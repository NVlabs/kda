# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every job reaches one terminal state, whenever it is cancelled or the broker closes."""

from __future__ import annotations

import asyncio
import json
import math
import os
import threading
import weakref
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from kda.backends import jobs
from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    MAX_JOB_TIMEOUT_S,
    ExecHooks,
    ExecRequest,
    ExecResult,
    ExecutorError,
    QueueUpdate,
)
from kda.backends.jobs import JobManager

Job = Callable[[ExecRequest, ExecHooks], Awaitable[ExecResult]]


class _Executor:
    backend = "docker"
    capacity = 8

    def __init__(self, job: Job) -> None:
        self._job = job

    async def execute(
        self, request: ExecRequest, hooks: ExecHooks = DEFAULT_EXEC_HOOKS
    ) -> ExecResult:
        return await self._job(request, hooks)

    async def aclose(self) -> None:
        return None


async def _write_artifact(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
    (request.work_dir / "artifact.txt").write_text("42")
    return ExecResult(exit_code=0)


async def _sleep(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
    await asyncio.sleep(60)
    return ExecResult(exit_code=0)


@pytest.fixture
def cell(tmp_path: Path) -> Path:
    (tmp_path / "cell" / "repo").mkdir(parents=True)
    return tmp_path / "cell"


def _run(coroutine) -> None:
    async def bounded() -> None:
        async with asyncio.timeout(20):
            await coroutine

    asyncio.run(bounded())


async def _submit(manager: JobManager) -> str:
    status, error = await manager.submit(argv=("x",))
    assert error is None and status is not None
    return status.job_id


@pytest.fixture
def held_harvest(monkeypatch: pytest.MonkeyPatch):
    """A harvest that waits: ``(it started, let it go on)``."""
    started, proceed = threading.Event(), threading.Event()
    collect = jobs.collect_artifacts

    def held(*args):
        started.set()
        assert proceed.wait(20)
        return collect(*args)

    monkeypatch.setattr(jobs, "collect_artifacts", held)
    yield started, proceed
    proceed.set()


def test_a_second_cancel_returns_too(cell: Path) -> None:
    async def run() -> None:
        cleaned_up = False

        async def job(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
            nonlocal cleaned_up
            try:
                await asyncio.sleep(60)
            finally:  # an executor removing its container
                await asyncio.sleep(0.1)
                cleaned_up = True
            return ExecResult(exit_code=0)

        manager = JobManager(_Executor(job), cell)
        job_id = await _submit(manager)
        first = asyncio.create_task(manager.cancel(job_id))
        await asyncio.sleep(0.05)
        again = await manager.cancel(job_id)
        assert again == await first == await manager.cancel(job_id)
        assert again.state == "cancelled" and again.exit_code == 130
        assert cleaned_up  # the second cancel did not interrupt it
        await manager.aclose()

    _run(run())


def test_a_cancelled_job_whose_executor_fails_to_clean_up_is_cancelled(
    cell: Path,
) -> None:
    async def run() -> None:
        async def job(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError as exc:
                raise RuntimeError("the container would not go") from exc
            return ExecResult(exit_code=0)

        manager = JobManager(_Executor(job), cell)
        status = await manager.cancel(await _submit(manager))
        assert status is not None and status.state == "cancelled"
        assert "the container would not go" in (status.note or "")

    _run(run())


@pytest.mark.parametrize("cycle", [False, True])
def test_a_failed_job_keeps_nothing_its_executor_held(cell: Path, cycle: bool) -> None:
    class Workspace:
        pass

    held: list[weakref.ref[Workspace]] = []

    async def job(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        workspace = Workspace()
        held.append(weakref.ref(workspace))
        try:
            raise ConnectionError
        except ConnectionError as exc:
            if cycle:
                _error = exc  # its traceback refers to this frame
            raise ExecutorError("lost") from exc

    async def scenario() -> None:
        manager = JobManager(_Executor(job), cell)
        job_id = await _submit(manager)
        await manager._jobs[job_id].done_event.wait()
        status = manager.get_status(job_id)
        assert status is not None and status.state == "failed"
        assert held[0]() is None
        await manager.aclose()

    _run(scenario())


def test_jobs_of_an_earlier_broker_have_failed(cell: Path) -> None:
    async def run() -> None:
        earlier = JobManager(_Executor(_sleep), cell)
        job_ids = [earlier.new_job(argv=("x",)).status.job_id for _ in range(5)]
        assert any((cell / ".runs/jobs").glob("*/snap"))

        manager = JobManager(_Executor(_sleep), cell)
        server = await manager.serve()
        assert [job.job_id for job in manager.list_jobs()] == job_ids
        assert {job.state for job in manager.list_jobs()} == {"failed"}
        assert not any((cell / ".runs/jobs").glob("*/snap"))
        assert await manager.cancel(job_ids[0]) == manager.list_jobs()[0]
        await server.aclose()

    _run(run())


def test_a_job_cancelled_while_its_outputs_are_collected_has_completed(
    cell: Path, held_harvest
) -> None:
    started, proceed = held_harvest

    async def run() -> None:
        manager = JobManager(_Executor(_write_artifact), cell)
        job_id = await _submit(manager)
        await asyncio.to_thread(started.wait, 20)
        cancels = [asyncio.create_task(manager.cancel(job_id)) for _ in range(2)]
        await asyncio.sleep(0.05)
        assert not any(task.done() for task in cancels)
        proceed.set()
        for status in await asyncio.gather(*cancels):
            assert status.state == "completed" and status.exit_code == 0
            assert status.artifacts == ("artifact.txt",)

    _run(run())


def test_the_broker_closes_while_outputs_are_collected(
    cell: Path, held_harvest
) -> None:
    started, proceed = held_harvest

    async def run() -> None:
        manager = JobManager(_Executor(_write_artifact), cell)
        server = await manager.serve()
        job_id = await _submit(manager)
        await asyncio.to_thread(started.wait, 20)
        closing = asyncio.create_task(server.aclose())
        await asyncio.sleep(0.05)
        proceed.set()
        await closing
        status = manager.get_status(job_id)
        assert status is not None and status.state == "completed"
        refused, error = await manager.submit(argv=("x",))
        assert refused is None and error is not None
        assert [path.name for path in (cell / ".runs/jobs").iterdir()] == [job_id]

    _run(run())


def test_the_broker_closes_over_running_and_cancelled_jobs(cell: Path) -> None:
    async def run() -> None:
        manager = JobManager(_Executor(_sleep), cell)
        job_ids = [await _submit(manager) for _ in range(3)]
        cancel = asyncio.create_task(manager.cancel(job_ids[0]))
        await asyncio.sleep(0)
        await manager.aclose()
        await cancel
        assert {job.state for job in manager.list_jobs()} == {"cancelled"}

    _run(run())


def test_a_job_whose_harvest_crashes_still_ends(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*_args):
        raise RecursionError("deep")

    monkeypatch.setattr(jobs, "collect_artifacts", crash)

    async def run() -> None:
        manager = JobManager(_Executor(_write_artifact), cell)
        job_id = await _submit(manager)
        await manager._jobs[job_id].done_event.wait()
        status = manager.get_status(job_id)
        assert status is not None and status.state == "failed"
        assert "deep" in (status.note or "")

    _run(run())


@pytest.mark.parametrize(
    ("requested", "used"),
    [(math.nan, jobs.DEFAULT_JOB_TIMEOUT_S), (math.inf, MAX_JOB_TIMEOUT_S)],
)
def test_a_timeout_that_is_no_duration_is_replaced(requested, used) -> None:
    assert jobs.normalize_job_timeout(requested) == used


def test_submit_copies_the_workspace_once_and_skips_profiler_reports(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profiles = cell / "repo" / "profiles"
    (profiles / "run").mkdir(parents=True)
    (profiles / "run" / "full.ncu-rep").write_bytes(b"a profile")
    (profiles / "run" / "notes.md").write_text("bottleneck\n")
    (cell / "repo" / "kernel.py").write_text("VERSION = 1\n")
    second_copy = threading.Event()
    materialize = jobs.materialize_work_dir

    def held(*args):
        assert second_copy.wait(20)
        materialize(*args)

    monkeypatch.setattr(jobs, "materialize_work_dir", held)
    seen: dict[str, str] = {}

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        for path in request.work_dir.rglob("*"):
            if path.is_file() and path.name != ".kda_job.json":
                seen[path.relative_to(request.work_dir).as_posix()] = path.read_text()
        return ExecResult(exit_code=0)

    async def run() -> None:
        manager = JobManager(_Executor(job), cell)
        job_id = await _submit(manager)  # does not wait for the second copy
        assert manager.list_jobs()[0].state == "queued"
        (cell / "repo" / "kernel.py").write_text("VERSION = 2\n")
        second_copy.set()
        await manager._jobs[job_id].done_event.wait()

    _run(run())
    assert seen == {
        "kernel.py": "VERSION = 1\n",
        "profiles/run/notes.md": "bottleneck\n",
    }


def test_a_job_cancelled_before_it_is_handed_over_never_runs(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    second_copy = threading.Event()
    monkeypatch.setattr(
        jobs, "materialize_work_dir", lambda *_args: second_copy.wait(20)
    )

    async def job(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        raise AssertionError("the job ran")

    async def run() -> None:
        manager = JobManager(_Executor(job), cell)
        job_id = await _submit(manager)
        cancel = asyncio.create_task(manager.cancel(job_id))
        await asyncio.sleep(0)
        second_copy.set()
        status = await cancel
        assert status is not None
        assert (status.state, status.note) == ("cancelled", "job cancelled")
        assert not list((cell / ".runs/jobs" / job_id).glob("*/"))

    _run(run())


def test_a_job_whose_workspace_cannot_be_copied_has_failed(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def half(_snap_dir: Path, work_dir: Path) -> None:
        work_dir.mkdir()
        (work_dir / "half-copied.bin").write_text("x")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(jobs, "materialize_work_dir", half)

    async def run() -> None:
        manager = JobManager(_Executor(_write_artifact), cell)
        job_id = await _submit(manager)
        await manager._jobs[job_id].done_event.wait()
        status = manager.get_status(job_id)
        assert status is not None and status.state == "failed"
        assert "No space left" in (status.note or "")
        assert status.artifacts == ()

    _run(run())


async def _connect(cell: Path, request: dict):
    cwd = os.getcwd()
    os.chdir(cell / ".runs")  # the path may be too long for a socket address
    try:
        reader, writer = await asyncio.open_unix_connection("gpu.sock")
    finally:
        os.chdir(cwd)
    writer.write((json.dumps(request) + "\n").encode())
    return reader, writer


def test_a_waiting_client_that_goes_away_leaves_its_job_running(cell: Path) -> None:
    release = asyncio.Event()

    async def chatter(_request: ExecRequest, hooks: ExecHooks) -> ExecResult:
        while not release.is_set():
            hooks.on_output("out", "x" * 4096 + "\n")
            await asyncio.sleep(0.001)
        return ExecResult(exit_code=0)

    async def run() -> None:
        manager = JobManager(_Executor(chatter), cell)
        server = await manager.serve()
        request = {"op": "submit", "v": jobs.PROTOCOL, "wait": True, "argv": ["x"]}
        reader, writer = await _connect(cell, request)
        first = json.loads(await reader.readline())
        assert first["v"] == jobs.PROTOCOL
        job_id = first["job"]["job_id"]
        await reader.readline()
        writer.transport.abort()
        await asyncio.sleep(0.2)
        assert not jobs.is_terminal_state(manager.get_status(job_id).state)
        # Waiting again replays what it said, then its end.
        request = {"op": "wait", "v": jobs.PROTOCOL, "job_id": job_id}
        reader, _writer = await _connect(cell, request)
        assert json.loads(await reader.readline())["job"]["job_id"] == job_id
        release.set()
        frames = [json.loads(line) async for line in reader]
        assert frames[0]["d"].startswith("x") and frames[-1]["exit"] == 0
        await server.aclose()

    _run(run())


def test_a_wait_that_times_out_says_the_job_goes_on(cell: Path) -> None:
    async def run() -> None:
        manager = JobManager(_Executor(_sleep), cell)
        server = await manager.serve()
        job_id = await _submit(manager)
        request = {"op": "wait", "v": jobs.PROTOCOL, "job_id": job_id, "timeout": 0.2}
        reader, _writer = await _connect(cell, request)
        frames = [json.loads(line) async for line in reader]
        assert frames[-1]["exit"] == jobs.STILL_RUNNING
        assert frames[-1]["job"]["state"] in ("queued", "running")
        assert not jobs.is_terminal_state(manager.get_status(job_id).state)
        await server.aclose()

    _run(run())


def test_unsupported_protocol_cannot_submit_a_job(cell: Path) -> None:
    async def run() -> None:
        manager = JobManager(_Executor(_sleep), cell)
        server = await manager.serve()
        for request in (
            {"op": "submit"},
            {"op": "submit", "v": 1},
            {"v": jobs.PROTOCOL},
        ):
            reader, _writer = await _connect(cell, {**request, "argv": ["x"]})
            assert json.loads(await reader.readline())["exit"] == 2
        assert not manager.list_jobs()
        await server.aclose()

    _run(run())


def test_a_command_that_exits_2_or_125_is_its_own_failure(cell: Path) -> None:
    async def exits(code: int):
        async def job(_request: ExecRequest, hooks: ExecHooks) -> ExecResult:
            hooks.on_status(QueueUpdate(backend="docker", phase="running"))
            return ExecResult(exit_code=code)

        return job

    async def run() -> None:
        for code in (2, jobs.BACKEND_ERROR):
            manager = JobManager(_Executor(await exits(code)), cell)
            server = await manager.serve()
            reader, _writer = await _connect(
                cell, {"op": "submit", "v": jobs.PROTOCOL, "argv": ["x"]}
            )
            answer = json.loads(await reader.readline())
            assert answer["ok"] is True  # it ran: not a refusal
            job_id = answer["job"]["job_id"]
            await manager._jobs[job_id].done_event.wait()
            status = manager.get_status(job_id)
            assert (status.exit_code, status.backend_error) == (code, False)
            await server.aclose()

    _run(run())


@pytest.mark.parametrize("wait", [True, False])
def test_a_refused_request_to_lock_the_clock_is_answered(cell: Path, wait) -> None:
    async def run() -> None:
        manager = JobManager(_Executor(_sleep), cell)
        server = await manager.serve()
        request = {
            "op": "submit",
            "v": jobs.PROTOCOL,
            "wait": wait,
            "argv": ["x"],
            "gpus": 99,
        }
        reader, _writer = await _connect(cell, request | {"lock_clock_mhz": 1005})
        frames = [json.loads(line) async for line in reader]
        assert "clock" in frames[0] and frames[0]["clock"] is None
        assert frames[-1]["exit"] == 2
        await server.aclose()

    _run(run())


def test_a_job_that_ends_before_its_clock_is_locked_is_answered_unlocked(
    cell: Path,
) -> None:
    async def fails_to_start(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        return ExecResult(exit_code=1, error_note="the image could not be inspected")

    async def run() -> None:
        manager = JobManager(_Executor(fails_to_start), cell)
        server = await manager.serve()
        request = {
            "op": "submit",
            "v": jobs.PROTOCOL,
            "wait": True,
            "argv": ["x"],
            "lock_clock_mhz": 1005,
        }
        reader, _writer = await _connect(cell, request)
        frames = [json.loads(line) async for line in reader]
        assert frames[-1]["exit"] == 1
        assert "clock" in frames[-1] and frames[-1]["clock"] is None
        await server.aclose()

    _run(run())
