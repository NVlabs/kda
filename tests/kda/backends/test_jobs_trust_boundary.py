# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host-side job manager against an agent that controls its repository and its jobs."""

from __future__ import annotations

import asyncio
import csv
import errno
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest

from kda.backends import agent_files, jobs
from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    ExecHooks,
    ExecRequest,
    ExecResult,
)
from kda.backends.jobs import PROTOCOL, JobManager, JobStatus

ROOT = Path(__file__).parents[3]
ARGV = {"argv": ["x"]}
Job = Callable[[ExecRequest, ExecHooks], Awaitable[ExecResult]]


async def _succeed(_request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
    return ExecResult(exit_code=0)


class _Executor:
    """A GpuExecutor whose job is a Python coroutine."""

    backend = "docker"
    capacity = 8

    def __init__(self, job: Job = _succeed) -> None:
        self._job = job

    async def execute(
        self, request: ExecRequest, hooks: ExecHooks = DEFAULT_EXEC_HOOKS
    ) -> ExecResult:
        return await self._job(request, hooks)

    async def aclose(self) -> None:
        return None


@pytest.fixture
def cell(tmp_path: Path) -> Path:
    repo = tmp_path / "cell" / "repo"
    repo.mkdir(parents=True)
    (tmp_path / "cell" / "TASK.md").write_text("task\n")
    (repo / "kernel.py").write_text("VERSION = 1\n")
    return repo.parent


def _run(cell: Path, job: Job = _succeed) -> tuple[JobStatus, str]:
    """Run one job to its end: ``(its status, the broker's log of it)``."""

    async def run() -> tuple[JobStatus, str]:
        manager = JobManager(_Executor(job), cell)
        status, error = await manager.submit(argv=("x",))
        assert error is None and status is not None
        entry = manager._jobs[status.job_id]
        await asyncio.wait_for(entry.done_event.wait(), 20)
        return entry.status, entry.read_log()

    return asyncio.run(run())


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=x", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _job_metadata(cell: Path, **git) -> dict:
    """Submit one job and return the ``.kda_job.json`` it saw."""
    seen: list[dict] = []

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        seen.append(json.loads((request.work_dir / ".kda_job.json").read_text()))
        return ExecResult(exit_code=0)

    async def run() -> None:
        manager = JobManager(_Executor(job), cell)
        status, error = await manager.submit(argv=("x",), **git)
        assert error is None and status is not None
        await manager._jobs[status.job_id].done_event.wait()

    asyncio.run(run())
    return seen[0]


def test_submit_runs_none_of_the_commands_the_repository_configures(
    cell: Path, tmp_path: Path
) -> None:
    repo, marker = cell / "repo", tmp_path / "ran-on-host"
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "i")
    _git(repo, "config", "core.fsmonitor", f"touch {marker}")

    _job_metadata(cell)

    assert not marker.exists()


def test_a_job_records_the_git_state_its_client_reports(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = cell / "repo"
    loader = importlib.machinery.SourceFileLoader(
        "_git_state_client", str(ROOT / "src" / "kda" / "resources" / "gpu-run")
    )
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    client = importlib.util.module_from_spec(spec)
    loader.exec_module(client)
    monkeypatch.setattr(client, "REPO_ROOT", str(repo))
    assert client._git_state() == {}  # no repository

    _git(repo, "init", "-q")
    assert _job_metadata(cell, **client._git_state())["git_sha"] == "unknown"
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "i")
    sha = _git(repo, "rev-parse", "HEAD")
    (repo / "benchmark.csv").write_text("not a source change\n")
    assert client._git_state() == {"git_sha": sha, "git_dirty": False}
    (repo / "kernel.py").write_text("VERSION = 2\n")
    assert client._git_state() == {"git_sha": sha, "git_dirty": True}

    recorded = _job_metadata(cell, **client._git_state())
    assert recorded["git_sha"] == sha and recorded["git_dirty"] is True
    assert _job_metadata(cell, git_sha="x\ny")["git_sha"] == "unknown"


async def _request(sock: Path, request: dict) -> list[dict]:
    cwd = os.getcwd()
    os.chdir(sock.parent)  # the path may be too long for a socket address
    try:
        reader, writer = await asyncio.open_unix_connection(sock.name)
    finally:
        os.chdir(cwd)
    writer.write((json.dumps({"v": PROTOCOL, **request}) + "\n").encode())
    frames = [json.loads(line) async for line in reader]
    writer.close()
    return frames


def test_paths_the_agent_replaces_neither_leak_nor_redirect_the_broker(
    cell: Path, tmp_path: Path
) -> None:
    repo = cell / "repo"
    secret, host_dir, host_file = (tmp_path / name for name in ("s", "dir", "file"))
    secret.write_text("HOLDOUT SEEDS\n")
    host_dir.mkdir()
    host_file.write_text("orig\n")

    async def run() -> tuple[JobStatus, list[dict]]:
        go = asyncio.Event()

        async def job(request: ExecRequest, hooks: ExecHooks) -> ExecResult:
            await go.wait()
            (request.work_dir / "authorized_keys").write_text("attacker\n")
            rows = request.work_dir / "bench_results" / ".kda_benchmark_rows.jsonl"
            rows.parent.mkdir()
            rows.write_text(json.dumps({"ts_utc": "PWNED"}) + "\n")
            hooks.on_output("out", "the job's output\n")
            return ExecResult(exit_code=0)

        manager = JobManager(_Executor(job), cell)
        server = await manager.serve()
        [accepted] = await _request(cell / ".runs/gpu.sock", {"op": "submit"} | ARGV)
        job_id = accepted["job"]["job_id"]
        published = repo / ".runs/jobs" / job_id
        (published / "out").rmdir()
        (published / "out").symlink_to(host_dir)
        (published / "output.log").unlink()
        (published / "output.log").symlink_to(secret)
        (repo / "benchmark.csv").symlink_to(host_file)
        go.set()
        await manager._jobs[job_id].done_event.wait()
        logs = await _request(cell / ".runs/gpu.sock", {"op": "logs", "job_id": job_id})
        await server.aclose()
        return manager._jobs[job_id].status, logs

    status, logs = asyncio.run(run())

    log = "".join(frame.get("d", "") for frame in logs)
    assert "the job's output" in log and "HOLDOUT" not in log
    assert list(host_dir.iterdir()) == []
    assert host_file.read_text() == "orig\n"
    assert secret.read_text() == "HOLDOUT SEEDS\n"
    # The agent broke its own output directory: it is told, not shown a success.
    assert status.state == "failed" and status.exit_code == jobs.BACKEND_ERROR
    assert "authorized_keys" in status.note and "benchmark.csv" in status.note
    assert status.note in log


@pytest.mark.parametrize("linked", [".runs", ".runs/jobs"])
def test_submit_refuses_a_linked_output_directory(
    cell: Path, tmp_path: Path, linked: str
) -> None:
    host_dir = tmp_path / "host"
    host_dir.mkdir()
    link = cell / "repo" / linked
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(host_dir)

    async def run() -> dict | None:
        manager = JobManager(_Executor(), cell)
        status, error = await manager.submit(argv=("x",))
        assert status is None
        return error

    error = asyncio.run(run())
    assert error is not None and error["ok"] is False and error["exit"] == 1
    assert list(host_dir.iterdir()) == []
    assert list((cell / ".runs/jobs").iterdir()) == []


@pytest.mark.parametrize("component", [".runs", ".runs/jobs", "out", "out/a"])
def test_a_component_swapped_during_the_harvest_stays_in_the_repository(
    cell: Path, tmp_path: Path, component: str
) -> None:
    repo, host_dir = cell / "repo", tmp_path / "host"
    (host_dir / "jobs").mkdir(parents=True)
    before = sorted(host_dir.rglob("*"))
    stop, swapped = threading.Event(), threading.Event()
    swaps = 0

    def swap(target: Path) -> None:
        nonlocal swaps
        aside = target.with_name(target.name + "-aside")
        while not stop.is_set():
            try:
                target.rename(aside)
                target.symlink_to(host_dir)
                target.unlink()
                aside.rename(target)
                swaps += 1
                swapped.set()
            except OSError:
                continue

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        for index in range(300):
            path = request.work_dir / "a" / "b" / f"{index}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        target = repo / component
        if component.startswith("out"):
            target = repo / ".runs/jobs" / request.exec_id / component
        target.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=swap, args=(target,), daemon=True).start()
        # On a loaded host the thread may not run before the harvest ends.
        await asyncio.to_thread(swapped.wait, 10)
        return ExecResult(exit_code=0)

    try:
        _run(cell, job)
    finally:
        stop.set()
    assert swaps > 0
    assert sorted(host_dir.rglob("*")) == before


def test_a_snapshot_holds_regular_files_only(cell: Path, tmp_path: Path) -> None:
    repo = cell / "repo"
    secret = tmp_path / "secret.py"
    secret.write_text("HOLDOUT")
    (tmp_path / "dir").mkdir()
    (tmp_path / "dir" / "holdout.py").write_text("HOLDOUT")
    (repo / "link.py").symlink_to(secret)
    (repo / "linked_dir").symlink_to(tmp_path / "dir")
    (repo / ".kda_job.json").symlink_to(secret)
    os.mkfifo(repo / "fifo")
    (repo / "profiles").mkdir()
    (repo / "run.sh").write_text("true\n")
    (repo / "run.sh").chmod(0o755)
    seen: set[str] = set()

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        work = request.work_dir
        seen.update(path.relative_to(work).as_posix() for path in work.rglob("*"))
        assert os.access(work / "run.sh", os.X_OK)
        assert not os.access(work / "kernel.py", os.X_OK)
        return ExecResult(exit_code=0)

    assert _run(cell, job)[0].state == "completed"
    assert seen == {"kernel.py", "run.sh", "profiles", ".kda_job.json"}
    assert secret.read_text() == "HOLDOUT"


@pytest.mark.parametrize("swapped_to", ["link", "fifo"])
def test_a_file_swapped_while_it_is_snapshotted_is_refused(
    cell: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swapped_to: str
) -> None:
    kernel, secret = cell / "repo" / "kernel.py", tmp_path / "secret"
    secret.write_text("HOLDOUT")
    walk = agent_files.walk

    def swapping(*args):
        for item in walk(*args):
            if item[0] == "kernel.py":
                kernel.unlink()
                if swapped_to == "link":
                    kernel.symlink_to(secret)
                else:
                    os.mkfifo(kernel)
            yield item

    monkeypatch.setattr(agent_files, "walk", swapping)

    async def run() -> dict | None:
        status, error = await JobManager(_Executor(), cell).submit(argv=("x",))
        assert status is None
        return error

    error = asyncio.run(asyncio.wait_for(run(), 20))
    assert error is not None and "kernel.py" in error["error"]
    assert list((cell / ".runs/jobs").iterdir()) == []


def test_a_sparse_file_is_not_copied(cell: Path) -> None:
    with (cell / "repo" / "sparse.bin").open("wb") as sparse:
        sparse.truncate(1 << 40)

    async def run() -> dict | None:
        status, error = await JobManager(_Executor(), cell).submit(argv=("x",))
        assert status is None
        return error

    error = asyncio.run(run())
    assert error is not None and "sparse.bin" in error["error"]
    assert "4 GiB" in error["error"]
    (cell / "repo" / "sparse.bin").unlink()

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        with (request.work_dir / "a-sparse.bin").open("wb") as artifact:
            artifact.truncate(1 << 40)
        (request.work_dir / "b.txt").write_text("kept")
        return ExecResult(exit_code=0)

    status, _log = _run(cell, job)
    assert status.artifacts == ("b.txt",)
    assert status.state == "failed" and "a-sparse.bin" in status.note


def test_artifacts_are_the_regular_files_a_job_changed(
    cell: Path, tmp_path: Path
) -> None:
    repo, secret = cell / "repo", tmp_path / "secret"
    secret.write_text("HOLDOUT")
    (repo / "same.py").write_text("1234")
    (repo / "changed.py").write_text("1234")

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        work = request.work_dir
        stat = (work / "changed.py").stat()
        (work / "changed.py").write_text("5678")
        os.utime(work / "changed.py", ns=(stat.st_atime_ns, stat.st_mtime_ns))
        (work / "same.py").write_text("1234")
        (work / "new").mkdir()
        (work / "new/tool.sh").write_text("true\n")
        (work / "new/tool.sh").chmod(0o755)
        (work / "link").symlink_to(secret)
        (work / "linked_dir").symlink_to(tmp_path)
        os.mkfifo(work / "fifo")
        # What the agent put at an artifact's name is replaced, not written through.
        out = repo / ".runs/jobs" / request.exec_id / "out"
        os.link(repo / "same.py", out / "changed.py")
        return ExecResult(exit_code=0)

    status, _log = _run(cell, job)
    assert status.state == "completed", status.note
    assert status.artifacts == ("changed.py", "new/tool.sh")
    out = repo / status.out_dir
    assert (out / "changed.py").read_text() == "5678"
    assert os.access(out / "new/tool.sh", os.X_OK)
    assert (repo / "same.py").read_text() == "1234"
    assert {p.name for p in out.rglob("*")} == {"changed.py", "new", "tool.sh"}


def test_a_failed_harvest_is_not_reported_as_a_success(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(_src: int, _dst: int) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        (request.work_dir / "report.txt").write_text("numbers")
        (request.work_dir / "bench_results").mkdir()
        (request.work_dir / "bench_results/.kda_benchmark_rows.jsonl").write_text(
            '{"kernel": "k"}\n{"kernel": "trunc'
        )
        monkeypatch.setattr(agent_files, "copy_file", full_disk)
        return ExecResult(exit_code=0)

    status, log = _run(cell, job)
    assert status.state == "failed" and status.exit_code == jobs.BACKEND_ERROR
    assert status.artifacts == ()
    assert "report.txt: No space left on device" in status.note
    assert "benchmark.csv: 1 unreadable rows" in status.note
    assert status.note in log
    with (cell / "repo/benchmark.csv").open() as rows:
        assert [row["kernel"] for row in csv.DictReader(rows)] == ["k"]


def test_rows_a_job_appends_itself_are_tagged_with_the_job(cell: Path) -> None:
    header = ",".join(jobs.BENCHMARK_CSV_FIELDS) + "\n"

    async def job(request: ExecRequest, _hooks: ExecHooks) -> ExecResult:
        path = request.work_dir / "benchmark.csv"
        with path.open("a") as rows:
            rows.write("" if path.stat().st_size else header)
            rows.write("t,sha,False,k\n")
        return ExecResult(exit_code=0)

    first, second = _run(cell, job)[0], _run(cell, job)[0]
    with (cell / "repo/benchmark.csv").open() as rows:
        assert [(row["kernel"], row["job_id"]) for row in csv.DictReader(rows)] == [
            ("k", first.job_id),
            ("k", second.job_id),
        ]


def test_a_job_cannot_grow_its_log_without_end(
    cell: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs, "MAX_LOG_BYTES", 1000)

    async def job(_request: ExecRequest, hooks: ExecHooks) -> ExecResult:
        for _ in range(100):
            hooks.on_output("out", "x" * 99 + "\n")
        return ExecResult(exit_code=0)

    status, log = _run(cell, job)
    assert len(log) < 1200 and "the log is full" in log
    assert (cell / "repo" / status.log_path).read_text() == log
