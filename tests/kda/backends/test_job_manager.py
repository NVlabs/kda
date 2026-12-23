# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for :class:`kda.backends.jobs.JobManager` and async ``gpu-run``."""

from __future__ import annotations

import asyncio
import csv
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from kda import gpu_locks
from kda.backends.executor import (
    DEFAULT_EXEC_HOOKS,
    BackendKind,
    ExecHooks,
    ExecPaths,
    ExecProvenance,
    ExecRequest,
    ExecResult,
    ExecutorCapacityError,
    ExecutorError,
    LeaseAttempt,
    QueueUpdate,
    resolve_exec_command,
)
from kda.backends.jobs import BACKEND_ERROR, JobManager
from kda.backends.native import NativeExecutor
from kda.tasks import resolve_task
from kda.tasks.workspace import stage_task_workspace

ROOT = Path(__file__).parents[3]


def _load_container_client():
    path = ROOT / "src" / "kda" / "resources" / "gpu-run"
    loader = importlib.machinery.SourceFileLoader("_test_gpu_run_cli", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ScriptedExecutor:
    """In-memory GpuExecutor running real local commands against request.work_dir."""

    def __init__(
        self,
        *,
        backend: BackendKind = "docker",
        capacity: int | None = 2,
        fail_first_with_foreign: bool = False,
        gate: asyncio.Event | None = None,
        slurm_job_id: int | None = None,
    ) -> None:
        self._backend = backend
        self._capacity = capacity
        self._fail_first_foreign = fail_first_with_foreign
        self._foreign_triggered = False
        self._gate = gate
        self._slurm_job_id = slurm_job_id
        self.requests: list[ExecRequest] = []

    @property
    def backend(self) -> BackendKind:
        return self._backend

    @property
    def capacity(self) -> int | None:
        return self._capacity

    async def execute(
        self, request: ExecRequest, hooks: ExecHooks = DEFAULT_EXEC_HOOKS
    ) -> ExecResult:
        self.requests.append(request)
        if self._capacity is not None and request.gpus > self._capacity:
            raise ExecutorCapacityError(f"exceeds capacity {self._capacity}")
        if request.lock_clock_mhz == 1999:
            hooks.on_status(
                QueueUpdate(
                    backend=self._backend,
                    phase="configuring",
                    locked_clock_mhz=None,
                    note="cannot lock the SM clock: denied",
                )
            )
            return ExecResult(exit_code=4, clock_answered=True, error_note="denied")

        hooks.on_status(
            QueueUpdate(
                backend=self._backend,
                phase="queued",
                position=1,
                queue_depth=1,
                slurm_job_id=self._slurm_job_id,
                slurm_state="PENDING" if self._slurm_job_id else None,
                slurm_reason="Priority" if self._slurm_job_id else None,
                note="queued on test executor",
            )
        )
        if self._gate is not None:
            await self._gate.wait()

        if self._fail_first_foreign and not self._foreign_triggered:
            self._foreign_triggered = True
            hooks.on_status(
                QueueUpdate(backend=self._backend, phase="running", gpus=("0",))
            )
            hooks.on_output("out", "contaminated-output-line\n")
            (request.work_dir / "contaminated.bin").write_bytes(b"bad")
            hooks.on_attempt_reset(
                2,
                "foreign process appeared on GPU 0",
                request.work_dir,
            )

        hooks.on_status(
            QueueUpdate(
                backend=self._backend,
                phase="running",
                gpus=("0",),
                # A card snaps some requests to a clock it supports (an H200 locks 1845 at 1830).
                locked_clock_mhz=1830 if request.lock_clock_mhz == 1845 else request.lock_clock_mhz,
                slurm_job_id=self._slurm_job_id,
                slurm_state="RUNNING" if self._slurm_job_id else None,
                note="running on GPU 0",
            )
        )
        paths = ExecPaths(
            workspace=str(request.work_dir),
            resources=None,
            python=sys.executable,
        )
        argv, clean_env, _dropped = resolve_exec_command(request, paths)
        cwd = request.work_dir / request.cwd if request.cwd else request.work_dir
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env={**os.environ, **clean_env},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(
                proc.communicate(), timeout=request.timeout_s
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return ExecResult(exit_code=124, timed_out=True)
        except asyncio.CancelledError:
            proc.kill()
            await proc.wait()
            raise

        if out_b:
            hooks.on_output("out", out_b.decode("utf-8", errors="replace"))
        if err_b:
            hooks.on_output("err", err_b.decode("utf-8", errors="replace"))
        code = int(proc.returncode or 0)
        return ExecResult(
            exit_code=code,
            clock_answered=request.lock_clock_mhz is not None,
            provenance=ExecProvenance(
                runtime_digest="test:1",
                gpu_model="Test GPU",
                driver_version="580.00",
                cuda_version="13.2",
            ),
            attempts=(
                LeaseAttempt(
                    leased_at=time.time(),
                    gpus=("0",),
                    started_at=time.time(),
                    ended_at=time.time(),
                    outcome="exit",
                    exit_code=code,
                ),
            ),
        )

    async def aclose(self) -> None:
        return None


def _make_cell(tmp_path: Path, task_name: str = "kda_forward") -> Path:
    cell = tmp_path / "cell"
    stage_task_workspace(resolve_task(task_name), cell)
    return cell


def test_instant_submit_workspace_isolation_artifact_collection_and_atomic_csv(
    tmp_path: Path,
):
    cell = _make_cell(tmp_path)
    repo = cell / "repo"
    kernel = repo / "solution" / "kernel.py"
    kernel.write_text("VERSION = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "solution/kernel.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "v1"], check=True)
    expected_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()

    gate = asyncio.Event()
    executor = _ScriptedExecutor(backend="slurm", gate=gate, slurm_job_id=482910)
    manager = JobManager(executor, cell)

    job_script = (
        "import json, pathlib, subprocess, sys\n"
        "assert 'VERSION = 1' in pathlib.Path('solution/kernel.py').read_text()\n"
        # Mutate solution/kernel.py inside work_dir to prove it NEVER writes back over repo/!
        "pathlib.Path('solution/kernel.py').write_text('CLOBBERED_BY_JOB\\n')\n"
        "pathlib.Path('profiles/trace.ncu-rep').write_bytes(b'NCU_DATA')\n"
        "jsonl = pathlib.Path('bench_results/run_1.jsonl')\n"
        "jsonl.parent.mkdir(exist_ok=True)\n"
        "jsonl.write_text(json.dumps({'rows': [{'id': 'w1', 'passed': True, 'speedup': 1.75}]}) + '\\n')\n"
        "subprocess.run([sys.executable, 'scripts/bench_record.py', 'record', "
        "'--kernel', 'kda_forward', '--mode', 'full', '--kernel-file', 'solution/kernel.py', "
        "'--jsonl', str(jsonl)], check=True)\n"
    )

    async def _run():
        t0 = time.monotonic()
        status, err = await manager.submit(
            argv=(sys.executable, "-c", job_script),
            gpus=1,
            timeout=60,
            git_sha=expected_sha,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert err is None and status is not None
        assert elapsed_ms < 500.0
        assert status.state == "queued"
        assert status.slurm_job_id == 482910
        assert status.slurm_state == "PENDING"
        assert status.slurm_reason == "Priority"
        assert status.log_path == f".runs/jobs/{status.job_id}/output.log"
        assert status.out_dir == f".runs/jobs/{status.job_id}/out/"

        # Agent edits repo/solution/kernel.py WHILE the GPU job is still queued/running!
        kernel.write_text("VERSION = 2  # agent concurrent edit\n", encoding="utf-8")

        gate.set()
        for _ in range(200):
            cur = manager.get_status(status.job_id)
            assert cur is not None
            if cur.state in ("completed", "failed", "timed_out", "cancelled"):
                break
            await asyncio.sleep(0.01)
        final = manager.get_status(status.job_id)
        await manager.aclose()
        return final

    final = asyncio.run(_run())
    assert final is not None
    assert final.state == "completed" and final.exit_code == 0
    # Slurm's reason for a pending job goes once the job runs.
    assert (final.slurm_state, final.slurm_reason) == ("RUNNING", None)

    # 1) Agent's concurrent edit in repo/ was NEVER overwritten!
    assert (
        kernel.read_text(encoding="utf-8") == "VERSION = 2  # agent concurrent edit\n"
    )

    # 2) Produced artifacts landed in repo/.runs/jobs/<id>/out/
    out_root = repo / ".runs" / "jobs" / final.job_id / "out"
    assert (out_root / "profiles" / "trace.ncu-rep").read_bytes() == b"NCU_DATA"
    assert (out_root / "bench_results" / "run_1.jsonl").is_file()

    # 3) Host-private snap/ and work/ were cleaned up; lock file is outside repo/
    assert not (cell / ".runs" / "jobs" / final.job_id / "snap").exists()
    assert not (cell / ".runs" / "jobs" / final.job_id / "work").exists()
    assert (cell / ".runs" / "benchmark.csv.lock").is_file()
    assert not (repo / "benchmark.csv.lock").exists()

    # 4) Atomic benchmark.csv row carries submit-time git_sha, job_id, and rewritten jsonl path!
    with (repo / "benchmark.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["git_sha"] == expected_sha
    assert rows[0]["git_dirty"] == "False"
    assert rows[0]["job_id"] == final.job_id
    assert rows[0]["geomean_speedup"] == "1.7500"
    assert (
        rows[0]["jsonl"] == f".runs/jobs/{final.job_id}/out/bench_results/run_1.jsonl"
    )
    assert (repo / rows[0]["jsonl"]).is_file()


def test_foreign_pid_attempt_reset_wipes_work_dir_and_resets_log(tmp_path: Path):
    cell = _make_cell(tmp_path, "gdn_prefill")
    repo = cell / "repo"
    executor = _ScriptedExecutor(fail_first_with_foreign=True)
    manager = JobManager(executor, cell)

    script = (
        "import pathlib\n"
        "assert not pathlib.Path('contaminated.bin').exists()\n"
        "pathlib.Path('profiles/clean.txt').write_text('ok\\n')\n"
        "print('clean-attempt-succeeded')\n"
    )

    async def _run():
        status, err = await manager.submit(argv=(sys.executable, "-c", script))
        assert err is None and status is not None
        for _ in range(200):
            cur = manager.get_status(status.job_id)
            assert cur is not None
            if cur.state == "completed":
                break
            await asyncio.sleep(0.01)
        final = manager.get_status(status.job_id)
        await manager.aclose()
        return final

    final = asyncio.run(_run())
    assert final is not None and final.state == "completed"
    log_text = (repo / final.log_path).read_text(encoding="utf-8")
    assert "contaminated-output-line" not in log_text
    assert "log reset for clean retry (attempt 2/3)" in log_text
    assert "clean-attempt-succeeded" in log_text
    out_root = repo / ".runs" / "jobs" / final.job_id / "out"
    assert not (out_root / "contaminated.bin").exists()
    assert (out_root / "profiles" / "clean.txt").read_text() == "ok\n"


def test_dangling_dataset_symlink_is_preserved(tmp_path: Path):
    cell = _make_cell(tmp_path, "kda_forward")
    repo = cell / "repo"
    ds_link = repo / "dataset" / "datasets"
    if ds_link.exists() or ds_link.is_symlink():
        ds_link.unlink()
    os.symlink(tmp_path / "missing-host-datasets", ds_link)
    assert ds_link.is_symlink() and not ds_link.exists()

    manager = JobManager(_ScriptedExecutor(), cell)

    async def _run():
        st, err = await manager.submit(
            argv=(
                sys.executable,
                "-c",
                "import os; assert os.path.islink('dataset/datasets')",
            )
        )
        assert err is None and st is not None
        for _ in range(100):
            cur = manager.get_status(st.job_id)
            if cur and cur.state in ("completed", "failed"):
                break
            await asyncio.sleep(0.01)
        final = manager.get_status(st.job_id)
        await manager.aclose()
        return final

    final = asyncio.run(_run())
    assert final is not None and final.state == "completed"


def test_dangling_dataset_symlink_becomes_a_binding_on_remote(tmp_path: Path):
    cell = _make_cell(tmp_path, "kda_forward")
    repo = cell / "repo"
    ds_link = repo / "dataset" / "datasets"
    if ds_link.exists() or ds_link.is_symlink():
        ds_link.unlink()
    os.symlink(tmp_path / "missing-host-datasets", ds_link)
    assert ds_link.is_symlink() and not ds_link.exists()

    remote_exec = _ScriptedExecutor(backend="kcoral", capacity=4)
    manager = JobManager(remote_exec, cell)

    async def _run():
        st, err = await manager.submit(
            argv=(
                sys.executable,
                "-c",
                "import os; assert not os.path.lexists('dataset/datasets')",
            )
        )
        assert err is None and st is not None
        for _ in range(100):
            cur = manager.get_status(st.job_id)
            if cur and cur.state in ("completed", "failed"):
                break
            await asyncio.sleep(0.01)
        final = manager.get_status(st.job_id)
        await manager.aclose()
        return final

    final = asyncio.run(_run())
    assert final is not None and final.state == "completed"
    assert remote_exec.requests[0].dataset_binding is not None
    assert remote_exec.requests[0].dataset_binding.names == ("kda-forward",)


def test_gpu_run_cli_end_to_end_over_unix_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    cell = _make_cell(tmp_path, "gdn_prefill")
    repo = cell / "repo"
    sock_path = cell / ".runs" / "gpu.sock"

    loop = asyncio.new_event_loop()
    gate = asyncio.Event()
    server_holder = {}
    ready = threading.Event()
    stop_ev = threading.Event()

    def _serve_thread() -> None:
        asyncio.set_event_loop(loop)

        async def _runner():
            executor = _ScriptedExecutor(backend="docker", capacity=2, gate=gate)
            manager = JobManager(executor, cell)
            srv = await manager.serve(sock_path)
            server_holder["srv"] = srv
            ready.set()
            while not stop_ev.is_set():
                await asyncio.sleep(0.02)
            await srv.aclose()

        loop.run_until_complete(_runner())
        loop.close()

    thread = threading.Thread(target=_serve_thread, daemon=True)
    thread.start()
    assert ready.wait(5.0)

    cli = _load_container_client()
    monkeypatch.setattr(cli, "SOCKET_PATH", str(sock_path))
    monkeypatch.setattr(cli, "_resolve_cwd", lambda: "")

    try:
        # 1) Capacity overflow returns exit 2 synchronously
        rc_cap = cli.main(["--gpus", "4", "--", "true"])
        assert rc_cap == 2
        capsys.readouterr()

        # 2) Clock lock refusal returns exit 4
        loop.call_soon_threadsafe(gate.set)
        rc_clk = cli.main(["--wait", "--lock-clock", "1999", "--", "true"])
        assert rc_clk == 4
        capsys.readouterr()

        # 3) Detached submit + status + ps + logs -f + wait
        loop.call_soon_threadsafe(gate.clear)
        rc_sub = cli.main(
            [
                "-d",
                "--json",
                "--",
                sys.executable,
                "-c",
                "import pathlib; print('stream-hello'); pathlib.Path('artifact.txt').write_text('42')",
            ]
        )
        assert rc_sub == 0
        sub_job = json.loads(capsys.readouterr().out)
        job_id = sub_job["job_id"]
        assert sub_job["state"] in ("queued", "running")

        assert cli.main(["status", job_id]) == 0
        assert f"job_id: {job_id}" in capsys.readouterr().out

        assert cli.main(["ps"]) == 0
        assert job_id in capsys.readouterr().out

        # Release gate after a short delay while `logs -f` follows live!
        def _release_soon():
            time.sleep(0.05)
            loop.call_soon_threadsafe(gate.set)

        threading.Thread(target=_release_soon, daemon=True).start()
        assert cli.main(["logs", job_id, "-f"]) == 0
        assert "stream-hello" in capsys.readouterr().out

        assert cli.main(["wait", job_id, "--json"]) == 0
        waited = json.loads(capsys.readouterr().out)
        assert waited["state"] == "completed"
        assert "artifact.txt" in waited["artifacts"]
        assert (
            repo / ".runs" / "jobs" / job_id / "out" / "artifact.txt"
        ).read_text() == "42"

        # 4) Cancel a queued job cleanly
        loop.call_soon_threadsafe(gate.clear)
        assert (
            cli.main(
                [
                    "-d",
                    "--json",
                    "--",
                    sys.executable,
                    "-c",
                    "import time; time.sleep(30)",
                ]
            )
            == 0
        )
        cancel_id = json.loads(capsys.readouterr().out)["job_id"]
        assert cli.main(["cancel", cancel_id, "--json"]) == 0
        cancelled = json.loads(capsys.readouterr().out)
        assert cancelled["state"] == "cancelled"
        assert cancelled["exit_code"] == 130

        # 5) By default gpu-run waits: its id, the output, a last line, the exit code
        loop.call_soon_threadsafe(gate.set)
        script = "print('blocking-hello'); raise SystemExit(3)"
        assert cli.main(["--", sys.executable, "-c", script]) == 3
        out, err = capsys.readouterr()
        assert "blocking-hello" in out
        assert re.search(r"\[gpu-run\] (j-\w+) submitted", err)
        assert re.search(r"\[gpu-run\] j-\w+ failed: exited 3 after", err)

        # 6) A job with no GPU within the window keeps its place, and says where
        loop.call_soon_threadsafe(gate.clear)
        monkeypatch.setattr(cli, "START_WINDOW_S", 0.3)
        script = "print('later-hello')"
        assert cli.main(["--", sys.executable, "-c", script]) == cli.STILL_RUNNING
        err = capsys.readouterr().err
        queued = re.search(
            r"\[gpu-run\] (j-\w+) queued: for \d+s, 0 older requests waiting", err
        )
        assert queued and "it stays queued, wait for it with: gpu-run wait" in err
        assert err.count("queued on test executor") == 2  # the note, then the line
        loop.call_soon_threadsafe(gate.set)
        assert cli.main(["wait", queued.group(1)]) == 0
        out, err = capsys.readouterr()
        assert "later-hello" in out and "completed: exited 0 after" in err

        # 7) --wait waits to the end, however long the job is queued
        loop.call_soon_threadsafe(gate.clear)

        def _release_after_the_window():
            time.sleep(cli.START_WINDOW_S * 2)
            loop.call_soon_threadsafe(gate.set)

        threading.Thread(target=_release_after_the_window, daemon=True).start()
        assert cli.main(["--wait", "--", sys.executable, "-c", "print('hi')"]) == 0
        assert "hi" in capsys.readouterr().out
    finally:
        stop_ev.set()
        thread.join(timeout=5.0)


def test_the_applied_clock_outlives_the_job(tmp_path: Path):
    """The clock a card applied, not the request, is what a finished or reattached job reports."""
    cell = _make_cell(tmp_path, "gdn_prefill")
    manager = JobManager(_ScriptedExecutor(backend="docker", capacity=2), cell)

    async def _run():
        st, err = await manager.submit(argv=(sys.executable, "-c", "pass"), lock_clock_mhz=1845)
        assert err is None and st is not None
        for _ in range(200):
            cur = manager.get_status(st.job_id)
            if cur and cur.state in ("completed", "failed"):
                break
            await asyncio.sleep(0.01)
        frame = manager._exit_frame(manager._jobs[st.job_id])
        final = manager.get_status(st.job_id)
        await manager.aclose()
        return final, frame

    final, frame = asyncio.run(_run())
    assert final is not None and final.state == "completed"
    assert (final.lock_clock_mhz, final.applied_clock_mhz) == (1845, 1830)
    assert frame["clock"] == 1830
    # A restarted broker reloads the job from meta.json and answers the same.
    again = JobManager(_ScriptedExecutor(backend="docker", capacity=2), cell)
    again._load_existing_jobs()  # what serve() does first
    reloaded = again.get_status(final.job_id)
    assert reloaded is not None and reloaded.applied_clock_mhz == 1830
    assert again._exit_frame(again._jobs[final.job_id])["clock"] == 1830


def _native_cell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A cell whose jobs run here, on one GPU that nothing else uses."""
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpu_locks, "foreign_pids", lambda *_a, **_k: [])
    cell = tmp_path / "cell"
    (cell / "repo").mkdir(parents=True)
    executor = NativeExecutor(
        sys.executable,
        gpu_indices=(0,),
        lock_dir=tmp_path / "locks",
        recheck_interval=0.02,
    )
    return cell, executor, JobManager(executor, cell)


def _job_records(cell: Path) -> dict[str, tuple[dict, dict]]:
    """Each job's ``(meta.json, gpu-jobs.jsonl record)``."""
    runs = cell / ".runs"
    lines = (runs / "gpu-jobs.jsonl").read_text(encoding="utf-8").splitlines()
    return {
        record["job_id"]: (
            json.loads((runs / "jobs" / record["job_id"] / "meta.json").read_text()),
            record,
        )
        for record in map(json.loads, lines)
    }


def test_a_job_cancelled_while_it_runs_keeps_its_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Cancelled once it held the GPU, a job's attempt is recorded; cancelled while it
    waited for the GPU, it had none."""
    cell, executor, manager = _native_cell(tmp_path, monkeypatch)
    started = tmp_path / "started"
    script = (
        f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); time.sleep(60)"
    )

    async def _run() -> tuple[str, str]:
        async with asyncio.timeout(20):
            running, _ = await manager.submit(argv=(sys.executable, "-c", script))
            while not started.exists():
                await asyncio.sleep(0.02)
            queued, _ = await manager.submit(argv=(sys.executable, "-c", "pass"))
            assert running is not None and queued is not None
            while manager.get_status(queued.job_id).position is None:
                await asyncio.sleep(0.02)
            await manager.cancel(queued.job_id)
            await manager.cancel(running.job_id)
            await manager.aclose()
            await executor.aclose()
        return running.job_id, queued.job_id

    running_id, queued_id = asyncio.run(_run())
    records = _job_records(cell)
    for meta, record in records.values():
        assert meta["status"]["state"] == record["state"] == "cancelled"
        assert meta["attempts"] == record["attempts"]
    assert records[queued_id][1]["attempts"] == []
    (attempt,) = records[running_id][1]["attempts"]
    assert attempt["outcome"] == "cancelled" and attempt["gpus"] == ["0"]
    assert attempt["leased"] <= attempt["started"] <= attempt["ended"]
    assert "exit" not in attempt


def test_a_job_whose_executor_fails_after_the_lease_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cell, executor, manager = _native_cell(tmp_path, monkeypatch)

    def _verify(_self, when: str) -> None:
        if when == "during":
            raise ExecutorError("the toolchain changed during the job")

    monkeypatch.setattr(NativeExecutor, "_verify_environment", _verify)

    async def _run() -> str:
        async with asyncio.timeout(20):
            status, _ = await manager.submit(argv=(sys.executable, "-c", "pass"))
            assert status is not None
            await manager._jobs[status.job_id].done_event.wait()
            await manager.aclose()
            await executor.aclose()
        return status.job_id

    job_id = asyncio.run(_run())
    meta, record = _job_records(cell)[job_id]
    assert (record["state"], record["exit"]) == ("failed", BACKEND_ERROR)
    assert meta["attempts"] == record["attempts"]
    (attempt,) = record["attempts"]
    assert attempt["outcome"] == "error" and attempt["gpus"] == ["0"]
    assert attempt["leased"] <= attempt["started"] <= attempt["ended"]
