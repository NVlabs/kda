# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and real-subprocess tests for :class:`kda.backends.native.NativeExecutor`."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from kda import gpu_clocks, gpu_locks
from kda.backends.executor import (
    ExecHooks,
    ExecRequest,
    ExecutorCapacityError,
    GpuExecutor,
)
from kda.backends.native import EnvironmentDriftError, NativeExecutor
from kda.judge import gpu_lease



@pytest.fixture(autouse=True)
def _no_real_clock_readback(monkeypatch):
    """The lock path reads the applied clock back with nvidia-smi: never from the test host's GPU."""
    monkeypatch.setattr(gpu_clocks, "applied_sm_clock", lambda _gpu: None)

def _patch_no_foreign(monkeypatch):
    for name in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gpu_locks, "foreign_pids", lambda *_a, **_k: [])


def test_native_executor_streams_live_output_rewrites_paths_and_sanitizes_env(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    executor = NativeExecutor(
        sys.executable,
        gpu_indices=(2,),
        lock_dir=tmp_path / "locks",
    )
    assert isinstance(executor, GpuExecutor)
    assert executor.backend == "native"
    assert executor.capacity == 1

    work_dir = tmp_path / "work"
    (work_dir / "solution").mkdir(parents=True)
    script = work_dir / "solution" / "probe.py"
    script.write_text(
        "import os, sys\n"
        "print('CUDA=' + os.environ.get('CUDA_VISIBLE_DEVICES', ''))\n"
        "print('KEY=' + os.environ.get('ANTHROPIC_API_KEY', 'clean'))\n"
        "print('ARG=' + sys.argv[1])\n"
        "sys.stderr.write('err-line\\n')\n"
    )
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    hooks = ExecHooks(
        on_output=lambda s, d: (out_chunks if s == "out" else err_chunks).append(d)
    )

    async def _run():
        try:
            req = ExecRequest(
                exec_id="j-native-1",
                work_dir=work_dir,
                cwd="solution",
                argv=(
                    sys.executable,
                    "/workspace/repo/solution/probe.py",
                    "/workspace/repo/data.bin",
                ),
                env={"ANTHROPIC_API_KEY": "leak"},
            )
            return await executor.execute(req, hooks)
        finally:
            await executor.aclose()

    res = asyncio.run(_run())
    assert res.exit_code == 0
    assert res.provenance is not None
    assert res.provenance.runtime_digest.startswith("native:")
    stdout = "".join(out_chunks)
    assert "CUDA=2\n" in stdout
    assert "KEY=clean\n" in stdout
    assert f"ARG={work_dir.resolve()}/data.bin\n" in stdout
    assert "".join(err_chunks) == "err-line\n"


def test_native_executor_pin_environment_detects_drift_and_locks_resources_ro(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    monkeypatch.setattr("kda.backends.native._import_roots", lambda _py, _env: ())
    toolchain_dir = tmp_path / "toolchain"
    toolchain_dir.mkdir()
    lib_file = toolchain_dir / "helper.py"
    lib_file.write_text("VALUE = 1\n")

    snap = tmp_path / "snapshot"
    (snap / "kda").mkdir(parents=True)
    (snap / "kda" / "__init__.py").write_text("SNAP = True\n")
    (snap / "task").mkdir(parents=True)
    (snap / "task" / "eval.py").write_text(
        "import os, pathlib, sys\n"
        "import kda\n"
        "root = pathlib.Path(os.environ['BENCH_REPO_ROOT'])\n"
        "try:\n"
        "    (root / 'task' / 'tamper.txt').write_text('x')\n"
        "    sys.exit(9)\n"
        "except PermissionError:\n"
        "    pass\n"
        "print('RO_OK', kda.SNAP)\n"
    )

    executor = NativeExecutor(
        sys.executable,
        env_roots=(toolchain_dir,),
        gpu_indices=(0,),
        lock_dir=tmp_path / "locks",
        pin_environment=True,
    )
    work_dir = tmp_path / "eval_work"
    work_dir.mkdir()
    outputs: list[str] = []

    async def _run_clean_then_tamper():
        try:
            req = ExecRequest(
                exec_id="eval-ro",
                work_dir=work_dir,
                resources_dir=snap,
                prepend_pythonpath=True,
                build_command=lambda p: (
                    [p.python, f"{p.resources}/task/eval.py"],
                    {"BENCH_REPO_ROOT": p.resources or ""},
                ),
            )
            ok = await executor.execute(
                req, ExecHooks(on_output=lambda _s, d: outputs.append(d))
            )
            assert ok.exit_code == 0

            # Mutate the pinned toolchain during the next run
            tamper_req = ExecRequest(
                exec_id="eval-drift",
                work_dir=work_dir,
                argv=(
                    sys.executable,
                    "-c",
                    f"import pathlib; pathlib.Path({str(lib_file)!r}).write_text('VALUE = 2\\n')",
                ),
            )
            with pytest.raises(EnvironmentDriftError, match="changed during"):
                await executor.execute(tamper_req)
        finally:
            await executor.aclose()

    asyncio.run(_run_clean_then_tamper())
    assert "RO_OK True\n" in "".join(outputs)


@pytest.mark.parametrize("wanted", [True, False])
def test_native_executor_links_the_datasets_into_the_resources(
    tmp_path: Path, monkeypatch, wanted: bool
):
    _patch_no_foreign(monkeypatch)
    datasets, snap, work_dir = (tmp_path / n for n in ("ds", "snapshot", "work"))
    for path in (datasets / "kda-forward", snap / "datasets", work_dir):
        path.mkdir(parents=True)
    monkeypatch.setattr("kda.backends.native.datasets_root", lambda: datasets)
    executor = NativeExecutor(
        sys.executable, gpu_indices=(0,), lock_dir=tmp_path / "locks"
    )
    outputs: list[str] = []

    async def _run():
        try:
            request = ExecRequest(
                exec_id="eval-ds",
                work_dir=work_dir,
                resources_dir=snap,
                datasets=wanted,
                build_command=lambda p: (["ls", f"{p.resources}/datasets"], {}),
            )
            return await executor.execute(
                request, ExecHooks(on_output=lambda _s, d: outputs.append(d))
            )
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).exit_code == 0
    assert "".join(outputs) == ("kda-forward\n" if wanted else "")


def test_native_executor_dedicated_mode_cancel_and_timeout_reap_process_group(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc-123")
    executor = NativeExecutor(
        sys.executable,
        lease_gpus=False,
        lock_dir=tmp_path / "locks",
    )
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    child_pid_file = tmp_path / "grandchild.pid"

    spawner = (
        "import os, pathlib, subprocess, sys, time\n"
        f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(child_pid_file)!r}).write_text(str(p.pid))\n"
        "time.sleep(60)\n"
    )

    async def _run():
        try:
            with pytest.raises(ExecutorCapacityError):
                await executor.execute(
                    ExecRequest(
                        exec_id="multi", work_dir=work_dir, argv=("true",), gpus=2
                    )
                )

            cancel_ev = asyncio.Event()

            async def _cancel_when_ready():
                for _ in range(200):
                    if child_pid_file.exists():
                        break
                    await asyncio.sleep(0.01)
                cancel_ev.set()

            watcher = asyncio.create_task(_cancel_when_ready())
            cancelled = await executor.execute(
                ExecRequest(
                    exec_id="cancel-tree",
                    work_dir=work_dir,
                    argv=(sys.executable, "-c", spawner),
                    timeout_s=30.0,
                ),
                cancel_event=cancel_ev,
            )
            await watcher
            assert cancelled.exit_code == 130 and cancelled.cancelled is True

            grandchild_pid = int(child_pid_file.read_text())
            for _ in range(50):
                if not Path(f"/proc/{grandchild_pid}").exists():
                    break
                await asyncio.sleep(0.01)
            assert not Path(f"/proc/{grandchild_pid}").exists()

            # Timeout case + ClockLockDenied case
            timed_out = await executor.execute(
                ExecRequest(
                    exec_id="timeout-1",
                    work_dir=work_dir,
                    argv=(sys.executable, "-c", "import time; time.sleep(10)"),
                    timeout_s=0.05,
                )
            )
            assert timed_out.exit_code == 124 and timed_out.timed_out is True

            monkeypatch.setattr(
                gpu_clocks,
                "lock_sm_clock",
                lambda *_a: (_ for _ in ()).throw(gpu_clocks.ClockLockDenied("denied")),
            )
            denied = await executor.execute(
                ExecRequest(
                    exec_id="clock-denied",
                    work_dir=work_dir,
                    argv=(sys.executable, "-c", "pass"),
                    lock_clock_mhz=1400,
                )
            )
            assert (
                denied.exit_code == gpu_clocks.NO_PERMISSION
                and denied.clock_answered is True
            )
        finally:
            await executor.aclose()

    asyncio.run(_run())
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "GPU-abc-123"


def test_native_executor_job_cannot_modify_the_shared_resources(
    tmp_path: Path, monkeypatch
):
    _patch_no_foreign(monkeypatch)
    snap = tmp_path / "snapshot"
    (snap / "kda").mkdir(parents=True)
    shared = snap / "kda" / "harness.py"
    shared.write_text("VALUE = 1\n")
    shared.chmod(0o640)
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    poison = (
        "import os, pathlib\n"
        "path = pathlib.Path(os.environ['BENCH_REPO_ROOT']) / 'kda' / 'harness.py'\n"
        "path.chmod(0o644)\n"
        "path.write_text('VALUE = 2\\n')\n"
    )
    executor = NativeExecutor(sys.executable, lease_gpus=False)

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(
                    exec_id="poison",
                    work_dir=work_dir,
                    resources_dir=snap,
                    build_command=lambda p: (
                        [p.python, "-c", poison],
                        {"BENCH_REPO_ROOT": p.resources or ""},
                    ),
                )
            )
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).exit_code == 0
    assert shared.read_text() == "VALUE = 1\n"
    assert shared.stat().st_mode & 0o777 == 0o640
    assert not (tmp_path / ".poison.resources").exists()


def _await_gone(pids: list[int]) -> None:
    deadline = time.monotonic() + 5.0
    while any(Path(f"/proc/{pid}").exists() for pid in pids):
        assert time.monotonic() < deadline, f"job processes survived: {pids}"
        time.sleep(0.01)


@pytest.mark.parametrize(
    ("command", "exit_code"), [("echo done", 0), ("sleep 60", 124)]
)
def test_native_executor_leaves_no_process_of_a_job_behind(
    tmp_path: Path, command: str, exit_code: int
):
    executor = NativeExecutor(sys.executable, lease_gpus=False)
    # Children that hold stdout open, one of them in a session of its own.
    script = (
        "sleep 60 & echo $! >> pids; setsid sleep 60 & echo $! >> pids; "
        f"(setsid sleep 60 & echo $! >> pids); {command}"
    )

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(
                    exec_id="stray",
                    work_dir=tmp_path,
                    argv=("bash", "-c", script),
                    timeout_s=1.0,
                )
            )
        finally:
            await executor.aclose()

    started = time.monotonic()
    result = asyncio.run(_run())
    assert time.monotonic() - started < 15.0
    assert result.exit_code == exit_code
    assert result.timed_out is (exit_code == 124)
    pids = [int(pid) for pid in (tmp_path / "pids").read_text().split()]
    assert len(pids) == 3
    _await_gone(pids)


def test_native_job_ends_when_its_executor_is_killed(tmp_path: Path):
    script = textwrap.dedent(
        """
        import asyncio, sys
        from pathlib import Path
        from kda.backends.executor import ExecRequest
        from kda.backends.native import NativeExecutor

        request = ExecRequest(
            exec_id="orphan",
            work_dir=Path(sys.argv[1]),
            argv=("bash", "-c", "echo $$ > pid.tmp; mv pid.tmp pid; sleep 60"),
        )
        executor = NativeExecutor(sys.executable, lease_gpus=False)
        asyncio.run(executor.execute(request))
        """
    )
    executor = subprocess.Popen([sys.executable, "-c", script, str(tmp_path)])
    try:
        pid_file = tmp_path / "pid"
        deadline = time.monotonic() + 20.0
        while not pid_file.exists():
            assert executor.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        executor.kill()
        executor.wait()
    _await_gone([int(pid_file.read_text())])


def test_native_job_cannot_read_its_supervisor(tmp_path: Path):
    executor = NativeExecutor(sys.executable, lease_gpus=False)

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(
                    exec_id="spy",
                    work_dir=tmp_path,
                    argv=("bash", "-c", "cat /proc/$PPID/environ"),
                )
            )
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).exit_code != 0


def _visible_to_job(executor: NativeExecutor, work_dir: Path) -> str:
    chunks: list[str] = []

    async def _run():
        try:
            return await executor.execute(
                ExecRequest(
                    exec_id="j",
                    work_dir=work_dir,
                    argv=("bash", "-c", "echo $CUDA_VISIBLE_DEVICES"),
                ),
                ExecHooks(on_output=lambda _s, data: chunks.append(data)),
            )
        finally:
            await executor.aclose()

    assert asyncio.run(_run()).exit_code == 0
    return "".join(chunks).strip()


def test_default_pool_follows_cuda_visible_devices(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    locks = tmp_path / "locks"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert NativeExecutor(lock_dir=locks).capacity == 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    executor = NativeExecutor(lock_dir=locks)
    assert executor.capacity == 1
    assert _visible_to_job(executor, tmp_path) == "5"
    assert (locks / "gpu-5.lock").exists()

    # An explicit list is the operator's word.
    assert NativeExecutor(gpu_indices=(1, 2), lock_dir=locks).capacity == 2


def test_default_pool_follows_a_slurm_allocation(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    cards = {"GPU-first": 3, "GPU-second": 7}
    uuids = {index: uuid for uuid, index in cards.items()}
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=cards.__getitem__,
            nvmlDeviceGetHandleByIndex=lambda index: index,
            nvmlDeviceGetIndex=lambda handle: handle,
            nvmlDeviceGetUUID=uuids.__getitem__,
        ),
    )
    asked: list[str] = []

    def _probe(command, **_kwargs):
        asked.append(command[0])
        return SimpleNamespace(stdout='["second", "first"]')

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with monkeypatch.context() as patch:
        patch.setattr(gpu_lease.subprocess, "run", _probe)
        executor = NativeExecutor(sys.executable, lock_dir=tmp_path / "locks")
    assert asked == [sys.executable]
    assert executor.capacity == 2
    assert _visible_to_job(executor, tmp_path) == "GPU-second"
    assert (tmp_path / "locks" / "gpu-7.lock").exists()


def test_request_gives_up_on_its_gpu_after_lease_timeout(tmp_path: Path, monkeypatch):
    _patch_no_foreign(monkeypatch)
    locks = tmp_path / "locks"
    executor = NativeExecutor(gpus=["0"], lock_dir=locks, recheck_interval=0.02)

    def _execute(lease_timeout_s: float | None) -> asyncio.Task:
        request = ExecRequest(
            exec_id="j",
            work_dir=tmp_path,
            argv=("true",),
            lease_timeout_s=lease_timeout_s,
        )
        return asyncio.create_task(executor.execute(request))

    async def _run():
        held = gpu_locks.try_lock_card("0", locks)
        try:
            impatient, patient = _execute(0.1), _execute(None)
            gave_up = await asyncio.wait_for(impatient, 5.0)
            assert not patient.done()
            gpu_locks.unlock_card(held)
            return gave_up, await asyncio.wait_for(patient, 5.0)
        finally:
            await executor.aclose()

    gave_up, ran = asyncio.run(_run())
    assert gave_up.lease_timed_out and not gave_up.timed_out
    assert gave_up.exit_code == 1 and gave_up.attempts == ()
    assert "did not come free within 0.1s" in (gave_up.error_note or "")
    assert ran.exit_code == 0 and not ran.lease_timed_out


def test_runtime_identity_names_the_pinned_environment_and_the_gpu_model(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("kda.backends.native._import_roots", lambda _py, _env: ())
    package = tmp_path / "site-packages" / "pkg.py"
    package.parent.mkdir()
    package.write_text("VERSION = 1\n")
    model = ["B300"]
    monkeypatch.setattr(
        NativeExecutor, "_query_gpu_smi", staticmethod(lambda _g: (model[0], "615"))
    )

    def _identity(*, pin: bool = True) -> str | None:
        executor = NativeExecutor(
            sys.executable,
            env_roots=(package.parent,),
            gpus=["0"],
            pin_environment=pin,
        )
        return executor.runtime_identity()

    old = _identity()
    assert old is not None and old == _identity()
    package.write_text("VERSION = 2\n")
    upgraded = _identity()
    assert upgraded not in (None, old)
    model[0] = "B200"
    assert _identity() not in (None, old, upgraded)
    model[0] = "unknown"
    assert _identity() is None
    model[0] = "B300"
    assert _identity(pin=False) is None


def test_a_cancel_while_the_lease_ends_waits_until_the_job_is_gone(
    tmp_path: Path, monkeypatch
):
    import threading

    from kda.backends.executor import ExecResult

    _patch_no_foreign(monkeypatch)
    ending, release, ended = threading.Event(), threading.Event(), []

    def end_job() -> bool:
        ending.set()
        release.wait(5)
        ended.append(True)
        return True

    class _Executor(NativeExecutor):
        async def _run(self, request, hooks, attempts):
            async with self._leased(request, hooks, attempts) as lease:
                lease.end_job = end_job
            return ExecResult(exit_code=0)

    async def _run():
        executor = _Executor(
            sys.executable, gpu_indices=(0,), lock_dir=tmp_path / "locks"
        )
        cancel = asyncio.Event()
        request = ExecRequest(
            exec_id="j-cancel-at-return",
            work_dir=tmp_path,
            argv=(sys.executable, "-c", "pass"),
        )
        run = asyncio.ensure_future(executor.execute(request, cancel_event=cancel))
        await asyncio.to_thread(ending.wait, 5)
        cancel.set()
        await asyncio.sleep(0.1)
        done_before_the_job_ended = run.done()
        release.set()
        result = await run
        await executor.aclose()
        return done_before_the_job_ended, result

    done_early, result = asyncio.run(_run())
    assert not done_early
    assert ended and result.cancelled
