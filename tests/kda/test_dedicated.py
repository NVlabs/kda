# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real process/lock checks for the dedicated container's ownership handoff."""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kda.gpu_locks import card_lock_path, try_lock_card, unlock_card


@pytest.fixture
def dedicated():
    path = Path(__file__).parents[2] / "launcher/dedicated.py"
    spec = importlib.util.spec_from_file_location("_test_dedicated", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("process did not reach the expected state")
        time.sleep(0.01)


def test_pause_covers_detached_children_and_resumes_after_error(dedicated, tmp_path):
    child_script = """
import os, pathlib, time
pathlib.Path('child.pid').write_text(str(os.getpid()))
while True:
    with open('heartbeat', 'a') as f:
        f.write('x')
    time.sleep(0.01)
"""
    parent_script = f"""
import subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', {child_script!r}], start_new_session=True)
child.wait()
"""
    parent = subprocess.Popen([sys.executable, "-c", parent_script], cwd=tmp_path)
    child = None
    worker = None
    try:
        wait_for(lambda: (tmp_path / "heartbeat").exists())
        child = int((tmp_path / "child.pid").read_text())
        with (
            pytest.raises(RuntimeError, match="failed measurement"),
            dedicated.paused_children(),
        ):
            for pid in (parent.pid, child):
                assert (
                    Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
                    == "T"
                )
            size = (tmp_path / "heartbeat").stat().st_size
            time.sleep(0.05)
            assert (tmp_path / "heartbeat").stat().st_size == size
            worker = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            raise RuntimeError("failed measurement")
        assert not Path(f"/proc/{worker.pid}").exists()
        wait_for(lambda: (tmp_path / "heartbeat").stat().st_size > size)
    finally:
        if worker is not None:
            worker.wait()
        if child is not None:
            os.kill(child, signal.SIGKILL)
        try:
            parent.wait(timeout=5)
        except subprocess.TimeoutExpired:
            parent.kill()
            parent.wait()


def test_reservation_shares_the_broker_lock_and_releases_on_failure(
    dedicated, tmp_path
):
    path = card_lock_path(3, tmp_path)
    path.touch()
    with pytest.raises(ValueError), dedicated.reserved_gpu(path):
        assert try_lock_card(3, tmp_path) is None
        with (
            pytest.raises(RuntimeError, match="already reserved"),
            dedicated.reserved_gpu(path),
        ):
            pytest.fail("double reservation")
        raise ValueError("container failed")
    fd = try_lock_card(3, tmp_path)
    assert fd is not None
    unlock_card(fd)


def test_resident_cuda_processes_prevent_judging(dedicated, monkeypatch):
    from types import SimpleNamespace

    shutdown = []
    monkeypatch.setitem(
        sys.modules,
        "pynvml",
        SimpleNamespace(
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: shutdown.append(True),
            nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
            nvmlDeviceGetComputeRunningProcesses=lambda handle: [123],
        ),
    )
    with pytest.raises(dedicated.EvaluationError, match="finish GPU commands"):
        dedicated.require_idle_gpu("GPU-test")
    assert shutdown == [True]


def test_incomplete_pause_resumes_without_killing_agent_children(
    dedicated, monkeypatch
):
    processes = [
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        for _ in range(3)
    ]
    real_kill = os.kill
    ordered = sorted(p.pid for p in processes)

    def interrupt_pause(pid, sig):
        if pid == ordered[1] and sig == signal.SIGSTOP:
            raise PermissionError("cannot stop child")
        real_kill(pid, sig)

    try:
        monkeypatch.setattr(dedicated.os, "kill", interrupt_pause)
        with pytest.raises(PermissionError), dedicated.paused_children():
            pytest.fail("partial pause must not start judging")
        for process in processes:
            assert process.poll() is None
            wait_for(lambda pid=process.pid: dedicated.process_state(pid)[0] != "T")
    finally:
        for process in processes:
            real_kill(process.pid, signal.SIGKILL)
            process.wait()


def test_the_controller_starts_in_an_image_without_the_docker_sdk():
    """The cell's runtime image has no ``docker`` package; dedicated.py imports the judge."""
    path = Path(__file__).parents[2] / "launcher/dedicated.py"
    script = (
        "import runpy, sys\n"
        "sys.modules['docker'] = None  # as if not installed\n"
        "sys.argv = ['dedicated.py', '--help']\n"
        f"runpy.run_path({str(path)!r}, run_name='__main__')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "--per-workload-dir" in done.stdout
