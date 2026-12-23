# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for host-native and container ``gpu-run`` CLIs (async default + ``--wait``)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest

from kda import gpu_locks, gpu_run
from kda.backends.jobs import BACKEND_ERROR


def test_broker_client_ships_inside_the_python_package():
    client = Path(gpu_run._client().__file__).resolve()
    assert client.is_relative_to(Path(gpu_run.__file__).resolve().parent)


def test_native_detached_job_submits_and_waits_cleanly(native_repo, capsys):
    rc = gpu_run.main(
        [
            "-d",
            "--json",
            "--",
            sys.executable,
            "-c",
            "import pathlib; pathlib.Path('out.txt').write_text('hello'); print('done-native')",
        ]
    )
    assert rc == 0
    submitted = json.loads(capsys.readouterr().out)
    job_id = submitted["job_id"]
    assert gpu_run.main(["wait", job_id, "--timeout", "10", "--json"]) == 0
    finished = json.loads(capsys.readouterr().out)
    assert finished["state"] == "completed"
    assert (
        native_repo / ".runs" / "jobs" / job_id / "out" / "out.txt"
    ).read_text() == "hello"
    assert gpu_run.main(["logs", job_id]) == 0
    assert "done-native" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments", [["--gpus", "0", "true"], ["--gpus=-1", "true"], ["--gpus"]]
)
def test_invalid_gpu_count_is_rejected(arguments):
    assert gpu_run.main(arguments) == 2


@pytest.mark.parametrize("count", [2, 4])
def test_docker_client_forwards_gpu_count_timeout_and_repo_relative_cwd(
    monkeypatch, tmp_path, count
):
    path = Path(__file__).resolve().parents[2] / "src/kda/resources/gpu-run"
    loader = importlib.machinery.SourceFileLoader("_test_broker_client", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    loader.exec_module(client)
    messages = []

    answers = [b'{"exit": 7}\n', b""]

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def connect(self, _path):
            pass

        def sendall(self, data):
            messages.append(json.loads(data))

        def settimeout(self, _seconds):
            pass

        def recv(self, _size):
            return answers.pop(0)

    monkeypatch.setattr(client.socket, "socket", lambda *args: FakeSocket())
    monkeypatch.setattr(client.signal, "signal", lambda *args: None)
    monkeypatch.setattr(client.os, "getcwd", lambda: "/workspace/repo/solution")
    start = tmp_path / "environ"
    start.write_bytes(b"PATH=/usr/bin\0HOME=/workspace\0")
    monkeypatch.setattr(client, "START_ENVIRON", str(start))
    monkeypatch.setattr(client.os, "getpid", lambda: 2)
    monkeypatch.setattr(
        client.os,
        "environ",
        {
            "PATH": "/usr/bin",
            "HOME": "/workspace",
            "PROFILE_DIR": "profiles/run",
            "PWD": "/workspace/repo/solution",
            "SHLVL": "2",
        },
    )
    assert (
        client.main(
            [
                f"--gpus={count}",
                "--timeout",
                "60",
                "--",
                "python3",
                "/workspace/repo/./solution/kernel.py",
            ]
        )
        == 7
    )
    assert messages == [
        {
            "op": "submit",
            "v": 2,
            "wait": True,
            "cwd": "solution",
            "argv": ["python3", "/workspace/repo/solution/kernel.py"],
            "env": {"PROFILE_DIR": "profiles/run"},
            "gpus": count,
            "timeout": 60,
        }
    ]


def test_docker_client_as_first_process_sends_its_whole_environment(
    monkeypatch, tmp_path
):
    path = Path(__file__).resolve().parents[2] / "src/kda/resources/gpu-run"
    loader = importlib.machinery.SourceFileLoader("_test_broker_client_pid1", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    loader.exec_module(client)
    start = tmp_path / "environ"
    start.write_bytes(b"PATH=/usr/bin\0")
    monkeypatch.setattr(client, "START_ENVIRON", str(start))
    monkeypatch.setattr(
        client.os, "environ", {"PATH": "/usr/bin", "FOO": "1", "_": "/bin/sh"}
    )
    monkeypatch.setattr(client.os, "getpid", lambda: 1)
    assert client._exported() == {"PATH": "/usr/bin", "FOO": "1"}


_WORKER = """
import sys
from kda import gpu_locks, gpu_run
gpu_locks.foreign_pids = lambda *_args: []
raise SystemExit(gpu_run.main(["--worker", *sys.argv[1:]]))
"""


@pytest.fixture
def native_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository on a host with one free GPU that no job really uses."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    worker = tmp_path / "worker.py"
    worker.write_text(_WORKER)
    monkeypatch.setattr(gpu_run, "WORKER", (sys.executable, str(worker)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # the worker's GPU locks
    monkeypatch.setenv("MY_API_KEY", "sk-SECRET-123")
    monkeypatch.chdir(repo)
    return repo


def _native_submit(capsys: pytest.CaptureFixture[str], script: str) -> str:
    assert gpu_run.main(["-d", "--json", "--", sys.executable, "-c", script]) == 0
    return json.loads(capsys.readouterr().out)["job_id"]


def _wait_until(condition) -> None:
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_native_cancel_kills_the_job_and_its_children(
    native_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pids = native_repo / "pids"
    job_id = _native_submit(
        capsys,
        "import os, pathlib, subprocess, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        f"path = pathlib.Path({str(pids)!r})\n"
        "path.with_suffix('.tmp').write_text(f'{os.getpid()} {child.pid}')\n"
        "path.with_suffix('.tmp').rename(path)\n"
        "pathlib.Path('partial.txt').write_text('so far')\n"
        "time.sleep(60)\n",
    )
    _wait_until(pids.exists)

    for _ in range(2):
        assert gpu_run.main(["cancel", job_id, "--json"]) == 0
        status = json.loads(capsys.readouterr().out)
        assert (status["state"], status["exit_code"]) == ("cancelled", 130)

    _wait_until(lambda: all(_gone(int(pid)) for pid in pids.read_text().split()))
    lock_fd = gpu_locks.try_lock_card("0", native_repo.parent / "kda-gpu-locks")
    assert lock_fd is not None
    gpu_locks.unlock_card(lock_fd)
    job_dir = native_repo / ".runs/.host/jobs" / job_id
    assert {path.name for path in job_dir.iterdir()} == {
        "meta.json",
        "output.log",
        "worker.pid",
    }
    assert (native_repo / ".runs/jobs" / job_id / "out/partial.txt").exists()


def test_native_cancel_before_the_worker_is_up(
    native_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job_id = _native_submit(capsys, "import time; time.sleep(60)")
    assert gpu_run.main(["cancel", job_id]) == 0
    assert "state: cancelled" in capsys.readouterr().out
    assert gpu_run.main(["wait", job_id]) == 130
    assert not (native_repo / ".runs/.host/jobs" / job_id / "work").exists()


def test_native_jobs_inherit_the_environment_and_store_none_of_it(
    native_repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    monkeypatch.setenv("PROFILE_DIR", "profiles/run")
    job_id = _native_submit(
        capsys,
        "import os; print(os.environ['PROFILE_DIR'], 'MY_API_KEY' in os.environ)",
    )
    stored = b"".join(
        path.read_bytes()
        for path in (native_repo / ".runs").rglob("*")
        if path.is_file()
    )
    assert b"sk-SECRET" not in stored and b"profiles/run" not in stored
    assert gpu_run.main(["wait", job_id]) == 0
    capsys.readouterr()
    assert gpu_run.main(["logs", job_id, "-f", "--tail", "1"]) == 0
    assert capsys.readouterr().out == "profiles/run False\n"
    assert gpu_run.main(["ps"]) == 0
    assert job_id in capsys.readouterr().out


def test_native_job_whose_worker_died_has_failed(
    native_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job_id = _native_submit(capsys, "pass")
    job_dir = native_repo / ".runs/.host/jobs" / job_id
    pid = gpu_run._worker_pid(job_dir)
    assert pid is not None
    os.kill(pid, signal.SIGKILL)
    assert gpu_run.main(["wait", job_id, "--timeout", "20"]) == BACKEND_ERROR
    err = capsys.readouterr().err
    assert "failed: in gpu-run, not in your command (exit 125)" in err
    assert "the worker exited" in err
    # Its pid may be another process's by now: that one is left alone.
    (job_dir / "worker.pid").write_text(str(os.getpid()))
    assert gpu_run.main(["cancel", job_id]) == 0


def test_the_client_blames_gpu_run_only_for_its_own_failures() -> None:
    path = Path(__file__).resolve().parents[2] / "src/kda/resources/gpu-run"
    loader = importlib.machinery.SourceFileLoader("_test_describe", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None and spec.loader is not None
    client = importlib.util.module_from_spec(spec)
    loader.exec_module(client)
    job = {"state": "failed", "exit_code": 125, "started_at": 100, "finished_at": 141}
    assert client.describe(job) == "failed: exited 125 after 41s"
    lost = {**job, "backend_error": True, "note": "Slurm job step did not start"}
    assert client.describe(lost) == (
        "failed: in gpu-run, not in your command (exit 125): Slurm job step did not start"
    )
    queued = {"state": "queued", "submitted_at": 0, "position": 3, "note": "waiting"}
    assert "2 older requests waiting; waiting" in client.describe(queued)


def test_native_run_waits_like_the_command(
    native_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = (
        "import os, sys; print('on', os.environ['CUDA_VISIBLE_DEVICES']); sys.exit(7)"
    )
    assert gpu_run.main(["--", sys.executable, "-c", script]) == 7
    out, err = capsys.readouterr()
    assert "on 0" in out
    assert re.search(r"\[gpu-run\] j-\w+ submitted", err)
    assert re.search(r"\[gpu-run\] j-\w+ failed: exited 7 after", err)
    # Its time limit ends it, and says so.
    assert gpu_run.main(["--timeout", "1", "--", "sleep", "30"]) == 124
    assert "timed_out: hit its 1s limit" in capsys.readouterr().err


def test_native_wait_replays_and_a_wait_timeout_says_the_job_goes_on(
    native_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    job_id = _native_submit(capsys, "import time; print('early'); time.sleep(3)")
    assert gpu_run.main(["wait", job_id, "--timeout", "0.5"]) == gpu_run.STILL_RUNNING
    assert f"wait for it with: gpu-run wait {job_id}" in capsys.readouterr().err
    assert gpu_run.main(["wait", job_id]) == 0
    out, err = capsys.readouterr()
    assert "early" in out and "completed: exited 0 after" in err
