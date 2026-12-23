# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The submission queue across judge restarts, host errors and hostile drops."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType

import pytest

from kda.backends.executor import ExecResult, QueueUpdate
from kda.judge import server as judge_server
from kda.judge.evaluator import AuthoritativeEvaluator, RawResult
from kda.judge.packaging import pack_submission
from kda.judge.runner import JudgeRunner
from kda.judge.server import JudgeServer
from kda.tasks import TaskCatalog, load_task_toml

ROOT = Path(__file__).parents[3]
CELL = "cell-a"


def _passing(_dir, _spec) -> RawResult:
    return RawResult(
        rows=[{"id": "w", "axes": {"seq_len": 4096}, "passed": True, "speedup": 2.0}],
        benchmarks_sha="a" * 64,
        image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580",
        cuda_version="13.2",
    )


def _server(root: Path, runner=_passing, **kwargs) -> JudgeServer:
    return JudgeServer(
        root / "submissions",
        root / "results",
        evaluator=AuthoritativeEvaluator(runner),
        ledger_path=root / "ledger.csv",
        per_workload_dir=root / "pw",
        work_root=root / "work",
        **kwargs,
    )


def _drop(root: Path, sid: str, *, kernel: str = "moe", cell: str = CELL) -> Path:
    sub = root / "submissions" / cell / sid
    sub.mkdir(parents=True)
    solution = root / "solutions" / sid
    solution.mkdir(parents=True)
    (solution / "kernel.py").write_text(f"def run(): ...  # {sid}\n")
    pack_submission(solution, sub / "submission.tar.gz")
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": sid,
                "kernel": kernel,
                "entrypoint": "solution/kernel.py",
                "token": cell,
            }
        )
    )
    (sub / "READY").touch()
    return sub


def _feedback(root: Path, sid: str) -> str:
    return (root / "results" / CELL / sid / "feedback.txt").read_text()


def _status(root: Path, sid: str) -> dict:
    return json.loads((root / "results" / CELL / sid / "status.json").read_text())


_CRASHING_JUDGE = """
import os, signal, sys
from pathlib import Path
from kda.judge.evaluator import AuthoritativeEvaluator
from kda.judge.server import JudgeServer

root = Path(sys.argv[1])

def runner(_dir, spec):
    with (root / "evaluated").open("a") as log:
        log.write(spec.submission_id + "\\n")
    os.kill(os.getpid(), signal.SIGKILL)

JudgeServer(
    root / "submissions",
    root / "results",
    evaluator=AuthoritativeEvaluator(runner),
    ledger_path=root / "ledger.csv",
    per_workload_dir=root / "pw",
    work_root=root / "work",
).serve(interval=0.05)
"""


def test_a_restarted_judge_resumes_its_queue_without_rerunning_what_killed_it(
    tmp_path,
):
    # Named so that the claim order is the order they were dropped in, not the names'.
    for sid in ("zz-first", "mm-second", "aa-third"):
        _drop(tmp_path, sid)
        time.sleep(0.02)

    died = subprocess.run(
        [sys.executable, "-c", _CRASHING_JUDGE, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        check=False,
        timeout=60,
    )
    assert died.returncode == -signal.SIGKILL
    assert (tmp_path / "evaluated").read_text().split() == ["zz-first"]
    assert _status(tmp_path, "zz-first")["state"] == "running"
    submitted = _status(tmp_path, "mm-second")["submitted_at_utc"]

    evaluated = []

    def runner(directory, spec):
        evaluated.append(spec.submission_id)
        return _passing(directory, spec)

    server = _server(tmp_path, runner)
    assert server.poll_once() == ["mm-second", "aa-third"]
    assert evaluated == ["mm-second", "aa-third"]

    assert _feedback(tmp_path, "zz-first").startswith("SUBMISSION ERROR")
    assert "submit it again" in _feedback(tmp_path, "zz-first")
    assert _status(tmp_path, "zz-first")["state"] == "error"
    for sid in ("mm-second", "aa-third"):
        assert _feedback(tmp_path, sid).startswith("SUBMISSION ACCEPTED")
        assert _status(tmp_path, sid)["state"] == "done"
    assert _status(tmp_path, "mm-second")["submitted_at_utc"] == submitted
    queue = json.loads((tmp_path / "results" / CELL / "_queue.json").read_text())
    assert (queue["running_count"], queue["queued_count"]) == (0, 0)
    assert server.poll_once() == []


def test_a_stopping_judge_leaves_its_queue_to_the_next(tmp_path):
    started, release = threading.Event(), threading.Event()

    def runner(directory, spec):
        started.set()
        assert release.wait(timeout=10)
        return _passing(directory, spec)

    for sid in ("s1", "s2"):
        _drop(tmp_path, sid)
    server = _server(tmp_path, runner)
    assert server.poll_once(wait=False) == ["s1", "s2"]
    assert started.wait(timeout=10)
    threading.Timer(0.2, release.set).start()
    server.close()
    assert _feedback(tmp_path, "s1").startswith("SUBMISSION ACCEPTED")
    assert _status(tmp_path, "s2")["state"] == "queued"

    assert _server(tmp_path).poll_once() == ["s2"]
    assert _feedback(tmp_path, "s2").startswith("SUBMISSION ACCEPTED")


def test_only_one_judge_serves_a_directory(tmp_path):
    first = _server(tmp_path)
    with pytest.raises(RuntimeError, match="another judge already serves"):
        _server(tmp_path)
    first.close()
    _server(tmp_path).close()


@pytest.mark.parametrize("wait", [True, False])
def test_a_host_error_before_the_evaluation_retries_the_submission(
    tmp_path, monkeypatch, wait
):
    evaluated = []

    def runner(directory, spec):
        evaluated.append(spec.submission_id)
        return _passing(directory, spec)

    server = _server(tmp_path, runner)
    _drop(tmp_path, "s1")
    write = judge_server._atomic_write_json
    full = True

    def disk(path, data):
        if full:
            raise OSError(28, "No space left on device")
        write(path, data)

    monkeypatch.setattr(judge_server, "_atomic_write_json", disk)
    if not wait:
        server.poll_once(wait=False)
        while server._tracked:  # the background claim fails and is dropped ...
            time.sleep(0.01)
    with pytest.raises(OSError, match="No space left"):
        server.poll_once(wait=wait)  # ... which serve() learns on its next poll
    assert evaluated == []

    full = False
    server.poll_once(wait=wait)
    server.wait_idle(timeout=10)
    assert evaluated == ["s1"]
    assert _feedback(tmp_path, "s1").startswith("SUBMISSION ACCEPTED")
    server.close()


def test_a_host_error_after_the_evaluation_never_evaluates_again(tmp_path, monkeypatch):
    evaluated = []

    def runner(directory, spec):
        evaluated.append(spec.submission_id)
        return _passing(directory, spec)

    server = _server(tmp_path, runner)
    _drop(tmp_path, "s1")
    write = judge_server._atomic_write
    full = True

    def disk(path, text):
        if full and path.name == "feedback.txt":
            raise OSError(28, "No space left on device")
        write(path, text)

    monkeypatch.setattr(judge_server, "_atomic_write", disk)
    with pytest.raises(OSError, match="No space left"):
        server.poll_once()
    full = False
    assert server.poll_once() == []
    assert evaluated == ["s1"]
    assert "submit it again" in _feedback(tmp_path, "s1")


def test_the_judge_never_follows_a_link_out_of_a_submission(tmp_path):
    evaluated = []

    def runner(directory, spec):
        evaluated.append(spec.submission_id)
        return _passing(directory, spec)

    other = _drop(tmp_path, "theirs", cell="cell-b")
    (other / "READY").unlink()
    archive = _drop(tmp_path, "archive-link") / "submission.tar.gz"
    archive.unlink()
    archive.symlink_to(other / "submission.tar.gz")
    fifo = _drop(tmp_path, "archive-fifo") / "submission.tar.gz"
    fifo.unlink()
    os.mkfifo(fifo)
    request = _drop(tmp_path, "request-link") / "request.json"
    shutil.move(request, tmp_path / "request.json")
    request.symlink_to(tmp_path / "request.json")
    (tmp_path / "submissions" / CELL / "whole-link").symlink_to(other)
    (other / "READY").touch()
    (tmp_path / "submissions/cell-b").rename(tmp_path / "other-cell")

    server = _server(tmp_path, runner)
    claimed = server.poll_once()
    assert sorted(claimed) == ["archive-fifo", "archive-link", "request-link"]
    for sid in claimed:
        assert _feedback(tmp_path, sid).startswith("SUBMISSION REJECTED")
    assert evaluated == []


def test_a_submission_id_cannot_name_the_judges_own_files(tmp_path):
    for sid in (".prewarm-cache", "_queue.json", ".judge.lock", "gpu-evals.jsonl"):
        _drop(tmp_path, sid)
    server = _server(tmp_path)
    assert server.poll_once() == []
    assert (tmp_path / "results" / CELL / "_queue.json").is_file()


def test_the_judge_evaluates_a_private_copy_and_writes_nothing_to_submissions(tmp_path):
    sub = _drop(tmp_path, "s1")
    before = sorted(p.relative_to(sub) for p in sub.rglob("*"))

    def runner(directory, spec):
        assert directory.is_relative_to(tmp_path / "work")
        # The agent swaps the archive while its submission is measured.
        (sub / "submission.tar.gz").write_bytes(b"")
        assert (directory / "solution/kernel.py").read_text().endswith("# s1\n")
        return _passing(directory, spec)

    server = _server(tmp_path, runner)
    assert server.poll_once() == ["s1"]
    assert _feedback(tmp_path, "s1").startswith("SUBMISSION ACCEPTED")
    assert sorted(p.relative_to(sub) for p in sub.rglob("*")) == before
    assert list((tmp_path / "work").iterdir()) == []


def test_text_that_cannot_be_encoded_does_not_end_the_judge(tmp_path):
    request = _drop(tmp_path, "s1") / "request.json"
    request.write_text(
        request.read_text().replace("solution/kernel.py", "\\ud800")  # a lone surrogate
    )
    server = _server(tmp_path)
    assert server.poll_once() == ["s1"]
    assert _feedback(tmp_path, "s1").startswith("SUBMISSION REJECTED")


class _HeartbeatExecutor:
    """A remote-style executor that reports until it is told to end."""

    backend = "kcoral"

    def __init__(self, updates: list[QueueUpdate]) -> None:
        self.updates = updates
        self.release = threading.Event()

    async def execute(self, _request, hooks):
        for update in self.updates:
            hooks.on_status(update)
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        return ExecResult(exit_code=1)

    async def aclose(self) -> None:
        return None


def _wait_for_status(root: Path, sid: str, **expected) -> None:
    deadline = time.monotonic() + 10
    status = {}
    while time.monotonic() < deadline:
        path = root / "results" / CELL / sid / "status.json"
        if path.exists():
            status = json.loads(path.read_text())
            if expected.items() <= status.items():
                return
        time.sleep(0.01)
    pytest.fail(f"status.json never showed {expected}: {status}")


def test_status_json_follows_the_executor_while_the_evaluation_runs(tmp_path):
    task_dir = tmp_path / "tasks" / "plain"
    task_dir.mkdir(parents=True)
    (task_dir / "TASK.md").write_text("# Task\n")
    (task_dir / "baseline.py").write_text("def run(): ...\n")
    (task_dir / "eval.py").write_text("")
    (task_dir / "task.toml").write_text(
        'name = "plain"\nlanguages = ["cute"]\n[eval]\nrunner = "script"\n'
        'entry = "eval.py"\n[size_policy]\nall_large = true\n'
    )
    task = load_task_toml(task_dir)
    executor = _HeartbeatExecutor(
        [
            QueueUpdate("kcoral", "queued", position=1, queue_depth=3, note="waiting"),
            QueueUpdate(
                "kcoral",
                "running",
                gpus=("3",),
                slurm_job_id=77,
                kcoral_status="RUNNING",
                note="still running (30s)",
            ),
        ]
    )
    server = _server(
        tmp_path,
        JudgeRunner(executor, work_root=tmp_path / "work"),
        task_catalog=TaskCatalog(
            tasks=MappingProxyType({"plain": task}), search_roots=(task_dir,)
        ),
        backend="kcoral",
    )
    try:
        _drop(tmp_path, "s1", kernel="plain")
        server.poll_once(wait=False)
        _wait_for_status(
            tmp_path,
            "s1",
            state="running",
            phase="running",
            position=None,
            gpus=["3"],
            slurm_job_id=77,
            backend_job_id="77",
            kcoral_status="RUNNING",
            detail="still running (30s)",
        )
    finally:
        executor.release.set()
        server.close()
    assert _status(tmp_path, "s1")["state"] == "error"


def test_a_request_too_deeply_nested_to_parse_is_rejected_not_fatal(tmp_path):
    sub = _drop(tmp_path, "deep")
    (sub / "request.json").write_text("[" * 60_000)
    _drop(tmp_path, "after")
    assert sorted(_server(tmp_path).poll_once()) == ["after", "deep"]
    assert "SUBMISSION" in _feedback(tmp_path, "deep")
    assert "ledger row" in _feedback(tmp_path, "after")
