# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import os
import tarfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from kda.judge.evaluator import AuthoritativeEvaluator, RawResult
from kda.judge.packaging import pack_submission
from kda.judge.runner import EvaluationError, JudgeRunner
from kda.judge.server import JudgeServer, build_server
from kda.tasks import discover_tasks
from kda.tasks.spec import KDA_RUNTIME_IMAGE


def _runner(_dir, _spec):
    return RawResult(
        rows=[
            {
                "id": "w",
                "axes": {"seq_len": 4096},
                "passed": True,
                "speedup": 6.0,
                "timing_mode": "eager",
            }
        ],
        benchmarks_sha="a" * 40,
        image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580",
        cuda_version="13.2",
    )


def _server(tmp_path):
    return JudgeServer(
        tmp_path / "submissions",
        tmp_path / "results",
        evaluator=AuthoritativeEvaluator(_runner),
        task_catalog=discover_tasks(),
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "pw",
    )


def _drop(
    subs,
    sid,
    tmp_path,
    *,
    cell="cell-a",
    token=None,
    kernel="moe",
    entrypoint="solution/kernel.py",
):
    sub = subs / cell / sid
    sub.mkdir(parents=True)
    sol = tmp_path / f"sol-{sid}"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(): ...")
    pack_submission(sol, sub / "submission.tar.gz")
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": sid,
                "kernel": kernel,
                "entrypoint": entrypoint,
                "token": cell if token is None else token,
            }
        )
    )
    (sub / "READY").touch()
    return sub


def test_build_server_wires_authoritative_evaluator_and_catalog(tmp_path):
    server = build_server(
        submissions_dir=tmp_path / "submissions",
        results_dir=tmp_path / "results",
        work_root=tmp_path / "work",
        ledger=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "per-workload",
    )
    try:
        assert isinstance(server.evaluator, AuthoritativeEvaluator)
        assert isinstance(server.evaluator.runner, JudgeRunner)
        assert server.evaluator.runner.image == KDA_RUNTIME_IMAGE
        assert "moe" in server.task_catalog
    finally:
        server.close()


def test_server_processes_ready_submission(tmp_path):
    srv = _server(tmp_path)
    _drop(tmp_path / "submissions", "s1", tmp_path)
    assert srv.poll_once() == ["s1"]
    fb = (tmp_path / "results/cell-a/s1/feedback.txt").read_text()
    assert "ACCEPTED" in fb and "large (primary): 6.0000x" in fb
    assert (tmp_path / "ledger.csv").exists()
    status = json.loads((tmp_path / "results/cell-a/s1/status.json").read_text())
    assert status["state"] == "done"
    assert status["verdict"] == "accepted"
    assert status["ledger_row"] == 1
    assert "eager" in fb
    data = json.loads((tmp_path / "results/cell-a/s1/report.json").read_text())
    assert data == {"ledger_row": 1, "timing_mode": "eager"}
    assert srv.poll_once() == []


def test_non_blocking_fifo_queue_publishes_live_status_and_queue_json(tmp_path):
    s1_running = threading.Event()
    release_s1 = threading.Event()

    def slow_runner(eval_dir, spec):
        if spec.submission_id == "s1":
            s1_running.set()
            assert release_s1.wait(timeout=5.0)
        return _runner(eval_dir, spec)

    srv = JudgeServer(
        tmp_path / "submissions",
        tmp_path / "results",
        evaluator=AuthoritativeEvaluator(slow_runner),
        task_catalog=discover_tasks(),
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "pw",
        max_parallel=1,
        backend="native",
    )
    try:
        _drop(tmp_path / "submissions", "s1", tmp_path)
        assert srv.poll_once(wait=False) == ["s1"]
        assert s1_running.wait(timeout=3.0)

        # Wait briefly so s1 has transitioned from queued -> running in status.json.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            q = json.loads((tmp_path / "results/cell-a/_queue.json").read_text())
            if q.get("running_count") == 1:
                break
            time.sleep(0.02)

        _drop(tmp_path / "submissions", "s2", tmp_path)
        _drop(tmp_path / "submissions", "s3", tmp_path)
        assert srv.poll_once(wait=False) == ["s2", "s3"]

        q = json.loads((tmp_path / "results/cell-a/_queue.json").read_text())
        assert q["backend"] == "native"
        assert q["mode"] == "async"
        assert q["running_count"] == 1
        assert q["queued_count"] == 2
        assert [a["submission_id"] for a in q["active"]] == ["s1"]
        assert [
            (x["submission_id"], x["position"], x["queue_depth"]) for x in q["queued"]
        ] == [
            ("s2", 1, 3),
            ("s3", 2, 3),
        ]

        st_s2 = json.loads((tmp_path / "results/cell-a/s2/status.json").read_text())
        assert st_s2["state"] == "queued"
        assert st_s2["position"] == 1
        assert st_s2["queue_depth"] == 3

        release_s1.set()
        srv.wait_idle(timeout=5.0)

        for sid in ("s1", "s2", "s3"):
            assert (
                "ACCEPTED"
                in (tmp_path / f"results/cell-a/{sid}/feedback.txt").read_text()
            )
            st = json.loads(
                (tmp_path / f"results/cell-a/{sid}/status.json").read_text()
            )
            assert st["state"] == "done" and st["verdict"] == "accepted"

        q_final = json.loads((tmp_path / "results/cell-a/_queue.json").read_text())
        assert q_final["running_count"] == 0 and q_final["queued_count"] == 0
    finally:
        release_s1.set()
        srv.close()


def test_feedback_is_written_after_the_report(tmp_path, monkeypatch) -> None:
    # The agent's client returns as soon as feedback.txt exists, so it appears whole.
    written = []
    replace = os.replace

    def record(src, dst):
        if Path(dst).name != "_queue.json":
            written.append(Path(dst).name)
        return replace(src, dst)

    srv = _server(tmp_path)
    _drop(tmp_path / "submissions", "s1", tmp_path)
    monkeypatch.setattr(os, "replace", record)
    srv.poll_once()
    assert written[-3:] == ["status.json", "report.json", "feedback.txt"]


def test_server_ignores_submission_without_ready(tmp_path):
    srv = _server(tmp_path)
    sub = _drop(tmp_path / "submissions", "s2", tmp_path)
    (sub / "READY").unlink()
    assert srv.poll_once() == []


def test_server_fails_closed_on_bad_archive(tmp_path):
    srv = _server(tmp_path)
    sub = tmp_path / "submissions/cell-a/bad"
    sub.mkdir(parents=True)
    with tarfile.open(sub / "submission.tar.gz", "w:gz") as tar:
        info = tarfile.TarInfo("solution/../evil.py")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": "bad",
                "kernel": "moe",
                "entrypoint": "solution/kernel.py",
                "token": "cell-a",
            }
        )
    )
    (sub / "READY").touch()
    srv.poll_once()
    fb = (tmp_path / "results/cell-a/bad/feedback.txt").read_text()
    assert "REJECTED" in fb
    ledger = tmp_path / "ledger.csv"
    assert not ledger.exists() or "bad" not in ledger.read_text()


def test_server_rejects_agent_controlled_task_definition(tmp_path):
    srv = _server(tmp_path)
    sub = _drop(tmp_path / "submissions", "mismatch", tmp_path)
    request_path = sub / "request.json"
    request = json.loads(request_path.read_text())
    request["definition"] = "agent-controlled-definition"
    request_path.write_text(json.dumps(request))

    srv.poll_once()

    feedback = (tmp_path / "results/cell-a/mismatch/feedback.txt").read_text()
    assert "REJECTED" in feedback
    assert not (tmp_path / "ledger.csv").exists()


def test_server_rejects_path_like_kernel_in_request(tmp_path):
    srv = _server(tmp_path)
    _drop(
        tmp_path / "submissions",
        "path-attack",
        tmp_path,
        kernel=str(Path(__file__).resolve().parents[3] / "tasks/mlsys26/moe"),
    )

    srv.poll_once()

    feedback = (tmp_path / "results/cell-a/path-attack/feedback.txt").read_text()
    assert "REJECTED" in feedback
    assert not (tmp_path / "ledger.csv").exists()


def test_server_rejects_forged_cell_token(tmp_path):
    srv = _server(tmp_path)
    _drop(tmp_path / "submissions", "forged", tmp_path, cell="cell-a", token="cell-b")

    srv.poll_once()

    feedback = (tmp_path / "results/cell-a/forged/feedback.txt").read_text()
    assert "REJECTED" in feedback and "token" in feedback
    assert not (tmp_path / "results/cell-b").exists()
    assert not (tmp_path / "ledger.csv").exists()


def test_server_scans_all_cell_namespaces(tmp_path):
    srv = _server(tmp_path)
    _drop(tmp_path / "submissions", "s1", tmp_path, cell="cell-a")
    _drop(tmp_path / "submissions", "s2", tmp_path, cell="cell-b")

    assert srv.poll_once() == ["s1", "s2"]
    assert (tmp_path / "results/cell-a/s1/feedback.txt").exists()
    assert (tmp_path / "results/cell-b/s2/feedback.txt").exists()


def test_evaluation_guard_failure_returns_feedback_and_unwinds(tmp_path):
    events = []

    @contextmanager
    def guard():
        events.append("pause")
        try:
            raise EvaluationError("GPU still busy")
            yield
        finally:
            events.append("resume")

    srv = _server(tmp_path)
    srv.evaluation_context = guard
    _drop(tmp_path / "submissions", "s1", tmp_path)
    assert srv.poll_once() == ["s1"]
    assert events == ["pause", "resume"]
    assert "GPU still busy" in (tmp_path / "results/cell-a/s1/feedback.txt").read_text()
    assert not (tmp_path / "ledger.csv").exists()


def test_measurement_runs_inside_guard(tmp_path):
    events = []

    @contextmanager
    def guard():
        events.append("pause")
        try:
            yield
        finally:
            events.append("resume")

    def measure(directory, spec):
        assert events == ["pause"]
        events.append("measure")
        return _runner(directory, spec)

    srv = _server(tmp_path)
    srv.evaluation_context = guard
    srv.evaluator = AuthoritativeEvaluator(measure)
    _drop(tmp_path / "submissions", "s1", tmp_path)
    srv.poll_once()
    assert events == ["pause", "measure", "resume"]
    assert "ACCEPTED" in (tmp_path / "results/cell-a/s1/feedback.txt").read_text()


def test_a_slurm_reason_goes_with_the_state_it_came_with(tmp_path):
    from kda.backends.executor import QueueUpdate
    from kda.judge.server import _Submission

    sub = tmp_path / "submissions" / "cell" / "s1"
    sub.mkdir(parents=True)
    results = tmp_path / "results"
    results.mkdir()
    submission = _Submission(
        sub, results, backend="slurm", submitted_at_utc="2026-12-02T00:00:00Z"
    )

    def status():
        return json.loads((results / "status.json").read_text())

    submission.on_backend_status(
        QueueUpdate(
            backend="slurm",
            phase="queued",
            slurm_state="PENDING",
            slurm_reason="Priority",
        )
    )
    assert (status()["slurm_state"], status()["slurm_reason"]) == (
        "PENDING",
        "Priority",
    )
    submission.on_backend_status(
        QueueUpdate(backend="slurm", phase="running", slurm_state="RUNNING")
    )
    assert (status()["slurm_state"], status()["slurm_reason"]) == ("RUNNING", None)


class _FailingRunner:
    """Reports a backend note, then fails with text that describes a hidden row."""

    def __init__(self):
        self.callback = None

    @contextmanager
    def status_listener(self, callback):
        self.callback = callback
        yield

    def __call__(self, _dir, _spec):
        from kda.backends.executor import QueueUpdate

        self.callback(QueueUpdate(backend="docker", phase="running", note="(7, 9)"))
        raise EvaluationError("benchmark exited 1: hidden shape (7, 9)")


def test_a_hidden_tasks_evaluation_error_stays_in_the_judges_log(tmp_path, capsys):
    import dataclasses
    from types import MappingProxyType

    from kda.tasks import ScoringSpec, TaskCatalog, resolve_task

    # So does that of a task with judge-only datasets, whatever its scoring.
    for mode, judge in (("size_policy", ()), ("hidden", ()), ("size_policy", ("d",))):
        spec = dataclasses.replace(
            resolve_task("moe"), scoring=ScoringSpec(mode), judge_datasets=judge
        )
        root = tmp_path / f"{mode}{len(judge)}"
        srv = _server(root)
        srv.evaluator = AuthoritativeEvaluator(_FailingRunner())
        srv.task_catalog = TaskCatalog(MappingProxyType({"moe": spec}), ())
        _drop(root / "submissions", "s1", root)
        srv.poll_once()
        results = root / "results/cell-a/s1"
        seen = (results / "feedback.txt").read_text()
        seen += (results / "status.json").read_text()
        assert ("(7, 9)" in seen) is (mode == "size_policy" and not judge)
    assert "SUBMISSION ERROR — evaluation did not complete;" in seen
    assert "hidden shape (7, 9)" in capsys.readouterr().err
