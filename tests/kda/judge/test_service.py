# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses

from kda.judge.evaluator import AuthoritativeEvaluator, RawResult, SubmissionSpec
from kda.judge.service import handle_submission
from kda.tasks import resolve_task


def _runner(submission_dir, spec):
    return RawResult(
        rows=[
            {"id": "w1", "axes": {"seq_len": 4096}, "passed": True, "speedup": 6.0},
            {"id": "w2", "axes": {"seq_len": 8}, "passed": True, "speedup": 2.0},
        ],
        benchmarks_sha="a" * 40,
        image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580",
        cuda_version="13.2",
    )


def _evaluator(runner=_runner):
    return AuthoritativeEvaluator(runner)


def test_handle_submission_records_and_returns_feedback(tmp_path):
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/kernel.py").write_bytes(b"def run(): ...")
    spec = SubmissionSpec("sub-9", resolve_task("moe"), "solution/kernel.py")
    result = handle_submission(
        spec,
        tmp_path,
        ["solution/kernel.py"],
        _evaluator(),
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "pw",
        created_at_utc="2026-07-14T10:00:00Z",
    )
    assert result.correctness_passed is True
    assert result.ref.row_index == 1
    assert "ACCEPTED" in result.feedback
    assert "large (primary): 6.0000x" in result.feedback
    assert (tmp_path / "ledger.csv").exists()


def test_an_over_budget_hidden_run_is_logged_for_the_packager_not_shown(
    tmp_path, capsys, hidden_task
):
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/kernel.py").write_bytes(b"def run(): ...")
    task = hidden_task()
    timed = {"axes": {}, "passed": True, "speedup": 2.0, "status": "ok"}
    timed |= {"baseline_ms": 2.0, "kernel_ms": 1.0}

    def runner(submission_dir, spec):
        return dataclasses.replace(
            _runner(submission_dir, spec),
            rows=[{**timed, "id": "v"}, {**timed, "id": "h", "hidden": True}],
            wall_time_s=900.0,
        )

    result = handle_submission(
        SubmissionSpec("sub-h", task, "solution/kernel.py"),
        tmp_path,
        ["solution/kernel.py"],
        _evaluator(runner),
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "pw",
        created_at_utc="2026-07-14T10:00:00Z",
    )
    assert result.feedback.startswith("SUBMISSION ACCEPTED")
    assert "900" not in result.feedback and "budget" not in result.feedback
    assert "took 900 s, over hidden_task's time_budget_s = 600" in (
        capsys.readouterr().err
    )
