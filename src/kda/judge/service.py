# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge submission service: evaluate → record → feedback.

Ties the pieces together for one submission: run the authoritative evaluation,
append the immutable report to the ledger, and return the concise agent feedback.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from .evaluator import AuthoritativeEvaluator, SubmissionSpec
from .feedback import render_feedback
from .ledger import LedgerRef, append_report


@dataclass(frozen=True)
class JudgeResult:
    ref: LedgerRef
    feedback: str
    correctness_passed: bool
    timing_mode: str | None = None


def handle_submission(
    spec: SubmissionSpec,
    submission_dir: Path,
    relpaths: list,
    evaluator: AuthoritativeEvaluator,
    *,
    ledger_path: Path,
    per_workload_dir: Path,
    created_at_utc: str,
    cell: str | None = None,
    prior_best_small: float | None = None,
    check_syntax: bool = True,
) -> JudgeResult:
    """Evaluate an extracted submission, record it authoritatively, and render feedback."""
    report = evaluator.evaluate(
        spec,
        submission_dir,
        relpaths,
        created_at_utc=created_at_utc,
        check_syntax=check_syntax,
    )
    ref = append_report(report, ledger_path, per_workload_dir, cell=cell)
    budget = spec.task.scoring.time_budget_s
    if spec.task.scoring.mode == "hidden" and (report.wall_time_s or 0) > budget:
        # For the task's packager, in the judge's own log: never to the agent.
        print(
            f"[judge] {spec.submission_id}: the judge run took "
            f"{report.wall_time_s:.0f} s, over {spec.kernel}'s time_budget_s "
            f"= {budget}; the task is too slow",
            file=sys.stderr,
            flush=True,
        )
    return JudgeResult(
        ref=ref,
        feedback=render_feedback(
            report,
            ref,
            prior_best_small=prior_best_small,
        ),
        correctness_passed=report.correctness_passed,
        timing_mode=report.provenance.timing_mode,
    )
