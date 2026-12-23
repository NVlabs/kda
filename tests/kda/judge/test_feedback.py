# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-facing feedback, including the small-geomean guardrail marker (AC-6)."""

from kda.judge.feedback import render_feedback
from kda.judge.ledger import LedgerRef
from kda.judge.report import Provenance, WorkloadResult, build_report


def _ref():
    return LedgerRef(
        ledger_path="ledger.csv", row_index=3, per_workload_file="pw/x.csv"
    )


def _report(small_speedup):
    return build_report(
        submission_id="s",
        kernel="moe",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=Provenance(
            benchmarks_sha="a" * 40,
            artifact_digest="b" * 64,
            judge_image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        ),
        workloads=(
            WorkloadResult("w-l", "large", True, "ok", 4.0),
            WorkloadResult("w-s", "small", True, "ok", small_speedup),
        ),
        source="authoritative",
    )


def test_flags_small_geomean_regression_against_prior_best():
    fb = render_feedback(_report(1.2), _ref(), prior_best_small=2.0)
    assert "small-geomean guardrail regressed" in fb
    assert "1.2000x" in fb and "2.0000x" in fb


def test_no_regression_marker_when_small_holds_or_no_history():
    # at/above the prior best -> no marker
    assert "regressed" not in render_feedback(
        _report(2.0), _ref(), prior_best_small=2.0
    )
    # first submission (no history) -> no marker
    assert "regressed" not in render_feedback(
        _report(0.1), _ref(), prior_best_small=None
    )


def test_no_marker_when_correctness_failed():
    rep = build_report(
        submission_id="s",
        kernel="moe",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=Provenance(
            benchmarks_sha="a" * 40,
            artifact_digest="b" * 64,
            judge_image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        ),
        workloads=(
            WorkloadResult(
                "w",
                "small",
                False,
                "incorrect",
                None,
                "batch invariance candidate run: size=64",
            ),
        ),
        source="authoritative",
    )
    fb = render_feedback(rep, _ref(), prior_best_small=9.0)
    assert "REJECTED" in fb and "regressed" not in fb
    assert "Failures:\n  w: batch invariance candidate run: size=64" in fb


def _rejected_report(workloads):
    return build_report(
        submission_id="s",
        kernel="kda_forward",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=Provenance(
            benchmarks_sha="a" * 40,
            artifact_digest="b" * 64,
            judge_image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        ),
        workloads=workloads,
        source="authoritative",
    )


_DIAGNOSTICS = {
    "tensors": [
        {
            "name": "output",
            "matched": 0.828,
            "rel_l2": 4440.0,
            "max_abs": 1000.0,
            "non_finite": 0,
            "bins": {
                "deepest channel decay in chunk (bits)": {
                    ">-64": 0.0,
                    "-190..-252": 0.97,
                }
            },
            "first_failure": [0, 33, 5, 17],
        }
    ]
}


def test_rejection_lists_every_failure_with_public_diagnostics_only():
    rep = _rejected_report(
        (
            WorkloadResult("h96-fixed", "large", True, "ok", 3.1),
            WorkloadResult(
                "h64-saturated",
                "large",
                False,
                "incorrect",
                None,
                "numerical mismatch",
                _DIAGNOSTICS,
            ),
            WorkloadResult(
                "holdout", "large", False, "incorrect", None, "numerical mismatch"
            ),
        )
    )
    fb = render_feedback(rep, _ref())
    assert fb.startswith(
        "SUBMISSION REJECTED — correctness failed (1/3 workloads passed)"
    )
    assert "  h64-saturated: numerical mismatch" in fb
    assert "output: matched=0.828 rel_l2=4440.0 max_abs=1000.0 non_finite=0" in fb
    assert (
        "failing fraction by deepest channel decay in chunk (bits): >-64 0.00 | -190..-252 0.97"
        in fb
    )
    assert "  holdout: numerical mismatch" in fb
    # element coordinates never reach the agent through the judge
    assert "[0, 33, 5, 17]" not in fb


def test_a_failed_hidden_workload_is_named_by_neither_its_id_nor_its_note():
    rep = build_report(
        submission_id="s",
        kernel="moe",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=Provenance(
            benchmarks_sha="a" * 40,
            artifact_digest="b" * 64,
            judge_image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        ),
        workloads=(
            WorkloadResult("visible-1", "large", False, "incorrect", None, "bad sum"),
            WorkloadResult(
                "secret-uuid",
                "large",
                False,
                "error",
                None,
                "ValueError: shape (7, 9)",
                hidden=True,
            ),
        ),
        source="authoritative",
    )
    fb = render_feedback(rep, _ref())
    assert "visible-1: bad sum" in fb
    assert "a judge-only workload: error" in fb
    assert "secret-uuid" not in fb and "(7, 9)" not in fb


def _hidden_report(*, holdout_passed=True, wall_time_s=120.0):
    return build_report(
        submission_id="s",
        kernel="sparse_mla",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=Provenance(
            benchmarks_sha="a" * 40,
            artifact_digest="b" * 64,
            judge_image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
        ),
        workloads=(
            WorkloadResult(
                "k640:visible-1",
                "large",
                True,
                "ok",
                1.5,
                baseline_ms=0.300123,
                kernel_ms=0.200082,
            ),
            WorkloadResult("stress-1", "large", True, "candidate_only", None),
            WorkloadResult(
                "k640:secret-uuid",
                "large",
                True,
                "ok",
                2.0,
                "secret note",
                hidden=True,
                baseline_ms=4.25,
                kernel_ms=2.125,
                weight=3.0,
            ),
            WorkloadResult(
                "holdout",
                "large",
                holdout_passed,
                "candidate_only" if holdout_passed else "incorrect",
                None,
                "ok" if holdout_passed else "numerical mismatch",
            ),
        ),
        source="authoritative",
        scoring_mode="hidden",
        wall_time_s=wall_time_s,
    )


def test_hidden_mode_shows_the_score_and_the_visible_rows_only():
    fb = render_feedback(_hidden_report(), _ref())
    assert fb == (
        "SUBMISSION ACCEPTED — correctness passed. "
        "authoritative record: ledger row 3.\n"
        "Score (hidden shapes): 2.00×\n"
        "Visible shapes (not scored):\n"
        "  workload        baseline ms    kernel ms  speedup\n"
        "  k640:visible-1          0.3          0.2  1.50×"
    )
    # Nothing per hidden row: no id, time, speedup or note, and no row count.
    for leak in ("secret", "4.25", "2.12", "2/", "4/"):
        assert leak not in fb


def test_hidden_mode_never_tells_the_agent_its_run_time():
    fb = render_feedback(_hidden_report(wall_time_s=9812.4), _ref())
    assert "9812" not in fb and "budget" not in fb


def test_a_hidden_mode_rejection_gives_no_workload_counts():
    fb = render_feedback(_hidden_report(holdout_passed=False), _ref())
    assert fb.startswith("SUBMISSION REJECTED — correctness failed; speed not ranked.")
    assert "workloads passed" not in fb and "3/4" not in fb


def test_size_policy_feedback_includes_the_three_geomeans():
    fb = render_feedback(_report(1.2), _ref())
    assert fb == (
        "SUBMISSION ACCEPTED — correctness 2/2 passed. geomean speedup vs "
        "baseline — large (primary): 4.0000x, small (guardrail): 1.2000x, "
        "all: 2.1909x. authoritative record: ledger row 3."
    )
