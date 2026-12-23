# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest

from kda.judge.report import (
    SCORING_SCHEMA_VERSION,
    InvalidReport,
    Provenance,
    WorkloadResult,
    build_report,
    compute_geomeans,
    from_json,
    to_json,
    validate_report,
)


def _provenance(**overrides):
    base = {
        "benchmarks_sha": "a" * 40,
        "artifact_digest": "b" * 64,
        "judge_image_digest": "sha256:" + "c" * 64,
        "gpu_model": "NVIDIA B200",
        "driver_version": "560.35.03",
        "cuda_version": "13.0",
    }
    base.update(overrides)
    return Provenance(**base)


def _workloads():
    return (
        WorkloadResult("w-small-1", "small", True, "ok", 2.0),
        WorkloadResult("w-small-2", "small", True, "ok", 8.0),
        WorkloadResult("w-large-1", "large", True, "ok", 3.0),
        WorkloadResult("w-large-2", "large", True, "ok", 12.0),
        WorkloadResult(
            "w-fail", "large", False, "incorrect", None, "numerical mismatch"
        ),
    )


def _build(**overrides):
    kwargs = {
        "submission_id": "sub-1",
        "kernel": "gdn_prefill",
        "created_at_utc": "2026-07-14T08:00:00Z",
        "provenance": _provenance(),
        "workloads": _workloads(),
    }
    kwargs.update(overrides)
    return build_report(**kwargs)


def test_geomeans_split_and_primary_metric():
    g = compute_geomeans(_workloads())
    assert g.large == pytest.approx(6.0)  # geomean(3,12)
    assert g.small == pytest.approx(4.0)  # geomean(2,8)
    assert g.all == pytest.approx((2 * 8 * 3 * 12) ** 0.25)


def test_compute_geomeans_fail_closed_on_bad_size_class():
    with pytest.raises(InvalidReport):
        compute_geomeans((WorkloadResult("x", "medium", True, "ok", 1.0),))


def test_build_sets_correctness_gate_and_validates():
    report = _build()
    assert report.correctness_passed is False  # one workload failed
    assert report.primary_metric == "large_geomean"
    assert report.provenance.scoring_schema_version == SCORING_SCHEMA_VERSION


def test_correctness_passed_true_when_all_pass():
    ok = tuple(w for w in _workloads() if w.passed)
    assert _build(workloads=ok).correctness_passed is True


def test_json_roundtrip_is_deterministic():
    report = _build()
    a = to_json(report)
    b = to_json(_build())  # same inputs (same timestamp)
    assert a == b
    assert from_json(a)["submission_id"] == "sub-1"


@pytest.mark.parametrize(
    "missing", ["benchmarks_sha", "artifact_digest", "gpu_model", "cuda_version"]
)
def test_validate_fails_on_missing_provenance(missing):
    report = _build()
    data = from_json(to_json(report))
    data["provenance"][missing] = ""
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_validate_fails_on_wrong_schema_version():
    data = from_json(to_json(_build()))
    data["provenance"]["scoring_schema_version"] = "999"
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_validate_fails_on_missing_geomean_key():
    data = from_json(to_json(_build()))
    del data["geomeans"]["large"]
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_validate_fails_on_invalid_size_class_and_status():
    data = from_json(to_json(_build()))
    data["workloads"][0]["size_class"] = "medium"
    with pytest.raises(InvalidReport):
        validate_report(data)
    data = from_json(to_json(_build()))
    data["workloads"][0]["status"] = "weird"
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_validate_fails_on_bad_source():
    with pytest.raises(InvalidReport):
        _build(source="made_up")


def test_holdout_workload_never_carries_diagnostics():
    from kda.judge.report import (
        InvalidReport,
        Provenance,
        WorkloadResult,
        build_report,
    )

    provenance = Provenance(
        benchmarks_sha="a" * 40,
        artifact_digest="b" * 64,
        judge_image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580",
        cuda_version="13.2",
    )
    public = WorkloadResult(
        "h64-saturated",
        "large",
        False,
        "incorrect",
        None,
        "numerical mismatch",
        {"tensors": []},
    )
    build_report(
        submission_id="s",
        kernel="kda_forward",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=provenance,
        workloads=(public,),
    )
    holdout = WorkloadResult(
        "holdout",
        "large",
        False,
        "incorrect",
        None,
        "numerical mismatch",
        {"tensors": []},
    )
    with pytest.raises(InvalidReport, match="holdout"):
        build_report(
            submission_id="s",
            kernel="kda_forward",
            created_at_utc="2026-07-14T09:00:00Z",
            provenance=provenance,
            workloads=(holdout,),
        )


def test_holdout_reserved_empty_by_default():
    assert _build().holdout == {}


def test_validate_recomputes_geomeans_and_rejects_tampering():
    data = from_json(to_json(_build()))
    data["geomeans"]["large"] = 999.0
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_validate_rejects_correctness_lie():
    data = from_json(
        to_json(_build())
    )  # has a failing workload -> correctness_passed False
    data["correctness_passed"] = True
    with pytest.raises(InvalidReport):
        validate_report(data)


@pytest.mark.parametrize(
    "wl_index,field,value",
    [
        (4, "status", "ok"),  # a failed workload cannot be status ok
        (
            0,
            "status",
            "candidate_only",
        ),  # ok row has a speedup, cannot be candidate_only
    ],
)
def test_validate_enforces_status_invariants(wl_index, field, value):
    data = from_json(to_json(_build()))
    data["workloads"][wl_index][field] = value
    with pytest.raises(InvalidReport):
        validate_report(data)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_validate_rejects_non_finite_or_nonpositive_speedup(bad):
    data = from_json(to_json(_build()))
    data["workloads"][0]["speedup"] = bad
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_non_finite_speedup_excluded_from_geomeans():
    workloads = (
        WorkloadResult("l1", "large", True, "ok", 6.0),
        WorkloadResult("l2", "large", True, "ok", float("inf")),
    )
    assert compute_geomeans(workloads).large == pytest.approx(6.0)


# ------------------------------------------------------- hidden-shape scoring


def _hidden_workloads():
    return (
        # A visible timed row: reported, never in the score.
        WorkloadResult(
            "v1", "large", True, "ok", 10.0, baseline_ms=10.0, kernel_ms=1.0
        ),
        WorkloadResult(
            "h1",
            "large",
            True,
            "ok",
            2.0,
            hidden=True,
            baseline_ms=4.0,
            kernel_ms=2.0,
            weight=3.0,
        ),
        WorkloadResult(
            "h2", "large", True, "ok", 1.0, hidden=True, baseline_ms=1.0, kernel_ms=1.0
        ),
        # An untimed judge-only correctness probe.
        WorkloadResult(
            "h3", "large", True, "candidate_only", None, hidden=True, timed=False
        ),
    )


def _hidden_data(**report):
    return from_json(
        to_json(_build(workloads=_hidden_workloads(), scoring_mode="hidden", **report))
    )


def test_hidden_score_is_the_weighted_time_ratio_over_timed_hidden_rows():
    report = _build(workloads=_hidden_workloads(), scoring_mode="hidden")
    assert report.scoring_mode == "hidden"
    assert report.primary_metric == "hidden_score"
    # (3*4 + 1*1) / (3*2 + 1*1): v1's 10x and the untimed h3 stay out.
    assert report.score == pytest.approx(13 / 7)
    assert report.geomeans.large is not None
    validate_report(from_json(to_json(report)))


def test_an_untimed_hidden_rows_times_stay_out_of_the_score():
    rows = _hidden_workloads()
    probe = dataclasses.replace(rows[3], baseline_ms=9.0, kernel_ms=1.0)
    report = _build(workloads=(*rows[:3], probe), scoring_mode="hidden")
    assert report.score == pytest.approx(13 / 7)


def test_size_policy_score_is_the_large_geomean():
    report = _build()
    assert report.scoring_mode == "size_policy"
    assert report.score == pytest.approx(report.geomeans.large)


def test_hidden_score_is_undefined_unless_correctness_passed():
    failed = WorkloadResult("v2", "large", False, "incorrect", None, "mismatch")
    report = _build(workloads=(*_hidden_workloads(), failed), scoring_mode="hidden")
    assert report.correctness_passed is False
    assert report.score is None


def test_a_huge_weight_cannot_overflow_the_score():
    heavy = WorkloadResult(
        "h", "large", True, "ok", 2.0, hidden=True, baseline_ms=2.0, kernel_ms=1.0
    )
    light = dataclasses.replace(heavy, workload_id="g", speedup=1.0, baseline_ms=1.0)
    report = _build(
        workloads=(dataclasses.replace(heavy, weight=1e308), light),
        scoring_mode="hidden",
    )
    assert report.score == pytest.approx(2.0)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda d: d.update(score=9.0),
        lambda d: d.update(score=float("nan")),
        lambda d: d.update(score=None),
        lambda d: d.pop("score"),
        lambda d: d["workloads"][1].update(kernel_ms=0.5),
        lambda d: d["workloads"][1].update(kernel_ms=None),  # a timed row untimed
        lambda d: d["workloads"][1].update(speedup=2.5),  # disagrees with its times
        lambda d: d["workloads"][1].update(weight=0),
        lambda d: d["workloads"][2].update(baseline_ms=-1.0),
        lambda d: d["workloads"][0].update(baseline_ms=-3.0),  # a public row's
        lambda d: d["workloads"][0].update(kernel_ms="1.0"),
        lambda d: d.update(scoring_mode="size_policy"),
        lambda d: d.update(scoring_mode="fastest"),
        lambda d: d.update(primary_metric="large_geomean"),
        lambda d: d.update(wall_time_s=-3.0),
    ],
)
def test_validate_recomputes_the_hidden_score_and_rejects_tampering(tamper):
    data = _hidden_data()
    tamper(data)
    with pytest.raises(InvalidReport):
        validate_report(data)


def test_a_passing_hidden_report_needs_its_timed_hidden_rows():
    untimed = tuple(
        dataclasses.replace(w, baseline_ms=None, kernel_ms=None) if w.hidden else w
        for w in _hidden_workloads()
    )
    with pytest.raises(InvalidReport, match="timed, but without both times"):
        _build(workloads=untimed, scoring_mode="hidden")
    # An advisory run may stop short of timing; its score is then undefined.
    advisory = _build(workloads=untimed, scoring_mode="hidden", source="advisory")
    assert advisory.score is None
    with pytest.raises(InvalidReport, match="needs a score"):
        _build(workloads=_hidden_workloads()[:1], scoring_mode="hidden")


def test_size_policy_ignores_hidden_weights_and_times():
    zero = WorkloadResult("w", "large", True, "ok", 2.0, hidden=True, weight=0)
    assert _build(workloads=(zero,)).score == pytest.approx(2.0)


def test_an_invalid_report_never_names_a_hidden_row():
    data = _hidden_data()
    data["workloads"][1]["status"] = "weird"
    with pytest.raises(InvalidReport) as raised:
        validate_report(data)
    assert "h1" not in str(raised.value)
    assert "a judge-only workload" in str(raised.value)


def test_rejects_unsupported_scoring_schema():
    data = from_json(to_json(_build()))
    data["provenance"]["scoring_schema_version"] = "1"
    with pytest.raises(InvalidReport, match="scoring_schema_version"):
        validate_report(data)
