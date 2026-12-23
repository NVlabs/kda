# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable per-submission evaluation report.

The judge evaluates a submitted kernel on a pinned, pristine benchmark checkout
outside the agent's container and emits one of these records per submission. The
record is the authoritative unit the progress curves and archive consume, so it pins
enough provenance to reproduce the run and is validated fail-closed before being
accepted.

Correctness is the only hard pass/fail. Speed is reported as three geomeans
(all / large / small); the large geomean is the primary ranking metric and the
small geomean is a guardrail. There is no fixed speed threshold. A task scored
on hidden shapes (``scoring_mode == "hidden"``) ranks by its hidden score
instead: Σ w·t_baseline / Σ w·t_candidate over the timed judge-only rows. The
primary ranking value of either mode is ``score``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

SCORING_SCHEMA_VERSION = "2"
SMALL = "small"
LARGE = "large"
SIZE_CLASSES = (SMALL, LARGE)
STATUSES = ("ok", "candidate_only", "incorrect", "error")
SIZE_POLICY = "size_policy"
HIDDEN = "hidden"
PRIMARY_METRICS = {SIZE_POLICY: "large_geomean", HIDDEN: "hidden_score"}
PRIMARY_METRIC = PRIMARY_METRICS[SIZE_POLICY]
SOURCES = ("authoritative", "advisory")
# The private, secret-seeded correctness gate: it answers pass or fail and nothing else.
HOLDOUT_WORKLOAD_ID = "holdout"

_PROVENANCE_FIELDS = (
    "benchmarks_sha",
    "artifact_digest",
    "judge_image_digest",
    "gpu_model",
    "driver_version",
    "cuda_version",
    "scoring_schema_version",
)


class InvalidReport(ValueError):
    """Raised when a report is missing provenance or is otherwise malformed."""


@dataclass(frozen=True)
class Provenance:
    """Everything needed to reproduce and trust a scored run."""

    benchmarks_sha: str
    artifact_digest: str
    judge_image_digest: str
    gpu_model: str
    driver_version: str
    cuda_version: str
    scoring_schema_version: str = SCORING_SCHEMA_VERSION
    timing_mode: str | None = None


@dataclass(frozen=True)
class WorkloadResult:
    workload_id: str
    size_class: str
    passed: bool
    status: str
    speedup: float | None = None
    note: str = ""
    # Failure diagnostics of a public workload (coarse error pattern, see
    # ``diagnose_outputs`` in the harness); always None for the holdout.
    diagnostics: dict | None = None
    # A judge-only (hidden) row: the agent's feedback never names or describes it.
    hidden: bool = False
    # Optional evaluation funnel stage (smoke, public, stress, real, private, timing).
    stage: str | None = None
    # A timed row's median live-baseline and candidate times; speedup is their ratio.
    baseline_ms: float | None = None
    kernel_ms: float | None = None
    # A hidden-scored task's judge-only row: whether it is timed, and its weight.
    timed: bool = True
    weight: float = 1.0


@dataclass(frozen=True)
class Geomeans:
    all: float | None
    large: float | None
    small: float | None


@dataclass(frozen=True)
class SubmissionReport:
    submission_id: str
    kernel: str
    created_at_utc: str
    source: str
    correctness_passed: bool
    provenance: Provenance
    geomeans: Geomeans
    workloads: tuple[WorkloadResult, ...]
    holdout: dict = field(default_factory=dict)
    primary_metric: str = PRIMARY_METRIC
    scoring_mode: str = SIZE_POLICY
    # The primary ranking value: the large geomean, or the hidden score.
    score: float | None = None
    # How long the judge run took, GPU queueing left out.
    wall_time_s: float | None = None
    # Private measurements, including checks without a completed scoring row.
    accuracy: tuple[dict, ...] = ()


def _geomean(values: list[float]) -> float | None:
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _is_scored_speedup(value) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _is_positive(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _geomeans_from_dicts(workloads: list) -> dict:
    scored = [
        w for w in workloads if w.get("passed") and _is_scored_speedup(w.get("speedup"))
    ]
    return {
        "all": _geomean([w["speedup"] for w in scored]),
        "large": _geomean([w["speedup"] for w in scored if w["size_class"] == LARGE]),
        "small": _geomean([w["speedup"] for w in scored if w["size_class"] == SMALL]),
    }


def _score_from_dicts(
    mode: str, correctness_passed: bool, workloads: list, geomeans: dict
) -> float | None:
    """The primary score: the large geomean, or in hidden mode
    Σ w·t_baseline / Σ w·t_candidate over the timed judge-only rows of a correct run."""
    if mode != HIDDEN:
        return geomeans["large"]
    timed = [
        (w.get("weight", 1.0), w.get("baseline_ms"), w.get("kernel_ms"))
        for w in workloads
        if w.get("hidden") and w.get("timed", True)
    ]
    # Only well-formed rows are summed; validate_report rejects the others.
    timed = [row for row in timed if all(map(_is_positive, row))]
    if not correctness_passed or not timed:
        return None
    # Weights relative to the largest, so their sums cannot overflow.
    top = max(weight for weight, _, _ in timed)
    baseline = sum(weight / top * b for weight, b, _ in timed)
    return baseline / sum(weight / top * k for weight, _, k in timed)


def compute_geomeans(workloads: tuple[WorkloadResult, ...]) -> Geomeans:
    """All/large/small geomeans over workloads that passed with a positive speedup."""
    scored = []
    for w in workloads:
        if w.size_class not in SIZE_CLASSES:
            raise InvalidReport(
                f"workload {w.workload_id!r} has invalid size_class {w.size_class!r}"
            )
        if w.passed and _is_scored_speedup(w.speedup):
            scored.append(w)
    return Geomeans(
        all=_geomean([w.speedup for w in scored]),
        large=_geomean([w.speedup for w in scored if w.size_class == LARGE]),
        small=_geomean([w.speedup for w in scored if w.size_class == SMALL]),
    )


def build_report(
    *,
    submission_id: str,
    kernel: str,
    created_at_utc: str,
    provenance: Provenance,
    workloads: tuple[WorkloadResult, ...],
    source: str = "authoritative",
    holdout: dict | None = None,
    scoring_mode: str = SIZE_POLICY,
    wall_time_s: float | None = None,
    accuracy: tuple[dict, ...] = (),
) -> SubmissionReport:
    """Assemble a report and validate it fail-closed before returning."""
    correctness_passed = all(w.passed for w in workloads)
    geomeans = compute_geomeans(workloads)
    report = SubmissionReport(
        submission_id=submission_id,
        kernel=kernel,
        created_at_utc=created_at_utc,
        source=source,
        correctness_passed=correctness_passed,
        provenance=provenance,
        geomeans=geomeans,
        workloads=tuple(workloads),
        holdout=dict(holdout or {}),
        primary_metric=PRIMARY_METRICS.get(scoring_mode, ""),
        scoring_mode=scoring_mode,
        score=_score_from_dicts(
            scoring_mode,
            correctness_passed,
            [asdict(w) for w in workloads],
            asdict(geomeans),
        ),
        wall_time_s=wall_time_s,
        accuracy=accuracy,
    )
    validate_report(report)
    return report


def _as_dict(report) -> dict:
    return report if isinstance(report, dict) else asdict(report)


def _check_recomputed(name: str, stored, expected) -> None:
    if (stored is None) != (expected is None):
        raise InvalidReport(f"{name} presence disagrees with workloads")
    if stored is not None and abs(stored - expected) > 1e-6 * max(1.0, abs(expected)):
        raise InvalidReport(f"{name} {stored} != recomputed {expected}")


def validate_report(report) -> None:
    """Raise InvalidReport unless every required field is present and well-formed."""
    data = _as_dict(report)

    provenance = data.get("provenance") or {}
    if provenance.get("timing_mode") not in (None, "cuda_graph", "eager"):
        raise InvalidReport("invalid timing_mode in provenance")
    mode = data.get("scoring_mode")
    if mode not in PRIMARY_METRICS:
        raise InvalidReport(f"scoring_mode must be one of {tuple(PRIMARY_METRICS)}")

    for key in (
        "submission_id",
        "kernel",
        "created_at_utc",
        "source",
        "primary_metric",
    ):
        if not data.get(key):
            raise InvalidReport(f"missing required field {key!r}")
    if data["source"] not in SOURCES:
        raise InvalidReport(f"source must be one of {SOURCES}, got {data['source']!r}")
    if data["primary_metric"] != PRIMARY_METRICS[mode]:
        raise InvalidReport(f"primary_metric must be {PRIMARY_METRICS[mode]!r}")
    if not isinstance(data.get("correctness_passed"), bool):
        raise InvalidReport("correctness_passed must be a bool")

    for key in _PROVENANCE_FIELDS:
        if not provenance.get(key):
            raise InvalidReport(f"missing provenance field {key!r}")
    if provenance["scoring_schema_version"] != SCORING_SCHEMA_VERSION:
        raise InvalidReport(
            f"scoring_schema_version {provenance['scoring_schema_version']!r} "
            f"expected {SCORING_SCHEMA_VERSION!r}"
        )

    geomeans = data.get("geomeans")
    if not isinstance(geomeans, dict) or set(geomeans) != {"all", "large", "small"}:
        raise InvalidReport("geomeans must contain exactly all/large/small keys")

    workloads = data.get("workloads")
    if not workloads:
        raise InvalidReport("report has no workloads")
    # A passing authoritative run of a hidden-scored task timed every timed hidden row.
    complete = data["correctness_passed"] and data["source"] == "authoritative"
    for w in workloads:
        wid = w.get("workload_id")
        # The message may reach the agent: a hidden row goes unnamed.
        name = "a judge-only workload" if w.get("hidden") else f"workload {wid!r}"
        if w.get("size_class") not in SIZE_CLASSES:
            raise InvalidReport(f"{name}: invalid size_class")
        status = w.get("status")
        if status not in STATUSES:
            raise InvalidReport(f"{name}: invalid status")
        diagnostics = w.get("diagnostics")
        if diagnostics is not None and not isinstance(diagnostics, dict):
            raise InvalidReport(f"{name}: diagnostics must be a mapping")
        if wid == HOLDOUT_WORKLOAD_ID and diagnostics is not None:
            raise InvalidReport("the holdout workload carries no diagnostics")
        stage = w.get("stage")
        if stage is not None and (not isinstance(stage, str) or not stage):
            raise InvalidReport(f"{name}: stage must be a non-empty string")
        passed = w.get("passed")
        speedup = w.get("speedup")
        if speedup is not None and (not math.isfinite(speedup) or speedup <= 0):
            raise InvalidReport(f"{name}: speedup must be finite and positive")
        for key in ("baseline_ms", "kernel_ms"):
            if w.get(key) is not None and not _is_positive(w[key]):
                raise InvalidReport(f"{name}: {key} must be finite and positive")
        if mode == HIDDEN and w.get("hidden"):
            if not _is_positive(w.get("weight", 1.0)):
                raise InvalidReport(f"{name}: weight must be positive")
            if complete and w.get("timed", True):
                base, kernel = w.get("baseline_ms"), w.get("kernel_ms")
                if not (_is_positive(base) and _is_positive(kernel)):
                    raise InvalidReport(f"{name}: timed, but without both times")
                if not math.isclose(speedup or 0.0, base / kernel, rel_tol=1e-6):
                    raise InvalidReport(f"{name}: speedup disagrees with its times")
        # status must be consistent with passed/speedup, so downstream code can
        # trust the label without re-deriving it.
        if status == "ok" and not (passed and speedup and speedup > 0):
            raise InvalidReport(f"{name}: status 'ok' requires passed with speedup>0")
        if status == "candidate_only" and not (passed and speedup is None):
            raise InvalidReport(
                f"{name}: status 'candidate_only' requires passed and no speedup"
            )
        if status in ("incorrect", "error") and passed:
            raise InvalidReport(f"{name}: status {status!r} requires passed=False")

    # The gate and the reported speed must match the workload rows they claim to
    # summarize, so a tampered report cannot inflate its score or hide a failure.
    if data["correctness_passed"] != all(w.get("passed") for w in workloads):
        raise InvalidReport("correctness_passed must equal all(workload.passed)")
    recomputed = _geomeans_from_dicts(workloads)
    for key in ("all", "large", "small"):
        _check_recomputed(f"geomean {key!r}", geomeans[key], recomputed[key])
    score = data.get("score")
    if score is not None and not _is_positive(score):
        raise InvalidReport("score must be finite and positive")
    if mode == HIDDEN and complete and score is None:
        raise InvalidReport("a passing hidden-scored report needs a score")
    _check_recomputed(
        "score",
        score,
        _score_from_dicts(mode, data["correctness_passed"], workloads, recomputed),
    )
    wall_time_s = data.get("wall_time_s")
    if wall_time_s is not None and not _is_positive(wall_time_s):
        raise InvalidReport("wall_time_s must be positive")


def to_json(report: SubmissionReport) -> str:
    """Deterministic JSON (stable key order); identical inputs give identical output."""
    return json.dumps(asdict(report), sort_keys=True, separators=(",", ":"))


def from_json(text: str) -> dict:
    """Parse and validate a serialized report, returning the plain dict form."""
    data = json.loads(text)
    validate_report(data)
    return data
