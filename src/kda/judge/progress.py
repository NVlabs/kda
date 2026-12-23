# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Best-so-far progress from the authoritative ledger.

Reads the immutable per-submission records the judge appends (``ledger.csv``) and
derives the best-so-far progress: the monotonic best authoritative score up to each
submission, in timestamp order. Only correctness-passing submissions count; the
primary metric is ``score`` (the large geomean, or a hidden-scored task's hidden
score). This feeds
the progress curves (score vs wall-time / tokens / cost) — the point is to see a
kernel improve over an experiment, not to rank kernels against each other.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

PRIMARY_METRIC = "score"


def read_ledger(path: Path) -> list[dict]:
    """Read rows using the header written by this judge."""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _passed(row: dict) -> bool:
    return str(row.get("correctness_passed")).lower() == "true"


def _metric(row: dict, metric: str):
    value = row.get(metric)
    if value in (None, "", "None"):
        return None
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    # A NaN would poison best-so-far (never displaced by `>`); treat as unscored.
    return parsed if math.isfinite(parsed) else None


def best_metric(
    rows: list[dict],
    metric: str,
    *,
    kernel: str | None = None,
    cell: str | None = None,
) -> float | None:
    """Best (max) value of ``metric`` over correctness-passing rows, or None.

    Used to compare a new submission's small-geomean guardrail against the best
    seen so far, so an agent that improves the primary (large) metric while
    quietly regressing small workloads is flagged.
    """
    best = None
    for row in rows:
        if kernel is not None and row.get("kernel") != kernel:
            continue
        if cell is not None and row.get("cell") != cell:
            continue
        if not _passed(row):
            continue
        value = _metric(row, metric)
        if value is None:
            continue
        if best is None or value > best:
            best = value
    return best


@dataclass(frozen=True)
class CurvePoint:
    ts_utc: str
    submission_id: str
    score: float  # best-so-far metric up to and including this submission


def best_so_far(rows: list[dict], *, metric: str = PRIMARY_METRIC) -> list[CurvePoint]:
    """Monotonic best authoritative score over submissions, in timestamp order.

    A failing or unscored submission does not advance the best and is not itself a
    point; the curve only rises. Rows are sorted by ``ts_utc``.
    """
    points: list[CurvePoint] = []
    best = None
    for row in sorted(rows, key=lambda r: r.get("ts_utc", "")):
        if not _passed(row):
            continue
        score = _metric(row, metric)
        if score is None:
            continue
        if best is None or score > best:
            best = score
        points.append(
            CurvePoint(row.get("ts_utc", ""), row.get("submission_id", ""), best)
        )
    return points
