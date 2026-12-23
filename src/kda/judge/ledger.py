# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Authoritative submission ledger.

The out-of-container judge is the single source of truth. Every authoritative
``SubmissionReport`` is appended here as one CSV row (the file-form record, like
the workspace ``benchmark.csv``) plus per-workload CSV results and
private accuracy records in JSONL. Advisory results measured inside the agent's container are
never written here: they exist only for the agent's fast local iteration, and
the external evaluation is what counts.

The CSV is append-only; a row is identified by its 1-based data-row index so the
feedback returned to the agent can point at exactly where its result landed.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .report import validate_report

PER_WORKLOAD_COLUMNS = (
    "submission_id",
    "kernel",
    "workload_id",
    "size_class",
    "passed",
    "status",
    "speedup",
    "note",
    "hidden",
    "baseline_ms",
    "kernel_ms",
    "weight",
    "timing_mode",
)

LEDGER_COLUMNS = (
    "ts_utc",
    "submission_id",
    "cell",
    "kernel",
    "source",
    "correctness_passed",
    "all_geomean",
    "large_geomean",
    "small_geomean",
    "benchmarks_sha",
    "artifact_digest",
    "gpu_model",
    "cuda_version",
    "scoring_schema_version",
    "per_workload_file",
    # Last, so a row appended to a ledger begun before them keeps its columns aligned.
    "scoring_mode",
    "score",
    "wall_time_s",
    "timing_mode",
)


@dataclass(frozen=True)
class LedgerRef:
    """Where an authoritative result was persisted."""

    ledger_path: str
    # 1-based position among its cell's rows: the agent sees it, so it counts no other cell's.
    row_index: int
    per_workload_file: str


def _as_dict(report) -> dict:
    return report if isinstance(report, dict) else asdict(report)


@contextlib.contextmanager
def _ledger_lock(ledger_path: Path):
    """Serialize appends across concurrent judges (one per agent cell) writing the
    same authoritative ledger, so their CSV rows never interleave."""
    lock_path = ledger_path.with_name(ledger_path.name + ".lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def append_report(report, ledger_path, per_workload_dir, *, cell=None) -> LedgerRef:
    """Append an authoritative report to the ledger; return where it landed.

    Only authoritative reports (external judge) may enter the ledger — an advisory
    (in-container) result is rejected so the source of truth cannot be polluted.
    ``cell`` records which agent cell (the submission token) the result came from,
    the hard key linking a ledger row back to the run that produced it.
    """
    data = _as_dict(report)
    validate_report(data)
    if data["source"] != "authoritative":
        raise ValueError(
            "only authoritative reports may enter the ledger; "
            f"got source={data['source']!r}"
        )

    ledger_path = Path(ledger_path)
    per_workload_dir = Path(per_workload_dir)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    per_workload_dir.mkdir(parents=True, exist_ok=True)

    if data.get("accuracy"):
        directory = ledger_path.parent / "accuracy"
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / f"{data['submission_id']}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for record in data["accuracy"]:
                entry = {
                    **record,
                    "submission_id": data["submission_id"],
                    "kernel": data["kernel"],
                    "benchmarks_sha": data["provenance"]["benchmarks_sha"],
                    "artifact_digest": data["provenance"]["artifact_digest"],
                }
                fh.write(
                    json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n"
                )

    # Per-workload detail is recorded as its own CSV: one row per workload with
    # its size_class, correctness, status, and speedup — the full breakdown the
    # summary row's geomeans are computed from.
    per_workload_file = per_workload_dir / f"{data['submission_id']}.csv"
    with per_workload_file.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PER_WORKLOAD_COLUMNS)
        writer.writeheader()
        for w in data["workloads"]:
            writer.writerow(
                {
                    "submission_id": data["submission_id"],
                    "kernel": data["kernel"],
                    "workload_id": w.get("workload_id"),
                    "size_class": w.get("size_class"),
                    "passed": w.get("passed"),
                    "status": w.get("status"),
                    "speedup": w.get("speedup"),
                    "note": w.get("note", ""),
                    "hidden": w.get("hidden"),
                    "baseline_ms": w.get("baseline_ms"),
                    "kernel_ms": w.get("kernel_ms"),
                    "weight": w.get("weight"),
                    "timing_mode": data["provenance"].get("timing_mode"),
                }
            )

    geomeans = data["geomeans"]
    provenance = data["provenance"]
    row = {
        "ts_utc": data["created_at_utc"],
        "submission_id": data["submission_id"],
        "cell": cell or "",
        "kernel": data["kernel"],
        "source": data["source"],
        "correctness_passed": data["correctness_passed"],
        "all_geomean": geomeans["all"],
        "large_geomean": geomeans["large"],
        "small_geomean": geomeans["small"],
        "benchmarks_sha": provenance["benchmarks_sha"],
        "artifact_digest": provenance["artifact_digest"],
        "gpu_model": provenance["gpu_model"],
        "cuda_version": provenance["cuda_version"],
        "scoring_schema_version": provenance["scoring_schema_version"],
        # Relative to the ledger, whose directory has another name in a dedicated cell.
        "per_workload_file": str(
            per_workload_file.relative_to(ledger_path.parent)
            if per_workload_file.is_relative_to(ledger_path.parent)
            else per_workload_file
        ),
        "scoring_mode": data["scoring_mode"],
        "score": data["score"],
        "wall_time_s": data["wall_time_s"],
        "timing_mode": provenance.get("timing_mode"),
    }

    # The append + row-index read are one critical section so concurrent judges
    # (one per cell) never interleave rows or read a half-written count.
    with _ledger_lock(ledger_path), ledger_path.open("a+", newline="") as fh:
        fh.seek(0)
        rows = csv.DictReader(fh)
        if rows.fieldnames and tuple(rows.fieldnames) != LEDGER_COLUMNS:
            raise ValueError("Unexpected ledger columns. Start a new experiment.")
        row_index = 1 + sum(r["cell"] == row["cell"] for r in rows)
        writer = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        if not rows.fieldnames:
            writer.writeheader()
        writer.writerow(row)

    return LedgerRef(
        ledger_path=str(ledger_path),
        row_index=row_index,
        per_workload_file=str(per_workload_file),
    )
