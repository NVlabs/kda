#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Append recorded benchmark runs to benchmark.csv and gate correctness.

Subcommands:
  record  -- parse a BENCH_OUTPUT_JSONL file produced by one benchmark run and
             append one row to benchmark.csv (called by scripts/bench_kernel.sh).
  check   -- correctness gate: the latest ``full`` row for the kernel must have
             every workload passing, a clean git tree, and an unmodified
             benchmark harness. There is no fixed speedup threshold; speed is a
             continuously-optimized objective, not a pass/fail gate.

benchmark.csv is the append-only performance record used to reconstruct
speedup-vs-time curves post hoc; every row carries a UTC timestamp, the git
commit, and a hash of the benchmark harness so tampered rows are detectable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = REPO_ROOT / "benchmark.csv"
JOB_METADATA_PATH = REPO_ROOT / ".kda_job.json"
ROWS_STAGING_PATH = REPO_ROOT / "bench_results" / ".kda_benchmark_rows.jsonl"

# The benchmark harness an agent must not modify. Hashed into every row so a
# recorded number measured under an edited harness is distinguishable.
PROTECTED = [
    "dataset",
    "baseline_kernels",
    "scripts",
    "pyproject.toml",
    "uv.lock",
]

FIELDS = [
    "ts_utc",
    "git_sha",
    "git_dirty",
    "kernel",
    "mode",
    "kernel_file",
    "workloads_total",
    "workloads_passed",
    "mean_speedup",
    "geomean_speedup",
    "min_speedup",
    "max_speedup",
    "kernel_sha",
    "gpu",
    "harness_sha",
    "jsonl",
    "job_id",
    "timing_mode",
]


def gpu_name() -> str:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return out.splitlines()[0] if out else "unknown"


def harness_sha() -> str:
    digest = hashlib.sha256()
    for name in PROTECTED:
        root = REPO_ROOT / name
        if root.is_symlink() or not root.exists():
            continue
        if root.is_dir():
            files: list[Path] = []
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d != "__pycache__" and not (Path(dirpath) / d).is_symlink()
                )
                for filename in sorted(filenames):
                    path = Path(dirpath) / filename
                    if path.is_symlink() or path.suffix in {".pyc", ".pyo"}:
                        continue
                    files.append(path)
        else:
            files = [root]
        for path in sorted(files):
            if not path.is_file():
                continue
            digest.update(path.relative_to(REPO_ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _job_metadata() -> dict | None:
    if (REPO_ROOT / ".git").exists() or not JOB_METADATA_PATH.is_file():
        return None
    try:
        data = json.loads(JOB_METADATA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def git_state() -> tuple[str, bool]:
    job = _job_metadata()
    if job is not None:
        return str(job.get("git_sha") or "unknown"), bool(job.get("git_dirty", False))
    sha = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        or "unknown"
    )
    # Benchmark outputs are written during the run itself; only tracked source
    # modifications make a run "dirty" (kernel/harness must be committed).
    dirty = bool(
        subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ".",
                ":!benchmark.csv",
                ":!bench_results",
            ],
            check=False,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return sha, dirty


def record(args: argparse.Namespace) -> int:
    rows = []
    for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.extend(json.loads(line)["rows"])

    valid = [
        r["speedup"]
        for r in rows
        if r["passed"]
        and isinstance(r["speedup"], (int, float))
        and r["speedup"]
        and r["speedup"] > 0
    ]
    mean = statistics.mean(valid) if valid else None
    geomean = math.exp(statistics.mean(math.log(s) for s in valid)) if valid else None
    total, passed = len(rows), sum(r["passed"] for r in rows)

    sha, dirty = git_state()
    job = _job_metadata()
    row = {
        "ts_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": sha,
        "git_dirty": dirty,
        "kernel": args.kernel,
        "mode": args.mode,
        "timing_mode": rows[0].get("timing_mode", "") if rows else "",
        "kernel_file": str(Path(args.kernel_file).resolve().relative_to(REPO_ROOT)),
        "workloads_total": total,
        "workloads_passed": passed,
        "mean_speedup": f"{mean:.4f}" if mean is not None else "",
        "geomean_speedup": f"{geomean:.4f}" if geomean is not None else "",
        "min_speedup": f"{min(valid):.4f}" if valid else "",
        "max_speedup": f"{max(valid):.4f}" if valid else "",
        "kernel_sha": hashlib.sha256(Path(args.kernel_file).read_bytes()).hexdigest()[
            :16
        ],
        "gpu": gpu_name(),
        "harness_sha": harness_sha(),
        "jsonl": str(Path(args.jsonl).resolve().relative_to(REPO_ROOT)),
        "job_id": str(job.get("job_id", "")) if job is not None else "",
    }

    new_file = not CSV_PATH.exists()
    with CSV_PATH.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)

    ROWS_STAGING_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ROWS_STAGING_PATH.open("a", encoding="utf-8") as staged:
        staged.write(json.dumps(row, sort_keys=True) + "\n")

    print(
        f"recorded {args.kernel} {args.mode}: {passed}/{total} passed, "
        f"mean={row['mean_speedup'] or 'n/a'}x geomean={row['geomean_speedup'] or 'n/a'}x"
    )
    return 0 if total > 0 and passed == total else 1


def check(args: argparse.Namespace) -> int:
    if not CSV_PATH.exists():
        print("benchmark.csv does not exist; run scripts/bench_kernel.sh first")
        return 1

    with CSV_PATH.open(encoding="utf-8") as fh:
        full_rows = [
            r
            for r in csv.DictReader(fh)
            if r["kernel"] == args.kernel and r["mode"] == "full"
        ]
    if not full_rows:
        print(f"no full recorded run for {args.kernel}")
        return 1

    row = full_rows[-1]
    problems = []
    if (
        row["workloads_total"] in ("", "0")
        or row["workloads_passed"] != row["workloads_total"]
    ):
        problems.append(
            f"latest full run is not fully correct: {row['workloads_passed']}/"
            f"{row['workloads_total']} workloads passed"
        )
    if row["git_dirty"] == "True":
        problems.append("recorded run had uncommitted changes; commit and re-run")
    if row["harness_sha"] != harness_sha():
        problems.append("benchmark harness changed since the recorded run")

    if problems:
        print(f"CORRECTNESS NOT MET for {args.kernel}:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(
        f"CORRECTNESS OK for {args.kernel}: {row['workloads_passed']}/"
        f"{row['workloads_total']} workloads passed, mean {row['mean_speedup'] or 'n/a'}x "
        f"(geomean {row['geomean_speedup'] or 'n/a'}x) at commit {row['git_sha'][:12]}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record")
    rec.add_argument("--kernel", required=True)
    rec.add_argument("--mode", required=True, choices=["full", "fast"])
    rec.add_argument("--kernel-file", required=True)
    rec.add_argument("--jsonl", required=True)

    chk = sub.add_parser("check")
    chk.add_argument("--kernel", required=True)

    args = parser.parse_args()
    return record(args) if args.cmd == "record" else check(args)


if __name__ == "__main__":
    sys.exit(main())
