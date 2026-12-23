# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the task-agnostic scripts/bench_kernel.sh and scripts/bench_record.py."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from kda.tasks import resolve_task
from kda.tasks.workspace import stage_task_workspace


def _install_fake_python(venv_root: Path, log_file: Path, *, rows: list[dict]) -> Path:
    """Fake venv python: delegates -c and bench_record.py to real Python, fakes eval."""
    python = venv_root / "bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"op": "demo", "rows": rows})
    python.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "${{1:-}}" == "-c" || "${{1:-}}" == "scripts/bench_record.py" ]]; then
  exec "{sys.executable}" "$@"
fi
printf 'ARGV=%s\\n' "$*" >> "{log_file}"
printf 'PYTHONPATH=%s\\n' "${{PYTHONPATH:-}}" >> "{log_file}"
printf 'BENCH_REPO_ROOT=%s\\n' "${{BENCH_REPO_ROOT:-}}" >> "{log_file}"
printf 'BENCH_EXTRA=%s\\n' "${{BENCH_EXTRA:-}}" >> "{log_file}"
if [[ -n "${{BENCH_OUTPUT_JSONL:-}}" ]]; then
  mkdir -p "$(dirname "$BENCH_OUTPUT_JSONL")"
  printf '%s\\n' '{payload}' > "$BENCH_OUTPUT_JSONL"
fi
""",
        encoding="utf-8",
    )
    python.chmod(0o755)
    return venv_root


def test_bench_kernel_sh_script_and_trace_modes_and_recording(tmp_path: Path) -> None:
    # Exercise full and fast runs, the Python path and BENCH_* scrubbing.
    work_script = tmp_path / "script_cell"
    stage_task_workspace(resolve_task("gdn_prefill"), work_script)
    repo = work_script / "repo"
    kernel = repo / "solution/kernel.py"
    kernel.write_text("def run(*args): return args\n", encoding="utf-8")

    log_file = tmp_path / "script.log"
    venv = _install_fake_python(
        tmp_path / "venv_script",
        log_file,
        rows=[{"id": "w1", "passed": True, "speedup": 2.5}],
    )
    env = {
        **os.environ,
        "UV_PROJECT_ENVIRONMENT": str(venv),
        "PYTHONPATH": "/existing/site",
        "BENCH_EXTRA": "must_be_scrubbed",
    }

    # Fast run
    res = subprocess.run(
        ["bash", "scripts/bench_kernel.sh", "solution/kernel.py", "--fast"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    lines = dict(
        line.split("=", 1) for line in log_file.read_text(encoding="utf-8").splitlines()
    )
    assert lines["ARGV"] == (
        f"-u {repo}/dataset/task/eval.py --candidate {kernel.resolve()} --fast"
    )
    assert lines["PYTHONPATH"] == f"{repo}/dataset:/existing/site"
    assert lines["BENCH_REPO_ROOT"] == f"{repo}/dataset"
    assert lines["BENCH_EXTRA"] == ""

    # The full run records both benchmark.csv and staged JSONL.
    log_file.unlink()
    res_full = subprocess.run(
        ["bash", "scripts/bench_kernel.sh", "solution/kernel.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_full.returncode == 0, res_full.stderr
    lines_full = dict(
        line.split("=", 1) for line in log_file.read_text(encoding="utf-8").splitlines()
    )
    assert lines_full["ARGV"] == (
        f"-u {repo}/dataset/task/eval.py --candidate {kernel.resolve()}"
    )

    with (repo / "benchmark.csv").open(encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert [(r["kernel"], r["mode"], r["workloads_passed"]) for r in csv_rows] == [
        ("gdn_prefill", "fast", "1"),
        ("gdn_prefill", "full", "1"),
    ]
    staged_rows = [
        json.loads(line)
        for line in (repo / "bench_results/.kda_benchmark_rows.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(staged_rows) == 2
    assert staged_rows[1]["geomean_speedup"] == "2.5000"

    # The staged task determines the name.
    mismatch = subprocess.run(
        ["bash", "scripts/bench_kernel.sh", "moe", "solution/kernel.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatch.returncode == 2
    assert "usage:" in mismatch.stderr

    # 2) Trace task (sparse_mla_prefill_h64_d512): dispatches -m kda.harness.trace_judge.
    work_trace = tmp_path / "trace_cell"
    stage_task_workspace(resolve_task("sparse_mla_prefill_h64_d512"), work_trace)
    trace_repo = work_trace / "repo"
    trace_kernel = trace_repo / "solution/kernel.py"
    trace_kernel.write_text("def run(*args): return args\n", encoding="utf-8")
    trace_log = tmp_path / "trace.log"
    trace_venv = _install_fake_python(
        tmp_path / "venv_trace",
        trace_log,
        rows=[{"id": "t1", "passed": True, "speedup": 1.5}],
    )
    trace_res = subprocess.run(
        ["bash", "scripts/bench_kernel.sh", "solution/kernel.py", "--fast"],
        cwd=trace_repo,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(trace_venv)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert trace_res.returncode == 0, trace_res.stderr
    trace_lines = dict(
        line.split("=", 1)
        for line in trace_log.read_text(encoding="utf-8").splitlines()
    )
    assert trace_lines["ARGV"] == (
        f"-u -m kda.harness.trace_judge --config {trace_repo}/dataset/task/trace.json "
        f"--candidate {trace_kernel.resolve()} --fast"
    )


def test_bench_record_handles_broker_job_metadata_and_ignores_symlinks_and_pyc(
    tmp_path: Path,
) -> None:
    work = tmp_path / "cell"
    stage_task_workspace(resolve_task("kda_forward"), work)
    repo = work / "repo"
    kernel = repo / "solution/kernel.py"
    kernel.write_text("def run(*args): return args\n", encoding="utf-8")

    # Simulate a broker job snapshot: no .git directory, .kda_job.json present,
    # and a symlinked dataset/datasets + __pycache__/*.pyc that must not perturb harness_sha.
    shutil.rmtree(repo / ".git")
    (repo / ".kda_job.json").write_text(
        json.dumps({"job_id": "job-42", "git_sha": "deadbeef1234", "git_dirty": False}),
        encoding="utf-8",
    )
    jsonl = repo / "bench_results/run.jsonl"
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    jsonl.write_text(
        json.dumps(
            {
                "op": "kda_forward",
                "rows": [{"id": "w1", "passed": True, "speedup": 1.2}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/bench_record.py",
            "record",
            "--kernel",
            "kda_forward",
            "--mode",
            "full",
            "--kernel-file",
            str(kernel),
            "--jsonl",
            str(jsonl),
        ],
        cwd=repo,
        check=True,
    )
    with (repo / "benchmark.csv").open(encoding="utf-8") as fh:
        first_row = next(iter(csv.DictReader(fh)))
    assert first_row["git_sha"] == "deadbeef1234"
    assert first_row["git_dirty"] == "False"
    assert first_row["job_id"] == "job-42"

    # Adding __pycache__/*.pyc under dataset/ must not change harness_sha.
    pycache = repo / "dataset/kda/harness/__pycache__"
    pycache.mkdir(parents=True, exist_ok=True)
    (pycache / "bench_common.cpython-312.pyc").write_bytes(b"volatile")

    check_res = subprocess.run(
        [sys.executable, "scripts/bench_record.py", "check", "--kernel", "kda_forward"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_res.returncode == 0, check_res.stdout + check_res.stderr
    assert "CORRECTNESS OK" in check_res.stdout
