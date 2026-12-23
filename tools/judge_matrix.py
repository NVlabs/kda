# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge every discovered task's baseline kernel, and compare two such runs.

    uv run python tools/judge_matrix.py run --out matrix-main
    uv run python tools/judge_matrix.py run --out matrix-new --tasks-dir /ext/tasks
    uv run python tools/judge_matrix.py compare matrix-main/summary.json \\
        matrix-new/summary.json

``run`` exits 1 unless each task's baseline run was accepted and, for a hidden-scored
task, scored in a known time within its ``time_budget_s``. A task whose gate is
stricter than its baseline (``[workspace] correct_reference``) may see its baseline fail
rows on correctness, never with an error; its correct reference, judged too, must then pass
in the baseline's place.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from types import MappingProxyType

from kda.backends import BackendKind, SlurmConfig
from kda.gpu_locks import parse_gpu_indices
from kda.judge.packaging import pack_submission
from kda.judge.server import build_server
from kda.tasks import TaskCatalog, TaskSpec, discover_tasks
from kda.tasks.spec import KDA_RUNTIME_IMAGE
from kda.tasks.workspace import copy_baseline

CELL = "matrix"


def _resolve_specs(refs: list[str] | None, tasks_dirs: list[Path]) -> list[TaskSpec]:
    catalog = discover_tasks(tasks_dirs)
    if not refs:
        return list(catalog.all().values())
    return [catalog.resolve(ref) for ref in refs]


def _runs(specs: list[TaskSpec], languages: list[str] | None):
    for spec in specs:
        for language in spec.languages:
            if languages and language not in languages:
                continue
            roles = (
                ("baseline", "correct_reference")
                if spec.workspace.correct_reference
                else ("baseline",)
            )
            for role in roles:
                yield spec, language, spec.runtime_image(language), role


def _drop(
    out: Path, submission_id: str, spec: TaskSpec, correct_reference: bool = False
) -> None:
    solution = out / "solutions" / submission_id
    if correct_reference:
        solution.mkdir(parents=True)
        shutil.copy2(
            spec.task_dir / spec.workspace.correct_reference, solution / "kernel.py"
        )
    else:
        copy_baseline(spec, solution, "kernel.py")
    sub = out / "submissions" / CELL / submission_id
    sub.mkdir(parents=True)
    pack_submission(solution, sub / "submission.tar.gz")
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": submission_id,
                "kernel": spec.name,
                "entrypoint": "solution/kernel.py",
                "token": CELL,
            }
        )
    )
    (sub / "READY").touch()


def _record(out: Path, submission_id: str) -> dict:
    feedback = (out / "results" / CELL / submission_id / "feedback.txt").read_text()
    entry = {"verdict": feedback.split(" — ")[0].strip(), "feedback": feedback}
    report = out / "results" / CELL / submission_id / "report.json"
    if not report.exists():
        return entry
    with (out / "ledger.csv").open(newline="") as fh:
        row = next(
            r
            for r in csv.DictReader(fh)
            if r["cell"] == CELL and r["submission_id"] == submission_id
        )
    with (out / row["per_workload_file"]).open(newline="") as fh:
        workloads = {
            w["workload_id"]: {"size_class": w["size_class"], "status": w["status"]}
            for w in csv.DictReader(fh)
        }
    entry.update(
        correctness_passed=row["correctness_passed"],
        geomeans={k: row[f"{k}_geomean"] for k in ("all", "large", "small")},
        gpu_model=row["gpu_model"],
        timing_mode=row["timing_mode"],
        benchmarks_sha=row["benchmarks_sha"],
        workloads=workloads,
        scoring_mode=row["scoring_mode"],
        score=row["score"] or None,
        wall_time_s=float(row["wall_time_s"]) if row["wall_time_s"] else None,
    )
    return entry


def _self_check(spec: TaskSpec, entry: dict, role: str) -> str | None:
    """Why a task's baseline (or correct reference) run fails the self-check, if it does."""
    statuses = {w["status"] for w in entry.get("workloads", {}).values()}
    if (
        role == "baseline"
        and spec.workspace.correct_reference
        and "incorrect" in statuses
        and "error" not in statuses
    ):
        return None  # below the gate by design: the correct reference's run is checked
    if entry["verdict"] != "SUBMISSION ACCEPTED":
        return f"the {role} run was not accepted"
    if spec.scoring.mode != "hidden":
        return None
    if not entry.get("score"):
        return f"the {role} run was not scored"
    if entry["wall_time_s"] is None:
        return "the judge run's time is unknown"
    if entry["wall_time_s"] > spec.scoring.time_budget_s:
        return (
            f"the judge run took {entry['wall_time_s']:.0f} s, over the task's "
            f"time_budget_s = {spec.scoring.time_budget_s}; time fewer rows"
        )
    return None


def run(args) -> int:
    out = args.out.resolve()
    if out.exists():
        sys.exit(f"{out} exists; pick a new --out")
    specs = _resolve_specs(args.task, args.tasks_dir)
    catalog = TaskCatalog(
        tasks=MappingProxyType({spec.name: spec for spec in specs}),
        search_roots=tuple(spec.task_dir for spec in specs),
    )
    backend: BackendKind = args.backend or (
        "native" if args.native_python is not None else "docker"
    )
    slurm_image = (
        SlurmConfig.from_json(args.slurm_config).image
        if backend == "slurm" and args.slurm_config is not None
        else None
    )
    summary = {}
    failed = False
    for spec, language, image, role in _runs(specs, args.language):
        submission_id = f"{spec.name}-{language}" + (
            "-correct-reference" if role == "correct_reference" else ""
        )
        _drop(out, submission_id, spec, role == "correct_reference")
        server_image = image if backend == "docker" else KDA_RUNTIME_IMAGE
        shown_image = (
            image
            if backend == "docker"
            else (slurm_image if slurm_image is not None else backend)
        )
        server = build_server(
            submissions_dir=out / "submissions",
            results_dir=out / "results",
            work_root=out / "work",
            ledger=out / "ledger.csv",
            per_workload_dir=out / "per_workload",
            backend=backend,
            image=server_image,
            gpu_indices=args.gpu_indices,
            native_python=args.native_python,
            kcoral_url=args.kcoral_url,
            remote_datasets_dir=args.remote_datasets_dir,
            slurm_config=args.slurm_config,
            task_catalog=catalog,
            synchronous=True,
        )
        try:
            print(
                f"[matrix] judging {submission_id} ({backend}: {shown_image})",
                flush=True,
            )
            server.poll_once()
        finally:
            server.close()
        summary[submission_id] = {
            "task": spec.name,
            "language": language,
            "image": shown_image,
            **_record(out, submission_id),
        }
        print(f"[matrix] {submission_id}: {summary[submission_id]['verdict']}")
        if failure := _self_check(spec, summary[submission_id], role):
            failed = True
            summary[submission_id]["self_check"] = f"FAILED: {failure}"
            print(f"[matrix] {submission_id}: self-check FAILED: {failure}")
        shutil.rmtree(out / "work", ignore_errors=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return int(failed)


def _differences(before: dict, after: dict, tolerance: float) -> list[str]:
    found = []
    if before.get("timing_mode") != after.get("timing_mode"):
        found.append(
            f"timing_mode {before.get('timing_mode')} -> {after.get('timing_mode')}"
        )
    for key in ("verdict", "correctness_passed"):
        if before.get(key) != after.get(key):
            found.append(f"{key} {before.get(key)!r} -> {after.get(key)!r}")
    if bool(before.get("self_check")) != bool(after.get("self_check")):
        found.append(
            f"self-check {before.get('self_check') or 'passed'} -> "
            f"{after.get('self_check') or 'passed'}"
        )
    old, new = before.get("workloads", {}), after.get("workloads", {})
    if set(old) != set(new):
        found.append(f"workloads {sorted(set(old) ^ set(new))} only on one side")
    for workload in sorted(set(old) & set(new)):
        if old[workload] != new[workload]:
            found.append(f"{workload}: {old[workload]} -> {new[workload]}")
    for kind, value in before.get("geomeans", {}).items():
        a, b = value, after.get("geomeans", {}).get(kind)
        if a and b and abs(float(b) / float(a) - 1.0) > tolerance:
            found.append(f"{kind} geomean {a} -> {b}")
    if "hidden" in (before.get("scoring_mode"), after.get("scoring_mode")):
        a, b = before.get("score"), after.get("score")
        if bool(a) != bool(b) or (
            a and b and abs(float(b) / float(a) - 1.0) > tolerance
        ):
            found.append(f"score {a} -> {b}")
    return found


def compare(args) -> int:
    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    failed = False
    for key in sorted(set(before) | set(after)):
        if key not in before or key not in after:
            print(f"{key}: judged in only one run")
            failed = True
            continue
        found = _differences(before[key], after[key], args.tolerance)
        print(f"{key}: {'; '.join(found) if found else 'same'}")
        failed |= bool(found)
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    judge = sub.add_parser("run", help="judge each task's baseline kernel")
    judge.add_argument("--out", type=Path, required=True)
    judge.add_argument(
        "--task",
        action="append",
        help="task name or direct task directory path (repeatable; default all)",
    )
    judge.add_argument(
        "--tasks-dir",
        type=Path,
        action="append",
        default=[],
        help="additional directory to scan for task.toml definitions (repeatable)",
    )
    judge.add_argument("--language", action="append", help="repeatable; default all")
    judge.add_argument(
        "--backend",
        choices=("docker", "native", "kcoral", "slurm"),
        default=None,
    )
    judge.add_argument("--gpu-indices", type=parse_gpu_indices)
    judge.add_argument("--native-python", type=Path)
    judge.add_argument("--kcoral-url", default=None)
    judge.add_argument("--slurm-config", type=Path, default=None)
    judge.add_argument("--remote-datasets-dir", default=None)
    judge.set_defaults(handler=run)
    check = sub.add_parser("compare", help="compare two runs' summary.json")
    check.add_argument("before", type=Path)
    check.add_argument("after", type=Path)
    check.add_argument(
        "--tolerance", type=float, default=0.10, help="relative geomean drift"
    )
    check.set_defaults(handler=compare)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
