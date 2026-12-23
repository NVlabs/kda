#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Submit a candidate kernel to the authoritative judge and inspect queue/verdicts.

Usage:
  python3 scripts/submit_kernel.py [kernel] [--entrypoint solution/kernel.py]
      [--solution-dir solution] [--wait] [--timeout 3600] [--json]
  python3 scripts/submit_kernel.py status [submission_id] [--json]
  python3 scripts/submit_kernel.py wait [submission_id] [--timeout 3600]
  python3 scripts/submit_kernel.py list [--json]

By default ``submit_kernel.py`` validates and drops the archive into
``.runs/judge/submissions/`` and returns immediately with ``submission_id`` and
live queue status from ``.runs/judge/results/_queue.json`` (except in
``dedicated`` single-GPU mode, where it automatically blocks so the in-container
judge can evaluate while the agent process tree is paused). Pass ``--wait`` on
any backend to block until ``feedback.txt`` arrives.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tarfile
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

ALLOWED_SUFFIXES = (".py", ".cuh", ".cu", ".h", ".hpp", ".cpp", ".cc", ".json")
SUBCOMMANDS = frozenset({"status", "wait", "list"})


def pack_solution(solution_dir: Path, tar_path: Path) -> list[str]:
    names: list[str] = []
    root = Path(solution_dir)
    if not root.is_dir():
        return names
    with tarfile.open(tar_path, "w:gz") as tar:
        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.is_symlink()
                or path.suffix not in ALLOWED_SUFFIXES
            ):
                continue
            arcname = f"solution/{path.relative_to(root).as_posix()}"
            tar.add(path, arcname=arcname, recursive=False)
            names.append(arcname)
    return names


def drop_submission(
    subs_dir: Path,
    submission_id: str,
    *,
    solution_dir: Path,
    kernel: str,
    entrypoint: str,
    token: str,
) -> tuple[Path, list[str]]:
    sub = Path(subs_dir) / submission_id
    sub.mkdir(parents=True, exist_ok=True)
    names = pack_solution(solution_dir, sub / "submission.tar.gz")
    if not names:
        raise ValueError(f"no eligible kernel files found under {solution_dir}")
    if entrypoint not in names:
        raise ValueError(
            f"entrypoint {entrypoint!r} not found in archive (packed: {names})"
        )
    (sub / "request.json").write_text(
        json.dumps(
            {
                "submission_id": submission_id,
                "kernel": kernel,
                "entrypoint": entrypoint,
                "token": token,
            }
        ),
        encoding="utf-8",
    )
    (sub / "READY").touch()
    return sub, names


def read_queue_info(results_dir: Path) -> dict[str, Any]:
    qfile = Path(results_dir) / "_queue.json"
    if not qfile.is_file():
        return {}
    with contextlib.suppress(OSError, json.JSONDecodeError):
        data = json.loads(qfile.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    return {}


def read_submission_status(
    subs_dir: Path, results_dir: Path, submission_id: str
) -> dict[str, Any] | None:
    sub_dir = Path(subs_dir) / submission_id
    res_dir = Path(results_dir) / submission_id
    status_file = res_dir / "status.json"
    feedback_file = res_dir / "feedback.txt"
    report_file = res_dir / "report.json"

    if not sub_dir.is_dir() and not res_dir.is_dir():
        return None

    doc: dict[str, Any] = {}
    if status_file.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            loaded = json.loads(status_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                doc.update(loaded)

    if not doc:
        kernel = "unknown"
        req_file = sub_dir / "request.json"
        if req_file.is_file():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                req = json.loads(req_file.read_text(encoding="utf-8"))
                kernel = str(req.get("kernel") or "unknown")
        queue = read_queue_info(results_dir)
        doc = {
            "submission_id": submission_id,
            "kernel": kernel,
            "state": "queued",
            "verdict": None,
            "backend": queue.get("backend", "unknown"),
            "position": None,
            "queue_depth": None,
        }

    if feedback_file.is_file():
        fb = feedback_file.read_text(encoding="utf-8").strip()
        doc["feedback"] = fb
        if fb.startswith("SUBMISSION ACCEPTED"):
            doc["state"] = "done"
            doc["verdict"] = "accepted"
        elif fb.startswith("SUBMISSION REJECTED"):
            doc["state"] = "done"
            doc["verdict"] = "rejected"
        else:
            doc["state"] = "error"
            doc["verdict"] = "error"

    if report_file.is_file() and doc.get("ledger_row") is None:
        with contextlib.suppress(OSError, json.JSONDecodeError):
            rep = json.loads(report_file.read_text(encoding="utf-8"))
            if isinstance(rep, dict) and "ledger_row" in rep:
                doc["ledger_row"] = rep["ledger_row"]

    return doc


def list_submission_ids(subs_dir: Path, results_dir: Path) -> list[str]:
    entries: list[tuple[float, str]] = []
    seen: set[str] = set()
    for base in (Path(subs_dir), Path(results_dir)):
        if not base.is_dir():
            continue
        for child in base.iterdir():
            if not child.is_dir() or child.name.startswith(("_", ".")):
                continue
            if child.name in seen:
                continue
            seen.add(child.name)
            with contextlib.suppress(OSError):
                entries.append((child.stat().st_mtime, child.name))
    entries.sort(key=lambda item: (item[0], item[1]))
    return [sid for _ts, sid in entries]


def poll_feedback(
    results_dir: Path,
    submission_id: str,
    *,
    timeout: float,
    interval: float = 0.25,
    subs_dir: Path | None = None,
) -> str | None:
    feedback = Path(results_dir) / submission_id / "feedback.txt"
    deadline = time.monotonic() + timeout
    last_state: str | None = None
    while time.monotonic() < deadline:
        if feedback.is_file():
            return feedback.read_text(encoding="utf-8").strip()
        if subs_dir is not None:
            st = read_submission_status(subs_dir, results_dir, submission_id)
            if st is not None:
                cur = str(st.get("state") or "")
                detail = st.get("detail")
                summary = f"{cur} ({detail})" if detail else cur
                if summary and summary != last_state:
                    last_state = summary
                    print(
                        f"[judge] {submission_id}: {summary}",
                        file=sys.stderr,
                        flush=True,
                    )
        time.sleep(interval)
    if feedback.is_file():
        return feedback.read_text(encoding="utf-8").strip()
    return None


def feedback_exit_code(feedback: str) -> int:
    """Return success only for an explicitly accepted authoritative result."""
    return 0 if feedback.strip().startswith("SUBMISSION ACCEPTED") else 1


def _format_state_line(doc: dict[str, Any]) -> str:
    parts = [f"backend={doc.get('backend') or 'unknown'}"]
    if doc.get("verdict"):
        parts.append(f"verdict={doc['verdict']}")
    pos = doc.get("position")
    depth = doc.get("queue_depth")
    if pos is not None:
        parts.append(
            f"position={pos}/{depth}" if depth is not None else f"position={pos}"
        )
    if doc.get("backend_job_id"):
        parts.append(f"backend_job_id={doc['backend_job_id']}")
    if doc.get("slurm_state"):
        parts.append(f"slurm_state={doc['slurm_state']}")
    if doc.get("kcoral_status"):
        parts.append(f"kcoral_status={doc['kcoral_status']}")
    if doc.get("ledger_row") is not None:
        parts.append(f"ledger_row={doc['ledger_row']}")
    return f"{doc.get('state', 'queued')} ({', '.join(parts)})"


def _transport_dirs(repo: Path) -> tuple[Path, Path, str]:
    subs = Path(
        os.environ.get("JUDGE_SUBMISSIONS_DIR", repo / ".runs/judge/submissions")
    )
    results = Path(os.environ.get("JUDGE_RESULTS_DIR", repo / ".runs/judge/results"))
    token = os.environ.get("JUDGE_TOKEN", "cell")
    return subs, results, token


def _handle_subcommand(sub: str, rest: list[str], repo: Path) -> int:
    subs, results, _token = _transport_dirs(repo)
    parser = argparse.ArgumentParser(prog=f"submit_kernel.py {sub}")
    if sub in ("status", "wait"):
        parser.add_argument("submission_id", nargs="?", default=None)
    if sub in ("status", "list"):
        parser.add_argument("--json", action="store_true")
    if sub == "wait":
        parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args(rest)

    all_ids = list_submission_ids(subs, results)
    if sub == "list":
        docs = [
            read_submission_status(subs, results, sid) or {"submission_id": sid}
            for sid in all_ids
        ]
        if args.json:
            print(json.dumps(docs))
        elif not docs:
            print("no submissions")
        else:
            for d in docs:
                print(
                    f"{d['submission_id']}  kernel={d.get('kernel', 'unknown')}  {_format_state_line(d)}"
                )
        return 0

    target_id = args.submission_id or (all_ids[-1] if all_ids else None)
    if not target_id:
        print("submit_kernel.py: no submissions found", file=sys.stderr)
        return 1

    if sub == "status":
        doc = read_submission_status(subs, results, target_id)
        if doc is None:
            print(f"submit_kernel.py: unknown submission: {target_id}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(doc))
            return 0
        print(f"submission_id: {doc['submission_id']}")
        print(f"kernel: {doc.get('kernel', 'unknown')}")
        print(f"state: {_format_state_line(doc)}")
        if doc.get("feedback"):
            print(doc["feedback"])
        return 0

    # sub == "wait"
    if read_submission_status(subs, results, target_id) is None:
        print(f"submit_kernel.py: unknown submission: {target_id}", file=sys.stderr)
        return 1
    feedback = poll_feedback(results, target_id, timeout=args.timeout, subs_dir=subs)
    if feedback is None:
        print(f"[agent] timed out waiting for the judge ({target_id})", file=sys.stderr)
        return 124
    print(feedback)
    return feedback_exit_code(feedback)


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    repo = Path(__file__).resolve().parent.parent

    if raw_args and raw_args[0] in SUBCOMMANDS:
        return _handle_subcommand(raw_args[0], raw_args[1:], repo)

    parser = argparse.ArgumentParser(
        description="submit a kernel to the authoritative judge"
    )
    parser.add_argument(
        "kernel",
        nargs="?",
        help="KDA task ID (defaults to dataset/task/task.toml name)",
    )
    parser.add_argument("--entrypoint", default="solution/kernel.py")
    parser.add_argument("--solution-dir", default="solution")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="block until the authoritative judge finishes evaluating",
    )
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(raw_args)

    kernel = args.kernel
    if kernel is None:
        task_toml = repo / "dataset" / "task" / "task.toml"
        if not task_toml.is_file():
            parser.error("kernel is required when dataset/task/task.toml is absent")
        kernel = tomllib.loads(task_toml.read_text(encoding="utf-8"))["name"]

    subs, results, token = _transport_dirs(repo)
    submission_id = uuid.uuid4().hex[:16]
    try:
        drop_submission(
            subs,
            submission_id,
            solution_dir=Path(args.solution_dir),
            kernel=kernel,
            entrypoint=args.entrypoint,
            token=token,
        )
    except ValueError as exc:
        print(f"submit_kernel.py: {exc}", file=sys.stderr)
        return 2

    queue = read_queue_info(results)
    dedicated_mode = queue.get("mode") == "dedicated"
    effective_wait = args.wait or dedicated_mode

    if effective_wait:
        print(
            f"[agent] submitted {kernel} as {submission_id}; awaiting the judge...",
            file=sys.stderr,
            flush=True,
        )
        feedback = poll_feedback(
            results, submission_id, timeout=args.timeout, subs_dir=subs
        )
        if feedback is None:
            print(
                f"[agent] timed out waiting for the judge ({submission_id})",
                file=sys.stderr,
            )
            return 124
        if args.json:
            doc = read_submission_status(subs, results, submission_id) or {}
            print(json.dumps(doc))
        else:
            print(feedback)
        return feedback_exit_code(feedback)

    # Async default: wait briefly (<0.5s) for JudgeServer to claim and assign queue position.
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        if (results / submission_id / "status.json").is_file() or (
            results / submission_id / "feedback.txt"
        ).is_file():
            break
        time.sleep(0.05)

    doc = read_submission_status(subs, results, submission_id) or {
        "submission_id": submission_id,
        "kernel": kernel,
        "state": "queued",
        "backend": queue.get("backend", "unknown"),
    }
    if args.json:
        print(json.dumps(doc))
    else:
        print(f"submission_id: {submission_id}")
        print(f"kernel: {kernel}")
        print(f"state: {_format_state_line(doc)}")
        print(f"status_cmd: python3 scripts/submit_kernel.py status {submission_id}")
        print(f"wait_cmd: python3 scripts/submit_kernel.py wait {submission_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
