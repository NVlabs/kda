# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The judge of a smoke-test cell (`cellctl.sh smoke`): answers every submission, evaluates none.

    python judge.py --submissions <transport>/submissions/<token> \
        --results <transport>/results/<token> [--once]

Writes `<results>/_queue.json` (`mode="async", backend="smoke"`), validates each
`<id>/READY` drop's archive contains its requested entrypoint, and writes
`<results>/<id>/{status.json,report.json,feedback.txt}`.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import tarfile
import time
from pathlib import Path


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_queue_file(results_dir: Path) -> None:
    _atomic_write_json(
        results_dir / "_queue.json",
        {
            "updated_at_utc": _utc_now(),
            "backend": "smoke",
            "mode": "async",
            "max_parallel": 1,
            "running_count": 0,
            "queued_count": 0,
            "active": [],
            "queued": [],
        },
    )


def poll_once(submissions: Path, results: Path) -> list[str]:
    results.mkdir(parents=True, exist_ok=True)
    if not (results / "_queue.json").is_file():
        _write_queue_file(results)
    if not submissions.is_dir():
        return []

    handled: list[str] = []
    for ready in sorted(submissions.glob("*/READY")):
        sub = ready.parent
        res_dir = results / sub.name
        feedback = res_dir / "feedback.txt"
        if feedback.exists():
            continue

        kernel = "unknown"
        entrypoint = "solution/kernel.py"
        req_file = sub / "request.json"
        if req_file.is_file():
            req = json.loads(req_file.read_text(encoding="utf-8"))
            kernel = str(req.get("kernel") or "unknown")
            entrypoint = str(req.get("entrypoint") or "solution/kernel.py")

        with tarfile.open(sub / "submission.tar.gz") as tar:
            names = tar.getnames()

        res_dir.mkdir(parents=True, exist_ok=True)
        now = _utc_now()
        if entrypoint in names:
            verdict = "accepted"
            fb_text = "SUBMISSION ACCEPTED (smoke test: not evaluated)\n"
            (res_dir / "report.json").write_text(
                json.dumps({"ledger_row": 1}, indent=2) + "\n", encoding="utf-8"
            )
        else:
            verdict = "rejected"
            fb_text = f"SUBMISSION REJECTED — entrypoint not found: {entrypoint}\n"

        _atomic_write_json(
            res_dir / "status.json",
            {
                "submission_id": sub.name,
                "kernel": kernel,
                "state": "done",
                "verdict": verdict,
                "backend": "smoke",
                "position": None,
                "queue_depth": 0,
                "submitted_at_utc": now,
                "started_at_utc": now,
                "finished_at_utc": now,
                "ledger_row": 1 if verdict == "accepted" else None,
            },
        )
        feedback.write_text(fb_text, encoding="utf-8")
        print(f"{now} {sub.name}: {names} -> {verdict}", flush=True)
        handled.append(sub.name)

    _write_queue_file(results)
    return handled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--submissions", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args(argv)

    _write_queue_file(args.results)
    if args.once:
        poll_once(args.submissions, args.results)
        return 0
    while True:
        poll_once(args.submissions, args.results)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
