# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import threading
import time
from pathlib import Path


def _load_submit_kernel():
    path = (
        Path(__file__).resolve().parents[2]
        / "src/kda/resources/agent_workspace/scripts/submit_kernel.py"
    )
    spec = importlib.util.spec_from_file_location("_submit_kernel", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_submit_kernel_fails_for_non_acceptance_feedback() -> None:
    module = _load_submit_kernel()

    assert (
        module.feedback_exit_code("SUBMISSION ACCEPTED - correctness 7/7 passed.") == 0
    )
    assert module.feedback_exit_code("SUBMISSION REJECTED - correctness failed.") == 1
    assert (
        module.feedback_exit_code("SUBMISSION ERROR - evaluation did not complete.")
        == 1
    )
    assert module.feedback_exit_code("unexpected judge output") == 1


def test_submit_kernel_default_is_async_and_supports_status_list_wait(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_submit_kernel()
    subs = tmp_path / "subs"
    results = tmp_path / "results"
    subs.mkdir()
    results.mkdir()
    (results / "_queue.json").write_text(
        json.dumps({"backend": "kcoral", "mode": "async", "running_count": 1}),
        encoding="utf-8",
    )
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    monkeypatch.setenv("JUDGE_SUBMISSIONS_DIR", str(subs))
    monkeypatch.setenv("JUDGE_RESULTS_DIR", str(results))
    monkeypatch.setenv("JUDGE_TOKEN", "cell-1")

    rc = module.main(
        [
            "kda_forward",
            "--solution-dir",
            str(sol),
            "--entrypoint",
            "solution/kernel.py",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    sid = next(
        line.split(":", 1)[1].strip()
        for line in out.splitlines()
        if line.startswith("submission_id:")
    )
    assert (subs / sid / "READY").is_file()

    assert module.main(["status", sid, "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["submission_id"] == sid
    assert st["state"] == "queued"
    assert st["backend"] == "kcoral"

    res_dir = results / sid
    res_dir.mkdir(parents=True)
    (res_dir / "status.json").write_text(
        json.dumps(
            {
                "submission_id": sid,
                "kernel": "kda_forward",
                "state": "running",
                "backend": "kcoral",
                "kcoral_status": "RUNNING",
            }
        ),
        encoding="utf-8",
    )
    assert module.main(["status", sid]) == 0
    assert "kcoral_status=RUNNING" in capsys.readouterr().out

    def _complete_later() -> None:
        time.sleep(0.08)
        (res_dir / "report.json").write_text(
            json.dumps({"ledger_row": 7}), encoding="utf-8"
        )
        (res_dir / "feedback.txt").write_text(
            "SUBMISSION ACCEPTED — geomean 2.1000x\n", encoding="utf-8"
        )

    worker = threading.Thread(target=_complete_later, daemon=True)
    worker.start()
    assert module.main(["wait", sid, "--timeout", "5"]) == 0
    worker.join(timeout=2.0)
    assert "SUBMISSION ACCEPTED" in capsys.readouterr().out

    assert module.main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1
    assert listed[0]["submission_id"] == sid
    assert listed[0]["verdict"] == "accepted"
    assert listed[0]["ledger_row"] == 7


def test_submit_kernel_blocks_automatically_in_dedicated_mode(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_submit_kernel()
    subs = tmp_path / "subs"
    results = tmp_path / "results"
    subs.mkdir()
    results.mkdir()
    (results / "_queue.json").write_text(
        json.dumps({"backend": "native", "mode": "dedicated"}), encoding="utf-8"
    )
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    monkeypatch.setenv("JUDGE_SUBMISSIONS_DIR", str(subs))
    monkeypatch.setenv("JUDGE_RESULTS_DIR", str(results))
    monkeypatch.setenv("JUDGE_TOKEN", "cell-ded")

    stop = threading.Event()

    def _fake_dedicated_judge() -> None:
        while not stop.is_set():
            for ready in subs.glob("*/READY"):
                sid = ready.parent.name
                out_dir = results / sid
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "feedback.txt").write_text(
                    "SUBMISSION REJECTED — correctness failed\n", encoding="utf-8"
                )
                return
            time.sleep(0.02)

    t = threading.Thread(target=_fake_dedicated_judge, daemon=True)
    t.start()
    try:
        rc = module.main(
            [
                "kda_forward",
                "--solution-dir",
                str(sol),
                "--entrypoint",
                "solution/kernel.py",
                "--timeout",
                "5",
            ]
        )
        assert rc == 1
        assert "SUBMISSION REJECTED" in capsys.readouterr().out
    finally:
        stop.set()
        t.join(timeout=2.0)


def test_submit_kernel_rejects_missing_entrypoint_fast(tmp_path, monkeypatch) -> None:
    module = _load_submit_kernel()
    subs = tmp_path / "subs"
    results = tmp_path / "results"
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "other.py").write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setenv("JUDGE_SUBMISSIONS_DIR", str(subs))
    monkeypatch.setenv("JUDGE_RESULTS_DIR", str(results))

    assert (
        module.main(
            [
                "kda_forward",
                "--solution-dir",
                str(sol),
                "--entrypoint",
                "solution/kernel.py",
            ]
        )
        == 2
    )
