# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CPU-only smoke verification for staged cells (built-in and external tasks)."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def stage_cells_mod():
    path = ROOT / "launcher" / "stage_cells.py"
    spec = importlib.util.spec_from_file_location("_smoke_stage_cells", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def _read_cell_env(cell: Path) -> dict[str, str]:
    return {
        k: "".join(shlex.split(v))
        for k, v in (
            line.split("=", 1)
            for line in (cell / "cell.env").read_text(encoding="utf-8").splitlines()
        )
    }


def _make_external_single_shape_task(ext_root: Path) -> Path:
    task_dir = ext_root / "ext_smoke_add"
    task_dir.mkdir(parents=True)
    (task_dir / "TASK.md").write_text(
        "# External Add ({language.title})\n\n"
        "Run `gpu-run -- bash scripts/bench_kernel.sh solution/kernel.py --fast`.\n",
        encoding="utf-8",
    )
    (task_dir / "baseline.py").write_text(
        "def run(x):\n    return x + 1\n", encoding="utf-8"
    )
    (task_dir / "eval.py").write_text("# single-shape eval\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        'name = "ext_smoke_add"\n'
        'languages = ["cuda"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        "[size_policy]\nall_large = true\n",
        encoding="utf-8",
    )
    return task_dir


@pytest.mark.parametrize("use_external", [False, True])
def test_smoke_e2e_async_gpu_run_and_async_judge_for_builtin_and_external_task(
    stage_cells_mod, tmp_path: Path, use_external: bool
) -> None:
    exp = tmp_path / "exp"
    if use_external:
        ext_root = tmp_path / "external_tasks"
        _make_external_single_shape_task(ext_root)
        task_name = "ext_smoke_add"
        stage_argv = [
            str(exp),
            "s1",
            task_name,
            "--tasks-dir",
            str(ext_root),
            "--gpus",
            "0",
            "--skills",
            "",
            "--gpu",
            "gb300",
        ]
    else:
        task_name = "kda_forward"
        stage_argv = [str(exp), "s1", task_name, "--gpus", "0", "--skills", ""]
        stage_argv += ["--gpu", "gb300"]

    assert stage_cells_mod.main(stage_argv) == 0
    (cell,) = exp.glob(f"{task_name}/*/*/s1")
    cenv = _read_cell_env(cell)
    token = cenv["JUDGE_TOKEN"]
    repo = cell / "repo"
    (repo / "solution").mkdir(parents=True, exist_ok=True)
    if not (repo / "solution" / "kernel.py").is_file():
        (repo / "solution" / "kernel.py").write_text(
            "def run(*args):\n    return args\n", encoding="utf-8"
        )

    subs_dir = exp / ".judge" / "cells" / token / "transport" / "submissions" / token
    res_dir = exp / ".judge" / "cells" / token / "transport" / "results" / token
    smoke_bin = ROOT / "launcher" / "smoke"
    venv_root = Path(sys.executable).parents[1]

    env = {
        **os.environ,
        "PATH": f"{smoke_bin}:{venv_root / 'bin'}:{os.environ.get('PATH', '')}",
        "JUDGE_SUBMISSIONS_DIR": str(subs_dir),
        "JUDGE_RESULTS_DIR": str(res_dir),
        "JUDGE_TOKEN": token,
        "UV_PROJECT_ENVIRONMENT": str(venv_root),
    }

    # 1) gpu-run runs the benchmark, creates .runs/jobs/<id>/out/, appends benchmark.csv.
    run_proc = subprocess.run(
        [
            "gpu-run",
            "--json",
            "--",
            "bash",
            "scripts/bench_kernel.sh",
            "solution/kernel.py",
            "--fast",
        ],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    job_doc = json.loads(run_proc.stdout)
    job_id = job_doc["job_id"]
    assert (repo / f".runs/jobs/{job_id}/output.log").is_file()
    assert list((repo / f".runs/jobs/{job_id}/out/bench_results").glob("*.jsonl"))
    with (repo / "benchmark.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert (
        len(rows) == 1
        and rows[0]["kernel"] == task_name
        and rows[0]["job_id"] == job_id
    )

    # The dialogue of a waiting gpu-run: its id, the output, its last line; wait replays.
    plain = subprocess.run(
        ["gpu-run", "--", "bash", "scripts/bench_kernel.sh", "solution/kernel.py"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "recorded" in plain.stdout
    assert "submitted" in plain.stderr and "completed: exited 0" in plain.stderr
    replayed = subprocess.run(
        ["gpu-run", "wait", job_id],
        cwd=repo,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert replayed.returncode == 0 and "recorded" in replayed.stdout

    # Companion subcommands: status, ps, logs, wait.
    for subcmd in (
        ["gpu-run", "status", job_id, "--json"],
        ["gpu-run", "ps", "--json"],
        ["gpu-run", "logs", job_id],
        ["gpu-run", "wait", job_id],
    ):
        assert subprocess.run(subcmd, cwd=repo, env=env, check=False).returncode == 0

    # 2) Modify solution/kernel.py and run commit_and_submit.sh (async default).
    kernel_py = repo / "solution" / "kernel.py"
    kernel_py.write_text(
        kernel_py.read_text(encoding="utf-8") + "\n# smoke optimization\n",
        encoding="utf-8",
    )
    submit_proc = subprocess.run(
        ["bash", "scripts/commit_and_submit.sh", "solution/kernel.py", "-m", "opt 1"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "submission_id:" in submit_proc.stdout

    # 3) Run smoke/judge.py --once to process the dropped submission.
    subprocess.run(
        [
            sys.executable,
            str(smoke_bin / "judge.py"),
            "--submissions",
            str(subs_dir),
            "--results",
            str(res_dir),
            "--once",
        ],
        check=True,
    )
    assert (res_dir / "_queue.json").is_file()

    # 4) Verify submit_kernel.py status, wait, and list see ACCEPTED.
    wait_proc = subprocess.run(
        [sys.executable, "scripts/submit_kernel.py", "wait", "--timeout", "5"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "SUBMISSION ACCEPTED" in wait_proc.stdout

    list_proc = subprocess.run(
        [sys.executable, "scripts/submit_kernel.py", "list", "--json"],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    listed = json.loads(list_proc.stdout)
    assert len(listed) == 1 and listed[0]["verdict"] == "accepted"

    # 5) Nothing new since the last submission: no second submission. Work the agent
    #    committed by hand before running commit_and_submit.sh is still submitted,
    #    once, and so is work whose submission failed.
    def commit_and_submit(kernel: str = "solution/kernel.py") -> tuple[int, str]:
        proc = subprocess.run(
            ["bash", "scripts/commit_and_submit.sh", kernel],
            check=False,
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
        )
        return proc.returncode, proc.stdout

    def commits() -> str:
        return subprocess.check_output(
            ["git", "rev-list", "--count", "HEAD"], cwd=repo, text=True
        )

    def edit(note: str) -> None:
        kernel_py.write_text(
            kernel_py.read_text(encoding="utf-8") + f"# {note}\n", encoding="utf-8"
        )

    assert commit_and_submit() == (
        0,
        "[trigger] no change under solution/ since the last submission; nothing to submit\n",
    )
    edit("committed by hand")
    subprocess.run(["git", "commit", "-qam", "by hand"], cwd=repo, env=env, check=True)
    count = commits()
    rc, out = commit_and_submit()
    assert rc == 0 and "submission_id:" in out
    assert commits() == count
    assert "nothing to submit" in commit_and_submit()[1]
    edit("submission fails")
    assert commit_and_submit("./solution/kernel.py")[0] == 2
    rc, out = commit_and_submit()
    assert rc == 0 and "submission_id:" in out


def test_smoke_e2e_dedicated_backend_stages_and_blocks_synchronously(
    stage_cells_mod, tmp_path: Path
) -> None:
    exp = tmp_path / "exp_ded"
    assert (
        stage_cells_mod.main(
            [
                str(exp),
                "s1",
                "moe",
                "--backend",
                "dedicated",
                "--gpus",
                "0",
                "--skills",
                "",
                "--gpu",
                "gb300",
            ]
        )
        == 0
    )
    (cell,) = exp.glob("moe/*/*/s1")
    cenv = _read_cell_env(cell)
    assert cenv["BACKEND"] == "dedicated"
    token = cenv["JUDGE_TOKEN"]
    repo = cell / "repo"
    (repo / "solution").mkdir(parents=True, exist_ok=True)
    if not (repo / "solution" / "kernel.py").is_file():
        (repo / "solution" / "kernel.py").write_text(
            "def run(*args):\n    return args\n", encoding="utf-8"
        )
    subs_dir = exp / ".judge" / "cells" / token / "transport" / "submissions" / token
    res_dir = exp / ".judge" / "cells" / token / "transport" / "results" / token
    (res_dir / "_queue.json").write_text(
        json.dumps({"backend": "native", "mode": "dedicated"}), encoding="utf-8"
    )

    smoke_judge_mod_spec = importlib.util.spec_from_file_location(
        "_smoke_judge", ROOT / "launcher" / "smoke" / "judge.py"
    )
    assert smoke_judge_mod_spec and smoke_judge_mod_spec.loader
    smoke_judge = importlib.util.module_from_spec(smoke_judge_mod_spec)
    smoke_judge_mod_spec.loader.exec_module(smoke_judge)

    stop = threading.Event()

    def _bg_judge() -> None:
        while not stop.is_set():
            if list(subs_dir.glob("*/READY")):
                smoke_judge.poll_once(subs_dir, res_dir)
                # Keep mode="dedicated" after poll_once for dedicated test fidelity.
                (res_dir / "_queue.json").write_text(
                    json.dumps({"backend": "native", "mode": "dedicated"}),
                    encoding="utf-8",
                )
                return
            time.sleep(0.03)

    t = threading.Thread(target=_bg_judge, daemon=True)
    t.start()
    try:
        proc = subprocess.run(
            [sys.executable, "scripts/submit_kernel.py", "moe", "--timeout", "5"],
            cwd=repo,
            env={
                **os.environ,
                "JUDGE_SUBMISSIONS_DIR": str(subs_dir),
                "JUDGE_RESULTS_DIR": str(res_dir),
                "JUDGE_TOKEN": token,
            },
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert "SUBMISSION ACCEPTED" in proc.stdout
    finally:
        stop.set()
        t.join(timeout=2.0)
