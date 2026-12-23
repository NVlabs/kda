# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import functools
import importlib.util
import json
from pathlib import Path

import pytest

from kda.judge.evaluator import AuthoritativeEvaluator, RawResult
from kda.judge.runner import EvaluationError
from kda.judge.server import JudgeServer

TOOL = Path(__file__).resolve().parents[2] / "tools/judge_matrix.py"


def _tool():
    spec = importlib.util.spec_from_file_location("judge_matrix", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _runner(eval_dir, spec):
    kernel = (eval_dir / "solution/kernel.py").read_text()
    assert "baseline" in kernel.lower() or "run" in kernel
    axes = {"total_seq_len": 8192, "total_tokens": 8192, "seq_len": 4096, "M": 4096}
    return RawResult(
        rows=[
            {"id": "w1", "axes": axes, "passed": True, "speedup": 1.0},
            {"id": "w2", "axes": axes, "passed": True, "speedup": 1.0},
        ],
        benchmarks_sha="a" * 40,
        image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580",
        cuda_version="13.2",
    )


def _fake_build_server(
    *, image, submissions_dir, results_dir, runner=_runner, **kwargs
):
    return JudgeServer(
        submissions_dir,
        results_dir,
        evaluator=AuthoritativeEvaluator(runner),
        task_catalog=kwargs["task_catalog"],
        ledger_path=kwargs["ledger"],
        per_workload_dir=kwargs["per_workload_dir"],
        backend=kwargs.get("backend", "docker"),
        synchronous=kwargs.get("synchronous", True),
    )


def test_run_judges_each_baseline_and_compare_flags_drift(tmp_path, monkeypatch):
    tool = _tool()
    monkeypatch.setattr(tool, "build_server", _fake_build_server)
    tasks = ["gdn_prefill", "kda_forward"]
    out = tmp_path / "run"
    argv = ["run", "--out", str(out)] + [f"--task={t}" for t in tasks]
    assert tool.main(argv) == 0

    summary = json.loads((out / "summary.json").read_text())
    # FlashKDA, kda_forward's baseline, is below its gate: its correct reference is judged too.
    assert sorted(summary) == [
        "gdn_prefill-cuda",
        "gdn_prefill-cute",
        "gdn_prefill-tilelang",
        "gdn_prefill-tirx",
        "gdn_prefill-triton",
        "kda_forward-cuda",
        "kda_forward-cuda-correct-reference",
        "kda_forward-cute",
        "kda_forward-cute-correct-reference",
        "kda_forward-tilelang",
        "kda_forward-tilelang-correct-reference",
        "kda_forward-tirx",
        "kda_forward-tirx-correct-reference",
        "kda_forward-triton",
        "kda_forward-triton-correct-reference",
    ]
    for name in tasks:
        assert summary[f"{name}-tirx"]["image"] == "kda:tirx"
        assert summary[f"{name}-tilelang"]["image"] == "kda:tilelang"
        assert summary[f"{name}-triton"]["image"] == "kda"
    entry = summary["gdn_prefill-cute"]
    assert entry["verdict"].startswith("SUBMISSION ACCEPTED")
    assert entry["workloads"] == {
        "w1": {"size_class": "large", "status": "ok"},
        "w2": {"size_class": "large", "status": "ok"},
    }

    before = out / "summary.json"
    assert tool.main(["compare", str(before), str(before)]) == 0
    entry["workloads"]["w2"]["status"] = "incorrect"
    after = tmp_path / "after.json"
    after.write_text(json.dumps(summary))
    assert tool.main(["compare", str(before), str(after)]) == 1


def test_run_slurm_backend_preserves_slurm_sqsh_image(tmp_path, monkeypatch):
    tool = _tool()
    real_build_server = tool.build_server
    seen_slurm_images = []

    def spy_build_server(**kwargs):
        srv = real_build_server(**kwargs)
        seen_slurm_images.append(srv.evaluator.runner.executor.config.image)
        srv.evaluator = AuthoritativeEvaluator(_runner)
        return srv

    monkeypatch.setattr(tool, "build_server", spy_build_server)
    slurm_cfg = tmp_path / "slurm.json"
    slurm_cfg.write_text(
        json.dumps(
            {
                "host": "login.example.invalid",
                "remote_root": "/scratch/kda",
                "image": "/images/kda-b200.sqsh",
                "account": "proj",
                "partition": "gpu",
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "run_slurm"
    assert (
        tool.main(
            [
                "run",
                "--out",
                str(out),
                "--backend",
                "slurm",
                "--slurm-config",
                str(slurm_cfg),
                "--task=sparse_mla_prefill_h64_d512",
                "--task=kda_forward",
                "--language=tirx",
                "--language=cute",
            ]
        )
        == 0
    )
    assert seen_slurm_images
    assert set(seen_slurm_images) == {"/images/kda-b200.sqsh"}
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["kda_forward-tirx"]["image"] == "/images/kda-b200.sqsh"
    assert (
        summary["sparse_mla_prefill_h64_d512-cute"]["image"] == "/images/kda-b200.sqsh"
    )


def test_a_rejected_baseline_fails_the_self_check_and_a_bundle_is_submitted_whole(
    tmp_path, monkeypatch
):
    tool = _tool()
    submitted = []

    def runner(eval_dir, spec):
        submitted.append(sorted(p.name for p in (eval_dir / "solution").iterdir()))
        raw = _runner(eval_dir, spec)
        raw.rows[1] |= {"passed": False, "speedup": None, "note": "numerical mismatch"}
        return raw

    monkeypatch.setattr(
        tool, "build_server", functools.partial(_fake_build_server, runner=runner)
    )
    out = tmp_path / "run"
    argv = ["run", "--out", str(out), "--task=gdn_prefill", "--language=cute"]
    assert tool.main(argv) == 1

    entry = json.loads((out / "summary.json").read_text())["gdn_prefill-cute"]
    assert entry["verdict"] == "SUBMISSION REJECTED"
    assert entry["self_check"] == "FAILED: the baseline run was not accepted"
    # The GDN baseline reads its frozen package from beside itself, never the task.
    assert submitted == [["baseline_solution.json", "kernel.py"]]


def _hidden_task(root: Path) -> Path:
    task = root / "hidden_task"
    task.mkdir(parents=True)
    (task / "TASK.md").write_text("# Hidden task\n")
    (task / "baseline.py").write_text("def run(*args): return args\n")
    (task / "trace.json").write_text(json.dumps({"workloads": ["w.jsonl"]}))
    for name in ("w.jsonl", "w.hidden.jsonl"):
        (task / name).write_text(json.dumps({"workload": {"axes": {}}}) + "\n")
    (task / "task.toml").write_text(
        'name = "hidden_task"\nlanguages = ["cute"]\n'
        '[eval]\nrunner = "trace"\nentry = "trace.json"\n'
        '[scoring]\nmode = "hidden"\ntime_budget_s = 600\n'
    )
    return task


def _hidden_runner(*, wall_time_s=500.0, passed=True, error=None, kernel_ms=1.0):
    def runner(eval_dir, spec):
        if error is not None:
            raise EvaluationError(error)
        timed = {"axes": {}, "passed": passed, "speedup": 1.0 / kernel_ms}
        timed |= {"baseline_ms": 1.0, "kernel_ms": kernel_ms}
        if not passed:
            timed |= {"speedup": None, "note": "numerical mismatch"}
        return RawResult(
            rows=[{**timed, "id": "v"}, {**timed, "id": "h", "hidden": True}],
            benchmarks_sha="a" * 40,
            image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580",
            cuda_version="13.2",
            wall_time_s=wall_time_s,
        )

    return runner


def _judge_hidden(tmp_path, monkeypatch, name, runner):
    tool = _tool()
    monkeypatch.setattr(
        tool, "build_server", functools.partial(_fake_build_server, runner=runner)
    )
    out = tmp_path / name
    task = tmp_path / "task" / "hidden_task"
    if not task.exists():
        _hidden_task(tmp_path / "task")
    code = tool.main(["run", "--out", str(out), f"--task={task}"])
    return code, json.loads((out / "summary.json").read_text())["hidden_task-cute"]


@pytest.mark.parametrize(
    ("runner", "verdict"),
    [
        (_hidden_runner(wall_time_s=700.0), "SUBMISSION ACCEPTED"),
        (_hidden_runner(wall_time_s=None), "SUBMISSION ACCEPTED"),
        (_hidden_runner(passed=False), "SUBMISSION REJECTED"),
        (
            _hidden_runner(error="benchmark exceeded 30 minute timeout"),
            "SUBMISSION ERROR",
        ),
    ],
)
def test_a_hidden_task_passes_the_self_check_only_scored_within_its_budget(
    tmp_path, monkeypatch, runner, verdict
):
    assert _judge_hidden(tmp_path, monkeypatch, "ok", _hidden_runner())[0] == 0
    code, entry = _judge_hidden(tmp_path, monkeypatch, "bad", runner)
    assert code == 1
    assert entry["verdict"] == verdict  # the run's own verdict, kept
    assert entry["self_check"].startswith("FAILED: ")


def _erroring(runner):
    def wrapped(eval_dir, spec):
        raw = runner(eval_dir, spec)
        raw.rows[0] |= {"status": "error", "note": "RuntimeError: illegal access"}
        return raw

    return wrapped


@pytest.mark.parametrize(
    ("baseline", "correct_reference", "code", "failure"),
    [
        (_hidden_runner(passed=False), _hidden_runner(), 0, None),
        (_hidden_runner(), _hidden_runner(), 0, None),
        (
            _hidden_runner(passed=False),
            _hidden_runner(passed=False),
            1,
            "correct_reference",
        ),
        (_hidden_runner(error="crashed"), _hidden_runner(), 1, "baseline"),
        (_erroring(_hidden_runner(passed=False)), _hidden_runner(), 1, "baseline"),
    ],
)
def test_a_baseline_below_the_gate_hands_the_self_check_to_its_correct_reference(
    tmp_path, monkeypatch, baseline, correct_reference, code, failure
):
    tool = _tool()
    task = _hidden_task(tmp_path / "task")
    (task / "correct_reference.py").write_text("def run(*args): return args  # exact\n")
    with (task / "task.toml").open("a") as fh:
        fh.write('[workspace]\ncorrect_reference = "correct_reference.py"\n')

    def runner(eval_dir, spec):
        exact = "exact" in (eval_dir / "solution/kernel.py").read_text()
        return (correct_reference if exact else baseline)(eval_dir, spec)

    monkeypatch.setattr(
        tool, "build_server", functools.partial(_fake_build_server, runner=runner)
    )
    out = tmp_path / "run"
    assert tool.main(["run", "--out", str(out), f"--task={task}"]) == code
    summary = json.loads((out / "summary.json").read_text())
    assert sorted(summary) == ["hidden_task-cute", "hidden_task-cute-correct-reference"]
    checks = {k: v.get("self_check") for k, v in summary.items()}
    if failure is None:
        assert checks == {
            "hidden_task-cute": None,
            "hidden_task-cute-correct-reference": None,
        }
    else:
        key = "hidden_task-cute" + (
            "-correct-reference" if failure == "correct_reference" else ""
        )
        assert checks[key] == f"FAILED: the {failure} run was not accepted"


def test_compare_ranks_a_hidden_task_by_its_score(tmp_path):
    tool = _tool()
    geomeans = {"all": "1.2", "large": "1.2", "small": ""}
    old = {"verdict": "SUBMISSION ACCEPTED", "geomeans": geomeans}  # no score yet
    before = {**old, "scoring_mode": "hidden", "score": "1.2"}
    after = {**before, "score": "2.1"}  # the same geomeans
    runs = {}
    for name, entry in (("old", old), ("before", before), ("after", after)):
        runs[name] = tmp_path / f"{name}.json"
        runs[name].write_text(json.dumps({"hidden_task-cute": entry}))
    assert tool.main(["compare", str(runs["before"]), str(runs["before"])]) == 0
    assert tool.main(["compare", str(runs["before"]), str(runs["after"])]) == 1
    assert tool.main(["compare", str(runs["old"]), str(runs["before"])]) == 1


def test_comparison_requires_exact_workload_ids():
    tool = _tool()
    short = {"workloads": {"12345678": {}}}
    whole = {"workloads": {"12345678-9": {}}}
    assert tool._differences(short, whole, 0.1) == [
        "workloads ['12345678', '12345678-9'] only on one side"
    ]


def test_compare_reports_a_self_check_that_newly_fails(tmp_path):
    tool = _tool()
    passed = {
        "verdict": "SUBMISSION ACCEPTED",
        "scoring_mode": "hidden",
        "score": "1.2",
    }
    failed = {**passed, "self_check": "FAILED: the judge run took 601 s, over 600"}
    runs = []
    for name, entry in (("passed", passed), ("failed", failed)):
        runs.append(tmp_path / f"{name}.json")
        runs[-1].write_text(json.dumps({"hidden_task-cute": entry}))
    assert tool.main(["compare", str(runs[0]), str(runs[1])]) == 1


def test_timing_mode_comparison_detects_missing_or_changed_modes():
    tool = _tool()
    assert tool._differences({}, {"timing_mode": "cuda_graph"}, 0.1) == [
        "timing_mode None -> cuda_graph"
    ]
    assert tool._differences(
        {"timing_mode": "cuda_graph"}, {"timing_mode": "eager"}, 0.1
    ) == ["timing_mode cuda_graph -> eager"]
