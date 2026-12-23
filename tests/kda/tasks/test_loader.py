# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for declarative ``task.toml`` loading, SizePolicy, and discovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from kda.harness.size_policy import (
    LARGE,
    SMALL,
    SizePolicy,
    UnknownWorkload,
)
from kda.tasks import (
    ScoringSpec,
    TaskCatalog,
    build_eval_argv,
    discover_tasks,
    load_task_toml,
    resolve_task,
)


def _write_task(
    root: Path,
    name: str = "demo_task",
    *,
    toml_text: str | None = None,
    entry: str = "eval.py",
    baseline: str = "baseline.py",
    with_task_md: bool = True,
    manifests: dict[str, dict] | None = None,
) -> Path:
    task_dir = root / name
    task_dir.mkdir(parents=True, exist_ok=True)
    if with_task_md:
        (task_dir / "TASK.md").write_text("# Demo task\n", encoding="utf-8")
    if entry:
        entry_path = task_dir / entry
        entry_path.parent.mkdir(parents=True, exist_ok=True)
        entry_path.write_text("# entry\n", encoding="utf-8")
    if baseline:
        base_path = task_dir / baseline
        base_path.parent.mkdir(parents=True, exist_ok=True)
        base_path.write_text("def run(*args): return args\n", encoding="utf-8")
    if manifests:
        for rel, payload in manifests.items():
            mpath = task_dir / rel
            mpath.parent.mkdir(parents=True, exist_ok=True)
            mpath.write_text(json.dumps(payload), encoding="utf-8")
    if toml_text is None:
        toml_text = f"""
name = "{name}"
pack = "demo"
languages = ["cute", "cuda"]

[eval]
runner = "script"
entry = "{entry}"

[size_policy]
axis = "total_tokens"
large_min = 4096
"""
    (task_dir / "task.toml").write_text(toml_text.strip() + "\n", encoding="utf-8")
    return task_dir


def _sample_manifest(name: str) -> dict:
    return {
        "name": name,
        "repo_id": "humanfia-lab/kda-datasets",
        "repo_type": "dataset",
        "revision": "a" * 40,
        "folder": name,
        "files": {"shard0.safetensors": {"size": 16, "sha256": "0" * 64}},
    }


# ---------------------------------------------------------------- SizePolicy


def test_size_policy_all_four_forms(tmp_path: Path) -> None:
    single = SizePolicy.from_toml_dict({"axis": "total_tokens", "large_min": 4096})
    assert single.classify({"total_tokens": 4095}) == SMALL
    assert single.classify({"total_tokens": 4096}) == LARGE
    with pytest.raises(UnknownWorkload):
        single.classify({"other": 9999})
    with pytest.raises(UnknownWorkload):
        single.classify({"total_tokens": True})

    disjunction = SizePolicy.from_toml_dict(
        {
            "any": [
                {"axis": "num_tokens", "large_min": 16},
                {"axis": "num_pages", "large_min": 16384},
            ]
        }
    )
    assert disjunction.classify({"num_tokens": 8, "num_pages": 4096}) == SMALL
    assert disjunction.classify({"num_tokens": 16, "num_pages": 1}) == LARGE
    assert disjunction.classify({"num_tokens": 1, "num_pages": 16384}) == LARGE
    with pytest.raises(UnknownWorkload):
        disjunction.classify({"num_tokens": 32})

    all_large = SizePolicy.from_toml_dict({"all_large": True})
    assert all_large.classify({}) == LARGE

    from_row = SizePolicy.from_toml_dict({"mode": "from_row"})
    assert from_row.classify({}, row_size_class="small") == SMALL
    assert from_row.classify({}, row_size_class="large") == LARGE
    with pytest.raises(UnknownWorkload):
        from_row.classify({}, row_size_class="medium")

    task_toml = tmp_path / "task.toml"
    task_toml.write_text("[size_policy]\nall_large = true\n", encoding="utf-8")
    assert SizePolicy.load_from_task_toml(task_toml) == all_large


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"axis": "t"},
        {"large_min": 10},
        {"all_large": False},
        {"mode": "invalid"},
        {"axis": "t", "large_min": 10, "all_large": True},
        {"any": []},
        {"any": [{"axis": "t"}]},
        {"axis": "t", "large_min": True},
        {"axis": "t", "large_min": 10, "extra": 1},
    ],
)
def test_size_policy_rejects_invalid_configs(bad: dict) -> None:
    with pytest.raises(ValueError):
        SizePolicy.from_toml_dict(bad)


# ------------------------------------------------------------ load_task_toml


def test_load_task_toml_valid_script_and_trace(tmp_path: Path) -> None:
    pack = tmp_path / "mlsys27"
    script_dir = _write_task(
        pack,
        "kda_forward",
        toml_text="""
schema_version = 1
name = "kda_forward"
pack = "mlsys27"
definition = "kda_forward_k128_v128_bf16"
languages = ["cute", "cuda", "tirx"]
gpu_count = 1
datasets = ["kda-forward"]

[runtime]
default = "kda"
tirx = "example:tirx"
cpu = 8
memory_mb = 32768

[eval]
runner = "script"
entry = "eval.py"
prewarm = false
timeout_s = 1200

[size_policy]
axis = "total_tokens"
large_min = 4096

[workspace]
baseline = "baseline.py"
judge_only = ["secret_*.py"]
""",
        manifests={"manifest.json": _sample_manifest("kda-forward")},
    )
    (script_dir / "secret_probes.py").write_text("# probes\n", encoding="utf-8")
    cfg = load_task_toml(script_dir)
    assert cfg.name == "kda_forward"
    assert cfg.pack == "mlsys27"
    assert cfg.definition == "kda_forward_k128_v128_bf16"
    assert cfg.languages == ("cute", "cuda", "tirx")
    assert cfg.datasets == ("kda-forward",)
    assert cfg.runtime_image("cute") == "kda"
    assert cfg.runtime_image("tirx") == "example:tirx"
    assert cfg.agent_image("cute") == "kda"
    assert cfg.agent_image("tirx") == "example:tirx"
    assert cfg.runtime.cpu == 8
    assert cfg.runtime.memory_mb == 32768
    assert cfg.workspace.judge_only == ("secret_*.py",)
    assert cfg.manifest_path("kda-forward") == script_dir / "manifest.json"
    with pytest.raises(ValueError, match="does not support language"):
        cfg.runtime_image("triton")

    trace_dir = _write_task(
        pack,
        "mixed_mla_decode",
        entry="trace.json",
        toml_text="""
name = "mixed_mla_decode"
languages = ["cute", "cuda"]
datasets = ["mixed-mla-decode"]

[runtime]
default = "kda:sglang"
agent_image = "self"

[eval]
runner = "trace"
entry = "trace.json"
prewarm = true
prewarm_timeout_s = 900

[size_policy]
all_large = true
""",
        manifests={
            "manifests/mixed-mla-decode.json": _sample_manifest("mixed-mla-decode")
        },
    )
    trace_cfg = load_task_toml(trace_dir)
    assert trace_cfg.eval.runner == "trace"
    assert trace_cfg.eval.prewarm is True
    assert trace_cfg.eval.prewarm_timeout_s == 900
    assert trace_cfg.agent_image("cute") == "kda:sglang"
    assert (
        trace_cfg.manifest_path("mixed-mla-decode")
        == trace_dir / "manifests" / "mixed-mla-decode.json"
    )


@pytest.mark.parametrize(
    ("toml_text", "exc_type", "match"),
    [
        (
            (
                'name = "bad"\nunknown_key = 1\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "unknown top-level keys",
        ),
        (
            (
                'schema_version = 2\nname = "bad"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "schema_version",
        ),
        (
            (
                'name = "wrong_name"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "must match directory name",
        ),
        (
            (
                'name = "bad"\nlanguages = ["unsupported-lang"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "unsupported language",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute", "cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "duplicate language",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\ngpu_count = 0\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "gpu_count",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[runtime]\ntirx = "example:tirx"\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "unknown \\[runtime\\] key",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[runtime]\ndockerfile = "Dockerfile"\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "unknown \\[runtime\\] key",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "mlsys26"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "runner",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "../outside.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            ValueError,
            "must not contain",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
                '[workspace]\njudge_only = ["/abs/path"]\n'
            ),
            ValueError,
            "relative path",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
                '[workspace]\ncorrect_reference = "missing.py"\n'
            ),
            FileNotFoundError,
            "workspace.correct_reference does not exist",
        ),
        (
            (
                'name = "bad"\nlanguages = ["cute"]\ndatasets = ["missing-ds"]\n'
                '[eval]\nrunner = "script"\nentry = "eval.py"\n'
                "[size_policy]\nall_large = true\n"
            ),
            FileNotFoundError,
            "missing-ds",
        ),
    ],
)
def test_load_task_toml_fails_closed(
    tmp_path: Path, toml_text: str, exc_type: type[Exception], match: str
) -> None:
    task_dir = _write_task(tmp_path, "bad", toml_text=toml_text)
    with pytest.raises(exc_type, match=match):
        load_task_toml(task_dir)


def test_workspace_accepts_correct_reference(tmp_path: Path) -> None:
    head = (
        'name = "strict"\nlanguages = ["cute"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        "[size_policy]\nall_large = true\n[workspace]\n"
    )
    task_dir = _write_task(
        tmp_path, "strict", toml_text=head + 'correct_reference = "ref.py"\n'
    )
    (task_dir / "ref.py").write_text("def run(): pass\n", encoding="utf-8")
    assert load_task_toml(task_dir).workspace.correct_reference == "ref.py"


def test_a_baseline_directory_holds_its_module_as_kernel_py(tmp_path: Path) -> None:
    toml_text = (
        'name = "bundled"\nlanguages = ["cute"]\n'
        '[eval]\nrunner = "script"\nentry = "eval.py"\n'
        '[size_policy]\nall_large = true\n[workspace]\nbaseline = "baseline"\n'
    )
    task_dir = _write_task(
        tmp_path, "bundled", toml_text=toml_text, baseline="baseline/kernel.py"
    )
    assert load_task_toml(task_dir).workspace.baseline == "baseline"
    # Staged as baseline_kernels/bundled.py, kernel.py would overwrite a file so named.
    (task_dir / "baseline" / "bundled.py").write_text("RUN = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="holds bundled.py"):
        load_task_toml(task_dir)
    (task_dir / "baseline" / "bundled.py").unlink()
    # For a task named kernel, that file is the module itself.
    kernel = tmp_path / "kernel"
    (task_dir / "task.toml").write_text(toml_text.replace("bundled", "kernel"))
    task_dir.rename(kernel)
    assert load_task_toml(kernel).workspace.baseline == "baseline"
    task_dir = kernel.rename(task_dir)
    (task_dir / "task.toml").write_text(toml_text)
    (task_dir / "baseline" / "kernel.py").rename(task_dir / "baseline" / "run.py")
    with pytest.raises(FileNotFoundError, match="kernel.py"):
        load_task_toml(task_dir)


def test_load_task_toml_rejects_mismatched_manifest_name(tmp_path: Path) -> None:
    task_dir = _write_task(
        tmp_path,
        "ds_task",
        toml_text="""
name = "ds_task"
languages = ["cute"]
datasets = ["expected-ds"]

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true
""",
        manifests={"manifest.json": _sample_manifest("other-ds")},
    )
    with pytest.raises(ValueError, match="manifest name"):
        load_task_toml(task_dir)


@pytest.mark.parametrize(
    ("ds_name", "rel"),
    [("../escape", "a.safetensors"), ("ds", "../a.safetensors"), ("ds", "/a")],
)
def test_datasets_stay_under_the_datasets_root(
    tmp_path: Path, ds_name: str, rel: str
) -> None:
    manifest = _sample_manifest(ds_name)
    manifest["files"] = {rel: {"size": 1, "sha256": "0" * 64}}
    task_dir = _write_task(
        tmp_path,
        "ds_task",
        toml_text=f"""
name = "ds_task"
languages = ["cute"]
datasets = ["{ds_name}"]

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true
""",
        manifests={"manifest.json": manifest},
    )
    with pytest.raises(ValueError):
        load_task_toml(task_dir)


def _judge_dataset_task(root: Path, judge: str, manifests: dict[str, dict]) -> Path:
    return _write_task(
        root,
        "ds_task",
        toml_text=f"""
name = "ds_task"
languages = ["cute"]
datasets = ["pub"]
judge_datasets = [{judge}]

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true
""",
        manifests=manifests,
    )


def test_judge_datasets_are_declared_apart_from_the_agents(tmp_path: Path) -> None:
    task_dir = _judge_dataset_task(
        tmp_path,
        '"pub-hidden"',
        {
            "manifest.json": _sample_manifest("pub"),
            "manifests/pub-hidden.json": _sample_manifest("pub-hidden"),
        },
    )
    spec = load_task_toml(task_dir)
    assert spec.datasets == ("pub",)
    assert spec.judge_datasets == ("pub-hidden",)
    assert spec.all_datasets == ("pub", "pub-hidden")
    assert spec.manifest_path("pub-hidden") == task_dir / "manifests/pub-hidden.json"


@pytest.mark.parametrize(
    ("judge", "manifests", "error", "match"),
    [
        (
            '"pub"',
            {"manifest.json": _sample_manifest("pub")},
            ValueError,
            "duplicate dataset",
        ),
        # Only a manifest file of its own is left out of the agent's workspace.
        (
            '"solo"',
            {"manifest.json": _sample_manifest("pub")},
            FileNotFoundError,
            "needs manifests/solo.json",
        ),
    ],
)
def test_judge_datasets_fail_closed(
    tmp_path: Path, judge: str, manifests: dict, error: type, match: str
) -> None:
    with pytest.raises(error, match=match):
        load_task_toml(_judge_dataset_task(tmp_path, judge, manifests))


# ---------------------------------------------------------------- [scoring]

_VISIBLE_ROW = {"workload": {"uuid": "v1", "axes": {"n": 8}}}
_HIDDEN_ROW = {"workload": {"uuid": "h1", "axes": {"n": 24}}}


def _write_hidden_task(
    root: Path,
    *,
    scoring: str = 'mode = "hidden"',
    size_policy: str = "",
    runner: str = "trace",
    hidden_rows: tuple[dict, ...] = (_HIDDEN_ROW,),
) -> Path:
    task_dir = _write_task(
        root,
        "hidden_task",
        entry="trace.json",
        toml_text=f"""
name = "hidden_task"
languages = ["cute"]

[eval]
runner = "{runner}"
entry = "trace.json"

{size_policy}

[scoring]
{scoring}
""",
    )
    (task_dir / "trace.json").write_text(
        json.dumps({"workloads": ["workloads.jsonl"]}), encoding="utf-8"
    )
    (task_dir / "workloads.jsonl").write_text(
        json.dumps(_VISIBLE_ROW) + "\n", encoding="utf-8"
    )
    (task_dir / "workloads.hidden.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in hidden_rows), encoding="utf-8"
    )
    return task_dir


def test_scoring_defaults_to_the_size_policy(tmp_path: Path) -> None:
    assert load_task_toml(_write_task(tmp_path)).scoring == ScoringSpec(
        mode="size_policy", time_budget_s=600
    )


def test_hidden_scoring_needs_no_size_policy(tmp_path: Path) -> None:
    task_dir = _write_hidden_task(
        tmp_path, scoring='mode = "hidden"\ntime_budget_s = 300'
    )
    spec = load_task_toml(task_dir)
    assert spec.scoring == ScoringSpec(mode="hidden", time_budget_s=300)
    # Every row counts as large, in the loader and in the harness alike.
    assert spec.size_policy == SizePolicy(all_large=True)
    assert SizePolicy.load_from_task_toml(task_dir / "task.toml") == spec.size_policy

    declared = _write_hidden_task(
        tmp_path / "declared", size_policy="[size_policy]\naxis = 'n'\nlarge_min = 16"
    )
    assert load_task_toml(declared).size_policy.classify({"n": 8}) == SMALL


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scoring": 'mode = "hidden"\nbudget = 600'}, "unknown \\[scoring\\] keys"),
        ({"scoring": 'mode = "geomean"'}, "invalid \\[scoring\\].mode"),
        ({"scoring": 'mode = "hidden"\ntime_budget_s = 0'}, "time_budget_s"),
        ({"scoring": 'mode = "hidden"\ntime_budget_s = "600"'}, "time_budget_s"),
        ({"runner": "script"}, "only for runner = 'trace'"),
        ({"hidden_rows": ()}, "at least one timed row"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "timed": False},)}, "at least one timed"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "weight": 0},)}, "weight"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "weight": -2.0},)}, "weight"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "weight": True},)}, "weight"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "weight": "2"},)}, "weight"),
        ({"hidden_rows": ({**_HIDDEN_ROW, "timed": "false"},)}, "true or false"),
        ({"scoring": 'mode = "size_policy"'}, "missing required \\[size_policy\\]"),
    ],
)
def test_scoring_fails_closed(tmp_path: Path, kwargs: dict, match: str) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        load_task_toml(_write_hidden_task(tmp_path, **kwargs))


def test_a_hidden_scored_config_cannot_list_a_judge_only_file(tmp_path: Path) -> None:
    task_dir = _write_hidden_task(tmp_path)
    listed = {"workloads": ["workloads.jsonl", "workloads.hidden.jsonl"]}
    (task_dir / "trace.json").write_text(json.dumps(listed), encoding="utf-8")
    with pytest.raises(ValueError, match="lists a judge-only"):
        load_task_toml(task_dir)


def test_hidden_rows_are_found_beside_a_trace_config_in_a_subdirectory(
    tmp_path: Path,
) -> None:
    # As the judge finds them: relative to the config's directory, not the task's.
    task_dir = _write_hidden_task(tmp_path)
    (task_dir / "configs").mkdir()
    for name in ("trace.json", "workloads.jsonl", "workloads.hidden.jsonl"):
        (task_dir / name).rename(task_dir / "configs" / name)
    toml = task_dir / "task.toml"
    toml.write_text(toml.read_text().replace('"trace.json"', '"configs/trace.json"'))
    assert load_task_toml(task_dir).scoring.mode == "hidden"


# -------------------------------------------------------- discovery & argv


def test_discover_tasks_and_resolve_external_and_direct_paths(tmp_path: Path) -> None:
    pack_a = tmp_path / "ext_a"
    t1 = _write_task(pack_a / "pack1", "alpha")
    t2 = _write_task(tmp_path / "standalone", "beta")
    # Hidden directories must be ignored during rglob.
    _write_task(pack_a / ".hidden", "ignored")

    catalog = discover_tasks([pack_a, t2], include_builtin=False)
    assert isinstance(catalog, TaskCatalog)
    assert len(catalog) == 2
    assert set(catalog) == {"alpha", "beta"}
    assert set(catalog.all()) == {"alpha", "beta"}
    assert "alpha" in catalog
    assert catalog.get("alpha").task_dir == t1.resolve()
    assert catalog.resolve("beta").task_dir == t2.resolve()
    assert catalog.resolve(t1).task_dir == t1.resolve()
    assert resolve_task(t2, include_builtin=False).name == "beta"
    assert (
        resolve_task("alpha", tasks_dirs=[pack_a], include_builtin=False).task_dir
        == t1.resolve()
    )

    with pytest.raises(FileNotFoundError, match="missing task.toml"):
        catalog.resolve("./does_not_exist")
    with pytest.raises(ValueError, match="unknown task"):
        catalog.get("nonexistent")

    # Passing the same directory twice deduplicates cleanly.
    dup_same = discover_tasks([pack_a, pack_a], include_builtin=False)
    assert set(dup_same) == {"alpha"}

    # Duplicate task name in a different directory fails closed.
    pack_b = tmp_path / "ext_b"
    _write_task(pack_b, "alpha")
    with pytest.raises(ValueError, match="duplicate task name 'alpha'"):
        discover_tasks([pack_a, pack_b], include_builtin=False)


def test_build_eval_argv_for_script_and_trace(tmp_path: Path) -> None:
    script_cfg = load_task_toml(_write_task(tmp_path, "s_task", entry="eval.py"))
    trace_cfg = load_task_toml(
        _write_task(
            tmp_path,
            "t_task",
            entry="trace.json",
            toml_text="""
name = "t_task"
languages = ["cute"]

[eval]
runner = "trace"
entry = "trace.json"
prewarm = true

[size_policy]
all_large = true
""",
        )
    )

    assert build_eval_argv(
        script_cfg,
        python="/opt/kda/.venv/bin/python",
        resources_root="/kda-resources",
        candidate_path="/workspace/submission/kernel.py",
    ) == [
        "/opt/kda/.venv/bin/python",
        "-u",
        "/kda-resources/task/eval.py",
        "--candidate",
        "/workspace/submission/kernel.py",
    ]
    assert build_eval_argv(
        script_cfg,
        python="python",
        resources_root="/kda-resources/",
        candidate_path="solution/kernel.py",
        fast=True,
    ) == [
        "python",
        "-u",
        "/kda-resources/task/eval.py",
        "--candidate",
        "solution/kernel.py",
        "--fast",
    ]
    assert build_eval_argv(
        script_cfg,
        python="python",
        resources_root="/kda-resources",
        prewarm=True,
    ) == ["python", "-u", "/kda-resources/task/eval.py", "--prewarm"]

    assert build_eval_argv(
        trace_cfg,
        python="python",
        resources_root="/kda-resources",
        candidate_path="kernel.py",
    ) == [
        "python",
        "-P",
        "-u",
        "-m",
        "kda.harness.trace_judge",
        "--config",
        "/kda-resources/task/trace.json",
        "--candidate",
        "kernel.py",
    ]
    assert build_eval_argv(
        trace_cfg,
        python="python",
        resources_root="/kda-resources",
        prewarm=True,
    ) == [
        "python",
        "-P",
        "-u",
        "-m",
        "kda.harness.trace_judge",
        "--config",
        "/kda-resources/task/trace.json",
        "--prewarm",
    ]

    with pytest.raises(ValueError, match="candidate_path is required"):
        build_eval_argv(script_cfg, python="python", resources_root="/r")
    with pytest.raises(ValueError, match="prewarm and fast"):
        build_eval_argv(
            script_cfg,
            python="python",
            resources_root="/r",
            prewarm=True,
            fast=True,
        )


def test_builtin_repo_has_strictly_eight_tasks_and_no_large_files() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    catalog = discover_tasks()
    assert set(catalog) == {
        "gdn_prefill",
        "dsa_attention",
        "moe",
        "kda_forward",
        "kda_backward",
        "gdn2_backward",
        "sparse_mla_prefill_h64_d512",
        "mixed_mla_decode_h64_d512_k8128_k4512",
    }
    assert len(catalog) == 8

    max_bytes = 500 * 1024
    oversized = [
        (path.relative_to(repo_root).as_posix(), path.stat().st_size)
        for root in (repo_root / "tasks", repo_root / "src")
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.stat().st_size > max_bytes
    ]
    assert not oversized, f"files > 500 KB in tasks/ or src/: {oversized}"


def test_the_trusted_harness_is_never_imported_from_the_cwd(tmp_path: Path) -> None:
    """Judge evaluations run in a directory the candidate can write to."""
    spec = load_task_toml(
        _write_task(
            tmp_path,
            "t_task",
            entry="trace.json",
            toml_text="""
name = "t_task"
languages = ["cute"]

[eval]
runner = "trace"
entry = "trace.json"

[size_policy]
all_large = true
""",
        )
    )
    # The spawned worker re-imports the main module: it must be immune as well.
    source = (
        "import multiprocessing\n"
        "def where():\n    print({name!r})\n"
        "if __name__ == '__main__':\n"
        "    where()\n"
        "    multiprocessing.get_context('spawn').Process(target=where).start()\n"
    )
    resources, cwd = tmp_path / "resources", tmp_path / "cwd"
    for root, name in ((resources, "trusted"), (cwd, "planted")):
        harness = root / "kda" / "harness"
        harness.mkdir(parents=True)
        (root / "kda" / "__init__.py").touch()
        (harness / "__init__.py").touch()
        (harness / "trace_judge.py").write_text(source.format(name=name))

    argv = build_eval_argv(
        spec,
        python=sys.executable,
        resources_root=str(resources),
        candidate_path="kernel.py",
    )
    done = subprocess.run(
        argv,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(resources)},
        check=True,
        capture_output=True,
        text=True,
    )
    assert done.stdout.split() == ["trusted", "trusted"]
