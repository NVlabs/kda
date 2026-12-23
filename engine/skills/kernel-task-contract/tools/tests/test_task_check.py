# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise task_check with small files and local judge output. No GPU or supplied code runs."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parents[1]))
from task_check import inspect


def put(path, data):
    path.write_text(json.dumps(data))


def make_task(root, *, final=False):
    root.mkdir()
    (root / "private").mkdir()
    (root / "task.toml").write_text(
        'name = "op"\n[scoring]\nmode = "hidden"\n[workspace]\njudge_only = ["private"]\n'
    )
    (root / "baseline.py").write_text("raise RuntimeError")
    put(
        root / "trace.json",
        {
            "name": "op",
            "entry": "run",
            "definition": "definition.json",
            "timing": {},
            "outputs": {},
            "baseline": {"module": "baseline.py"},
            "workloads": ["workloads.jsonl"],
            "rebind": {"index": "roll"},
        },
    )
    put(
        root / "definition.json",
        {
            "name": "op",
            "axes": {"T": {"type": "var"}},
            "inputs": {"index": {"shape": ["T"], "dtype": "int64"}},
            "outputs": {"out": {"shape": ["T"], "dtype": "int64"}},
        },
    )
    receipt = []
    for hidden in (False, True):
        path = root / ("workloads.hidden.jsonl" if hidden else "workloads.jsonl")
        if final and not hidden:
            path.touch()
            continue
        uid = "final" if final else "hidden" if hidden else "public"
        filename = ("private/" if hidden else "") + uid + ".safetensors"
        save_file({"data": torch.arange(3) + int(hidden) + int(final)}, root / filename)
        src = {"type": "safetensors", "tensor_key": "data", "path": filename}
        put(path, {"definition": "op", "workload": {"uuid": uid, "axes": {"T": 3}, "inputs": {"index": src}}})
        receipt.append(
            {
                "id": uid,
                "axes": {"T": 3},
                "hidden": hidden,
                "passed": True,
                "baseline_ms": 1.1,
                "kernel_ms": 1,
            }
        )
    return {
        "op": "op",
        "rows": receipt,
        "accuracy": [
            {
                "workload_id": row["id"],
                "checks": [
                    {
                        "phase": "eager",
                        "passed": True,
                        "outputs": [{"output": "out", "passed": True, "mismatches": 0}],
                    }
                ],
            }
            for row in receipt
        ],
    }


def bind(task, receipt):
    return {"package_sha256": inspect(task)["package_sha256"], "seconds": 94, "judge": receipt}


@pytest.mark.parametrize("missing", ["workload", "output", "original", "value", "boolean"])
def test_original_measurement_coverage(tmp_path, missing):
    task = tmp_path / "op"
    receipt = make_task(task)
    check = receipt["accuracy"][-1]["checks"][0]
    if missing == "original":
        check["phase"] = "rebind"
    elif missing == "value":
        del check["outputs"][0]["mismatches"]
    elif missing == "output":
        check["outputs"].clear()
    elif missing == "boolean":
        check["outputs"][0]["mismatches"] = False
    else:
        receipt["accuracy"].pop()
    path = tmp_path / "result"
    put(path, bind(task, receipt))
    with pytest.raises(ValueError, match="incomplete output measurements: hidden"):
        inspect(task, baseline=path)


def test_public_probe_uses_original_judge_receipt(tmp_path):
    task = tmp_path / "task"
    receipt = make_task(task)
    path = task / "workloads.jsonl"
    entry = json.loads(path.read_text())
    entry["workload"]["uuid"] = "probe"
    entry["timed"] = False
    with path.open("a") as f:
        f.write("\n" + json.dumps(entry))
    probe = dict(receipt["rows"][0], id="probe", baseline_ms=None, kernel_ms=None)
    receipt["rows"].append(probe)
    receipt["accuracy"].append(dict(receipt["accuracy"][0], workload_id="probe"))
    result = tmp_path / "result"
    put(result, bind(task, receipt))
    assert inspect(task, baseline=result)["baseline"]["timed"] == 2
    probe["kernel_ms"] = 1
    put(result, bind(task, receipt))
    with pytest.raises(ValueError, match="unexpected timing"):
        inspect(task, baseline=result)


def test_exact_observation_flags_slack_without_imposing_exactness(tmp_path):
    task = tmp_path / "task"
    receipt = make_task(task)
    for row in receipt["accuracy"]:
        row["checks"][0]["outputs"][0].update(max_abs_error=0.0, limits={"rtol": 0.01})
    result = tmp_path / "result"
    put(result, bind(task, receipt))
    assert inspect(task, baseline=result)["baseline"]["zero_error_with_tolerance"] == ["out"]
    receipt["accuracy"][0]["checks"][0]["outputs"][0]["max_abs_error"] = 0.001
    put(result, bind(task, receipt))
    assert inspect(task, baseline=result)["baseline"]["zero_error_with_tolerance"] == []


def test_reported_mismatch_limit_must_agree_with_pass(tmp_path):
    task = tmp_path / "task"
    receipt = make_task(task)
    out = receipt["accuracy"][0]["checks"][0]["outputs"][0]
    del out["mismatches"]
    out["metrics"] = {"mismatches": {"value": 7, "limit": 0}, "mean_recall": {"value": 1, "limit": 0.9}}
    result = tmp_path / "result"
    put(result, bind(task, receipt))
    with pytest.raises(ValueError, match="mismatches exceed declared limit"):
        inspect(task, baseline=result)
    del out["metrics"]["mismatches"]["limit"]
    put(result, bind(task, receipt))
    assert inspect(task, baseline=result)["baseline"]["passed"] == 2
    out["passed"] = False
    put(result, bind(task, receipt))
    with pytest.raises(ValueError, match="failed output"):
        inspect(task, baseline=result)


def test_checked_baseline_and_separate_final(tmp_path):
    task = tmp_path / "task"
    result = tmp_path / "baseline.jsonl"
    put(result, bind(task, make_task(task)))
    final = tmp_path / "final"
    final_rows = make_task(final, final=True)
    final_result = tmp_path / "final.json"
    digest = inspect(task, final=final)["final_sha256"]
    put(final_result, {"package_sha256": digest, "seconds": 73, "judge": final_rows})
    info = inspect(task, final=final, baseline=result, final_baseline=final_result, stats=True)
    assert info["final_baseline"]["passed"] == 1 and info["final_baseline"]["seconds"] == 73
    assert info["baseline"]["seconds"] == 94 and info["baseline"]["passed"] == 2
    assert info["rebind"] == ["index"] and info["ranges"] == {"index": [0, 4]}
    assert info["splits"]["final"]["axes"] == {"T": [3]}
    # Same input bytes in a renamed file, despite a different workload ID.
    save_file({"data": torch.arange(3)}, final / "private/final.safetensors")
    with pytest.raises(ValueError, match="reused"):
        inspect(task, final=final)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"passed": False}, "baseline failed"),
        ({"timed": False}, "row mismatch"),
        ({"hidden": False}, "row mismatch"),
        ({"weight": 0.1}, "weight mismatch"),
        ({"kernel_ms": 0}, "missing timing"),
        ({"id": "other"}, "unexpected baseline"),
        ({"axes": {"T": 10}}, "row mismatch"),
        (None, "incomplete baseline"),
    ],
)
def test_baseline_is_checked_per_row(tmp_path, change, reason):
    task = tmp_path / "op"
    receipt = make_task(task)
    if change is None:
        receipt["rows"].pop()
    else:
        receipt["rows"][-1].update(change)
    put(tmp_path / "result", bind(task, receipt))
    with pytest.raises(ValueError, match=reason):
        inspect(task, baseline=tmp_path / "result")


@pytest.mark.parametrize(
    "issue,reason",
    [
        ("private", "accessible"),
        ("axis", "shape or dtype"),
        ("duplicate", "duplicate workload"),
        ("construction", "constructed"),
        ("weight", "weight"),
        ("escape", "invalid tensor path"),
        ("slot", "input names"),
        ("dev", "public dev"),
        ("rebind", "rebind input"),
    ],
)
def test_invalid_exports(tmp_path, issue, reason):
    task = tmp_path / "op"
    make_task(task)
    path = task / "workloads.hidden.jsonl"
    row = json.loads(path.read_text())
    w = row["workload"]
    if issue == "private":
        (task / "task.toml").write_text('name="op"\n[scoring]\nmode="hidden"\n')
    elif issue == "duplicate":
        w["uuid"] = "public"
    elif issue == "construction":
        row["constructed"] = True
    elif issue == "weight":
        row["weight"] = -1
    elif issue == "axis":
        w["axes"]["T"] = 4
    elif issue == "escape":
        w["inputs"]["index"]["path"] = "../foreign"
    elif issue == "slot":
        w["inputs"].clear()
    else:
        config = task / "trace.json"
        data = json.loads(config.read_text())
        data[issue] = ["hidden"] if issue == "dev" else {"z": "roll"}
        put(config, data)
    put(path, row)
    with pytest.raises(ValueError, match=reason):
        inspect(task)


def test_optional_private_probe_is_checked_separately(tmp_path):
    task = tmp_path / "op"
    receipt = make_task(task)
    (task / "holdout.py").write_text("raise RuntimeError")
    path = tmp_path / "result"
    put(path, bind(task, receipt))
    with pytest.raises(ValueError, match="incomplete"):
        inspect(task, baseline=path)
    receipt["rows"].append({"id": "holdout", "passed": True})
    put(path, bind(task, receipt))
    assert inspect(task, baseline=path)["baseline"]["holdout"]
    receipt["rows"][-1]["passed"] = False
    put(path, bind(task, receipt))
    with pytest.raises(ValueError, match="failing holdout"):
        inspect(task, baseline=path)


@pytest.mark.parametrize("change", ["input", "baseline", "task", "trace", "definition", "workload"])
def test_stale_baseline_is_rejected_even_if_workload_ids_are_unchanged(tmp_path, change):
    task = tmp_path / "op"
    receipt = make_task(task)
    result = tmp_path / "receipt"
    put(result, bind(task, receipt))
    if change == "input":
        save_file({"data": torch.arange(3) + 10}, task / "public.safetensors")
    else:
        path = (
            task
            / {
                "baseline": "baseline.py",
                "trace": "trace.json",
                "definition": "definition.json",
                "task": "task.toml",
                "workload": "workloads.hidden.jsonl",
            }[change]
        )
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="stale"):
        inspect(task, baseline=result)


def test_distinct_exported_datasets_for_final(tmp_path):
    task = tmp_path / "op"
    final = tmp_path / "final"
    make_task(task)
    make_task(final, final=True)
    root = tmp_path / "datasets"
    for directory, name in [(task, "dev"), (final, "final")]:
        path = directory / "trace.json"
        put(path, dict(json.loads(path.read_text()), dataset=name))
        toml = directory / "task.toml"
        toml.write_text(f'datasets=["{name}"]\njudge_datasets=["{name}-hidden"]\n' + toml.read_text())
        (directory / "manifests").mkdir()
        for hidden in [False, True]:
            ds = name + "-hidden" if hidden else name
            rows = directory / ("workloads.hidden.jsonl" if hidden else "workloads.jsonl")
            manifest = directory / ("manifests/" + ds + ".json" if hidden else "manifest.json")
            files = {}
            if rows.read_text():
                row = json.loads(rows.read_text())
                spec = row["workload"]["inputs"]["index"]
                f = directory / spec["path"]
                (root / ds).mkdir(parents=True)
                f.rename(root / ds / f.name)
                files[f.name] = {}
                spec["path"] = ds + "/" + f.name
                put(rows, row)
            put(manifest, {"name": ds, "folder": ds, "files": files})
    assert inspect(task, root=root, final=final)["splits"]["final"]["rows"] == 1
    config = final / "trace.json"
    put(config, dict(json.loads(config.read_text()), dataset="dev"))
    toml = final / "task.toml"
    toml.write_text(toml.read_text().replace('["final"]', '["dev"]'))
    with pytest.raises(ValueError, match="development dataset"):
        inspect(task, root=root, final=final)
