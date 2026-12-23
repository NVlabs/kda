# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import json
import sys
import types
from collections import Counter
from pathlib import Path

import pytest

import kda.harness as harness_pkg
from kda.tasks import resolve_task

SGLANG_IMAGE = "kda:sglang"
MLA_TASKS = (
    "sparse_mla_prefill_h64_d512",
    "mixed_mla_decode_h64_d512_k8128_k4512",
)


def _load_trace_judge(monkeypatch, root: Path):
    # Keep the verifier bound to real tensors when PyTorch is installed.
    try:
        importlib.import_module("torch")
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    fake_acceptance = types.ModuleType("kda.harness.acceptance")
    fake_acceptance.materialize_inputs = lambda *args: []
    monkeypatch.setitem(sys.modules, "kda.harness.acceptance", fake_acceptance)
    monkeypatch.setattr(harness_pkg, "acceptance", fake_acceptance, raising=False)

    common = types.ModuleType("kda.harness.bench_common")
    common.TASK_ROOT = root
    common.dataset_root = lambda name, task_root=None: root / "datasets" / name
    common.load_task_manifest = lambda name, task_root=None: json.loads(
        ((task_root or root) / "manifest.json").read_text(encoding="utf-8")
    )
    common.load_json = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    common.load_workloads = lambda path, limit: [
        json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
    ]
    for name in (
        "choose_device",
        "env_str",
        "load_candidate",
        "load_solution_json",
        "make_entries",
        "run_benchmark",
        "seed_for_entry",
    ):
        setattr(common, name, None)
    monkeypatch.setitem(sys.modules, "kda.harness.bench_common", common)
    monkeypatch.setattr(harness_pkg, "bench_common", common, raising=False)
    monkeypatch.delitem(sys.modules, "kda.harness.trace_judge", raising=False)
    importlib.import_module("kda.harness.trace_judge")
    # Not left behind: it is bound to the stubs, and other tests want the real one.
    return sys.modules.pop("kda.harness.trace_judge")


def _row(uuid: str) -> dict:
    tensor = {
        "type": "safetensors",
        "path": f"blob/workloads/op/{uuid}.safetensors",
        "tensor_key": "x",
    }
    return {"workload": {"uuid": uuid, "axes": {}, "inputs": {"x": tensor}}}


def _write_rows(path: Path, uuids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(_row(uuid)) for uuid in uuids))


def test_rows_keep_dev_subset_and_judge_only_rows(monkeypatch, tmp_path):
    trace_judge = _load_trace_judge(monkeypatch, tmp_path)
    _write_rows(tmp_path / "workloads/op.jsonl", ["a", "b", "c"])
    _write_rows(tmp_path / "workloads/op.hidden.jsonl", ["h"])
    config = {"workloads": ["workloads/op.jsonl"], "dev": ["b", "h"]}

    full = trace_judge._rows(config, tmp_path, dev=False)
    assert [row["workload"]["uuid"] for row in full] == ["a", "b", "c", "h"]
    assert [bool(row.get("hidden")) for row in full] == [False] * 3 + [True]
    dev = trace_judge._rows(config, tmp_path, dev=True)
    assert [row["workload"]["uuid"] for row in dev] == ["b"]

    _write_rows(tmp_path / "workloads/op.jsonl", ["0123456789ab", "0123456789cd"])
    dev = trace_judge._rows({**config, "dev": ["0123456789ab"]}, tmp_path, dev=True)
    assert [row["workload"]["uuid"] for row in dev] == ["0123456789ab"]
    assert not trace_judge._rows({**config, "dev": ["01234567"]}, tmp_path, dev=True)


def test_visibility_comes_from_the_workload_file(monkeypatch, tmp_path):
    trace_judge = _load_trace_judge(monkeypatch, tmp_path)
    (tmp_path / "op.ndjson").write_text(
        json.dumps({**_row("a"), "hidden": True}) + "\n"
    )
    _write_rows(tmp_path / "op.hidden.ndjson", ["x"])
    _write_rows(tmp_path / "op.hidden.jsonl", ["h"])
    config = {"workloads": ["op.ndjson"], "dev": ["a"]}

    def seen(**kwargs):
        rows = trace_judge._rows(config, tmp_path, **kwargs)
        return [(row["workload"]["uuid"], bool(row.get("hidden"))) for row in rows]

    assert seen(dev=False) == [("a", False), ("h", True)]
    (tmp_path / "op.hidden.jsonl").write_text("{not json\n")
    assert seen(dev=True) == [("a", False)]


def test_rows_resolve_tensors_inside_the_dataset_folder(monkeypatch, tmp_path):
    trace_judge = _load_trace_judge(monkeypatch, tmp_path)
    _write_rows(tmp_path / "workloads/op.jsonl", ["a"])
    (tmp_path / "manifest.json").write_text(json.dumps({"folder": "blob/workloads/op"}))
    config = {"workloads": ["workloads/op.jsonl"], "dataset": "op"}

    [row] = trace_judge._rows(config, tmp_path, dev=False)
    assert row["workload"]["inputs"]["x"]["path"] == str(
        tmp_path / "datasets/op/a.safetensors"
    )


def test_judge_only_rows_read_their_own_inputs_from_a_judge_dataset(
    monkeypatch, tmp_path
):
    trace_judge = _load_trace_judge(monkeypatch, tmp_path)
    # One upstream folder for both: the manifest that lists a file owns it.
    manifests = {
        "op": {"folder": "blob", "files": {"w.safetensors": {}}},
        "op-hidden": {"folder": "blob", "files": {"x.safetensors": {}}},
    }
    monkeypatch.setattr(
        trace_judge, "load_task_manifest", lambda name, task_root=None: manifests[name]
    )
    shared = {"type": "safetensors", "path": "blob/w.safetensors", "tensor_key": "w"}
    own = {"type": "safetensors", "path": "blob/x.safetensors", "tensor_key": "x"}
    row = {"workload": {"uuid": "h", "axes": {}, "inputs": {"w": shared, "x": own}}}
    (tmp_path / "op.jsonl").write_text("")
    (tmp_path / "op.hidden.jsonl").write_text(json.dumps(row) + "\n")
    config = {"workloads": ["op.jsonl"], "dataset": "op"}

    [row] = trace_judge._rows(config, tmp_path, False, ["op-hidden"])
    inputs = row["workload"]["inputs"]
    assert inputs["w"]["path"] == str(tmp_path / "datasets/op/w.safetensors")
    assert inputs["x"]["path"] == str(tmp_path / "datasets/op-hidden/x.safetensors")

    # A task whose public rows read no dataset.
    del config["dataset"]
    row = {"workload": {"uuid": "h", "axes": {}, "inputs": {"x": own}}}
    (tmp_path / "op.hidden.jsonl").write_text(json.dumps(row) + "\n")
    [row] = trace_judge._rows(config, tmp_path, False, ["op-hidden"])
    assert row["workload"]["inputs"]["x"]["path"] == str(
        tmp_path / "datasets/op-hidden/x.safetensors"
    )
    manifests["other"] = {"folder": "elsewhere", "files": {}}
    with pytest.raises(ValueError, match="no single dataset"):
        trace_judge._rows(config, tmp_path, False, ["other"])


def test_inference_groups_preserve_member_policies_and_complete_real_inputs():
    counts = Counter()
    all_uuids = set()
    for name in MLA_TASKS:
        spec = resolve_task(name)
        task_dir = spec.task_dir
        config = json.loads((task_dir / spec.eval.entry).read_text(encoding="utf-8"))
        definition = json.loads(
            (task_dir / config["definition"]).read_text(encoding="utf-8")
        )
        manifest = json.loads((task_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["repo_id"] == "humanfia-lab/kda-datasets"
        assert config["source"]["revision"] == manifest["revision"]
        assert {spec.runtime_image(lang) for lang in spec.languages} == {SGLANG_IMAGE}
        assert {spec.agent_image(lang) for lang in spec.languages} == {SGLANG_IMAGE}
        rows = [
            json.loads(line)
            for workload in config["workloads"]
            for line in (task_dir / workload).read_text(encoding="utf-8").splitlines()
        ]
        # Ten workloads a task keeps a full judge short.
        assert len(rows) == 10
        dev_members = set()
        assert 0 < len(config["dev"]) <= 4
        assert set(config["dev"]) <= {r["workload"]["uuid"] for r in rows}
        for row in rows:
            source, workload = row["source_definition"], row["workload"]
            assert workload["uuid"] not in all_uuids
            all_uuids.add(workload["uuid"])
            counts[source] += 1
            policy = config["members"][source]["tolerance"]
            assert policy["comparison"] == "additive"
            assert set(workload["inputs"]) == set(definition["inputs"])
            for input_spec in workload["inputs"].values():
                assert input_spec["type"] in ("safetensors", "scalar", "none")
                if input_spec["type"] == "safetensors":
                    relative = str(
                        Path(input_spec["path"]).relative_to(manifest["folder"])
                    )
                    assert relative in manifest["files"]
            if workload["uuid"] in config["dev"]:
                dev_members.add(source)
        assert dev_members == set(config["members"])
    assert counts == {
        "sparse_mla_prefill_h64_d512_k128": 2,
        "sparse_mla_prefill_h64_d512_k640": 8,
        "mixed_mla_decode_h64_d512_k8128_k4512": 10,
    }
    sparse_spec = resolve_task("sparse_mla_prefill_h64_d512")
    sparse = json.loads(
        (sparse_spec.task_dir / sparse_spec.eval.entry).read_text(encoding="utf-8")
    )
    policies = sparse["members"]
    assert policies["sparse_mla_prefill_h64_d512_k128"]["tolerance"]["atol"] == 0.005
    assert policies["sparse_mla_prefill_h64_d512_k640"]["tolerance"]["atol"] == 0.006


def test_every_trace_task_perturbs_valid_data_inputs_on_rebind():
    floating = ("float", "bfloat")
    for name in MLA_TASKS:
        spec = resolve_task(name)
        config = json.loads(
            (spec.task_dir / spec.eval.entry).read_text(encoding="utf-8")
        )
        inputs = json.loads(
            (spec.task_dir / config["definition"]).read_text(encoding="utf-8")
        )["inputs"]
        assert config["rebind"], name
        for input_name, how in config["rebind"].items():
            dtype = inputs[input_name]["dtype"]
            if how == "sign":
                assert dtype.startswith(floating), (name, input_name)
            elif how != "roll":
                assert dtype in ("int8", "uint8"), (name, input_name)
                assert 0 < how["xor"] < 256 and set(how) <= {"xor", "payload"}


def test_rebind_perturbations_keep_values_valid(monkeypatch):
    import pytest

    torch = pytest.importorskip("torch")
    from kda.harness.trace_judge import _perturb as perturb

    gen = torch.Generator().manual_seed(0)

    x = torch.randn(4096).bfloat16()
    y = x.clone()
    perturb(y, "sign", gen)
    assert torch.equal(y.abs(), x.abs())
    assert 0.4 < (y != x).float().mean() < 0.6

    # Two pages of four rows: 4 * 8 payload bytes, then 4 * 2 scale bytes.
    pages = torch.randint(0, 255, (2, 4, 1, 10), dtype=torch.uint8).view(torch.int8)
    before = pages.clone().view(torch.uint8).view(2, -1)
    perturb(pages, {"xor": 0x88, "payload": 8}, gen)
    after = pages.view(torch.uint8).view(2, -1)
    changed = before ^ after
    assert torch.equal(changed[:, 32:], torch.zeros_like(changed[:, 32:]))
    assert changed[:, :32].any() and not (changed & 0x77).any()
    assert not ((after == 0xFF) & (before != 0xFF)).any()

    rows = torch.arange(15).view(5, 3)
    rolled = rows.clone()
    perturb(rolled, "roll", gen)
    assert not torch.equal(rolled, rows)
    assert any(torch.equal(rolled, torch.roll(rows, s, 0)) for s in range(1, 5))
    single = torch.arange(3).view(1, 3)
    perturb(single, "roll", gen)
    assert torch.equal(single, torch.arange(3).view(1, 3))


@pytest.mark.parametrize(
    ("source", "defines"),
    [
        ("def run(x):\n    return x\n", False),
        ("def run(x):\n    return x\n\ndef prepare(x):\n    return lambda: x\n", True),
        ("prepare = None\n", True),
        ("from helpers import prepare\n", True),
        ("from helpers import plan as prepare\n", True),
        ("def run(x):\n    def prepare():\n        pass\n    return x\n", False),
    ],
)
def test_baseline_prepare_is_detected_at_top_level(
    monkeypatch, tmp_path, source, defines
):
    judge = _load_trace_judge(monkeypatch, tmp_path)
    path = tmp_path / "baseline.py"
    path.write_text(source)
    assert judge._defines_prepare(path) is defines
