# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import ModuleType

import kda.harness as harness_pkg
from kda.harness.size_policy import SizePolicy

ROOT = Path(__file__).resolve().parents[2]
MLSYS27 = ROOT / "tasks/mlsys27"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_kda_runner(monkeypatch, task_name: str, name: str):
    task_dir = MLSYS27 / task_name
    fake_torch = ModuleType("torch")
    fake_common = ModuleType("kda.harness.bench_common")
    fake_common._emit_output_jsonl = object()
    fake_common.choose_device = lambda device: device
    fake_common.env_str = lambda _name, default: default
    fake_common.load_candidate = object()
    fake_common.load_kernel = object()
    fake_common.dataset_root = object()
    fake_common.load_dataset_tensors = object()
    fake_common.run_benchmark = object()
    fake_common.seed_for_entry = object()
    fake_torch.nn = ModuleType("torch.nn")
    fake_torch.nn.functional = ModuleType("torch.nn.functional")
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch.nn.functional)
    monkeypatch.setitem(sys.modules, "kda.harness.bench_common", fake_common)
    monkeypatch.setattr(harness_pkg, "bench_common", fake_common, raising=False)
    monkeypatch.syspath_prepend(str(task_dir))
    return _load_module(task_dir / "eval.py", name)


def test_kda_forward_stress_probes_are_untimed(monkeypatch):
    forward = _load_kda_runner(monkeypatch, "kda_forward", "_test_kda_forward_stress")
    policy = SizePolicy.load_from_task_toml(MLSYS27 / "kda_forward/task.toml")

    probes = forward.make_stress_workloads()
    assert [entry["id"] for entry in probes] == [
        "h64-saturated",
        "h96-saturated",
        "h64-strong",
        "h96-strong",
        "h64-mixed_depth",
        "h96-switch",
        "h64-boundary",
        "h96-correlated",
        "h64-random_depth",
        "h96-random_depth",
        "h64-random_depth-exact",
        "h96-correlated-exact",
    ]
    assert all(entry["suite"] == "stress" for entry in probes)
    assert all(entry["timed"] is False for entry in probes)
    exact = [entry for entry in probes if entry["id"].endswith("-exact")]
    probes = [entry for entry in probes if not entry["id"].endswith("-exact")]
    assert {entry["axes"]["total_tokens"] for entry in probes} == {4096}
    assert all(policy.classify(entry["axes"]) == "large" for entry in probes)
    assert all("reference_fn" not in entry for entry in probes)
    # the ill-conditioned repeated-key regime carries its own relative tolerances
    relaxed = [entry["id"] for entry in probes + exact if "max_rel_l2" in entry]
    assert relaxed == ["h96-correlated", "h96-correlated-exact"]
    assert all(
        {key: entry[key] for key in forward.CORRELATED_TOLERANCE}
        == forward.CORRELATED_TOLERANCE
        for entry in probes + exact
        if entry["id"] in relaxed
    )
    # exact probes are short enough for an fp64 recurrence and carry it
    assert all(entry["axes"]["total_tokens"] < 1024 for entry in exact)
    assert all(entry["reference_fn"] is forward.recurrence_forward for entry in exact)
    assert any(1 in entry["seq_lens"] for entry in exact)
    # packed probes end with partial chunks and contain a one-token and a
    # one-chunk sequence
    packed = [entry for entry in probes if entry["axes"]["num_seqs"] > 1]
    assert any(1 in entry["seq_lens"] for entry in packed)
    assert any(64 in entry["seq_lens"] for entry in packed)
    assert any(length % 64 for entry in packed for length in entry["seq_lens"])


def test_kda_forward_runner_uses_six_real_varlen_workloads(monkeypatch):
    forward = _load_kda_runner(monkeypatch, "kda_forward", "_test_kda_forward")
    policy = SizePolicy.load_from_task_toml(MLSYS27 / "kda_forward/task.toml")

    expected = [
        ("h96-fixed", 96, [8192]),
        ("h96-mixed_varlen", 96, [1300, 547, 2048, 963, 271, 3063]),
        ("h96-uniform_varlen", 96, [1024] * 8),
        ("h64-fixed", 64, [8192]),
        ("h64-mixed_varlen", 64, [1300, 547, 2048, 963, 271, 3063]),
        ("h64-uniform_varlen", 64, [1024] * 8),
    ]

    workloads = forward.make_workloads()
    assert [
        (entry["id"], entry["axes"]["num_heads"], entry["seq_lens"])
        for entry in workloads
    ] == expected
    assert {entry["axes"]["total_tokens"] for entry in workloads} == {8192}
    assert [entry["axes"]["num_seqs"] for entry in workloads] == [1, 6, 8] * 2
    assert all(policy.classify(entry["axes"]) == "large" for entry in workloads)

    assert list(inspect.signature(forward.baseline_forward).parameters) == [
        "q",
        "k",
        "v",
        "g",
        "beta",
        "A_log",
        "dt_bias",
        "scale",
        "initial_state",
        "cu_seqlens",
    ]


def test_kda_backward_runner_uses_the_six_varlen_workloads(monkeypatch):
    backward = _load_kda_runner(monkeypatch, "kda_backward", "_test_kda_backward")
    policy = SizePolicy.load_from_task_toml(MLSYS27 / "kda_backward/task.toml")

    workloads = backward.make_workloads()
    assert [
        (entry["id"], entry["axes"]["num_heads"], entry["seq_lens"])
        for entry in workloads
    ] == [
        ("h96-fixed", 96, [8192]),
        ("h96-mixed_varlen", 96, [1300, 547, 2048, 963, 271, 3063]),
        ("h96-uniform_varlen", 96, [1024] * 8),
        ("h64-fixed", 64, [8192]),
        ("h64-mixed_varlen", 64, [1300, 547, 2048, 963, 271, 3063]),
        ("h64-uniform_varlen", 64, [1024] * 8),
    ]
    assert {entry["axes"]["total_tokens"] for entry in workloads} == {8192}
    assert [entry["axes"]["num_seqs"] for entry in workloads] == [1, 6, 8] * 2
    assert all(policy.classify(entry["axes"]) == "large" for entry in workloads)
    assert list(inspect.signature(backward.baseline_backward).parameters) == [
        "q",
        "q_rstd",
        "k",
        "k_rstd",
        "v",
        "g",
        "beta_raw",
        "beta",
        "Aqk",
        "Akk",
        "A_log",
        "dt_bias",
        "scale",
        "initial_state",
        "cu_seqlens",
        "chunk_indices",
        "grad_out",
    ]


def test_kda_backward_records_all_six_low_level_input_shapes(monkeypatch):
    backward = _load_kda_runner(
        monkeypatch, "kda_backward", "_test_kda_backward_shapes"
    )
    workloads = backward.make_workloads()

    assert [entry["axes"]["num_chunks"] for entry in workloads] == [
        128,
        131,
        128,
        128,
        131,
        128,
    ]
    for entry in workloads:
        shapes = backward.backward_input_shapes(entry)
        heads = entry["axes"]["num_heads"]
        sequences = entry["axes"]["num_seqs"]
        chunks = entry["axes"]["num_chunks"]
        assert shapes["q"] == (1, 8192, heads, 128)
        assert shapes["q_rstd"] == (8192 * heads,)
        assert shapes["k"] == shapes["q"]
        assert shapes["k_rstd"] == shapes["q_rstd"]
        assert shapes["v"] == shapes["q"]
        assert shapes["g"] == shapes["q"]
        assert shapes["beta_raw"] == (1, 8192, heads)
        assert shapes["beta"] == shapes["beta_raw"]
        assert shapes["Aqk"] == (1, 8192, heads, 64)
        assert shapes["Akk"] == shapes["Aqk"]
        assert shapes["A_log"] == (heads,)
        assert shapes["dt_bias"] == (heads * 128,)
        assert shapes["initial_state"] == (sequences, heads, 128, 128)
        assert shapes["grad_out"] == shapes["q"]
        if sequences == 1:
            assert shapes["cu_seqlens"] is None
            assert shapes["chunk_indices"] is None
        else:
            assert shapes["cu_seqlens"] == (sequences + 1,)
            assert shapes["chunk_indices"] == (chunks, 2)


def _fake_dataset(tmp_path: Path) -> Path:
    """Sample directories with the meta.json fields make_real_workloads reads."""
    root = tmp_path / "datasets/kda-forward"
    for sample, seq_lens in (
        ("math500-multi-8192", [8183]),
        ("math500-batch32", [100] * 31 + [603]),
        ("gsm8k-batch32", [101] * 32),
        ("math500-multi-4096", [4094]),
        ("gsm8k-8shot", [1595]),
    ):
        (root / sample).mkdir(parents=True)
        (root / sample / "meta.json").write_text(json.dumps({"seq_lens": seq_lens}))
    return root


def test_kda_forward_real_workload_probes_come_from_the_captured_dataset(
    monkeypatch, tmp_path
):
    forward = _load_kda_runner(monkeypatch, "kda_forward", "_test_kda_forward_real")
    root = _fake_dataset(tmp_path)
    monkeypatch.setattr(forward, "dataset_root", lambda name: root / ".." / name)

    probes = forward.make_real_workloads()
    assert [entry["id"] for entry in probes] == [
        "real-kimilinear-math500-8183-h96",
        "real-kimilinear-math500-batch32-h64",
        "real-kimilinear-gsm8k-batch32-h96",
        "real-kimilinear-math500-4094-split1000-h64",
        "real-kimilinear-gsm8k-8shot-h32-exact",
    ]
    assert all(entry["suite"] == "real" for entry in probes)
    assert all(entry["timed"] is False for entry in probes)
    assert all(entry["axes"]["head_dim"] == 128 for entry in probes)
    assert [len(entry["real"]["layers"]) for entry in probes] == [3, 2, 3, 2, 1]
    assert [entry["axes"]["num_heads"] for entry in probes] == [96, 64, 96, 64, 32]
    assert probes[0]["seq_lens"] == [8183] and probes[0]["axes"]["num_seqs"] == 1
    assert (
        probes[1]["axes"]["num_seqs"] == 32
        and probes[1]["axes"]["total_tokens"] == 3703
    )
    assert probes[3]["seq_lens"] == [3094] and probes[3]["real"]["split"] == 1000
    assert [entry.get("reference_fn") for entry in probes] == [None] * 4 + [
        forward.recurrence_forward
    ]
