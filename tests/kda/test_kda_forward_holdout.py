# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import kda.harness as harness_pkg

HOLDOUT = Path(__file__).resolve().parents[2] / "tasks/mlsys27/kda_forward/holdout.py"


def _load_holdout(monkeypatch, secret: str):
    common = ModuleType("kda.harness.bench_common")
    common._BENCH_INPUT_SECRET = secret
    common.clone_args = lambda args: args
    common.compare_outputs = lambda *_args: (True, 0.0, 0.0, 1.0, "ok")
    torch = ModuleType("torch")
    monkeypatch.setitem(sys.modules, "kda.harness.bench_common", common)
    monkeypatch.setattr(harness_pkg, "bench_common", common, raising=False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = importlib.util.spec_from_file_location(f"_holdout_{secret}", HOLDOUT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_holdout_shapes_and_parameters_are_secret_seeded(monkeypatch) -> None:
    first = _load_holdout(monkeypatch, "secret-a")._holdout_specs()
    second = _load_holdout(monkeypatch, "secret-b")._holdout_specs()

    assert len(first) == 6
    assert {spec["num_heads"] for spec in first} == {64, 96}
    assert {len(spec["seq_lens"]) for spec in first} == {1, 3, 5, 6, 7, 8}
    assert {spec["distribution_offset"] for spec in first} == {0, 1, 2, 3}
    packed = [spec for spec in first if len(spec["seq_lens"]) in {6, 8}]
    assert len(packed) == 2
    assert {sum(spec["seq_lens"]) for spec in packed} == {8192}
    assert all(sum(spec["seq_lens"]) != 8192 for spec in first[:4])
    assert all(min(spec["seq_lens"]) >= 64 for spec in first)
    assert any(
        len(set(spec["seq_lens"])) > 1 for spec in packed if len(spec["seq_lens"]) == 6
    )
    assert any(
        len(set(spec["seq_lens"])) > 1 for spec in packed if len(spec["seq_lens"]) == 8
    )
    six = next(spec["seq_lens"] for spec in packed if len(spec["seq_lens"]) == 6)
    eight = next(spec["seq_lens"] for spec in packed if len(spec["seq_lens"]) == 8)
    assert six != (1300, 547, 2048, 963, 271, 3063)
    assert eight != (1024,) * 8
    # Four probes drive part of the gate into the saturated regime, in a
    # per-secret assignment and pattern.
    assert sorted(spec["deep_mode"] for spec in first) == [
        "all",
        "bands",
        "channels",
        "none",
        "none",
        "random",
    ]
    assert all(0.1 <= spec["deep_fraction"] <= 0.6 for spec in first)
    assert all(48 <= spec["deep_band"] < 200 for spec in first)
    # One weak-decay probe repeats a secret handful of keys.
    repeated = [spec for spec in first if spec["key_mode"] == "repeated"]
    assert len(repeated) == 1
    assert repeated[0]["deep_mode"] == "none"
    assert all(1 <= spec["key_count"] <= 3 for spec in first)
    assert all(
        spec["key_mode"] == "random" for spec in first if spec["deep_mode"] != "none"
    )
    assert first != second


def test_holdout_shape_pin_keeps_one_single_sequence_shape(monkeypatch) -> None:
    pinned = _load_holdout(monkeypatch, "secret-a")._holdout_specs(shape=(96, 8192))
    other_secret = _load_holdout(monkeypatch, "secret-b")._holdout_specs(
        shape=(96, 8192)
    )

    assert len(pinned) == 5
    assert all(spec["num_heads"] == 96 for spec in pinned)
    assert all(spec["seq_lens"] == (8192,) for spec in pinned)
    assert len({spec["value_seed"] for spec in pinned}) == 5
    # One probe of each deep mode; the weak one repeats keys.
    assert sorted(spec["deep_mode"] for spec in pinned) == [
        "all",
        "bands",
        "channels",
        "none",
        "random",
    ]
    assert [spec["deep_mode"] for spec in pinned if spec["key_mode"] == "repeated"] == [
        "none"
    ]
    assert pinned != other_secret


@pytest.mark.parametrize("candidate_fails", [False, True])
def test_holdout_returns_one_opaque_numerical_gate(
    monkeypatch, candidate_fails
) -> None:
    module = _load_holdout(monkeypatch, "secret")

    @contextmanager
    def no_grad():
        yield

    module.torch.no_grad = no_grad
    module.torch.cuda = SimpleNamespace(synchronize=lambda _device: None)
    monkeypatch.setattr(
        module,
        "_holdout_specs",
        lambda shape=None, realistic=False: ({"probe": 1, "key_mode": "random"},),
    )
    monkeypatch.setattr(module, "_make_inputs", lambda _spec, _device: (1,))
    if candidate_fails:
        candidate = lambda _value: 2
        module.common.compare_outputs = lambda *_args: (
            False,
            1.0,
            1.0,
            0.0,
            "wrong shape",
        )
    else:
        candidate = lambda value: value

    row = module.verify_holdout(
        candidate,
        lambda value: value,
        "cuda:0",
        atol=0.1,
        rtol=0.1,
        required_matched_ratio=1.0,
        max_rel_l2=0.03,
        scale_atol_by_rms=True,
    )

    assert row["id"] == "holdout"
    assert row["axes"] == {"total_tokens": 4096}
    assert row["speedup"] is None
    assert row["passed"] is not candidate_fails
    assert row["note"] == ("numerical mismatch" if candidate_fails else "ok")


def test_a_realistic_holdout_keeps_its_probes_but_not_their_edges(monkeypatch) -> None:
    holdout = _load_holdout(monkeypatch, "secret-a")
    full, realistic = holdout._holdout_specs(), holdout._holdout_specs(realistic=True)

    assert {spec["deep_mode"] for spec in full} > {"none"}
    assert {spec["key_mode"] for spec in full} == {"random", "repeated"}
    assert {spec["deep_mode"] for spec in realistic} == {"none"}
    assert {spec["key_mode"] for spec in realistic} == {"random"}
    edges = {"deep_mode", "key_mode"}
    assert [{k: v for k, v in spec.items() if k not in edges} for spec in full] == [
        {k: v for k, v in spec.items() if k not in edges} for spec in realistic
    ]
