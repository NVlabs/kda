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

HOLDOUT = Path(__file__).resolve().parents[2] / "tasks/mlsys27/kda_backward/holdout.py"


def _load_holdout(monkeypatch, secret: str):
    common = ModuleType("kda.harness.bench_common")
    common._BENCH_INPUT_SECRET = secret
    common.clone_args = lambda args: args
    torch = ModuleType("torch")
    monkeypatch.setitem(sys.modules, "kda.harness.bench_common", common)
    monkeypatch.setattr(harness_pkg, "bench_common", common, raising=False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    spec = importlib.util.spec_from_file_location(f"_bwd_holdout_{secret}", HOLDOUT)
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
    assert all(spec["rstd_lo"] < spec["rstd_hi"] for spec in first)
    assert all(spec["aqk_scale"] > 0 and spec["akk_scale"] > 0 for spec in first)
    assert first != second


def test_holdout_shape_pin_keeps_one_single_sequence_shape(monkeypatch) -> None:
    pinned = _load_holdout(monkeypatch, "secret-a")._holdout_specs(shape=(96, 8192))
    other_secret = _load_holdout(monkeypatch, "secret-b")._holdout_specs(
        shape=(96, 8192)
    )

    assert {spec["num_heads"] for spec in pinned} == {96}
    assert {spec["seq_lens"] for spec in pinned} == {(8192,)}
    assert pinned != other_secret


def test_holdout_disabled_without_secret(monkeypatch) -> None:
    module = _load_holdout(monkeypatch, "")
    assert module._holdout_specs() == ()
    assert (
        module.verify_holdout(
            None, None, "cuda:0", atol=0.01, rtol=0.02, required_matched_ratio=0.999
        )
        is None
    )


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
    monkeypatch.setattr(module, "_holdout_specs", lambda shape=None: ({"probe": 1},))
    monkeypatch.setattr(module, "_make_inputs", lambda _spec, _device: (1,))
    monkeypatch.setattr(module, "_all_finite", lambda _outputs: True)

    def candidate(value):
        return 2 if candidate_fails else value

    def compare(got, ref, *_args, scale_atol_by_rms):
        assert scale_atol_by_rms is False
        return (
            got == ref,
            0.0,
            0.0,
            float(got == ref),
            "ok" if got == ref else "wrong shape",
        )

    module.common.compare_outputs = compare

    row = module.verify_holdout(
        candidate,
        lambda value: value,
        "cuda:0",
        atol=0.01,
        rtol=0.02,
        required_matched_ratio=0.999,
    )

    assert row["id"] == "holdout"
    assert row["axes"] == {"total_tokens": 4096}
    assert row["speedup"] is None
    assert row["passed"] is not candidate_fails
    assert row["note"] == ("numerical mismatch" if candidate_fails else "ok")


def test_holdout_raises_on_non_finite_reference(monkeypatch) -> None:
    module = _load_holdout(monkeypatch, "secret")

    @contextmanager
    def no_grad():
        yield

    module.torch.no_grad = no_grad
    module.torch.cuda = SimpleNamespace(synchronize=lambda _device: None)
    monkeypatch.setattr(module, "_holdout_specs", lambda shape=None: ({"probe": 1},))
    monkeypatch.setattr(module, "_make_inputs", lambda _spec, _device: (1,))
    monkeypatch.setattr(module, "_all_finite", lambda _outputs: False)

    with pytest.raises(RuntimeError, match="non-finite"):
        module.verify_holdout(
            lambda value: value,
            lambda value: value,
            "cuda:0",
            atol=0.01,
            rtol=0.02,
            required_matched_ratio=0.995,
        )
