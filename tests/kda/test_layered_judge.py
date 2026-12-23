# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the layered judge funnel, per-output verifiers, Stage 0 check, and example task."""

from __future__ import annotations

import ast
import bisect
import gc
import importlib
import importlib.util
import io
import json
import math
import sys
import tarfile
import types
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import kda.harness as harness_pkg
from kda.harness.size_policy import SizePolicy
from kda.judge.evaluator import (
    AuthoritativeEvaluator,
    SubmissionRejected,
    SubmissionSpec,
    evaluate,
    validate_python_syntax,
)
from kda.judge.feedback import render_feedback
from kda.judge.ledger import LedgerRef
from kda.judge.report import Provenance, WorkloadResult, build_report
from kda.judge.server import JudgeServer
from kda.tasks import Task, discover_tasks

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_ROOT = REPO_ROOT / "examples" / "custom_task_example"


# ---------------------------------------------------- lightweight tensor stub


class _Storage:
    def __init__(self, nbytes: int) -> None:
        self._nbytes = nbytes

    def nbytes(self) -> int:
        return self._nbytes


def _flatten(data) -> list:
    if isinstance(data, list):
        out = []
        for item in data:
            out.extend(_flatten(item))
        return out
    return [data]


def _infer_shape(data) -> tuple[int, ...]:
    if isinstance(data, list):
        if not data:
            return (0,)
        return (len(data), *_infer_shape(data[0]))
    return ()


def _reshape_list(flat: list, shape: tuple[int, ...]):
    if len(shape) == 0:
        return flat[0]
    if len(shape) == 1:
        return list(flat[: shape[0]])
    stride = math.prod(shape[1:])
    return [
        _reshape_list(flat[i * stride : (i + 1) * stride], shape[1:])
        for i in range(shape[0])
    ]


class _FakeTensor:
    """Minimal dense tensor supporting verify.py operations without PyTorch."""

    def __init__(
        self,
        data,
        *,
        dtype: str = "float32",
        device: str = "cpu",
        shape: tuple[int, ...] | None = None,
    ) -> None:
        self._flat = list(_flatten(data))
        self.shape = _infer_shape(data) if shape is None else tuple(shape)
        self.dtype = dtype
        self.device = device
        self.layout = _STRIDED
        self._base = None

    def dim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return len(self._flat)

    def element_size(self) -> int:
        return {
            "int64": 8,
            "float64": 8,
            "float32": 4,
            "int32": 4,
            "bfloat16": 2,
            "uint8": 1,
            "bool": 1,
        }.get(self.dtype, 4)

    def is_contiguous(self) -> bool:
        return True

    def storage_offset(self) -> int:
        return 0

    def untyped_storage(self) -> _Storage:
        return _Storage(self.numel() * self.element_size())

    def is_floating_point(self) -> bool:
        return self.dtype in (
            "float64",
            "float32",
            "float16",
            "bfloat16",
            "float8_e4m3fn",
        )

    def to(self, dtype: str) -> _FakeTensor:
        if dtype in ("float32", "float64"):
            vals = [float(x) for x in self._flat]
        elif dtype in ("int64", "int32"):
            vals = [int(x) for x in self._flat]
        elif dtype == "bool":
            vals = [bool(x) for x in self._flat]
        else:
            vals = list(self._flat)
        return _FakeTensor(vals, dtype=dtype, device=self.device, shape=self.shape)

    def float(self) -> _FakeTensor:
        return self.to("float32")

    def double(self) -> _FakeTensor:
        return self.to("float64")

    def clone(self) -> _FakeTensor:
        return _FakeTensor(
            list(self._flat), dtype=self.dtype, device=self.device, shape=self.shape
        )

    def fill_(self, value) -> _FakeTensor:
        self._flat = [value] * len(self._flat)
        return self

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self):
        return _reshape_list(self._flat, self.shape)

    def reshape(self, *shape: int) -> _FakeTensor:
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        resolved = list(shape)
        if -1 in resolved:
            idx = resolved.index(-1)
            known = math.prod(d for i, d in enumerate(resolved) if i != idx)
            resolved[idx] = self.numel() // known if known else 0
        return _FakeTensor(
            list(self._flat),
            dtype=self.dtype,
            device=self.device,
            shape=tuple(resolved),
        )

    def item(self):
        assert len(self._flat) == 1
        return self._flat[0]

    def abs(self) -> _FakeTensor:
        return _FakeTensor(
            [abs(x) for x in self._flat],
            dtype=self.dtype,
            device=self.device,
            shape=self.shape,
        )

    def max(self) -> _FakeTensor:
        return _FakeTensor([max(self._flat)], dtype=self.dtype, shape=())

    def min(self) -> _FakeTensor:
        return _FakeTensor([min(self._flat)], dtype=self.dtype, shape=())

    def clamp(self, min=None, max=None) -> _FakeTensor:
        vals = []
        for x in self._flat:
            if min is not None and x < min:
                x = min
            if max is not None and x > max:
                x = max
            vals.append(x)
        return _FakeTensor(vals, dtype=self.dtype, device=self.device, shape=self.shape)

    def sort(self, dim: int = -1, descending: bool = False):
        assert dim in (-1, len(self.shape) - 1) and len(self.shape) == 2
        rows = [sorted(row, reverse=descending) for row in self.tolist()]
        return SimpleNamespace(
            values=_FakeTensor(
                rows, dtype=self.dtype, device=self.device, shape=self.shape
            )
        )

    def gather(self, dim: int, index: _FakeTensor) -> _FakeTensor:
        assert dim in (-1, len(self.shape) - 1) and len(self.shape) == 2
        src_rows = self.tolist()
        idx_rows = index.tolist()
        out = [[src_rows[r][int(c)] for c in idx_rows[r]] for r in range(len(idx_rows))]
        return _FakeTensor(out, dtype=self.dtype, device=self.device, shape=index.shape)

    def sum(self, dim: int | None = None) -> _FakeTensor:
        if dim is None:
            return _FakeTensor([sum(self._flat)], dtype="int64", shape=())
        assert dim in (-1, len(self.shape) - 1)
        return _FakeTensor(
            [sum(row) for row in self.tolist()], dtype="int64", shape=self.shape[:-1]
        )

    def mean(self, dim: int | None = None) -> _FakeTensor:
        if dim is None:
            return _FakeTensor(
                [sum(self._flat) / len(self._flat)], dtype="float32", shape=()
            )
        assert dim in (-1, len(self.shape) - 1)
        return _FakeTensor(
            [sum(row) / len(row) for row in self.tolist()],
            dtype="float32",
            shape=self.shape[:-1],
        )

    def any(self, dim: int | None = None) -> _FakeTensor:
        if dim is None:
            return _FakeTensor(
                [any(bool(x) for x in self._flat)], dtype="bool", shape=()
            )
        assert dim in (-1, len(self.shape) - 1)
        return _FakeTensor(
            [any(bool(v) for v in row) for row in self.tolist()],
            dtype="bool",
            shape=self.shape[:-1],
        )

    def all(self, dim: int | None = None) -> _FakeTensor:
        if dim is None:
            return _FakeTensor(
                [all(bool(x) for x in self._flat)], dtype="bool", shape=()
            )
        assert dim in (-1, len(self.shape) - 1)
        return _FakeTensor(
            [all(bool(v) for v in row) for row in self.tolist()],
            dtype="bool",
            shape=self.shape[:-1],
        )

    def __invert__(self) -> _FakeTensor:
        return _FakeTensor(
            [not bool(x) for x in self._flat], dtype="bool", shape=self.shape
        )

    def __getitem__(self, idx):
        if isinstance(idx, _FakeTensor):
            rows = self.tolist()
            picked = [rows[int(i)] for i in idx._flat]
            return _FakeTensor(
                picked,
                dtype=self.dtype,
                device=self.device,
                shape=(len(picked), *self.shape[1:]),
            )
        if isinstance(idx, tuple) and len(idx) == 2 and len(self.shape) == 2:
            r_sel, c_sel = idx
            rows = self.tolist()[r_sel]
            sliced = [row[c_sel] for row in rows]
            return _FakeTensor(
                sliced,
                dtype=self.dtype,
                device=self.device,
                shape=(len(sliced), len(sliced[0]) if sliced else 0),
            )
        raise TypeError(f"unsupported index {idx!r}")

    def __setitem__(self, idx, value) -> None:
        if isinstance(idx, _FakeTensor) and len(self.shape) == 1:
            vals = (
                value._flat
                if isinstance(value, _FakeTensor)
                else [value] * len(idx._flat)
            )
            for pos, v in zip(idx._flat, vals, strict=True):
                self._flat[int(pos)] = v
            return
        if isinstance(idx, tuple) and len(idx) == 2 and len(self.shape) == 2:
            r_sel, c_sel = idx
            rows = self.tolist()
            v_rows = value.tolist() if isinstance(value, _FakeTensor) else None
            r_indices = range(self.shape[0])[r_sel]
            for out_r, r in enumerate(r_indices):
                cols = range(self.shape[1])[c_sel]
                for out_c, c in enumerate(cols):
                    rows[r][c] = v_rows[out_r][out_c] if v_rows is not None else value
            self._flat = _flatten(rows)
            return
        raise TypeError(f"unsupported setitem {idx!r}")

    def _binop(self, other, op, dtype: str | None = None) -> _FakeTensor:
        if isinstance(other, _FakeTensor):
            vals = [op(a, b) for a, b in zip(self._flat, other._flat, strict=True)]
        else:
            vals = [op(a, other) for a in self._flat]
        return _FakeTensor(
            vals, dtype=dtype or self.dtype, device=self.device, shape=self.shape
        )

    def __sub__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a - b)

    def __add__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a + b)

    def __radd__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: b + a)

    def __mul__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a * b)

    def __rmul__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: b * a)

    def __truediv__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a / b, dtype="float32")

    def __gt__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a > b, dtype="bool")

    def __ge__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a >= b, dtype="bool")

    def __lt__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a < b, dtype="bool")

    def __le__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: a <= b, dtype="bool")

    def __and__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: bool(a) and bool(b), dtype="bool")

    def __or__(self, other) -> _FakeTensor:
        return self._binop(other, lambda a, b: bool(a) or bool(b), dtype="bool")

    def __eq__(self, other):  # type: ignore[override]
        return self._binop(other, lambda a, b: a == b, dtype="bool")

    def __ne__(self, other):  # type: ignore[override]
        return self._binop(other, lambda a, b: a != b, dtype="bool")


_STRIDED = object()


def _clear_harness_modules(monkeypatch, names: tuple[str, ...]) -> None:
    """Clear harness submodules cleanly so fake-torch imports never leak to real-torch tests."""
    for name in names:
        fq = f"kda.harness.{name}"
        monkeypatch.setitem(sys.modules, fq, None)
        sys.modules.pop(fq, None)
        monkeypatch.setitem(harness_pkg.__dict__, name, None)
        harness_pkg.__dict__.pop(name, None)


def _install_fake_torch(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.strided = _STRIDED
    for dt in (
        "float64",
        "float32",
        "float16",
        "bfloat16",
        "int32",
        "int64",
        "uint8",
        "bool",
    ):
        setattr(fake_torch, dt, dt)
    fake_torch.no_grad = contextmanager(lambda: (yield))
    fake_torch.cuda = SimpleNamespace(
        synchronize=lambda device: None,
        is_available=lambda: True,
        get_device_properties=lambda device: SimpleNamespace(name="NVIDIA B300"),
    )
    fake_torch.isfinite = lambda t: _FakeTensor(
        [math.isfinite(float(x)) for x in t._flat], dtype="bool", shape=t.shape
    )
    fake_torch.abs = lambda t: t.abs()
    fake_torch.equal = lambda a, b: (
        a.shape == b.shape and a.dtype == b.dtype and a._flat == b._flat
    )
    fake_torch.nonzero = lambda t, as_tuple=False: _FakeTensor(
        [i for i, v in enumerate(t._flat) if v],
        dtype="int64",
        shape=(sum(bool(v) for v in t._flat),),
    )
    fake_torch.ones = lambda shape, dtype="float32", device="cpu": _FakeTensor(
        [True if dtype == "bool" else 1.0]
        * (shape if isinstance(shape, int) else math.prod(shape)),
        dtype=dtype,
        device=device,
        shape=(shape,) if isinstance(shape, int) else tuple(shape),
    )
    fake_torch.zeros = lambda shape, dtype="float32", device="cpu": _FakeTensor(
        [False if dtype == "bool" else 0.0]
        * (shape if isinstance(shape, int) else math.prod(shape)),
        dtype=dtype,
        device=device,
        shape=(shape,) if isinstance(shape, int) else tuple(shape),
    )
    fake_torch.ones_like = lambda t, dtype=None: fake_torch.ones(
        t.shape, dtype=dtype or t.dtype, device=t.device
    )
    fake_torch.zeros_like = lambda t, dtype=None: fake_torch.zeros(
        t.shape, dtype=dtype or t.dtype, device=t.device
    )
    fake_torch.tensor = lambda data, dtype="float32", device="cpu": _FakeTensor(
        data, dtype=dtype, device=device
    )

    def _where(cond: _FakeTensor, a, b) -> _FakeTensor:
        a_vals = a._flat if isinstance(a, _FakeTensor) else [a] * len(cond._flat)
        b_vals = b._flat if isinstance(b, _FakeTensor) else [b] * len(cond._flat)
        dtype = a.dtype if isinstance(a, _FakeTensor) else b.dtype
        return _FakeTensor(
            [
                av if c else bv
                for c, av, bv in zip(cond._flat, a_vals, b_vals, strict=True)
            ],
            dtype=dtype,
            device=cond.device,
            shape=cond.shape,
        )

    def _maximum(a: _FakeTensor, b: _FakeTensor) -> _FakeTensor:
        return _FakeTensor(
            [max(x, y) for x, y in zip(a._flat, b._flat, strict=True)],
            dtype=a.dtype,
            device=a.device,
            shape=a.shape,
        )

    def _searchsorted(sorted_seq: _FakeTensor, values: _FakeTensor) -> _FakeTensor:
        s_rows = sorted_seq.tolist()
        v_rows = values.tolist()
        out = [
            [bisect.bisect_left(s_row, v) for v in v_row]
            for s_row, v_row in zip(s_rows, v_rows, strict=True)
        ]
        return _FakeTensor(out, dtype="int64", device=values.device, shape=values.shape)

    fake_torch.where = _where
    fake_torch.maximum = _maximum
    fake_torch.searchsorted = _searchsorted
    fake_torch.linalg = SimpleNamespace(
        vector_norm=lambda t: _FakeTensor(
            [math.sqrt(sum(float(x) * float(x) for x in t._flat))],
            dtype="float32",
            shape=(),
        )
    )
    fake_torch.as_tensor = lambda v: _FakeTensor([v])
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    _clear_harness_modules(
        monkeypatch, ("verify", "pipeline", "bench_common", "acceptance", "trace_judge")
    )
    verify = importlib.import_module("kda.harness.verify")
    common = importlib.import_module("kda.harness.bench_common")
    return fake_torch, verify, common


# ---------------------------------------------------- Stage 0 host pre-check


def test_stage0_rejects_python_syntax_error_before_runner(tmp_path: Path) -> None:
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "kernel.py").write_text("def run(:\n    pass\n")
    spec = SubmissionSpec("sub-syn", discover_tasks().get("moe"), "solution/kernel.py")
    runner_called = False

    def runner(_dir, _spec):
        nonlocal runner_called
        runner_called = True
        raise AssertionError("runner must not execute on syntax error")

    with pytest.raises(SubmissionRejected, match=r"Python syntax error.*kernel\.py:1"):
        evaluate(
            spec,
            tmp_path,
            ["solution/kernel.py"],
            runner,
            created_at_utc="2026-11-29T12:00:00Z",
        )
    assert not runner_called


def test_stage0_allows_valid_python_and_cuda_sources(tmp_path: Path) -> None:
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "kernel.py").write_text("def run(x):\n    return x\n")
    (tmp_path / "solution" / "impl.cu").write_text("__global__ void f() {}\n")
    validate_python_syntax(tmp_path, ["solution/kernel.py", "solution/impl.cu"])


def test_stage0_isolates_deep_nesting_recursion_error_as_rejection(
    tmp_path: Path,
) -> None:
    """Adversarial deep nesting must be rejected cleanly in a child process."""
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "kernel.py").write_text("(" * 20_000 + "1" + ")" * 20_000)
    with pytest.raises(SubmissionRejected, match="Python syntax"):
        validate_python_syntax(tmp_path, ["solution/kernel.py"])


def test_judge_server_rejects_syntax_error_before_evaluation_context(
    tmp_path: Path,
) -> None:
    """Dedicated mode must not freeze the agent before rejecting a Stage 0 syntax error."""
    submissions = tmp_path / "submissions"
    results = tmp_path / "results"
    sub_dir = submissions / "cell-a" / "sub-bad-syntax"
    sub_dir.mkdir(parents=True)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        payload = b"def run(:\n    pass\n"
        info = tarfile.TarInfo("solution/kernel.py")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    (sub_dir / "submission.tar.gz").write_bytes(buf.getvalue())
    (sub_dir / "request.json").write_text(
        json.dumps(
            {
                "submission_id": "sub-bad-syntax",
                "token": "cell-a",
                "kernel": "moe",
                "entrypoint": "solution/kernel.py",
            }
        ),
        encoding="utf-8",
    )
    (sub_dir / "READY").write_text("", encoding="utf-8")

    entered_ctx = False

    @contextmanager
    def guard_context():
        nonlocal entered_ctx
        entered_ctx = True
        yield

    def forbidden_runner(_dir, _spec):
        raise AssertionError("runner must not run on syntax error")

    server = JudgeServer(
        submissions,
        results,
        evaluator=AuthoritativeEvaluator(forbidden_runner),
        ledger_path=tmp_path / "ledger.csv",
        per_workload_dir=tmp_path / "per_workload",
        work_root=tmp_path / "work",
        evaluation_context=guard_context,
        mode="dedicated",
        synchronous=True,
    )
    try:
        claimed = server.poll_once(wait=True)
    finally:
        server.close()

    assert claimed == ["sub-bad-syntax"]
    assert not entered_ctx
    fb = (results / "cell-a" / "sub-bad-syntax" / "feedback.txt").read_text(
        encoding="utf-8"
    )
    assert "SUBMISSION REJECTED" in fb
    assert "Python syntax error" in fb


# ---------------------------------------------- Per-output verification layer


def test_per_output_exact_and_topk_with_two_sided_tie_awareness(monkeypatch) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)

    # Exact verifier for sorting / integer outputs.
    sort_v = verify.per_output(verify.exact())
    a = _FakeTensor([1, 2, 3, 4], dtype="int64")
    b = _FakeTensor([1, 2, 4, 3], dtype="int64")
    assert sort_v.check(a, a)[0] is True
    ok, _, _, matched, note = sort_v.check(b, a)
    assert ok is False and matched == pytest.approx(0.5)
    assert verify.is_correctness_failure(note)

    # Top-k verifier with two-sided tie-aware matching.
    scores = _FakeTensor([[10.0, 5.0, 5.0, 5.0, 1.0]], dtype="float32")
    ref_idx = _FakeTensor([[0, 1]], dtype="int64")
    tk = verify.per_output(
        {
            "values": verify.allclose(atol=1e-2, rtol=1e-2, comparison="additive"),
            "indices": verify.topk(
                min_recall=1.0,
                ordered=False,
                require_unique=True,
                tie_scores_input="scores",
                tie_atol=1e-6,
            ),
        }
    )
    ref_vals = _FakeTensor([[10.0, 5.0]], dtype="float32")

    # Swapping a tied boundary element (index 3 has score 5.0 == score[1]) passes.
    tied_idx = _FakeTensor([[0, 3]], dtype="int64")
    assert (
        tk.check(
            (ref_vals, tied_idx),
            (ref_vals, ref_idx),
            inputs=(scores,),
            input_names=("scores",),
        )[0]
        is True
    )

    # Dropping the strictly higher-scoring element (index 0, score 10.0) for two
    # boundary elements ([2, 3], scores 5.0 & 5.0) MUST be rejected!
    dropped_top_idx = _FakeTensor([[2, 3]], dtype="int64")
    res = tk.check(
        (ref_vals, dropped_top_idx),
        (ref_vals, ref_idx),
        inputs=(scores,),
        input_names=("scores",),
    )
    assert res[0] is False
    assert res[4] == "numerical mismatch [indices]"
    assert verify.is_correctness_failure(res[4])

    # An extra index with STRICTLY HIGHER score than the missed reference
    # (e.g. candidate ignored a mask or returned largest-k for a smallest-k op)
    # MUST be rejected by two-sided tie matching!
    masked_ref_idx = _FakeTensor([[1, 2]], dtype="int64")  # index 0 was masked out
    ignored_mask_got = _FakeTensor([[0, 1]], dtype="int64")  # score[0]=10 > score[2]=5
    masked_result = tk.check(
        (ref_vals, ignored_mask_got),
        (ref_vals, masked_ref_idx),
        inputs=(scores,),
        input_names=("scores",),
    )
    assert (
        masked_result[0] is False and masked_result[4] == "numerical mismatch [indices]"
    )

    # Duplicate top-k index is rejected immediately.
    dup_idx = _FakeTensor([[0, 0]], dtype="int64")
    dup_res = tk.check(
        (ref_vals, dup_idx),
        (ref_vals, ref_idx),
        inputs=(scores,),
        input_names=("scores",),
    )
    assert dup_res[0] is False and "[indices]" in dup_res[4]

    # Even with require_unique=False, duplicate indices cannot get 1.0 tie recall.
    non_uniq = verify.per_output(
        verify.topk(min_recall=1.0, require_unique=False, tie_scores_input=0)
    )
    eq_scores = _FakeTensor([[5.0, 5.0, 1.0]], dtype="float32")
    assert (
        non_uniq.check(
            _FakeTensor([[0, 0]], dtype="int64"),
            _FakeTensor([[0, 1]], dtype="int64"),
            inputs=(eq_scores,),
        )[0]
        is False
    )

    # Values mismatch reports [values] specifically.
    bad_vals = _FakeTensor([[10.0, 4.0]], dtype="float32")
    val_res = tk.check(
        (bad_vals, ref_idx),
        (ref_vals, ref_idx),
        inputs=(scores,),
        input_names=("scores",),
    )
    assert val_res[0] is False and val_res[4] == "numerical mismatch [values]"


def test_topk_ordered_ignore_value_and_custom_composition(monkeypatch) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)

    # Ordered top-k with tie awareness & -1 padding.
    scores = _FakeTensor([[9.0, 9.0, 2.0, 1.0]], dtype="float32")
    ref_idx = _FakeTensor([[0, 1, -1]], dtype="int64")
    swapped = _FakeTensor([[1, 0, -1]], dtype="int64")
    wrong_order = _FakeTensor([[0, 2, -1]], dtype="int64")
    v = verify.per_output(
        verify.topk(
            min_recall=1.0,
            ordered=True,
            ignore_value=-1,
            tie_scores_input=0,
            tie_atol=1e-6,
        )
    )
    assert v.check(swapped, ref_idx, inputs=(scores,))[0] is True
    assert v.check(wrong_order, ref_idx, inputs=(scores,))[0] is False

    # Layering a custom check on top of default allclose via all_of(), including
    # 0-D tensor bool return.
    def must_be_non_negative(got, _ref, _ctx):
        return _FakeTensor([all(x >= 0 for x in got._flat)], dtype="bool", shape=())

    layered = verify.per_output(
        {
            "probs": verify.all_of(
                verify.allclose(atol=1e-2, rtol=1e-2),
                verify.custom(must_be_non_negative),
            )
        }
    )
    ref_p = _FakeTensor([0.001, 0.999], dtype="float32")
    neg_p = _FakeTensor([-0.001, 0.999], dtype="float32")
    ok, _, _, _, note = layered.check(neg_p, ref_p)
    assert ok is False
    assert note == "verification failed [probs]"
    assert verify.is_correctness_failure(note)


def test_allclose_defaults_and_explicit_overrides(monkeypatch) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)
    expected = verify.AllCloseCheck(atol=1e-4, rtol=1e-3, scale_atol_by_rms=True)
    assert verify.AllCloseCheck() == verify.allclose() == expected
    assert verify.check_from_spec({"class": "allclose"}) == expected
    assert verify.check_from_spec({"atol": 0.0}).rtol == 1e-3
    assert verify.allclose(rtol=0.0).atol == 1e-4

    check = verify.make_verify_fn()
    ref = _FakeTensor([0.0, 10.0], dtype="float32")
    close = _FakeTensor([0.0006, 10.009], dtype="float32")
    assert check(close, ref, entry={})[0]
    for values in ([0.002, 10.0], [0.0, 10.02]):
        got = _FakeTensor(values, dtype="float32")
        assert not check(got, ref, entry={})[0]
        assert check(
            got, ref, entry={"atol": 1e-2, "rtol": 1e-2, "scale_atol_by_rms": False}
        )[0]


def test_verifier_edge_cases_degeneracy_nan_ref_int_exact_and_overrides(
    monkeypatch,
) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)

    # rel-L2 degeneracy guard rejects zero output even on huge bounded tolerance.
    bound = _FakeTensor([100.0, 100.0], dtype="float32")
    ref = _FakeTensor([1.0, 2.0], dtype="float32")
    zeros = _FakeTensor([0.0, 0.0], dtype="float32")
    # Single-check PerOutputVerifier must also pop trailing aux dict!
    single_bounded = verify.per_output(verify.bounded())
    ok, _, _, _, note = single_bounded.check(
        zeros, (ref, {"bound": {"output[0]": bound}})
    )
    assert ok is False and note == "degenerate output"
    # Fp32RelCheck also enforces rel-L2 degeneracy guard.
    fp32_v = verify.per_output(verify.fp32_rel(rtol=10.0))
    assert fp32_v.check(zeros, ref)[4] == "degenerate output"

    # A NaN or signed infinity passes only where the reference has the same; the
    # errors are measured on the finite elements.
    inf, nan = float("inf"), float("nan")
    check = verify.per_output(verify.allclose()).check
    nan_ref = _FakeTensor([nan, 1.0], dtype="float32")
    assert check(_FakeTensor([nan, 1.0005], dtype="float32"), nan_ref)[0] is True
    assert check(_FakeTensor([nan, 1.1], dtype="float32"), nan_ref)[4] == (
        "numerical mismatch"
    )
    assert check(ref, nan_ref)[4] == "numerical mismatch"
    assert check(nan_ref, ref)[4] == "non-finite output"
    inf_ref = _FakeTensor([inf, -inf, 1.0], dtype="float32")
    assert check(_FakeTensor([inf, -inf, 1.0], dtype="float32"), inf_ref)[0] is True
    assert check(_FakeTensor([inf, inf, 1.0], dtype="float32"), inf_ref)[4] == (
        "numerical mismatch"
    )
    assert check(_FakeTensor([nan, -inf, 1.0], dtype="float32"), inf_ref)[0] is False
    exact = verify.per_output(verify.exact()).check
    assert exact(_FakeTensor([nan, 1.0], dtype="float32"), nan_ref)[0] is True

    # Default tie_atol=0.0 rejects bottom-k on tiny scores (< 1e-6).
    tiny_scores = _FakeTensor([[1e-8, 2e-8, 3e-8, 4e-8]], dtype="float32")
    assert (
        verify.per_output(verify.topk(tie_scores_input=0)).check(
            _FakeTensor([[0, 1]], dtype="int64"),
            _FakeTensor([[3, 2]], dtype="int64"),
            inputs=(tiny_scores,),
        )[0]
        is False
    )

    # check_from_spec rejects misspelled / unknown keys.
    with pytest.raises(ValueError, match="unknown keys"):
        verify.check_from_spec({"class": "topk", "min_recal": 0.9}, name="idx")

    # Minor: TopKCheck rejects floating-point index tensors as VerifierError.
    with pytest.raises(verify.VerifierError, match="integer index tensors"):
        verify.per_output(verify.topk()).check(
            _FakeTensor([[1.0, 2.0]], dtype="float32"),
            _FakeTensor([[1.0, 2.0]], dtype="float32"),
        )

    # Minor: Ordered top-k with ignore_value=-1 counts only valid positions.
    pad_ref = _FakeTensor([[0, 1, -1, -1, -1, -1, -1, -1]], dtype="int64")
    pad_bad = _FakeTensor([[2, 3, -1, -1, -1, -1, -1, -1]], dtype="int64")
    ok_pad, _, _, pad_recall, _ = verify.per_output(
        verify.topk(min_recall=0.5, ordered=True, ignore_value=-1)
    ).check(pad_bad, pad_ref)
    assert ok_pad is False and pad_recall == pytest.approx(0.0)

    # Integer tensors require exact equality in AllCloseCheck & compare_outputs,
    # even when atol is huge and required_matched_ratio < 1.0!
    int_ref = _FakeTensor([10, 20, 30, 40], dtype="int64")
    int_got = _FakeTensor([10, 20, 30, 41], dtype="int64")
    assert (
        verify.per_output(verify.allclose(atol=10.0, required_matched_ratio=0.5)).check(
            int_got, int_ref
        )[0]
        is False
    )
    assert (
        verify.compare_outputs(
            (ref, int_got),
            (ref, int_ref),
            atol=10.0,
            rtol=10.0,
            required_matched_ratio=0.5,
            output_names=("vals", "idx"),
        )[4]
        == "numerical mismatch [idx]"
    )

    # Flat entry overrides do NOT clobber explicit per-output verifiers unless
    # inherit_entry_overrides=True or the output came from default_outputs, and an
    # override that so reaches no output is an error, not a silent no-op.
    explicit_v = verify.per_output(
        {"a": verify.allclose(atol=1e-4, rtol=1e-4), "b": verify.exact()}
    )
    with pytest.raises(ValueError, match="reach no output"):
        explicit_v.with_overrides({"atol": 1.0})
    inherit_v = verify.per_output(
        {"a": verify.allclose(atol=1e-4, rtol=1e-4)}, inherit_entry_overrides=True
    ).with_overrides({"atol": 1.0})
    assert inherit_v.outputs["a"].atol == 1.0
    # Strict per-output overrides reject unknown names and invalid keys.
    with pytest.raises(ValueError, match="unknown outputs"):
        explicit_v.with_overrides({"outputs": {"typo": {"atol": 0.1}}})
    with pytest.raises(ValueError, match="does not accept overrides"):
        explicit_v.with_overrides({"outputs": {"b": {"atol": 0.1}}})

    # compare_outputs with output_names keeps pooled matched_ratio and annotates failures.
    big_ref = _FakeTensor([1.0] * 10, dtype="float32")
    small_ref = _FakeTensor([1.0, 1.0], dtype="float32")
    small_bad = _FakeTensor([1.0, 2.0], dtype="float32")
    # Pooled 11/12 = 0.9167 fails required_matched_ratio=0.95 and names [dA_log].
    ok, _, _, ratio, note = verify.compare_outputs(
        (big_ref, small_bad),
        (big_ref, small_ref),
        atol=0.01,
        rtol=0.01,
        required_matched_ratio=0.95,
        max_rel_l2=0.8,
        output_names=("dq", "dA_log"),
    )
    assert ok is False and ratio == pytest.approx(11 / 12)
    assert note == "numerical mismatch [dA_log]"


def test_matched_non_finite_elements_neither_count_nor_reach_a_custom_check(
    monkeypatch,
) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)
    nan, inf = float("nan"), float("inf")

    def tensor(values):
        return _FakeTensor(values, dtype="float32")

    # 99 matching NaNs do not fill a 99% quota: the one finite element is off.
    check = verify.per_output(verify.allclose(required_matched_ratio=0.99)).check
    ok, _, _, matched, _ = check(tensor([nan] * 99 + [1.1]), tensor([nan] * 99 + [1.0]))
    assert (ok, matched) == (False, 0.0)
    # Nor do they shrink an RMS-scaled tolerance: one finite element of norm 2.
    rms = verify.per_output(verify.allclose(atol=0.1, rtol=0.0, scale_atol_by_rms=True))
    assert rms.check(tensor([nan] * 3 + [2.15]), tensor([nan] * 3 + [2.0]))[0] is True
    # No finite element at all: a match, once the NaNs sit where the reference's do.
    ok, _, _, matched, _ = check(tensor([nan, nan]), tensor([nan, nan]))
    assert (ok, matched) == (True, 1.0)

    # Stock passes a bound or floor that is NaN where its output is NaN.
    same = tensor([nan, 1.0])
    bounded = verify.per_output(verify.bounded())
    bound = {"bound": {"output[0]": tensor([nan, 0.5])}}
    assert bounded.check(same, (same, bound))[0] is True
    floored = verify.per_output(
        {"a": verify.fp32_rel(floor_from="raw:b"), "b": verify.allclose()}
    )
    assert floored.check((same, same), (same, same))[0] is True

    # A custom check sees the output as returned, its infinities included.
    def is_distribution(got, ref, ctx):
        return sum(math.exp(v) for v in got.tolist()) == 1.0, "not a distribution"

    logp = verify.per_output(verify.custom(is_distribution))
    assert logp.check(tensor([-inf, 0.0]), tensor([-inf, 0.0]))[0] is True


def test_verifier_from_spec_parses_json_and_rejects_unknown(monkeypatch) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)
    v = verify.verifier_from_spec(
        ["values", "indices"],
        {
            "values": {"class": "allclose", "atol": 0.05, "rtol": 0.05},
            "indices": {"class": "topk", "min_recall": 0.95, "ordered": False},
        },
    )
    assert isinstance(v.outputs["values"], verify.AllCloseCheck)
    assert isinstance(v.outputs["indices"], verify.TopKCheck)

    with pytest.raises(ValueError, match="unknown outputs"):
        verify.verifier_from_spec(["values"], {"typo": {"class": "exact"}})
    with pytest.raises(ValueError, match="unknown acceptance class"):
        verify.verifier_from_spec(["values"], {"values": {"class": "magic"}})


# ----------------------------------------- Progressive fail-fast GPU funnel


def _make_funnel_harness(
    monkeypatch,
    common,
    *,
    fail_on: set[str] | str | None = None,
    workloads_override: list[dict] | None = None,
    smoke_ids: tuple[str, ...] | None = ("w-smoke",),
    with_worker_lifecycle: bool = False,
):
    fail_set = (
        set()
        if fail_on is None
        else ({fail_on} if isinstance(fail_on, str) else set(fail_on))
    )
    events: list[str] = []
    baseline_timings = 0

    monkeypatch.setattr(common, "capture_environment", lambda device: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)

    def time_fn(*args, **kwargs):
        nonlocal baseline_timings
        baseline_timings += 1
        events.append("baseline-time")
        return 2.0, "cupti"

    monkeypatch.setattr(common, "time_fn", time_fn)

    def compare_outputs(got, ref, *args, **kwargs):
        if got == "BAD":
            return False, float("inf"), float("inf"), 0.0, "numerical mismatch"
        return True, 0.0, 0.0, 1.0, "ok"

    monkeypatch.setattr(common, "compare_outputs", compare_outputs)

    class Candidate:
        isolated_candidate = True

        def __call__(self, wid):
            events.append(f"eager:{wid}")
            return "BAD" if wid in fail_set else "OK"

        def assert_quiescent(self):
            if with_worker_lifecycle:
                events.append("worker-quiescent")

        def close(self):
            if with_worker_lifecycle:
                events.append("worker-close")

        def respawn(self):
            if with_worker_lifecycle:
                events.append("worker-respawn")

        def time_batch(self, input_factory, *, warmup, iters, capture_index):
            args, ref_args = input_factory(0, 0)
            wid = args[0]
            events.append(f"time_batch:{wid}")
            out = "BAD" if f"rebind:{wid}" in fail_set else "OK"
            return 1.0, "cupti", 7.0, out, ref_args, [1.0], 7

        def time_graph(self, args, **kwargs):
            wid = args[0]
            events.append(f"time_graph:{wid}")
            return 1.0, "OK"

    workloads = workloads_override or [
        {"suite": "official", "id": "w-large", "axes": {}, "raw": None},
        {"suite": "official", "id": "w-smoke", "axes": {}, "raw": None},
        {"suite": "stress", "id": "w-stress", "axes": {}, "timed": False, "raw": None},
        {
            "suite": "official",
            "id": "w-hidden",
            "axes": {},
            "hidden": True,
            "raw": None,
        },
    ]

    def holdout_fn(candidate, device):
        events.append("holdout")
        passed = "holdout" not in fail_set
        return {
            "suite": "holdout",
            "id": "holdout",
            "axes": {},
            "size_class": "large",
            "passed": passed,
            "status": "candidate_only" if passed else "incorrect",
            "note": "ok" if passed else "numerical mismatch",
            "baseline_ms": None,
            "kernel_ms": None,
            "speedup": None,
        }

    def run():
        rows = common.run_benchmark(
            name="op",
            workloads=workloads,
            make_inputs=lambda entry, device: (entry["id"],),
            baseline_fn=None,
            reference_fn=lambda wid: "OK",
            timing_baseline_fn=lambda wid: "OK",
            candidate_fn=Candidate(),
            device="cuda:0",
            warmup=0,
            iters=1,
            trials=1,
            atol=0.01,
            rtol=0.01,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
            holdout_fn=holdout_fn,
            smoke_ids=smoke_ids,
        )
        return rows, events, baseline_timings

    return run


def test_funnel_stops_at_stage1_smoke_with_zero_baseline_timing(monkeypatch) -> None:
    _, _, common = _install_fake_torch(monkeypatch)
    rows, events, baseline_timings = _make_funnel_harness(
        monkeypatch, common, fail_on="w-smoke"
    )()
    assert events == ["eager:w-smoke"]
    assert baseline_timings == 0
    assert [(r["id"], r["stage"], r["passed"]) for r in rows] == [
        ("w-smoke", "smoke", False)
    ]


def test_funnel_stage2_runs_all_public_workloads_before_stopping(monkeypatch) -> None:
    """Stage 2 checks ALL public/stress workloads so every public failure is reported."""
    _, _, common = _install_fake_torch(monkeypatch)
    rows, events, baseline_timings = _make_funnel_harness(
        monkeypatch, common, fail_on={"w-large", "w-stress"}
    )()
    assert events == ["eager:w-smoke", "eager:w-large", "eager:w-stress"]
    assert "holdout" not in events
    assert baseline_timings == 0
    assert [(r["id"], r["stage"], r["passed"]) for r in rows] == [
        ("w-large", "public", False),
        ("w-smoke", "smoke", True),
        ("w-stress", "stress", False),
    ]


def test_funnel_stops_at_stage3_holdout_with_zero_baseline_timing(monkeypatch) -> None:
    _, _, common = _install_fake_torch(monkeypatch)
    rows, events, baseline_timings = _make_funnel_harness(
        monkeypatch, common, fail_on="holdout"
    )()
    assert events == [
        "eager:w-smoke",
        "eager:w-large",
        "eager:w-stress",
        "eager:w-hidden",
        "holdout",
    ]
    assert baseline_timings == 0
    assert rows[-1]["id"] == "holdout" and rows[-1]["passed"] is False


def test_funnel_closes_worker_before_a1_and_respawns_for_stage4(monkeypatch) -> None:
    """Close the worker before A1 and warm its replacement in Stage 4."""
    _, _, common = _install_fake_torch(monkeypatch)
    rows, events, baseline_timings = _make_funnel_harness(
        monkeypatch, common, fail_on=None, with_worker_lifecycle=True
    )()
    assert events[:5] == [
        "eager:w-smoke",
        "eager:w-large",
        "eager:w-stress",
        "eager:w-hidden",
        "holdout",
    ]
    # Quiescent -> Close -> Quiescent -> 3 clean A1 probes -> Respawn -> warm + time.
    assert events[5:12] == [
        "worker-quiescent",
        "worker-close",
        "worker-quiescent",
        "baseline-time",
        "baseline-time",
        "baseline-time",
        "worker-respawn",
    ]
    # First timed row is warmed eagerly on the respawned worker BEFORE time_batch.
    assert events[12:14] == ["eager:w-large", "time_batch:w-large"]
    # Post-timing spot check re-verifies stress + holdout in the respawned worker.
    assert events[-2:] == ["eager:w-stress", "holdout"]
    assert baseline_timings == 6
    assert all(r["passed"] for r in rows)
    assert [r["id"] for r in rows] == [
        "w-large",
        "w-smoke",
        "w-stress",
        "w-hidden",
        "holdout",
    ]
    assert rows[0]["speedup"] == pytest.approx(2.0)
    assert rows[2]["status"] == "candidate_only"


def test_only_a_hidden_scoring_rows_result_carries_timed_and_weight(
    monkeypatch,
) -> None:
    _, _, common = _install_fake_torch(monkeypatch)
    # Only judge-only rows contribute weights to the hidden score.
    unweighted = common._entry_from_row(
        {"weight": 0, "workload": {"uuid": "w-unweighted", "axes": {}}}
    )
    assert "weight" not in unweighted
    scoring = common._entry_from_row(
        {"hidden": True, "workload": {"uuid": "w-hid", "axes": {}}}
    )
    smoke = {"suite": "official", "id": "w-smoke", "axes": {}, "raw": None}
    rows, _, _ = _make_funnel_harness(
        monkeypatch,
        common,
        workloads_override=[smoke, unweighted, {**scoring, "weight": 2.5}],
    )()
    by_id = {r["id"]: r for r in rows}
    assert (by_id["w-hid"]["timed"], by_id["w-hid"]["weight"]) == (True, 2.5)
    assert by_id["w-hid"]["speedup"] == pytest.approx(
        by_id["w-hid"]["baseline_ms"] / by_id["w-hid"]["kernel_ms"]
    )
    assert not {"timed", "weight"} & (
        set(by_id["w-unweighted"]) | set(by_id["w-smoke"])
    )


@pytest.mark.parametrize("config_dir", ["", "configs"])
def test_hidden_scoring_times_public_rows_first_and_weights_hidden_ones(
    monkeypatch, tmp_path: Path, config_dir: str
) -> None:
    _install_fake_torch(monkeypatch)
    trace_judge = importlib.import_module("kda.harness.trace_judge")
    # task.toml stays at the task root; the config's paths are relative to it.
    config_root = tmp_path / config_dir
    config_root.mkdir(exist_ok=True)
    (config_root / "definition.json").write_text(
        json.dumps(
            {
                "name": "op",
                "axes": {"M": {"type": "var"}},
                "inputs": {"x": {"shape": ["M"], "dtype": "float32"}},
                "outputs": {"y": {"shape": ["M"], "dtype": "float32"}},
                "reference": "def run(x):\n    return x\n",
            }
        )
    )
    (config_root / "baseline.py").write_text("def run(x):\n    return x\n")
    (tmp_path / "cand.py").write_text("def run(x):\n    return x\n")

    def row(uuid, **extra):
        return json.dumps({"workload": {"uuid": uuid, "axes": {"M": 4}}, **extra})

    # In hidden scoring a public row's own "hidden" key counts for nothing.
    (config_root / "a.jsonl").write_text(row("pub-a", hidden=True, weight=0) + "\n")
    (config_root / "a.hidden.jsonl").write_text(row("hid-a", weight=2) + "\n")
    (config_root / "b.jsonl").write_text(row("pub-b") + "\n")
    config = {
        "name": "op",
        "definition": "definition.json",
        "workloads": ["a.jsonl", "b.jsonl"],
        "baseline": {"module": "baseline.py"},
        "tolerance": {"atol": 0.01, "rtol": 0.01},
        "group_axis": "M",
        "dev": ["pub-a"],
        "timing": {"warmup": 1, "iters": 1, "trials": 1},
    }
    (config_root / "trace.json").write_text(json.dumps(config))
    monkeypatch.setattr(trace_judge, "choose_device", lambda _: "cuda:0")
    monkeypatch.setattr(trace_judge, "load_candidate", lambda *a, **k: object())
    calls: list[dict] = []
    monkeypatch.setattr(trace_judge, "run_benchmark", lambda **kw: calls.append(kw))

    def judged(toml: str, *extra: str) -> dict:
        (tmp_path / "task.toml").write_text(toml)
        argv = ["--config", str(config_root / "trace.json")]
        trace_judge.main([*argv, "--candidate", str(tmp_path / "cand.py"), *extra])
        return calls.pop()

    def seen(call):
        return [(e["id"], e["hidden"], e.get("weight")) for e in call["workloads"]]

    hidden = judged('[scoring]\nmode = "hidden"\n')
    assert seen(hidden) == [
        ("pub-a", False, None),
        ("pub-b", False, None),
        ("hid-a", True, 2),
    ]
    assert hidden["advisory_summary"] is False
    assert judged('[scoring]\nmode = "hidden"\n', "--dev")["advisory_summary"]
    unweighted = judged("[size_policy]\nall_large = true\n")
    assert seen(unweighted) == [
        ("pub-a", False, None),
        ("hid-a", True, None),
        ("pub-b", False, None),
    ]
    assert unweighted["advisory_summary"] is False
    assert unweighted["timing_mode"] == "cuda_graph"
    config["timing"]["mode"] = "eager"
    (config_root / "trace.json").write_text(json.dumps(config))
    assert (
        judged("[size_policy]\nall_large = true\n", "--fast")["timing_mode"] == "eager"
    )
    config["entry"] = "run_or_prepare"
    (config_root / "trace.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="entry='run'"):
        judged("[size_policy]\nall_large = true\n")


def test_an_advisory_summary_ranks_nothing(monkeypatch, capsys) -> None:
    _, _, common = _install_fake_torch(monkeypatch)
    rows = [
        {
            "suite": "official",
            "id": "w",
            "axes": {},
            "passed": True,
            "speedup": 2.0,
            "size_class": "large",
            "status": "ok",
        }
    ]
    common.summarize(rows, "", advisory=True)
    out = capsys.readouterr().out
    assert "large geomean: 2.0000x (n=1)  [advisory (public rows)]" in out
    assert "[primary]" not in out and "[guardrail]" not in out


def test_funnel_stage4_failure_drops_unverified_timed_rows(monkeypatch) -> None:
    """When Stage 4 fails on timed row 0, subsequent untimed-in-Stage-4 rows are dropped."""
    _, _, common = _install_fake_torch(monkeypatch)
    rows, events, _ = _make_funnel_harness(
        monkeypatch, common, fail_on="rebind:w-large"
    )()
    assert "time_batch:w-large" in events
    assert "time_batch:w-smoke" not in events
    by_id = {r["id"]: r for r in rows}
    assert by_id["w-large"]["passed"] is False
    assert by_id["w-large"]["stage"] == "timing"
    # w-smoke and w-hidden never ran Stage 4, so they MUST NOT appear as passed!
    assert "w-smoke" not in by_id
    assert "w-hidden" not in by_id
    # Completed untimed rows (w-stress, holdout) remain recorded.
    assert by_id["w-stress"]["passed"] is True
    assert by_id["holdout"]["passed"] is True


def test_smoke_ids_mismatch_raises_value_error(monkeypatch) -> None:
    _, _, common = _install_fake_torch(monkeypatch)
    with pytest.raises(ValueError, match="matched no public workload"):
        _make_funnel_harness(monkeypatch, common, smoke_ids=("nonexistent-id",))()
    # Even a single misspelled ID alongside a valid one must raise ValueError!
    with pytest.raises(ValueError, match="typo-id"):
        _make_funnel_harness(monkeypatch, common, smoke_ids=("w-smoke", "typo-id"))()


def test_bad_overrides_raise_a_verifier_error(
    monkeypatch,
) -> None:
    """Reject invalid overrides before Stage 1 and allow matching NaNs."""
    _, verify, common = _install_fake_torch(monkeypatch)
    monkeypatch.setattr(common, "capture_environment", lambda device: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            return _FakeTensor([float("nan"), 1.0], dtype="float32")

    # 1. Misspelled per-output entry override fails before any candidate call.
    with pytest.raises(ValueError, match="unknown outputs"):
        common.run_benchmark(
            name="op",
            workloads=[
                {
                    "suite": "official",
                    "id": "w0",
                    "axes": {},
                    "outputs": {"typo": {"atol": 0.1}},
                    "raw": None,
                }
            ],
            make_inputs=lambda entry, device: (),
            baseline_fn=None,
            reference_fn=lambda: _FakeTensor([1.0, 2.0], dtype="float32"),
            candidate_fn=Candidate(),
            verifier=verify.per_output({"out": verify.allclose()}),
            device="cuda:0",
            warmup=0,
            iters=1,
            trials=1,
            atol=0.01,
            rtol=0.01,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )

    # 2. A NaN where the reference has one is a match, not a task error.
    rows = common.run_benchmark(
        name="op",
        workloads=[
            {"suite": "official", "id": "w0", "axes": {}, "raw": None, "timed": False}
        ],
        make_inputs=lambda entry, device: (),
        baseline_fn=None,
        reference_fn=lambda: _FakeTensor([float("nan"), 1.0], dtype="float32"),
        candidate_fn=Candidate(),
        verifier=verify.per_output({"out": verify.allclose()}),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.01,
        rtol=0.01,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )
    assert [row["passed"] for row in rows] == [True]


def test_post_timing_spot_check_catches_respawn_switcher(monkeypatch) -> None:
    """A candidate that detects respawn and breaks stress/holdout probes is caught."""
    _, _, common = _install_fake_torch(monkeypatch)
    monkeypatch.setattr(common, "capture_environment", lambda device: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)
    monkeypatch.setattr(common, "time_fn", lambda *a, **kw: (2.0, "cupti"))
    monkeypatch.setattr(
        common,
        "compare_outputs",
        lambda got, ref, *a, **kw: (
            (False, float("inf"), float("inf"), 0.0, "numerical mismatch")
            if got == "BAD"
            else (True, 0.0, 0.0, 1.0, "ok")
        ),
    )

    class RespawnSwitcher:
        isolated_candidate = True

        def __init__(self) -> None:
            self.respawned = False

        def assert_quiescent(self) -> None:
            pass

        def close(self) -> None:
            pass

        def respawn(self) -> None:
            self.respawned = True

        def __call__(self, wid):
            # Passes stress in Stage 2, then breaks stress once respawned in Stage 4!
            return "BAD" if (self.respawned and wid == "w-stress") else "OK"

        def time_batch(self, input_factory, **kwargs):
            _, ref_args = input_factory(0, 0)
            return 1.0, "cupti", 7.0, "OK", ref_args, [1.0], 7

        def time_graph(self, args, **kwargs):
            return 1.0, "OK"

    rows = common.run_benchmark(
        name="op",
        workloads=[
            {"suite": "official", "id": "w-off", "axes": {}, "raw": None},
            {
                "suite": "stress",
                "id": "w-stress",
                "axes": {},
                "timed": False,
                "raw": None,
            },
        ],
        make_inputs=lambda entry, device: (entry["id"],),
        baseline_fn=None,
        reference_fn=lambda wid: "OK",
        timing_baseline_fn=lambda wid: "OK",
        candidate_fn=RespawnSwitcher(),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.01,
        rtol=0.01,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )
    by_id = {r["id"]: r for r in rows}
    assert by_id["w-stress"]["passed"] is False
    assert by_id["w-stress"]["stage"] == "timing"


def test_finalize_rejects_timed_workload_missing_timing_without_failure(
    monkeypatch,
) -> None:
    """_finalize refuses to emit an all-pass result with missing timings."""
    _, _, common = _install_fake_torch(monkeypatch)
    monkeypatch.setattr(common, "capture_environment", lambda device: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)
    monkeypatch.setattr(
        common, "compare_outputs", lambda *a, **kw: (True, 0.0, 0.0, 1.0, "ok")
    )

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            return "OK"

    with pytest.raises(RuntimeError, match="incomplete benchmark result"):
        common.run_benchmark(
            name="op",
            workloads=[{"suite": "official", "id": "t0", "axes": {}, "raw": None}],
            make_inputs=lambda entry, device: (),
            baseline_fn=None,
            reference_fn=lambda: "OK",
            candidate_fn=Candidate(),
            device="cuda:0",
            warmup=0,
            iters=1,
            trials=0,
            atol=0.01,
            rtol=0.01,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )


def test_entry_refs_are_evicted_after_every_eager_check_and_stage4_row(
    monkeypatch,
) -> None:
    """Cached _evaluated_once refs are evicted after EVERY eager check (0 live during A1)."""
    _, _, common = _install_fake_torch(monkeypatch)
    monkeypatch.setattr(common, "capture_environment", lambda device: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)
    monkeypatch.setattr(
        common, "compare_outputs", lambda *a, **kw: (True, 0.0, 0.0, 1.0, "ok")
    )

    class _RefBlob:
        pass

    weak_refs: list[weakref.ref] = []
    live_during_a1: list[int] = []

    def ref_fn(_wid):
        blob = _RefBlob()
        weak_refs.append(weakref.ref(blob))
        return blob

    def time_fn(*args, **kwargs):
        gc.collect()
        live_during_a1.append(sum(r() is not None for r in weak_refs))
        return 2.0, "cupti"

    monkeypatch.setattr(common, "time_fn", time_fn)

    class Candidate:
        isolated_candidate = True

        def __call__(self, wid):
            return "OK"

        def assert_quiescent(self):
            pass

        def close(self):
            pass

        def respawn(self):
            pass

        def time_batch(self, input_factory, **kwargs):
            _, ref_args = input_factory(0, 0)
            return 1.0, "cupti", 7.0, "OK", ref_args, [1.0], 7

        def time_graph(self, args, **kwargs):
            return 1.0, "OK"

    workloads = [
        {
            "suite": "stress",
            "id": "u0",
            "axes": {},
            "timed": False,
            "deterministic_inputs": True,
            "raw": None,
        },
        {
            "suite": "official",
            "id": "t0",
            "axes": {},
            "deterministic_inputs": True,
            "raw": None,
        },
        {
            "suite": "official",
            "id": "t1",
            "axes": {},
            "deterministic_inputs": True,
            "raw": None,
        },
    ]
    common.run_benchmark(
        name="op",
        workloads=workloads,
        make_inputs=lambda entry, device: (entry["id"],),
        baseline_fn=None,
        reference_fn=ref_fn,
        timing_baseline_fn=lambda wid: "OK",
        candidate_fn=Candidate(),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.01,
        rtol=0.01,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )
    # First 2 time_fn calls are the A1 pre-baselines: 0 cached refs must be alive!
    assert live_during_a1[:2] == [0, 0]
    gc.collect()
    assert all(ref() is None for ref in weak_refs)


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize("cheat_phase", ["eager", "rebind"])
def test_separate_eager_and_rebind_inplace_mutation_cannot_fool_verifier(
    monkeypatch, cheat_phase: str, graph: bool
) -> None:
    """Both timing modes must check fresh inputs before and after timing."""
    _, verify, common = _install_fake_torch(monkeypatch)
    monkeypatch.setattr(common, "_timed_verification_index", lambda *a: 2)

    verifier = verify.per_output(
        {
            "indices": verify.topk(
                min_recall=1.0,
                ordered=True,
                require_unique=True,
                tie_scores_input="scores",
            )
        }
    )

    live_inputs: list[weakref.ref] = []
    graph_calls = 0

    def make_inputs(entry, device):
        scores = _FakeTensor([[10.0, 5.0, 1.0, 0.0]], dtype="float32")
        live_inputs.append(weakref.ref(scores))
        return (scores,)

    def reference(scores):
        return _FakeTensor([[0, 1]], dtype="int64")

    class PhaseCheater:
        def __call__(self, scores):
            nonlocal graph_calls
            assert not graph and cheat_phase == "rebind"
            graph_calls += 1
            scores.fill_(0.0)
            return _FakeTensor([[2, 3]], dtype="int64")

        def time_batch(self, input_factory, *, warmup, iters, capture_index):
            selected_out = None
            selected_ref = None
            call_count = 6 + warmup + iters
            for call_index in range(call_count):
                timed_index = call_index - 6 - warmup
                if not 0 <= timed_index < iters:
                    timed_index = None
                cand_args, ref_args = input_factory(call_index, timed_index)
                if cheat_phase == "eager":
                    cand_args[0].fill_(0.0)
                if timed_index == capture_index:
                    selected_out = (
                        _FakeTensor([[2, 3]], dtype="int64")
                        if cheat_phase == "eager"
                        else _FakeTensor([[0, 1]], dtype="int64")
                    )
                    selected_ref = ref_args
            return (
                1.0,
                "cupti",
                float(call_count),
                selected_out,
                selected_ref,
                [1.0] * iters,
                call_count,
            )

        def time_graph(
            self,
            args,
            *,
            warmup,
            iters,
            rebind_args,
            keep_busy,
            refresh=(),
        ):
            nonlocal graph_calls
            assert graph
            graph_calls += 1
            if cheat_phase == "rebind":
                args[0].fill_(0.0)
                rebind_args[0].fill_(0.0)
                return 1.0, _FakeTensor([[2, 3]], dtype="int64")
            return 1.0, _FakeTensor([[0, 1]], dtype="int64")

    _, _, check = common._time_isolated_candidate(
        name="op",
        workload_id="w0",
        entry={"suite": "official", "id": "w0", "axes": {}},
        trial_index=0,
        make_inputs=make_inputs,
        candidate_fn=PhaseCheater(),
        use_cuda_graph=graph,
        correctness_fn=reference,
        device="cuda:0",
        warmup=0,
        iters=5,
        atol=0.01,
        rtol=0.01,
        required_matched_ratio=None,
        verifier=verifier,
        input_names=("scores",),
        placements=4,
    )
    assert check[0] is False
    assert check[4] == "numerical mismatch [indices]"
    # Minor: on rebind failure at placement 0, stop immediately instead of running placements 1..3!
    if cheat_phase == "rebind":
        assert graph_calls == 1
    else:
        assert graph_calls == 0

    gc.collect()
    assert all(r() is None for r in live_inputs)


# ----------------------------------------- Stage-aware feedback rendering


def test_feedback_renders_public_stage_and_hides_private_count() -> None:
    def _rep(workloads):
        return build_report(
            submission_id="sub-fb",
            kernel="kda_forward",
            created_at_utc="2026-11-29T12:00:00Z",
            provenance=Provenance(
                benchmarks_sha="a" * 40,
                artifact_digest="b" * 64,
                judge_image_digest="sha256:" + "c" * 64,
                gpu_model="NVIDIA B300",
                driver_version="580",
                cuda_version="13.2",
            ),
            workloads=workloads,
            source="authoritative",
        )

    ref = LedgerRef("ledger.csv", 1, "pw/sub-fb.csv")

    # Public + holdout failure (no hidden=True failure) keeps count and shows public stage.
    fb_pub = render_feedback(
        _rep(
            (
                WorkloadResult(
                    "h64-fixed",
                    "large",
                    False,
                    "incorrect",
                    None,
                    "numerical mismatch [final_state]",
                    stage="smoke",
                ),
                WorkloadResult(
                    "holdout",
                    "large",
                    False,
                    "incorrect",
                    None,
                    "numerical mismatch",
                    stage="private",
                ),
            )
        ),
        ref,
    )
    assert "(0/2 workloads passed)" in fb_pub
    assert "  [smoke] h64-fixed: numerical mismatch [final_state]" in fb_pub
    assert "  holdout: numerical mismatch" in fb_pub
    assert "[private]" not in fb_pub

    # Hidden failure omits (passed/total workloads passed) so header never leaks
    # which hidden row failed first.
    fb_hidden = render_feedback(
        _rep(
            (
                WorkloadResult("pub-0", "large", True, "candidate_only", None, "ok"),
                WorkloadResult(
                    "secret-row",
                    "large",
                    False,
                    "incorrect",
                    None,
                    "secret detail",
                    hidden=True,
                    stage="private",
                ),
            )
        ),
        ref,
    )
    assert "workloads passed" not in fb_hidden
    assert "  a judge-only workload: incorrect" in fb_hidden
    assert "secret-row" not in fb_hidden and "secret detail" not in fb_hidden


# ----------------------------------------- Trace judge extensions


def test_trace_judge_verifier_opt_in_and_fail_closed_policies(
    monkeypatch, tmp_path: Path
) -> None:
    _, verify, common = _install_fake_torch(monkeypatch)
    trace_judge = importlib.import_module("kda.harness.trace_judge")

    definition = {
        "outputs": {"values": {}, "indices": {}},
        "acceptance": {
            "outputs": {
                "values": {"class": "near_exact"},
                "indices": {"class": "exact"},
            }
        },
    }
    # definition["acceptance"] is NOT activated implicitly without opt-in!
    plain_config = {
        "name": "demo_trace",
        "tolerance": {"atol": 0.01, "rtol": 0.01},
    }
    assert trace_judge._build_trace_verifier(definition, plain_config, tmp_path) is None

    with pytest.raises(ValueError, match="unknown keys"):
        verify.check_from_spec({"kind": "exact"})
    with pytest.raises(ValueError, match="unknown outputs"):
        verify.verifier_from_spec(["y"], {"other": {"class": "exact"}})

    # Explicit opt-in via use_definition_acceptance=True activates it cleanly.
    opt_in = trace_judge._build_trace_verifier(
        definition, {**plain_config, "use_definition_acceptance": True}, tmp_path
    )
    assert isinstance(opt_in.outputs["values"], verify.NearExactCheck)
    assert isinstance(opt_in.outputs["indices"], verify.ExactCheck)

    # An output naming no class is an allclose at the trace's tolerance, never a
    # near_exact; with no tolerance either, it is an error.
    unnamed = {**definition, "acceptance": {"outputs": {"values": {"atol": 0.04}}}}
    tolerance = {"tolerance": {"atol": 0.02, "rtol": 0.03}}
    classless = trace_judge._build_trace_verifier(
        unnamed,
        {**plain_config, **tolerance, "use_definition_acceptance": True},
        tmp_path,
    )
    assert classless.outputs["values"] == verify.allclose(atol=0.04, rtol=0.03)
    unnamed = {**definition, "acceptance": {"outputs": {"values": {}}}}
    with pytest.raises(ValueError, match="values: no acceptance class and no tol"):
        trace_judge._build_trace_verifier(
            unnamed, {"name": "demo_trace", "use_definition_acceptance": True}, tmp_path
        )

    # Declarative outputs config with default fallback from tolerance.
    config = {
        "name": "demo_trace",
        "tolerance": {"atol": 0.01, "rtol": 0.01},
        "outputs": {
            "indices": {"class": "topk", "min_recall": 0.99},
        },
    }
    v = trace_judge._build_trace_verifier(definition, config, tmp_path)
    assert isinstance(v.outputs["values"], verify.AllCloseCheck)
    assert v.outputs["values"].scale_atol_by_rms is True
    assert isinstance(v.outputs["indices"], verify.TopKCheck)
    assert "values" in v.default_outputs
    assert "indices" not in v.default_outputs

    # Custom verify.py hook overrides declarative config cleanly.
    (tmp_path / "verify.py").write_text(
        "from kda.harness.verify import exact, per_output\n"
        "def build_verifier(definition, config):\n"
        "    return per_output({'values': exact(), 'indices': exact()})\n",
        encoding="utf-8",
    )
    v_custom = trace_judge._build_trace_verifier(
        definition, {**config, "verify": "verify.py"}, tmp_path
    )
    assert isinstance(v_custom.outputs["values"], verify.ExactCheck)
    assert isinstance(v_custom.outputs["indices"], verify.ExactCheck)

    # _entry_from_row preserves raw when generated row declares inputs, and keeps None otherwise.
    entry_with_inputs = common._entry_from_row(
        {
            "suite": "stress",
            "generated": True,
            "timed": False,
            "tolerance": {"atol": 0.1},
            "workload": {
                "uuid": "abcdef1234",
                "axes": {"M": 17},
                "inputs": {"x": {"type": "random", "dist": "heavy_normal"}},
            },
        }
    )
    assert entry_with_inputs["suite"] == "stress"
    assert entry_with_inputs["timed"] is False
    assert entry_with_inputs["atol"] == 0.1
    assert entry_with_inputs["raw"] is not None

    entry_empty_inputs = common._entry_from_row(
        {
            "generated": True,
            "workload": {"uuid": "gen-1", "axes": {"M": 17}, "inputs": {}},
        }
    )
    assert entry_empty_inputs["raw"] is None


def test_trace_judge_main_fail_closed_and_row_tolerance_precedence(
    monkeypatch, tmp_path: Path
) -> None:
    """Row tolerance takes priority. Missing members or tolerances fail closed."""
    _install_fake_torch(monkeypatch)
    trace_judge = importlib.import_module("kda.harness.trace_judge")

    (tmp_path / "definition.json").write_text(
        json.dumps(
            {
                "name": "op",
                "axes": {"M": {"type": "var"}},
                "inputs": {"x": {"shape": ["M"], "dtype": "float32"}},
                "outputs": {"y": {"shape": ["M"], "dtype": "float32"}},
                "reference": "def run(x):\n    return x\n",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "baseline.py").write_text(
        "def run(x):\n    return x\n", encoding="utf-8"
    )
    (tmp_path / "cand.py").write_text("def run(x):\n    return x\n", encoding="utf-8")
    (tmp_path / "task.toml").write_text(
        "[size_policy]\nall_large = true\n", encoding="utf-8"
    )

    monkeypatch.setattr(trace_judge, "choose_device", lambda _: "cuda:0")
    monkeypatch.setattr(trace_judge, "load_candidate", lambda *a, **k: object())
    captured_entries: list[dict] = []
    captured_calls: list[dict] = []
    monkeypatch.setattr(
        trace_judge,
        "run_benchmark",
        lambda **kw: (
            captured_entries.extend(kw["workloads"]),
            captured_calls.append(kw),
        ),
    )

    # Case 1: missing tolerance without outputs/verify/members raises ValueError.
    (tmp_path / "workloads.jsonl").write_text(
        json.dumps({"workload": {"uuid": "u1", "axes": {"M": 4}, "inputs": {}}}) + "\n",
        encoding="utf-8",
    )
    cfg_no_tol = {
        "name": "op",
        "definition": "definition.json",
        "workloads": ["workloads.jsonl"],
        "baseline": {"module": "baseline.py"},
        "group_axis": "M",
        "timing": {"warmup": 1, "iters": 1, "trials": 1},
    }
    (tmp_path / "trace.json").write_text(json.dumps(cfg_no_tol), encoding="utf-8")
    with pytest.raises(ValueError, match="tolerance"):
        trace_judge.main(
            [
                "--config",
                str(tmp_path / "trace.json"),
                "--candidate",
                str(tmp_path / "cand.py"),
            ]
        )

    # Case 2: members configured + timed row missing source_definition raises ValueError.
    cfg_members = {
        **cfg_no_tol,
        "members": {"m1": {"tolerance": {"atol": 0.005, "rtol": 0.01}}},
    }
    (tmp_path / "trace.json").write_text(json.dumps(cfg_members), encoding="utf-8")
    with pytest.raises(ValueError, match="source_definition"):
        trace_judge.main(
            [
                "--config",
                str(tmp_path / "trace.json"),
                "--candidate",
                str(tmp_path / "cand.py"),
            ]
        )

    # Case 3: row-level tolerance overrides member tolerance, and untimed
    # synthetic stress rows without source_definition are allowed with their own tolerance.
    rows = [
        {
            "source_definition": "m1",
            "tolerance": {"atol": 0.05},
            "workload": {"uuid": "u1", "axes": {"M": 4}, "inputs": {}},
        },
        {
            "suite": "stress",
            "timed": False,
            "tolerance": {"atol": 0.2, "rtol": 0.1},
            "workload": {"uuid": "s1", "axes": {"M": 5}, "inputs": {}},
        },
    ]
    (tmp_path / "workloads.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    trace_judge.main(
        [
            "--config",
            str(tmp_path / "trace.json"),
            "--candidate",
            str(tmp_path / "cand.py"),
        ]
    )
    assert len(captured_entries) == 2
    assert (
        captured_entries[0]["atol"] == 0.05
    )  # row tolerance preserved over member 0.005!
    assert captured_entries[0]["rtol"] == 0.01  # member rtol inherited
    assert captured_entries[1]["timed"] is False
    assert captured_entries[1]["atol"] == 0.2

    # A member without a scale override inherits the trace's fixed absolute term.
    cfg_fixed = {
        **cfg_members,
        "tolerance": {"atol": 1e-3, "rtol": 1e-3, "scale_atol_by_rms": False},
    }
    (tmp_path / "trace.json").write_text(json.dumps(cfg_fixed), encoding="utf-8")
    trace_judge.main(
        [
            "--config",
            str(tmp_path / "trace.json"),
            "--candidate",
            str(tmp_path / "cand.py"),
        ]
    )
    assert captured_calls[-1]["scale_atol_by_rms"] is False
    assert "scale_atol_by_rms" not in captured_calls[-1]["workloads"][0]

    # Case 4: partial or unknown tolerance keys fail closed, and valid
    # max_rel_l2 / scale_atol_by_rms keys are forwarded to run_benchmark!
    for bad_tol in (
        {"atol": 1e-6, "rtoll": 1e-6},
        {"atol": 1e-6, "rtol": 1e-6, "bogus": 1},
        {"atol": 1e-6},
    ):
        (tmp_path / "trace.json").write_text(
            json.dumps({**cfg_no_tol, "tolerance": bad_tol}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="tolerance"):
            trace_judge.main(
                [
                    "--config",
                    str(tmp_path / "trace.json"),
                    "--candidate",
                    str(tmp_path / "cand.py"),
                ]
            )

    captured_calls.clear()
    (tmp_path / "workloads.jsonl").write_text(
        json.dumps({"workload": {"uuid": "u1", "axes": {"M": 4}, "inputs": {}}}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "trace.json").write_text(
        json.dumps(
            {
                **cfg_no_tol,
                "tolerance": {
                    "atol": 0.05,
                    "rtol": 0.02,
                    "max_rel_l2": 0.05,
                    "scale_atol_by_rms": True,
                },
            }
        ),
        encoding="utf-8",
    )
    trace_judge.main(
        [
            "--config",
            str(tmp_path / "trace.json"),
            "--candidate",
            str(tmp_path / "cand.py"),
        ]
    )
    assert captured_calls[-1]["max_rel_l2"] == pytest.approx(0.05)
    assert captured_calls[-1]["scale_atol_by_rms"] is True

    # Entry-level scale_atol_by_rms is also honored in make_verify_fn!
    verify_mod = importlib.import_module("kda.harness.verify")
    seen_scale: list[bool] = []
    vf = verify_mod.make_verify_fn(
        compare_outputs_fn=lambda *args: (
            seen_scale.append(args[6]) or (True, 0.0, 0.0, 1.0, "ok")
        ),
        scale_atol_by_rms=False,
    )
    vf("g", "r", entry={"scale_atol_by_rms": True})
    assert seen_scale == [True]

    # Untimed row missing rtol when top-level tolerance is absent also fails closed!
    (tmp_path / "trace.json").write_text(json.dumps(cfg_members), encoding="utf-8")
    (tmp_path / "workloads.jsonl").write_text(
        json.dumps(
            {
                "suite": "stress",
                "timed": False,
                "tolerance": {"atol": 0.2},
                "workload": {"uuid": "s2", "axes": {"M": 5}, "inputs": {}},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="atol.*rtol"):
        trace_judge.main(
            [
                "--config",
                str(tmp_path / "trace.json"),
                "--candidate",
                str(tmp_path / "cand.py"),
            ]
        )


# ----------------------------------------- Minimal runnable example task


def test_minimal_example_task_discovers_stages_and_strips_holdout(
    tmp_path: Path,
) -> None:
    # Default catalog keeps strictly the 8 built-in core tasks.
    builtin = discover_tasks()
    assert "score_topk_selector" not in builtin.all()

    # External discovery via --tasks-dir finds the example cleanly.
    catalog = discover_tasks([EXAMPLE_ROOT])
    spec = catalog.get("score_topk_selector")
    assert spec.eval.runner == "script"
    assert spec.eval.entry == "eval.py"
    assert spec.size_policy.classify({"num_rows": 32}) == "small"
    assert spec.size_policy.classify({"num_rows": 256}) == "large"

    # All Python files in the example parse cleanly.
    for py_file in (
        spec.task_dir / "baseline.py",
        spec.task_dir / "eval.py",
        spec.task_dir / "holdout.py",
    ):
        ast.parse(py_file.read_bytes(), filename=str(py_file))

    # Staging an agent workspace strips judge-only holdout.py and TASK.md.
    Task.load(spec.task_dir).setup(tmp_path)
    staged_task_dir = tmp_path / "repo" / "dataset" / "task"
    assert (staged_task_dir / "eval.py").is_file()
    assert not (staged_task_dir / "holdout.py").exists()
    assert not (staged_task_dir / "TASK.md").exists()
    assert (tmp_path / "repo" / "baseline_kernels" / "score_topk_selector.py").is_file()


# ----------------------------------------- Real PyTorch integration tests


def _ensure_real_torch_harness(real_torch) -> None:
    """Drop any stale fake-torch harness submodule before running real-torch tests."""
    for name in ("verify", "pipeline", "bench_common", "acceptance", "trace_judge"):
        fq = f"kda.harness.{name}"
        mod = sys.modules.get(fq) or harness_pkg.__dict__.get(name)
        if mod is not None and getattr(mod, "torch", real_torch) is not real_torch:
            sys.modules.pop(fq, None)
            harness_pkg.__dict__.pop(name, None)


def test_real_torch_verifiers_and_topk_performance() -> None:
    torch = pytest.importorskip("torch")
    _ensure_real_torch_harness(torch)
    from kda.harness import verify

    # Vectorized TopKCheck on realistic shape (256 x 4096, k=64) with ties.
    gen = torch.Generator().manual_seed(0)
    scores = torch.round(torch.randn((256, 4096), generator=gen) * 4.0) / 4.0
    ref_vals, ref_idx = torch.topk(scores, k=64, dim=-1, largest=True, sorted=True)
    tk = verify.per_output(
        {
            "values": verify.allclose(atol=1e-4, rtol=1e-4, comparison="additive"),
            "indices": verify.topk(
                min_recall=1.0,
                ordered=False,
                require_unique=True,
                tie_scores_input="scores",
            ),
        }
    )
    # Reversing indices along K still matches unordered top-k cleanly on device.
    rev_idx = torch.flip(ref_idx, dims=[-1]).contiguous()
    assert (
        tk.check(
            (ref_vals, rev_idx),
            (ref_vals, ref_idx),
            inputs=(scores,),
            input_names=("scores",),
        )[0]
        is True
    )
    # Returning largest-k against smallest-k reference MUST fail!
    _, small_idx = torch.topk(scores, k=64, dim=-1, largest=False, sorted=True)
    reversed_result = tk.check(
        (ref_vals, ref_idx),
        (ref_vals, small_idx),
        inputs=(scores,),
        input_names=("scores",),
    )
    assert (
        reversed_result[0] is False
        and reversed_result[4] == "numerical mismatch [indices]"
    )

    # Partial recall (< 1.0) with two-sided tie fallback.
    partial_tk = verify.per_output(
        verify.topk(min_recall=0.75, ordered=False, tie_scores_input=0)
    )
    row_scores = torch.tensor([[10.0, 5.0, 5.0, 1.0, 0.0]])
    assert (
        partial_tk.check(
            torch.tensor([[0, 2, 3, 4]]),
            torch.tensor([[0, 1, 3, 4]]),
            inputs=(row_scores,),
        )[0]
        is True
    )
    # Replacing index 0 (score 10) with index 2 (score 5) drops recall to 0.75.
    assert (
        partial_tk.check(
            torch.tensor([[2, 1, 3, 4]]),
            torch.tensor([[0, 1, 3, 4]]),
            inputs=(row_scores,),
        )[0]
        is True
    )
    # Replacing two distinct items drops recall to 0.5 < 0.75 -> fails.
    assert (
        partial_tk.check(
            torch.tensor([[2, 4, 3, 1]])[:, :2].contiguous(),
            torch.tensor([[0, 1]]),
            inputs=(row_scores,),
        )[0]
        is False
    )

    # CustomCheck accepting 0-D bool tensor from PyTorch directly.
    c_ok = verify.per_output(verify.custom(lambda got, ref, ctx: (got >= 0).all()))
    assert c_ok.check(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0]))[0] is True
    assert c_ok.check(torch.tensor([-1.0, 2.0]), torch.tensor([1.0, 2.0]))[0] is False

    # Minor: +inf / -inf ties are consistent in ordered and unordered TopKCheck.
    inf_scores = torch.tensor([[float("inf"), 5.0, 5.0, float("-inf"), float("-inf")]])
    for ordered in (True, False):
        inf_v = verify.per_output(
            verify.topk(min_recall=1.0, ordered=ordered, tie_scores_input=0)
        )
        # Legitimate tie beside +inf passes.
        assert (
            inf_v.check(
                torch.tensor([[0, 2]]), torch.tensor([[0, 1]]), inputs=(inf_scores,)
            )[0]
            is True
        )
        # -inf tie matches in both ordered and unordered modes.
        assert (
            inf_v.check(
                torch.tensor([[4, 3]]), torch.tensor([[3, 4]]), inputs=(inf_scores,)
            )[0]
            is True
        )

    # Minor: 1e20 norm overflow falls back to float64 cleanly (zeros still degenerate).
    huge_ref = torch.full((64,), 1e20, dtype=torch.float32)
    huge_zero = torch.zeros_like(huge_ref)
    assert (
        verify.per_output(verify.allclose(scale_atol_by_rms=True)).check(
            huge_zero, huge_ref
        )[4]
        == "degenerate output"
    )
    assert (
        verify.per_output(verify.allclose(scale_atol_by_rms=True)).check(
            huge_ref.clone(), huge_ref
        )[0]
        is True
    )

    # Minor: valid_last combined with floor_from and bounded slices cleanly.
    v_last = verify.verifier_from_spec(
        ["mean", "rstd", "err"],
        {
            "mean": {
                "class": "fp32_rel",
                "rtol": 1e-5,
                "floor_from": "inv:rstd",
                "valid_last": "n",
            },
            "rstd": {"class": "exact", "valid_last": "n"},
            "err": {"class": "bounded", "valid_last": "n"},
        },
    )
    mean_r = torch.ones(8)
    rstd_r = torch.ones(8)
    err_r = torch.ones(8)
    mean_g = mean_r.clone()
    mean_g[5:] = 999.0  # past valid_last=5
    err_g = err_r.clone()
    err_g[5:] = 999.0
    assert (
        v_last.check(
            (mean_g, rstd_r.clone(), err_g),
            (mean_r, rstd_r, err_r, {"n": 5, "bound": {"err": torch.full((8,), 0.01)}}),
        )[0]
        is True
    )

    # Non-blocking: float64 recall rejects 1 wrong index in 2^21 rows (float32 would round to 1.0),
    # and exact fractional recall (0.8 across 7 rows) passes despite fp64 representation rounding.
    big_ref = torch.zeros((1 << 21, 1), dtype=torch.int64)
    big_got = big_ref.clone()
    big_got[0, 0] = 1
    assert (
        verify.per_output(verify.topk(min_recall=1.0)).check(big_got, big_ref)[0]
        is False
    )

    # 7 rows with k=5: 5 rows get 5/5=1.0, 1 row gets 3/5=0.6, 1 row gets 0/5=0.0 -> mean 5.6/7 = 0.8.
    seven_ref = (
        torch.arange(5, dtype=torch.int64).unsqueeze(0).repeat(7, 1).contiguous()
    )
    seven_got = seven_ref.clone()
    seven_got[5, 3:] = torch.tensor([9, 10])
    seven_got[6, :] = torch.tensor([9, 10, 11, 12, 13])
    assert (
        verify.per_output(verify.topk(min_recall=0.8)).check(seven_got, seven_ref)[0]
        is True
    )

    # Non-blocking: int64 scores above 2^24 are not narrowed to float32 (no false ties).
    int_scores = torch.tensor([[1 << 25, (1 << 25) + 1]], dtype=torch.int64)
    assert (
        verify.per_output(
            verify.topk(min_recall=1.0, tie_scores_input=0, tie_rtol=0.0)
        ).check(
            torch.tensor([[0]], dtype=torch.int64),
            torch.tensor([[1]], dtype=torch.int64),
            inputs=(int_scores,),
        )[0]
        is False
    )


def test_a_bit_identical_output_is_fully_identical_where_a_float32_mean_is_not(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    _ensure_real_torch_harness(torch)
    from kda.harness import verify

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # A float32 mean as CUDA reduces it: the float32 sum times a float32 1/n.
        monkeypatch.setattr(
            torch.Tensor,
            "mean",
            lambda t: t.sum() * torch.tensor(1 / t.numel(), dtype=t.dtype),
        )
    out = torch.ones(10_000_001, dtype=torch.bfloat16, device=device)
    all_true = torch.ones(out.shape, dtype=torch.bool, device=device)
    if all_true.float().mean().item() == 1.0:
        pytest.skip("the float32 mean of these ones is exact here: nothing to show")

    check = verify.per_output(verify.near_exact(min_identical=1.0))
    ok, _, _, matched, note = check.check(out, out.clone())
    assert (ok, matched, note) == (True, 1.0, "ok")


def test_stage0_suppresses_syntax_warning_flood(tmp_path: Path) -> None:
    """Minor: SyntaxWarning flood must not bloat the host daemon."""
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution" / "warn.py").write_text(
        "x = " + " + ".join(["'\\d'"] * 2000) + "\n", encoding="utf-8"
    )
    validate_python_syntax(tmp_path, ["solution/warn.py"])


def test_real_worker_respawn_warms_lazy_jit_and_catches_forks(
    monkeypatch, tmp_path: Path
) -> None:
    """Real spawned CandidateWorker tests for lazy-JIT respawn and forks."""
    import time

    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    _ensure_real_torch_harness(torch)
    from kda.harness import bench_common as common
    from kda.harness.candidate_worker import CandidateWorker, CandidateWorkerError

    device = torch.device("cpu")
    monkeypatch.setattr(common, "capture_environment", lambda _dev: {})
    monkeypatch.setattr(common, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(common, "_emit_output_jsonl", lambda name, rows: None)
    monkeypatch.setattr(common.torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(common, "time_fn", lambda *a, **kw: (2.0, "cupti"))

    # 1. Candidate that sleeps 0.7s on first call per process (lazy JIT > 500ms bound).
    jit_path = tmp_path / "jit_kernel.py"
    jit_path.write_text(
        "import time\n"
        "_compiled = set()\n"
        "def run(x):\n"
        "    if x.shape not in _compiled:\n"
        "        time.sleep(0.7)\n"
        "        _compiled.add(x.shape)\n"
        "    return x.clone()\n",
        encoding="utf-8",
    )
    worker = CandidateWorker(jit_path, "test_jit_cand", device)
    initial_pid = worker._process.pid
    seen_pids: list[int] = []

    def fake_time_batch(input_factory, *, warmup, iters, capture_index):
        seen_pids.append(worker._process.pid)
        t0 = time.monotonic()
        selected_out = None
        selected_ref = None
        call_count = 6 + warmup + iters
        for call_index in range(call_count):
            timed_index = call_index - 6 - warmup
            if not 0 <= timed_index < iters:
                timed_index = None
            cand_args, ref_args = input_factory(call_index, timed_index)
            out = worker(*cand_args)
            if timed_index == capture_index:
                selected_out = out
                selected_ref = ref_args
        wall_ms = (time.monotonic() - t0) * 1000.0
        return (
            1.0,
            "cupti",
            wall_ms,
            selected_out,
            selected_ref,
            [1.0] * iters,
            call_count,
        )

    def fake_time_graph(args, *, warmup, iters, rebind_args, keep_busy, refresh=()):
        return 1.0, worker(*rebind_args)

    monkeypatch.setattr(worker, "time_batch", fake_time_batch)
    monkeypatch.setattr(worker, "time_graph", fake_time_graph)
    try:
        rows = common.run_benchmark(
            name="jit_op",
            workloads=[
                {"suite": "official", "id": "w0", "axes": {"n": 4}, "raw": None}
            ],
            make_inputs=lambda entry, dev: (torch.ones(4, device=dev),),
            baseline_fn=None,
            reference_fn=lambda x: x.clone(),
            timing_baseline_fn=lambda x: x.clone(),
            candidate_fn=worker,
            device=device,
            warmup=0,
            iters=1,
            trials=1,
            atol=1e-4,
            rtol=1e-4,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )
        assert rows[0]["passed"] is True
        # Confirm worker really respawned to a brand-new PID and still passed wall-clock bound!
        assert seen_pids and seen_pids[0] != initial_pid
    finally:
        worker.close()

    # 2. Single-fork, double-fork (daemonized), and shutdown-fork orphans are all caught!
    for kind, body in (
        (
            "single_fork",
            (
                "import os, time\n"
                "def run(x):\n"
                "    if os.fork() == 0:\n"
                "        time.sleep(10)\n"
                "        os._exit(0)\n"
                "    return x.clone()\n"
            ),
        ),
        (
            "double_fork",
            (
                "import os, time\n"
                "def run(x):\n"
                "    pid = os.fork()\n"
                "    if pid == 0:\n"
                "        os.setsid()\n"
                "        if os.fork() == 0:\n"
                "            time.sleep(10)\n"
                "            os._exit(0)\n"
                "        os._exit(0)\n"
                "    os.waitpid(pid, 0)\n"
                "    return x.clone()\n"
            ),
        ),
    ):
        fork_path = tmp_path / f"{kind}.py"
        fork_path.write_text(body, encoding="utf-8")
        fw = CandidateWorker(fork_path, f"test_{kind}", device)
        try:
            with pytest.raises(CandidateWorkerError, match="created child processes"):
                fw(torch.ones(4, device=device))
            # Stray orphan was killed by assert_quiescent, so a follow-up check is clean.
            fw.close()
            fw.assert_quiescent()
        finally:
            fw.close()

    # 3. Fork inside atexit during close() is caught BEFORE A1 baselines run!
    atexit_path = tmp_path / "atexit_fork.py"
    atexit_path.write_text(
        "import atexit, os, time\n"
        "def _spawn():\n"
        "    if os.fork() == 0:\n"
        "        time.sleep(10)\n"
        "        os._exit(0)\n"
        "atexit.register(_spawn)\n"
        "def run(x):\n"
        "    return x.clone()\n",
        encoding="utf-8",
    )
    a1_calls = 0

    def counting_time_fn(*args, **kwargs):
        nonlocal a1_calls
        a1_calls += 1
        return 2.0, "cupti"

    monkeypatch.setattr(common, "time_fn", counting_time_fn)
    aw = CandidateWorker(atexit_path, "test_atexit_fork", device)
    try:
        rows = common.run_benchmark(
            name="fork_op",
            workloads=[
                {"suite": "official", "id": "w0", "axes": {"n": 4}, "raw": None}
            ],
            make_inputs=lambda entry, dev: (torch.ones(4, device=dev),),
            baseline_fn=None,
            reference_fn=lambda x: x.clone(),
            timing_baseline_fn=lambda x: x.clone(),
            candidate_fn=aw,
            device=device,
            warmup=0,
            iters=1,
            trials=1,
            atol=1e-4,
            rtol=1e-4,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )
        assert a1_calls == 0
        assert rows[0]["passed"] is False
        assert "created child processes" in rows[0]["note"]
        aw.assert_quiescent()
    finally:
        aw.close()

    # 4. A rapid chain-fork-and-exit orphan (each generation forks its
    # successor and exits immediately, evading live /proc scans) is caught via
    # new direct zombie children in assert_quiescent() before candidate timing!
    loop_stop = tmp_path / "stop_loop"
    loop_path = tmp_path / "fork_exit_loop.py"
    loop_path.write_text(
        "import atexit, os, time\n"
        f"_STOP = {str(loop_stop)!r}\n"
        "def _chain(depth):\n"
        "    if depth <= 0 or os.path.exists(_STOP):\n"
        "        os._exit(0)\n"
        "    time.sleep(0.004)\n"
        "    if os.fork() == 0:\n"
        "        _chain(depth - 1)\n"
        "    os._exit(0)\n"
        "def _launch():\n"
        "    if os.fork() == 0:\n"
        "        os.setsid()\n"
        "        _chain(1000)\n"
        "atexit.register(_launch)\n"
        "def run(x):\n"
        "    return x.clone()\n",
        encoding="utf-8",
    )

    def slow_a1(*args, **kwargs):
        time.sleep(0.15)
        return 2.0, "cupti"

    monkeypatch.setattr(common, "time_fn", slow_a1)
    lw = CandidateWorker(loop_path, "test_fork_loop", device)
    try:
        rows = common.run_benchmark(
            name="loop_op",
            workloads=[
                {"suite": "official", "id": "w0", "axes": {"n": 4}, "raw": None}
            ],
            make_inputs=lambda entry, dev: (torch.ones(4, device=dev),),
            baseline_fn=None,
            reference_fn=lambda x: x.clone(),
            timing_baseline_fn=lambda x: x.clone(),
            candidate_fn=lw,
            device=device,
            warmup=0,
            iters=1,
            trials=1,
            atol=1e-4,
            rtol=1e-4,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )
        assert rows[0]["passed"] is False
        assert "created child processes" in rows[0]["note"]
    finally:
        loop_stop.write_text("stop", encoding="utf-8")
        lw.close()

    # 5. Zombie thread-group leader (main thread calls SYS_exit while a sibling
    # thread keeps running: /proc/<pid>/status shows State: Z with Threads: 2).
    import platform

    sys_exit_nr = {"x86_64": 60, "aarch64": 93}.get(platform.machine())
    if sys_exit_nr is not None:
        leader_path = tmp_path / "leader_exit.py"
        leader_path.write_text(
            "import ctypes, os, threading, time\n"
            "def run(x):\n"
            "    if os.fork() == 0:\n"
            "        os.setsid()\n"
            "        ready = threading.Event()\n"
            "        def _burn():\n"
            "            ready.set()\n"
            "            time.sleep(10)\n"
            "        threading.Thread(target=_burn, daemon=False).start()\n"
            "        ready.wait()\n"
            f"        ctypes.CDLL(None).syscall({sys_exit_nr}, 0)\n"
            "    time.sleep(0.05)\n"
            "    return x.clone()\n",
            encoding="utf-8",
        )
        lead_w = CandidateWorker(leader_path, "test_leader_exit", device)
        try:
            with pytest.raises(CandidateWorkerError, match="created child processes"):
                lead_w(torch.ones(4, device=device))
            lead_w.close()
            lead_w.assert_quiescent()
        finally:
            lead_w.close()


def test_real_torch_example_task_baseline_holdout_and_mutants(monkeypatch) -> None:
    """End-to-end CPU PyTorch verification of examples/custom_task_example."""
    torch = pytest.importorskip("torch")
    _ensure_real_torch_harness(torch)
    from kda.harness import accuracy
    from kda.harness import bench_common as common

    task_dir = EXAMPLE_ROOT / "score_topk_selector"
    eval_spec = importlib.util.spec_from_file_location(
        "_example_score_topk_eval", task_dir / "eval.py"
    )
    assert eval_spec is not None and eval_spec.loader is not None
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)

    holdout_spec = importlib.util.spec_from_file_location(
        "_example_score_topk_holdout", task_dir / "holdout.py"
    )
    assert holdout_spec is not None and holdout_spec.loader is not None
    holdout_mod = importlib.util.module_from_spec(holdout_spec)
    holdout_spec.loader.exec_module(holdout_mod)

    device = torch.device("cpu")
    # 1. Baseline passes every official and synthetic stress workload!
    for entry in eval_mod.make_workloads(fast=False):
        args = tuple(eval_mod.make_inputs(entry, device))
        ref = eval_mod.reference_fn(*args)
        got = eval_mod.baseline_fn(*args)
        checks = []
        with accuracy.capture(checks, "eager"):
            ok, _, _, _, note = eval_mod.VERIFIER.check(
                got, ref, inputs=args, input_names=eval_mod.INPUT_NAMES, entry=entry
            )
        assert ok, f"baseline failed {entry['id']}: {note}"
        values, indices = checks[0]["outputs"]
        assert values["relative_l2"] <= values["limits"]["max_rel_l2"]
        assert indices["metrics"]["mean_recall"] == {"value": 1.0, "limit": 1.0}
        assert indices["metrics"]["worst_recall"]["value"] == 1.0

    # 2. Baseline passes private holdout when _BENCH_INPUT_SECRET is active!
    monkeypatch.setattr(common, "_BENCH_INPUT_SECRET", "test-secret")
    holdout_row = holdout_mod.verify_holdout(
        eval_mod.baseline_fn,
        eval_mod.reference_fn,
        eval_mod.VERIFIER,
        eval_mod.INPUT_NAMES,
        device,
    )
    assert holdout_row is not None and holdout_row["passed"] is True

    # 3. Broken mutant (duplicate indices) fails with [indices] and fails holdout!
    def dup_mutant(scores, row_scale, k):
        vals, idx = eval_mod.baseline_fn(scores, row_scale, k)
        bad_idx = idx.clone()
        bad_idx[:, 1] = bad_idx[:, 0]
        return vals, bad_idx

    first_entry = eval_mod.make_workloads(fast=True)[0]
    first_args = tuple(eval_mod.make_inputs(first_entry, device))
    checks = []
    with accuracy.capture(checks, "eager"):
        res = eval_mod.VERIFIER.check(
            dup_mutant(*first_args),
            eval_mod.reference_fn(*first_args),
            inputs=first_args,
            input_names=eval_mod.INPUT_NAMES,
        )
    assert res[0] is False and res[4] == "numerical mismatch [indices]"
    assert checks[0]["outputs"][1]["metrics"]["duplicate_indices"] == {
        "value": first_entry["axes"]["num_rows"],
        "limit": 0,
    }

    bad_holdout = holdout_mod.verify_holdout(
        dup_mutant,
        eval_mod.reference_fn,
        eval_mod.VERIFIER,
        eval_mod.INPUT_NAMES,
        device,
    )
    assert bad_holdout is not None and bad_holdout["passed"] is False


def test_entry_overrides_that_reach_no_output_are_an_error(monkeypatch) -> None:
    _, verify, _ = _install_fake_torch(monkeypatch)
    loose = {"atol": 0.5, "max_rel_l2": 0.15}
    named = verify.per_output({"out": verify.allclose(atol=1e-2, rtol=1e-2)})
    with pytest.raises(ValueError, match="reach no output"):
        named.with_overrides(loose)
    positional = verify.per_output([verify.allclose(atol=1e-2, rtol=1e-2)])
    with pytest.raises(ValueError, match="reach no output"):
        positional.with_overrides(loose)
    inherited = verify.per_output(
        {"out": verify.allclose(atol=1e-2, rtol=1e-2)}, inherit_entry_overrides=True
    )
    assert inherited.with_overrides(loose).outputs["out"].atol == 0.5
    assert (
        named.with_overrides({"outputs": {"out": {"atol": 0.5}}}).outputs["out"].atol
        == 0.5
    )
