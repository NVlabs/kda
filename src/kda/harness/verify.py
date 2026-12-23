# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-output tensor verification layer shared by script and trace tasks.

Every output passes the shared structural guard first (tensor type, shape,
dtype, device, strided layout; views are fine; a floating output is NaN or
infinite exactly where the reference is, and its errors are measured on the
finite elements), then runs its configured verifier:

* ``allclose`` (default numeric): elementwise abs/rel tolerance (``additive`` or
  ``absolute_or_relative``), optional RMS-scaled ``atol``, ``max_rel_l2``
  degeneracy guard, and ``required_matched_ratio``. Non-floating (integer/bool)
  tensors automatically require exact equality.
* ``exact``: element-wise equality (``torch.equal``; fp8 compared by raw bytes)
  — for sorting, integer indices, masks, and deterministic ops.
* ``near_exact``: bf16 ULP distance + minimum bit-identical ratio with
  near-zero cancellation partition.
* ``fp32_rel``: relative tolerance on fp32 outputs with optional ``floor_from``
  referencing another output, plus the rel-L2 degeneracy guard.
* ``bounded``: elementwise check against a reference-supplied bound tensor, plus
  the rel-L2 degeneracy guard.
* ``topk``: vectorized row-wise set recall/overlap (or ordered match) for top-k
  index selectors, with uniqueness enforcement and two-sided tie-aware score
  matching.
* ``custom`` / ``all_of``: task-owned Python verifier callable, standalone or
  layered on top of any built-in default verifier.

Complex multi-output kernels can assign an independent verifier to each output
tensor by name or position via :func:`per_output` or JSON config via
:func:`verifier_from_spec`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import torch

from . import accuracy

CheckResult = tuple[bool, float, float, float, str]


class VerifierError(RuntimeError):
    """Raised when a task's reference output or verifier configuration is invalid."""


# Starting tolerances for floating outputs. Tasks can override each independently.
DEFAULT_ATOL = 1e-4
DEFAULT_RTOL = 1e-3
DEFAULT_SCALE_ATOL_BY_RMS = True
# Loose elementwise tolerances can accept zeros/constants when references are small.
DEFAULT_MAX_REL_L2 = 0.25
# Perturbed graph rebind checks that replay reads fresh inputs rather than strict
# rounding precision (which the unperturbed correctness gate already enforces).
DEFAULT_REBIND_MATCHED_RATIO = 0.99

# Canonical failure labels recognized as ``status="incorrect"`` (vs runtime ``"error"``).
CORRECTNESS_FAIL_NOTES = frozenset(
    {
        "degenerate output",
        "invalid output type",
        "numerical mismatch",
        "non-finite output",
        "output is not a strided tensor",
        "wrong device",
        "wrong dtype",
        "wrong shape",
        "wrong number of outputs",
        "verification failed",
    }
)

_ALLCLOSE_OVERRIDE_KEYS = frozenset(
    {
        "atol",
        "rtol",
        "required_matched_ratio",
        "max_rel_l2",
        "scale_atol_by_rms",
        "comparison",
    }
)


def is_correctness_failure(note: str | None) -> bool:
    """Return True when ``note`` names a verification failure rather than an exception."""
    if not note:
        return False
    if note in CORRECTNESS_FAIL_NOTES:
        return True
    base = note.split(" [", 1)[0].split(": ", 1)[0]
    return base in CORRECTNESS_FAIL_NOTES


def normalize_outputs(result: Any) -> list[Any]:
    if result is None:
        return []
    if isinstance(result, torch.Tensor):
        return [result]
    if isinstance(result, (tuple, list)):
        return list(result)
    return [torch.as_tensor(result)]


def _is_floating_tensor(tensor: Any) -> bool:
    checker = getattr(tensor, "is_floating_point", None)
    if callable(checker):
        return bool(checker())
    return True


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    """Byte-sized floats compared by raw bits (fp8 has no equality kernels)."""
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is not None and tensor.dtype == fp8:
        return tensor.view(torch.uint8)
    return tensor


def _bf16_ordinal(tensor: torch.Tensor) -> torch.Tensor:
    """bf16 bits mapped to integers whose difference counts adjacent values."""
    u = tensor.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    mag = u & 0x7FFF
    return torch.where(u >= 0x8000, -mag, mag)


def _wide(tensor: torch.Tensor) -> torch.Tensor:
    """A floating tensor for arithmetic: float64 stays float64, whose finite values can
    lie beyond float32's range; every narrower format fits float32."""
    return tensor.double() if tensor.dtype == torch.float64 else tensor.float()


def _scaled_norm(tensor: torch.Tensor) -> tuple[float, float]:
    """Return the maximum magnitude and norm without squaring unscaled values."""
    scale = float(tensor.abs().max().item()) if tensor.numel() else 0.0
    norm = (
        scale * float(torch.linalg.vector_norm(tensor / scale).item()) if scale else 0.0
    )
    return scale, norm


def _check_rel_l2(
    got: torch.Tensor,
    ref: torch.Tensor,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    *,
    stats=None,
    finite=None,
) -> tuple[bool, float]:
    """Reuse the guard's scaled norms for the private error record."""
    x, y = _wide(got), _wide(ref)
    scale, ref_norm = _scaled_norm(y)
    if not scale > 0 and stats is None:
        return True, 0.0
    divisor = scale or 1.0
    diff_norm = divisor * float(torch.linalg.vector_norm((x - y) / divisor).item())
    ratio = diff_norm / ref_norm if ref_norm else (0.0 if not diff_norm else None)
    # Preserve the original guard, including its zero-reference exemption.
    passed = not scale or not (ratio > max_rel_l2)
    if stats is not None:
        count = _finite_count(ref, finite)
        stats.update(finite_count=count, ref_max_abs=scale, non_finite_mismatch=0)
        if count:
            stats.update(
                ref_rms=accuracy.number(ref_norm / math.sqrt(count)),
                rmse=accuracy.number(diff_norm / math.sqrt(count)),
                mean_error=accuracy.number(
                    float((x - y).sum(dtype=torch.float64)) / count
                ),
                relative_l2=accuracy.number(ratio) if ratio is not None else None,
            )
            if not passed:
                stats["max_abs_error"] = accuracy.number(float((x - y).abs().max()))
    return passed, ref_norm


def _non_finite_mismatch(g: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """Where ``g`` breaks the rule for NaN and infinities: non-finite where ``r`` is
    finite, or not ``r``'s own NaN or signed infinity where ``r`` is not."""
    same = (g == r) | ((g != g) & (r != r))
    return torch.where(torch.isfinite(r), ~torch.isfinite(g), ~same)


def _check_structure_and_finiteness(
    got: Any, ref: torch.Tensor, *, stats=None
) -> tuple[str | None, Any, torch.Tensor, torch.Tensor | None]:
    """Check dense metadata, then that the candidate is NaN and infinite where, and only
    where, the reference is: NaN for NaN, the same signed infinity.

    Returns ``(error, got, ref, finite)``: both tensors with those elements zeroed, and
    the mask of the reference's finite elements (``None`` when all are), so that a check
    measures and counts its errors on the finite elements only.
    """
    err = check_tensor_structure(got, ref, check_finite=False)
    if err is not None or not _is_floating_tensor(ref):
        if err and stats is not None:
            stats["unavailable"] = err
        return err, got, ref, None
    g, r = _wide(got), _wide(ref)
    finite = torch.isfinite(r)

    def failure(note):
        if stats is not None:
            stats["non_finite_mismatch"] = int(_non_finite_mismatch(g, r).sum())
        return note, got, ref, None

    if bool(finite.all().item()):
        ok = bool(torch.isfinite(g).all().item())
        return (None, got, ref, None) if ok else failure("non-finite output")
    if not bool((torch.isfinite(g) | ~finite).all().item()):
        return failure("non-finite output")
    if bool(_non_finite_mismatch(g, r).any().item()):
        return failure("numerical mismatch")
    return (
        None,
        torch.where(finite, got, 0.0),
        torch.where(finite, ref, 0.0),
        finite,
    )


def check_tensor_structure(
    got: Any, ref: torch.Tensor, *, check_finite: bool = True
) -> str | None:
    """Shared structural guard for one candidate output tensor.

    Returns ``None`` on success, or a canonical failure label from
    :data:`CORRECTNESS_FAIL_NOTES`.
    """
    if not isinstance(got, torch.Tensor):
        return "invalid output type"
    if tuple(got.shape) != tuple(ref.shape):
        return "wrong shape"
    if got.dtype != ref.dtype:
        return "wrong dtype"
    if got.device != ref.device:
        return "wrong device"
    if got.layout != torch.strided:
        return "output is not a strided tensor"
    if (
        check_finite
        and _is_floating_tensor(got)
        and not torch.isfinite(_wide(got)).all().item()
    ):
        return "non-finite output"
    return None


@dataclass(frozen=True)
class VerifyContext:
    """Context passed to per-output verifiers (and custom task checks)."""

    output_name: str = "output"
    output_index: int = 0
    inputs: tuple[Any, ...] | None = None
    input_names: tuple[str, ...] | None = None
    entry: Mapping[str, Any] | None = None
    all_refs: Mapping[str, Any] = MappingProxyType({})
    aux: Mapping[str, Any] = MappingProxyType({})
    is_rebind: bool = False
    perturbed_rebind: bool = False
    _stats: dict | None = field(default=None, compare=False, repr=False)

    def record_metric(
        self, name: str, value: float | str, *, limit: float | None = None
    ) -> None:
        """Report a verifier-specific measurement and its optional bound to the judge."""
        if self._stats is None:
            return
        metric = {
            "value": value if isinstance(value, str) else accuracy.number(float(value))
        }
        if limit is not None:
            metric["limit"] = accuracy.number(float(limit))
        self._stats.setdefault("metrics", {})[name] = metric

    def input_by(self, key: int | str) -> Any:
        """Resolve an input argument by positional index or declared input name."""
        if self.inputs is None:
            raise VerifierError(
                f"verifier requested input {key!r}, but inputs were not provided"
            )
        if isinstance(key, int):
            if not -len(self.inputs) <= key < len(self.inputs):
                raise VerifierError(f"input index {key!r} out of range")
            return self.inputs[key]
        if self.input_names is None or key not in self.input_names:
            raise VerifierError(f"unknown input name {key!r}")
        return self.inputs[self.input_names.index(key)]


def _slice_valid_last(
    got: torch.Tensor,
    ref: torch.Tensor,
    valid_last: str | None,
    aux: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, str | None]:
    """Check the full buffer's structure before slicing a padded last dimension."""
    if not valid_last:
        return got, ref, None
    err = check_tensor_structure(got, ref, check_finite=False)
    if err is not None:
        return got, ref, err
    if valid_last not in aux:
        raise VerifierError(f"aux dict is missing valid_last key {valid_last!r}")
    n = int(aux[valid_last])
    if n < got.shape[-1]:
        got = got[..., :n]
        ref = ref[..., :n]
    return got, ref, None


def _fraction(mask: torch.Tensor) -> float:
    """The share of true elements, by count: a float32 mean of an all-true mask can round
    below 1 on CUDA, and a 100% threshold then rejects a bit-identical output."""
    return int(mask.sum().item()) / mask.numel() if mask.numel() else 1.0


def _finite_count(ref: torch.Tensor, finite: torch.Tensor | None) -> int:
    return ref.numel() if finite is None else int(finite.sum().item())


def _finite_fraction(mask: torch.Tensor, finite: torch.Tensor | None) -> float:
    """:func:`_fraction` over the reference's finite elements only."""
    if finite is None:
        return _fraction(mask)
    if tuple(finite.shape) != tuple(mask.shape):  # a bound broadcast to a larger shape
        finite = finite.expand(mask.shape)
    count = int(finite.sum().item())
    return int((mask & finite).sum().item()) / count if count else 1.0


def _fail_note(base: str, detail: str | None = None) -> str:
    if detail:
        print(f"  verification: {detail}")
    return base


def _effective_atol(
    atol: float, scale_by_rms: bool, ref_norm: float, count: int
) -> float:
    # An all-zero reference has no absolute slack unless the task opts into fixed units.
    return atol * (ref_norm / math.sqrt(count)) if scale_by_rms and count else atol


def _eval_numeric_tensor(
    got: Any,
    ref: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    max_rel_l2: float,
    scale_atol_by_rms: bool,
    comparison: str,
    required=1.0,
    stats=None,
) -> tuple[str | None, float, float, int, int]:
    """Shared structural + finiteness + rel-L2 + elementwise check for one tensor.

    Returns ``(early_error, max_abs, max_rel, bad_count, total_count)``.
    Non-floating tensors (integers/booleans) require exact equality.
    """
    err, got, ref, finite = _check_structure_and_finiteness(got, ref, stats=stats)
    if stats is not None and isinstance(ref, torch.Tensor):
        stats.update(count=ref.numel(), dtype=str(ref.dtype))
    if err is not None:
        return err, float("inf"), float("inf"), 0, 0
    if not _is_floating_tensor(ref):
        total = got.numel()
        bad = 0 if torch.equal(got, ref) else int((got != ref).sum().item())
        if stats is not None:
            stats.update(mismatches=bad, limits={"exact": True})
        if not bad:
            return None, 0.0, 0.0, 0, total
        diff = (got.float() - ref.float()).abs()
        max_abs = float(diff.max().item()) if total else 0.0
        rel = diff / (ref.float().abs() + 1e-8)
        max_rel = float(rel.max().item()) if total else 0.0
        return None, max_abs, max_rel, bad, total

    ok_l2, ref_norm = _check_rel_l2(got, ref, max_rel_l2, stats=stats, finite=finite)
    # Zeroed non-finite elements neither pass nor fail: only finite ones are counted.
    count = _finite_count(ref, finite)
    tolerance = _effective_atol(atol, scale_atol_by_rms, ref_norm, count)
    if stats is not None:
        stats["limits"] = {
            "atol": atol,
            "rtol": rtol,
            "comparison": comparison,
            "max_rel_l2": max_rel_l2,
            "scale_atol_by_rms": scale_atol_by_rms,
            "effective_atol": accuracy.number(tolerance),
            "required_matched_ratio": required,
        }
    if not ok_l2:
        return "degenerate output", float("inf"), float("inf"), 0, 0

    x = _wide(got)
    y = _wide(ref)
    abs_error = torch.abs(x - y)
    rel_error = abs_error / (torch.abs(y) + 1e-8)
    exceeds = (
        abs_error > tolerance + rtol * y.abs()
        if comparison == "additive"
        else (abs_error > tolerance) & (rel_error > rtol)
    )
    max_abs = float(abs_error.max().item()) if abs_error.numel() else 0.0
    max_rel = float(rel_error.max().item()) if rel_error.numel() else 0.0
    if stats is not None:
        stats["max_abs_error"] = accuracy.number(max_abs)
    return None, max_abs, max_rel, int(exceeds.sum().item()), count


class OutputCheck:
    """Base protocol for verifying a single output tensor."""

    valid_last: str | None = None

    def _evaluate(self, got, ref, ctx, event):
        if event is None:
            return self.check(got, ref, ctx)
        stats = accuracy.output(
            event, ctx.output_name, getattr(self, "name", None) or type(self).__name__
        )
        result = self.check(got, ref, replace(ctx, _stats=stats))
        stats.update(passed=bool(result[0]), matched_ratio=accuracy.number(result[3]))
        return result

    def check(
        self, got: Any, ref: torch.Tensor, ctx: VerifyContext
    ) -> CheckResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def with_overrides(
        self, overrides: Mapping[str, Any], *, strict: bool = False
    ) -> OutputCheck:
        if strict and overrides:
            raise ValueError(
                f"{type(self).__name__} does not accept overrides {sorted(overrides)}"
            )
        return self


@dataclass(frozen=True)
class AllCloseCheck(OutputCheck):
    """Default numeric verifier: elementwise abs/rel tolerance + rel-L2 guard.

    By default, atol is a fraction of the reference RMS for this output.
    Non-floating outputs (integers/booleans) require exact equality so default
    tolerances never silently accept off-by-N indices.
    """

    atol: float = DEFAULT_ATOL
    rtol: float = DEFAULT_RTOL
    required_matched_ratio: float | None = None
    max_rel_l2: float = DEFAULT_MAX_REL_L2
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS
    comparison: str = "absolute_or_relative"
    valid_last: str | None = None
    rebind_matched_ratio: float = DEFAULT_REBIND_MATCHED_RATIO

    def __post_init__(self) -> None:
        if self.comparison not in ("absolute_or_relative", "additive"):
            raise ValueError(f"unknown comparison: {self.comparison}")

    def with_overrides(
        self, overrides: Mapping[str, Any], *, strict: bool = False
    ) -> AllCloseCheck:
        if strict:
            unknown = set(overrides) - _ALLCLOSE_OVERRIDE_KEYS
            if unknown:
                raise ValueError(
                    f"AllCloseCheck does not accept overrides {sorted(unknown)}"
                )
        fields = {k: overrides[k] for k in _ALLCLOSE_OVERRIDE_KEYS if k in overrides}
        return replace(self, **fields) if fields else self

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        required = (
            1.0 if self.required_matched_ratio is None else self.required_matched_ratio
        )
        if ctx.is_rebind and ctx.perturbed_rebind:
            required = min(self.rebind_matched_ratio, required)
        early_err, max_abs, max_rel, bad, total = _eval_numeric_tensor(
            got,
            ref,
            atol=self.atol,
            rtol=self.rtol,
            max_rel_l2=self.max_rel_l2,
            scale_atol_by_rms=self.scale_atol_by_rms,
            comparison=self.comparison,
            required=required,
            stats=ctx._stats,
        )
        if early_err is not None:
            return False, float("inf"), float("inf"), 0.0, early_err
        matched = 1.0 - bad / total if total else 1.0
        if not _is_floating_tensor(ref):
            ok = bad == 0
            return ok, max_abs, max_rel, matched, "ok" if ok else "numerical mismatch"
        ok = matched >= required
        return ok, max_abs, max_rel, matched, "ok" if ok else "numerical mismatch"


@dataclass(frozen=True)
class ExactCheck(OutputCheck):
    """Element-wise equality (``torch.equal``; fp8 compared by raw bytes)."""

    valid_last: str | None = None

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err, got, ref, finite = _check_structure_and_finiteness(
            got, ref, stats=ctx._stats
        )
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err

        gb, rb = _bits(got), _bits(ref)
        if ctx._stats is not None:
            ctx._stats["mismatches"] = int((gb != rb).sum())
        if bool(torch.equal(gb, rb)):
            return True, 0.0, 0.0, 1.0, "ok"
        matched = _finite_fraction(gb == rb, finite)
        diff = (_wide(got) - _wide(ref)).abs()
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        rel = diff / (_wide(ref).abs() + 1e-8)
        max_rel = float(rel.max().item()) if rel.numel() else 0.0
        return (
            False,
            max_abs,
            max_rel,
            matched,
            _fail_note("numerical mismatch", f"{ctx.output_name}: not exact match"),
        )


@dataclass(frozen=True)
class NearExactCheck(OutputCheck):
    """bf16 ULP tolerance + minimum bit-identical fraction."""

    max_ulp: int = 1
    min_identical: float = 0.999
    abs_floor: float = 1e-30
    valid_last: str | None = None

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err, got, ref, finite = _check_structure_and_finiteness(
            got, ref, stats=ctx._stats
        )
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err
        if got.dtype != torch.bfloat16:
            return (
                False,
                float("inf"),
                float("inf"),
                0.0,
                _fail_note(
                    "numerical mismatch", f"{ctx.output_name}: near_exact needs bf16"
                ),
            )
        if not _check_rel_l2(got, ref, stats=ctx._stats, finite=finite)[0]:
            return False, float("inf"), float("inf"), 0.0, "degenerate output"

        g, r = got.float(), ref.float()
        abs_error = (g - r).abs()
        rel_error = abs_error / (r.abs() + 1e-8)
        max_abs = float(abs_error.max().item()) if abs_error.numel() else 0.0
        max_rel = float(rel_error.max().item()) if rel_error.numel() else 0.0
        dist = (_bf16_ordinal(got) - _bf16_ordinal(ref)).abs()
        scale = float(r.abs().max().item()) if r.numel() else 0.0
        small = r.abs() < scale * 2.0**-10
        small_ok = abs_error <= scale * 2.0**-16
        tiny = (g.abs() <= self.abs_floor) & (r.abs() <= self.abs_floor)
        within = torch.where(small, small_ok, dist <= self.max_ulp) | tiny
        identical = _finite_fraction((dist == 0) | tiny, finite)
        matched = _finite_fraction(within, finite)
        if ctx._stats is not None:
            ctx._stats.update(
                max_abs_error=accuracy.number(max_abs),
                limits={
                    "max_ulp": self.max_ulp,
                    "abs_floor": self.abs_floor,
                    "max_rel_l2": DEFAULT_MAX_REL_L2,
                },
            )
        ctx.record_metric("identical", identical, limit=self.min_identical)
        ctx.record_metric("within", matched, limit=1.0)
        ok = bool(within.all().item()) and identical >= self.min_identical
        if ok:
            return True, max_abs, max_rel, min(matched, identical), "ok"
        worst = int(dist[~within].max().item()) if (~within).any() else 0
        detail = (
            f"{ctx.output_name}: {(1 - matched) * 100:.4f}% beyond {self.max_ulp} bf16 ulp "
            f"(worst {worst}), {identical * 100:.3f}% identical "
            f"(need {self.min_identical * 100:.1f}%)"
        )
        return (
            False,
            max_abs,
            max_rel,
            min(matched, identical),
            _fail_note("numerical mismatch", detail),
        )


@dataclass(frozen=True)
class Fp32RelCheck(OutputCheck):
    """Relative tolerance on fp32 outputs with optional cross-output floor."""

    rtol: float = 1e-5
    floor_from: str | None = None
    valid_last: str | None = None

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err, got, ref, finite = _check_structure_and_finiteness(
            got, ref, stats=ctx._stats
        )
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err
        if got.dtype != torch.float32:
            return (
                False,
                float("inf"),
                float("inf"),
                0.0,
                _fail_note(
                    "numerical mismatch", f"{ctx.output_name}: fp32_rel needs fp32"
                ),
            )
        if not _check_rel_l2(got, ref, stats=ctx._stats, finite=finite)[0]:
            return False, float("inf"), float("inf"), 0.0, "degenerate output"

        floor = torch.zeros_like(ref)
        if self.floor_from:
            kind, _, other = self.floor_from.partition(":")
            if other not in ctx.all_refs:
                raise VerifierError(
                    f"{ctx.output_name}: floor_from references unknown output {other!r}"
                )
            base = ctx.all_refs[other].float()
            if self.valid_last and base.dim() >= 1 and base.shape[-1] > ref.shape[-1]:
                base = base[..., : ref.shape[-1]]
            floor = (1.0 / base) if kind == "inv" else base
        abs_error = (got - ref).abs()
        rel_error = abs_error / (ref.abs() + 1e-8)
        max_abs = float(abs_error.max().item()) if abs_error.numel() else 0.0
        max_rel = float(rel_error.max().item()) if rel_error.numel() else 0.0
        if ctx._stats is not None:
            ctx._stats.update(
                max_abs_error=accuracy.number(max_abs),
                limits={
                    "rtol": self.rtol,
                    "floor_from": self.floor_from,
                    "max_rel_l2": DEFAULT_MAX_REL_L2,
                },
            )
        bound = self.rtol * torch.maximum(ref.abs(), floor.abs())
        within = abs_error <= bound
        if finite is not None:  # a floor may be NaN where this output is NaN
            within = within | ~finite
        ok = bool(within.all().item())
        matched = _finite_fraction(within, finite)
        if ok:
            return True, max_abs, max_rel, matched, "ok"
        detail = (
            f"{ctx.output_name}: {(1 - matched) * 100:.4f}% beyond rtol {self.rtol:g}"
        )
        return (
            False,
            max_abs,
            max_rel,
            matched,
            _fail_note("numerical mismatch", detail),
        )


@dataclass(frozen=True)
class BoundedCheck(OutputCheck):
    """Elementwise comparison against a reference-supplied bound in ``aux``."""

    valid_last: str | None = None

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err, got, ref, finite = _check_structure_and_finiteness(
            got, ref, stats=ctx._stats
        )
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err
        if not _check_rel_l2(got, ref, stats=ctx._stats, finite=finite)[0]:
            return False, float("inf"), float("inf"), 0.0, "degenerate output"

        bounds = ctx.aux.get("bound")
        if not isinstance(bounds, Mapping) or ctx.output_name not in bounds:
            raise VerifierError(
                f"{ctx.output_name}: aux dict is missing bound[{ctx.output_name!r}]"
            )
        bound = bounds[ctx.output_name]
        if (
            self.valid_last
            and isinstance(bound, torch.Tensor)
            and bound.dim() >= 1
            and bound.shape[-1] > ref.shape[-1]
        ):
            bound = bound[..., : ref.shape[-1]]
        abs_error = (_wide(got) - _wide(ref)).abs()
        rel_error = abs_error / (_wide(ref).abs() + 1e-8)
        max_abs = float(abs_error.max().item()) if abs_error.numel() else 0.0
        max_rel = float(rel_error.max().item()) if rel_error.numel() else 0.0
        within = abs_error <= bound
        if ctx._stats is not None:
            ctx._stats.update(
                max_abs_error=accuracy.number(max_abs),
                limits={"max_rel_l2": DEFAULT_MAX_REL_L2},
            )
        if ctx._stats is not None and isinstance(bound, torch.Tensor) and bound.numel():
            ctx.record_metric("bound_max", float(bound.max()))
        if finite is not None:  # a bound may be NaN where the output is NaN
            within = within | ~finite
        matched = _finite_fraction(within, finite)
        ok = bool(within.all().item())
        if ok:
            return True, max_abs, max_rel, matched, "ok"
        detail = f"{ctx.output_name}: {(1 - matched) * 100:.4f}% beyond the bound"
        return (
            False,
            max_abs,
            max_rel,
            matched,
            _fail_note("numerical mismatch", detail),
        )


@dataclass(frozen=True)
class TopKCheck(OutputCheck):
    """Vectorized row-wise overlap / recall verifier for top-k index selectors.

    Checks the last dimension ``K`` of an integer index tensor ``[..., K]``:
    * Fast path: exact match (``torch.equal``) passes immediately on device.
    * Enforces per-row uniqueness (ignoring ``ignore_value``) on device when
      ``require_unique=True``.
    * Computes per-row recall against the reference indices on device. When
      ``tie_scores_input`` names or indexes the input scores tensor ``[..., N]``,
      an index not in the reference top-k counts as a match only when its score
      matches the corresponding missed reference item's score within two-sided
      ``|got_score - ref_score| <= tie_atol + tie_rtol * max(|got_score|, |ref_score|)``.
    """

    min_recall: float = 1.0
    min_row_recall: float | None = None
    ordered: bool = False
    require_unique: bool = True
    ignore_value: int | None = None
    tie_scores_input: int | str | None = None
    tie_atol: float = 0.0
    tie_rtol: float = 1e-5
    valid_last: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_recall <= 1.0:
            raise ValueError(f"min_recall must be in [0, 1], got {self.min_recall}")
        if self.min_row_recall is not None and not 0.0 <= self.min_row_recall <= 1.0:
            raise ValueError(
                f"min_row_recall must be in [0, 1], got {self.min_row_recall}"
            )

    def _two_sided_tie_close(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        both_finite = torch.isfinite(a) & torch.isfinite(b)
        tol = self.tie_atol + self.tie_rtol * torch.maximum(a.abs(), b.abs())
        # Equal infinities (+inf == +inf, -inf == -inf) are exact ties; NaN == NaN is False.
        same_inf = (~both_finite) & (a == b)
        return (both_finite & ((a - b).abs() <= tol)) | same_inf

    def _partial_tie_hits(
        self,
        g_row: list[int],
        r_row: list[int],
        g_sc_row: list[float],
        r_sc_row: list[float],
    ) -> float:
        """Exact unordered recall with two-sided score tie matching for one row."""
        ignore = self.ignore_value
        g_valid = [
            (idx, sc)
            for idx, sc in zip(g_row, g_sc_row, strict=True)
            if ignore is None or idx != ignore
        ]
        r_valid = [
            (idx, sc)
            for idx, sc in zip(r_row, r_sc_row, strict=True)
            if ignore is None or idx != ignore
        ]
        denom = max(len(r_valid), len(g_valid))
        if denom == 0:
            return 1.0
        g_map = dict(g_valid)
        r_map = dict(r_valid)
        exact_hits = len(g_map.keys() & r_map.keys())
        missed_scores = sorted(
            (
                r_map[i]
                for i in (r_map.keys() - g_map.keys())
                if not math.isnan(r_map[i])
            ),
            reverse=True,
        )
        extra_scores = sorted(
            (
                g_map[j]
                for j in (g_map.keys() - r_map.keys())
                if not math.isnan(g_map[j])
            ),
            reverse=True,
        )
        # Two-sided two-pointer match in descending score order.
        tie_hits = 0
        m_idx = e_idx = 0
        while m_idx < len(missed_scores) and e_idx < len(extra_scores):
            ms, es = missed_scores[m_idx], extra_scores[e_idx]
            if math.isfinite(ms) and math.isfinite(es):
                tol = self.tie_atol + self.tie_rtol * max(abs(ms), abs(es))
                matched_tie = abs(es - ms) <= tol
            else:
                matched_tie = es == ms
            if matched_tie:
                tie_hits += 1
                m_idx += 1
                e_idx += 1
            elif es > ms:
                e_idx += 1
            else:
                m_idx += 1
        return (exact_hits + tie_hits) / denom

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err = check_tensor_structure(got, ref, check_finite=False)
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err
        if _is_floating_tensor(ref):
            raise VerifierError(
                f"{ctx.output_name}: topk verifier requires integer index tensors, "
                f"got {ref.dtype}"
            )
        if got.numel() == 0:
            return True, 0.0, 0.0, 1.0, "ok"
        if torch.equal(got, ref):
            ctx.record_metric("mean_recall", 1.0, limit=self.min_recall)
            ctx.record_metric("worst_recall", 1.0, limit=self.min_row_recall)
            return True, 0.0, 0.0, 1.0, "ok"

        k = got.shape[-1] if got.dim() >= 1 else 1
        got_2d = got.reshape(-1, k).to(torch.int64)
        ref_2d = ref.reshape(-1, k).to(torch.int64)
        num_rows = got_2d.shape[0]
        ignore = self.ignore_value
        valid_g = (
            got_2d != ignore
            if ignore is not None
            else torch.ones_like(got_2d, dtype=torch.bool)
        )
        valid_r = (
            ref_2d != ignore
            if ignore is not None
            else torch.ones_like(ref_2d, dtype=torch.bool)
        )

        # Resolve optional tie scores and check index bounds on device.
        scores_2d = None
        num_candidates = None
        if self.tie_scores_input is not None:
            raw_scores = ctx.input_by(self.tie_scores_input)
            if not isinstance(raw_scores, torch.Tensor):
                raise VerifierError(
                    f"tie_scores_input {self.tie_scores_input!r} must resolve to a Tensor"
                )
            if raw_scores.shape[:-1] != got.shape[:-1]:
                raise VerifierError(
                    f"tie_scores_input shape {tuple(raw_scores.shape)} does not match "
                    f"leading dims of top-k output {tuple(got.shape)}"
                )
            num_candidates = raw_scores.shape[-1]
            # Keep raw score precision (avoid narrowing int64/fp64 to fp32 or
            # copying the full [R, N] matrix) and cast only gathered K scores.
            scores_2d = raw_scores.reshape(num_rows, num_candidates)
            invalid = ((got_2d < 0) | (got_2d >= num_candidates)) & valid_g
            if bool(invalid.any().item()):
                ctx.record_metric("out_of_range", int(invalid.sum().item()), limit=0)
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    0.0,
                    _fail_note(
                        "numerical mismatch",
                        f"{ctx.output_name}: top-k index out of bounds [0, {num_candidates})",
                    ),
                )

        # Vectorized uniqueness check on device (O(R K log K), zero host RAM).
        g_sorted = got_2d.sort(dim=-1).values
        if self.require_unique and k > 1:
            adj_eq = g_sorted[:, 1:] == g_sorted[:, :-1]
            if ignore is not None:
                adj_eq = adj_eq & (g_sorted[:, 1:] != ignore)
            if bool(adj_eq.any().item()):
                ctx.record_metric(
                    "duplicate_indices", int(adj_eq.sum().item()), limit=0
                )
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    0.0,
                    _fail_note(
                        "numerical mismatch",
                        f"{ctx.output_name}: duplicate indices in top-k output",
                    ),
                )

        g_count = valid_g.sum(dim=-1)
        r_count = valid_r.sum(dim=-1)
        denom = torch.maximum(g_count, r_count)

        if self.ordered:
            pos_ok = got_2d == ref_2d
            if scores_2d is not None and num_candidates:
                in_bounds_r = valid_r & (ref_2d >= 0) & (ref_2d < num_candidates)
                safe_g = got_2d.clamp(0, num_candidates - 1)
                safe_r = ref_2d.clamp(0, num_candidates - 1)
                g_scores = scores_2d.gather(-1, safe_g).double()
                r_scores = scores_2d.gather(-1, safe_r).double()
                tie_ok = (
                    valid_g
                    & in_bounds_r
                    & self._two_sided_tie_close(g_scores, r_scores)
                )
                pos_ok = pos_ok | tie_ok
            # Count only valid (non-padded) positions so ignore_value padding never
            # inflates ordered recall.
            valid_hits = (valid_g & valid_r & pos_ok).sum(dim=-1)
            row_recalls = torch.where(
                denom == 0,
                torch.ones(num_rows, dtype=torch.float64, device=got_2d.device),
                valid_hits.double() / denom.clamp(min=1).double(),
            )
        else:
            # Vectorized unordered set recall via sorted searchsorted on device.
            r_sorted = ref_2d.sort(dim=-1).values
            idx = torch.searchsorted(r_sorted, g_sorted).clamp(max=k - 1)
            matched_pos = r_sorted.gather(-1, idx) == g_sorted
            if ignore is not None:
                matched_pos = matched_pos & (g_sorted != ignore)
            # Without require_unique, deduplicate g_sorted hits so repeated indices
            # cannot be double-counted toward recall.
            if not self.require_unique and k > 1:
                first_occ = torch.ones_like(matched_pos)
                first_occ[:, 1:] = g_sorted[:, 1:] != g_sorted[:, :-1]
                matched_pos = matched_pos & first_occ
            exact_hits = matched_pos.sum(dim=-1)
            row_recalls = torch.where(
                denom == 0,
                torch.ones(num_rows, dtype=torch.float64, device=got_2d.device),
                exact_hits.double() / denom.clamp(min=1).double(),
            )

            # Vectorized two-sided sorted-score 1.0 check for tie-aware matching.
            if scores_2d is not None and num_candidates:
                in_bounds_r = valid_r & (ref_2d >= 0) & (ref_2d < num_candidates)
                safe_g = got_2d.clamp(0, num_candidates - 1)
                safe_r = ref_2d.clamp(0, num_candidates - 1)
                neg_inf = float("-inf")
                nan_val = float("nan")
                g_sc_gathered = scores_2d.gather(-1, safe_g).double()
                r_sc_gathered = torch.where(
                    in_bounds_r, scores_2d.gather(-1, safe_r).double(), nan_val
                )
                g_sc = torch.where(valid_g, g_sc_gathered, neg_inf)
                r_sc = torch.where(valid_r, r_sc_gathered, neg_inf)
                g_sc_sorted = g_sc.sort(dim=-1, descending=True).values
                r_sc_sorted = r_sc.sort(dim=-1, descending=True).values
                score_match = self._two_sided_tie_close(g_sc_sorted, r_sc_sorted)
                has_dup_valid = torch.zeros(
                    num_rows, dtype=torch.bool, device=got_2d.device
                )
                if not self.require_unique and k > 1:
                    dup = g_sorted[:, 1:] == g_sorted[:, :-1]
                    if ignore is not None:
                        dup = dup & (g_sorted[:, 1:] != ignore)
                    has_dup_valid = dup.any(dim=-1)
                all_r_in_bounds = (~valid_r | in_bounds_r).all(dim=-1)
                perfect_tie_row = (
                    (~has_dup_valid)
                    & all_r_in_bounds
                    & (g_count == r_count)
                    & score_match.all(dim=-1)
                )
                row_recalls = torch.where(
                    perfect_tie_row, torch.ones_like(row_recalls), row_recalls
                )

                # Only when partial recall (< 1.0) is allowed do unresolved rows need
                # per-row two-sided tie matching; copy only the K gathered scores (never
                # the full N-wide score tensor).
                unresolved = torch.nonzero(
                    (row_recalls < 1.0) & ~perfect_tie_row, as_tuple=False
                ).reshape(-1)
                if unresolved.numel() > 0 and self.min_recall < 1.0:
                    g_sub = got_2d[unresolved].detach().cpu().tolist()
                    r_sub = ref_2d[unresolved].detach().cpu().tolist()
                    g_sc_sub = g_sc_gathered[unresolved].detach().cpu().tolist()
                    r_sc_sub = r_sc_gathered[unresolved].detach().cpu().tolist()
                    updated = [
                        self._partial_tie_hits(gr, rr, gs, rs)
                        for gr, rr, gs, rs in zip(
                            g_sub, r_sub, g_sc_sub, r_sc_sub, strict=True
                        )
                    ]
                    row_recalls = row_recalls.clone()
                    row_recalls[unresolved] = torch.tensor(
                        updated, dtype=torch.float64, device=row_recalls.device
                    )

        mean_recall = float(row_recalls.mean().item())
        worst_recall = float(row_recalls.min().item())
        ctx.record_metric("mean_recall", mean_recall, limit=self.min_recall)
        ctx.record_metric("worst_recall", worst_recall, limit=self.min_row_recall)
        mean_ok = (
            bool((row_recalls == 1.0).all().item())
            if self.min_recall == 1.0
            else mean_recall + 1e-12 >= self.min_recall
        )
        row_ok = (
            True
            if self.min_row_recall is None
            else (
                bool((row_recalls == 1.0).all().item())
                if self.min_row_recall == 1.0
                else worst_recall + 1e-12 >= self.min_row_recall
            )
        )
        ok = mean_ok and row_ok
        if ok:
            return True, 0.0, 0.0, mean_recall, "ok"
        detail = (
            f"{ctx.output_name}: top-k recall={mean_recall:.4f} "
            f"(worst_row={worst_recall:.4f}, need mean>={self.min_recall:.4f}"
            + (
                f", row>={self.min_row_recall:.4f}"
                if self.min_row_recall is not None
                else ""
            )
            + ")"
        )
        return (
            False,
            float("inf"),
            float("inf"),
            mean_recall,
            _fail_note("numerical mismatch", detail),
        )


@dataclass(frozen=True)
class CustomCheck(OutputCheck):
    """Wrap a task-owned callable ``fn(got, ref, ctx)`` with the structural guard."""

    fn: Callable[[Any, torch.Tensor, VerifyContext], Any]
    name: str | None = None
    valid_last: str | None = None

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        got, ref, slice_err = _slice_valid_last(got, ref, self.valid_last, ctx.aux)
        if slice_err is not None:
            return False, float("inf"), float("inf"), 0.0, slice_err
        err = _check_structure_and_finiteness(got, ref, stats=ctx._stats)[0]
        if err is not None:
            return False, float("inf"), float("inf"), 0.0, err
        # The task's check sees the outputs as returned, NaN and infinities included.
        raw = self.fn(got, ref, ctx)
        if isinstance(raw, torch.Tensor) and raw.numel() == 1:
            raw = bool(raw.item())
        if isinstance(raw, bool):
            return (
                raw,
                0.0 if raw else float("inf"),
                0.0 if raw else float("inf"),
                1.0 if raw else 0.0,
                "ok" if raw else "verification failed",
            )
        if isinstance(raw, tuple) and len(raw) == 2:
            ok, msg = bool(raw[0]), str(raw[1])
            if ok:
                return True, 0.0, 0.0, 1.0, "ok"
            note = (
                msg
                if is_correctness_failure(msg)
                else _fail_note("verification failed", f"{ctx.output_name}: {msg}")
            )
            return False, float("inf"), float("inf"), 0.0, note
        if isinstance(raw, tuple) and len(raw) == 5:
            ok, max_abs, max_rel, matched, note = raw
            return bool(ok), float(max_abs), float(max_rel), float(matched), str(note)
        raise VerifierError(
            f"custom verifier {self.name or self.fn!r} returned unsupported value {raw!r}"
        )


@dataclass(frozen=True)
class CompositeCheck(OutputCheck):
    """Run multiple checks sequentially on one output (e.g. default + extra check)."""

    checks: tuple[OutputCheck, ...]

    def __post_init__(self) -> None:
        if not self.checks:
            raise ValueError("all_of requires at least one OutputCheck")

    def with_overrides(
        self, overrides: Mapping[str, Any], *, strict: bool = False
    ) -> CompositeCheck:
        if not overrides:
            return self
        updated = []
        applied = False
        for check in self.checks:
            new_check = check.with_overrides(overrides, strict=False)
            if new_check is not check:
                applied = True
            updated.append(new_check)
        if strict and not applied:
            raise ValueError(
                f"CompositeCheck has no sub-check accepting overrides {sorted(overrides)}"
            )
        return CompositeCheck(tuple(updated))

    def check(self, got: Any, ref: torch.Tensor, ctx: VerifyContext) -> CheckResult:
        return self._evaluate(got, ref, ctx, None)

    def _evaluate(self, got, ref, ctx, event):
        max_abs = 0.0
        max_rel = 0.0
        matched = 1.0
        for sub in self.checks:
            ok, a, rel, ratio, note = sub._evaluate(got, ref, ctx, event)
            max_abs = max(max_abs, a)
            max_rel = max(max_rel, rel)
            matched = min(matched, ratio)
            if not ok:
                return False, max_abs, max_rel, matched, note
        return True, max_abs, max_rel, matched, "ok"


def _unreached(flat: Mapping[str, Any]) -> None:
    """An entry's flat overrides that no output takes: a silent no-op would let a stress
    probe meant to be judged at its own tolerance be judged at another."""
    if flat:
        raise ValueError(
            f"entry overrides {sorted(flat)} reach no output: explicit per-output "
            "verifiers take them only with per_output(..., inherit_entry_overrides=True), "
            "or name each output under overrides['outputs']"
        )


@dataclass(frozen=True)
class PerOutputVerifier:
    """Verify all outputs of a kernel, each with its own :class:`OutputCheck`.

    ``outputs`` may be:
    * a single :class:`OutputCheck` applied to every output tensor,
    * a positional sequence of :class:`OutputCheck`, or
    * a mapping ``{output_name: OutputCheck}`` in declared output order.

    Flat entry-level overrides (``atol``/``rtol``/etc.) never silently clobber
    explicit per-output verifiers unless ``inherit_entry_overrides=True`` or an
    output came from the default fallback (``default_outputs``); flat overrides
    that would reach no output at all are an error, never dropped. Per-output
    overrides under ``overrides["outputs"][name]`` are validated strictly.
    """

    outputs: OutputCheck | tuple[OutputCheck, ...] | Mapping[str, OutputCheck]
    annotate_output_name: bool = True
    inherit_entry_overrides: bool = False
    default_outputs: frozenset[str] = frozenset()

    def with_overrides(self, overrides: Mapping[str, Any]) -> PerOutputVerifier:
        if not overrides:
            return self
        flat = {k: v for k, v in overrides.items() if k != "outputs"}
        per_name = overrides.get("outputs")
        if per_name is not None and not isinstance(per_name, Mapping):
            raise TypeError("entry 'outputs' override must be a mapping")

        if isinstance(self.outputs, OutputCheck):
            if per_name:
                raise ValueError(
                    "per-output overrides require named outputs on PerOutputVerifier"
                )
            return replace(self, outputs=self.outputs.with_overrides(flat))

        if isinstance(self.outputs, tuple):
            if per_name:
                raise ValueError(
                    "per-output overrides require named outputs on PerOutputVerifier"
                )
            if not self.inherit_entry_overrides:
                _unreached(flat)
                return self
            return replace(
                self,
                outputs=tuple(check.with_overrides(flat) for check in self.outputs),
            )

        if per_name:
            unknown = set(per_name) - set(self.outputs)
            if unknown:
                raise ValueError(
                    f"entry overrides name unknown outputs {sorted(unknown)}"
                )
        updated = {}
        reached = False
        for name, check in self.outputs.items():
            if per_name and name in per_name:
                check = check.with_overrides(per_name[name], strict=True)
            elif flat and (
                self.inherit_entry_overrides or name in self.default_outputs
            ):
                check = check.with_overrides(flat)
                reached = True
            updated[name] = check
        if not reached:
            _unreached(flat)
        return replace(self, outputs=MappingProxyType(updated))

    def _annotate(self, note: str, name: str, count: int) -> str:
        if not self.annotate_output_name or note == "ok":
            return note
        if isinstance(self.outputs, Mapping) or count > 1:
            return f"{note} [{name}]"
        return note

    def check(
        self,
        candidate: Any,
        reference: Any,
        *,
        inputs: tuple[Any, ...] | None = None,
        input_names: tuple[str, ...] | None = None,
        entry: Mapping[str, Any] | None = None,
        is_rebind: bool = False,
        perturbed_rebind: bool = False,
    ) -> CheckResult:
        if isinstance(candidate, torch.Tensor):
            got_list = [candidate]
        elif isinstance(candidate, (tuple, list)):
            got_list = list(candidate)
        else:
            return False, float("inf"), float("inf"), 0.0, "invalid output type"

        if isinstance(reference, (tuple, list)):
            ref_list = list(reference)
        elif reference is None:
            ref_list = []
        else:
            ref_list = [reference]

        if isinstance(self.outputs, Mapping):
            names = list(self.outputs.keys())
            checks = [self.outputs[n] for n in names]
            aux = (
                ref_list.pop()
                if len(ref_list) == len(names) + 1 and isinstance(ref_list[-1], dict)
                else {}
            )
            if len(got_list) != len(names) or len(ref_list) != len(names):
                return False, float("inf"), float("inf"), 0.0, "wrong number of outputs"
        elif isinstance(self.outputs, tuple):
            checks = list(self.outputs)
            names = [f"output[{i}]" for i in range(len(checks))]
            aux = (
                ref_list.pop()
                if len(ref_list) == len(checks) + 1 and isinstance(ref_list[-1], dict)
                else {}
            )
            if len(got_list) != len(checks) or len(ref_list) != len(checks):
                return False, float("inf"), float("inf"), 0.0, "wrong number of outputs"
        else:
            aux = (
                ref_list.pop()
                if len(ref_list) == len(got_list) + 1 and isinstance(ref_list[-1], dict)
                else {}
            )
            if len(got_list) != len(ref_list):
                return False, float("inf"), float("inf"), 0.0, "wrong number of outputs"
            names = [f"output[{i}]" for i in range(len(ref_list))]
            checks = [self.outputs] * len(ref_list)

        refs_by_name = dict(zip(names, ref_list, strict=True))
        event = accuracy.begin(rebind=is_rebind)
        max_abs = 0.0
        max_rel = 0.0
        matched = 1.0
        count = len(names)
        for index, (name, check, got, ref) in enumerate(
            zip(names, checks, got_list, ref_list, strict=True)
        ):
            if ref is None:
                if got is None:
                    continue
                return False, float("inf"), float("inf"), 0.0, "wrong number of outputs"
            if got is None:
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    0.0,
                    self._annotate("invalid output type", name, count),
                )
            ctx = VerifyContext(
                output_name=name,
                output_index=index,
                inputs=inputs,
                input_names=input_names,
                entry=entry,
                all_refs=refs_by_name,
                aux=aux,
                is_rebind=is_rebind,
                perturbed_rebind=perturbed_rebind,
            )
            ok, a, rel, ratio, note = check._evaluate(got, ref, ctx, event)
            max_abs = max(max_abs, a)
            max_rel = max(max_rel, rel)
            matched = min(matched, ratio)
            if not ok:
                return (
                    False,
                    max_abs,
                    max_rel,
                    matched,
                    self._annotate(note, name, count),
                )
        if event is not None:
            event["passed"] = True
        return True, max_abs, max_rel, matched, "ok"

    def __call__(self, candidate: Any, reference: Any) -> CheckResult:
        return self.check(candidate, reference)


# ------------------------------------------------------------------ factories


def allclose(
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    *,
    required_matched_ratio: float | None = None,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    comparison: str = "absolute_or_relative",
    valid_last: str | None = None,
    rebind_matched_ratio: float = DEFAULT_REBIND_MATCHED_RATIO,
) -> AllCloseCheck:
    return AllCloseCheck(
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        max_rel_l2=max_rel_l2,
        scale_atol_by_rms=scale_atol_by_rms,
        comparison=comparison,
        valid_last=valid_last,
        rebind_matched_ratio=rebind_matched_ratio,
    )


def exact(*, valid_last: str | None = None) -> ExactCheck:
    return ExactCheck(valid_last=valid_last)


def near_exact(
    *,
    max_ulp: int = 1,
    min_identical: float = 0.999,
    abs_floor: float = 1e-30,
    valid_last: str | None = None,
) -> NearExactCheck:
    return NearExactCheck(
        max_ulp=max_ulp,
        min_identical=min_identical,
        abs_floor=abs_floor,
        valid_last=valid_last,
    )


def fp32_rel(
    *,
    rtol: float = 1e-5,
    floor_from: str | None = None,
    valid_last: str | None = None,
) -> Fp32RelCheck:
    return Fp32RelCheck(rtol=rtol, floor_from=floor_from, valid_last=valid_last)


def bounded(*, valid_last: str | None = None) -> BoundedCheck:
    return BoundedCheck(valid_last=valid_last)


def topk(
    *,
    min_recall: float = 1.0,
    min_row_recall: float | None = None,
    ordered: bool = False,
    require_unique: bool = True,
    ignore_value: int | None = None,
    tie_scores_input: int | str | None = None,
    tie_atol: float = 0.0,
    tie_rtol: float = 1e-5,
    valid_last: str | None = None,
) -> TopKCheck:
    return TopKCheck(
        min_recall=min_recall,
        min_row_recall=min_row_recall,
        ordered=ordered,
        require_unique=require_unique,
        ignore_value=ignore_value,
        tie_scores_input=tie_scores_input,
        tie_atol=tie_atol,
        tie_rtol=tie_rtol,
        valid_last=valid_last,
    )


def custom(
    fn: Callable[[Any, torch.Tensor, VerifyContext], Any],
    *,
    name: str | None = None,
    valid_last: str | None = None,
) -> CustomCheck:
    return CustomCheck(fn=fn, name=name, valid_last=valid_last)


def all_of(*checks: OutputCheck) -> CompositeCheck:
    return CompositeCheck(tuple(checks))


def per_output(
    outputs: OutputCheck | Sequence[OutputCheck] | Mapping[str, OutputCheck],
    *,
    annotate_output_name: bool = True,
    inherit_entry_overrides: bool = False,
) -> PerOutputVerifier:
    if isinstance(outputs, OutputCheck):
        return PerOutputVerifier(
            outputs,
            annotate_output_name=annotate_output_name,
            inherit_entry_overrides=True,
        )
    if isinstance(outputs, Mapping):
        return PerOutputVerifier(
            MappingProxyType(dict(outputs)),
            annotate_output_name=annotate_output_name,
            inherit_entry_overrides=inherit_entry_overrides,
        )
    return PerOutputVerifier(
        tuple(outputs),
        annotate_output_name=annotate_output_name,
        inherit_entry_overrides=inherit_entry_overrides,
    )


# ----------------------------------------------------------- JSON spec loader


_COMMON_SPEC_KEYS = frozenset({"class", "valid_last"})
_SPEC_ALLOWED_KEYS = {
    "allclose": _COMMON_SPEC_KEYS
    | {
        "atol",
        "rtol",
        "required_matched_ratio",
        "max_rel_l2",
        "scale_atol_by_rms",
        "comparison",
        "rebind_matched_ratio",
    },
    "exact": _COMMON_SPEC_KEYS,
    "near_exact": _COMMON_SPEC_KEYS | {"max_ulp", "min_identical", "abs_floor"},
    "fp32_rel": _COMMON_SPEC_KEYS | {"rtol", "floor_from"},
    "bounded": _COMMON_SPEC_KEYS,
    "topk": _COMMON_SPEC_KEYS
    | {
        "min_recall",
        "min_row_recall",
        "ordered",
        "require_unique",
        "ignore_value",
        "tie_scores_input",
        "tie_atol",
        "tie_rtol",
    },
}


def check_from_spec(
    spec: Mapping[str, Any],
    *,
    name: str = "output",
    default_class: str | None = "allclose",
) -> OutputCheck:
    """Build one :class:`OutputCheck` from a declarative JSON/TOML mapping. With no
    ``default_class``, a mapping that names no class is an ``allclose`` at its own
    ``atol`` and ``rtol``, which it must then give."""
    cls = spec.get("class") or default_class
    if cls is None:
        if "atol" not in spec or "rtol" not in spec:
            raise ValueError(
                f"{name}: no acceptance class and no tolerance; name a class (one of "
                f"{sorted(_SPEC_ALLOWED_KEYS)}) or give atol and rtol"
            )
        cls = "allclose"
    cls = str(cls)
    if cls not in _SPEC_ALLOWED_KEYS:
        raise ValueError(f"{name}: unknown acceptance class {cls!r}")
    unknown = set(spec) - _SPEC_ALLOWED_KEYS[cls]
    if unknown:
        raise ValueError(
            f"{name}: unknown keys {sorted(unknown)} for acceptance class {cls!r}"
        )
    valid_last = spec.get("valid_last")
    if cls == "allclose":
        return allclose(
            atol=float(spec.get("atol", DEFAULT_ATOL)),
            rtol=float(spec.get("rtol", DEFAULT_RTOL)),
            required_matched_ratio=spec.get("required_matched_ratio"),
            max_rel_l2=float(spec.get("max_rel_l2", DEFAULT_MAX_REL_L2)),
            scale_atol_by_rms=bool(
                spec.get("scale_atol_by_rms", DEFAULT_SCALE_ATOL_BY_RMS)
            ),
            comparison=str(spec.get("comparison", "absolute_or_relative")),
            valid_last=valid_last,
            rebind_matched_ratio=float(
                spec.get("rebind_matched_ratio", DEFAULT_REBIND_MATCHED_RATIO)
            ),
        )
    if cls == "exact":
        return exact(valid_last=valid_last)
    if cls == "near_exact":
        return near_exact(
            max_ulp=int(spec.get("max_ulp", 1)),
            min_identical=float(spec.get("min_identical", 0.999)),
            abs_floor=float(spec.get("abs_floor", 1e-30)),
            valid_last=valid_last,
        )
    if cls == "fp32_rel":
        return fp32_rel(
            rtol=float(spec.get("rtol", 1e-5)),
            floor_from=spec.get("floor_from"),
            valid_last=valid_last,
        )
    if cls == "bounded":
        return bounded(valid_last=valid_last)
    return topk(
        min_recall=float(spec.get("min_recall", 1.0)),
        min_row_recall=(
            None
            if spec.get("min_row_recall") is None
            else float(spec["min_row_recall"])
        ),
        ordered=bool(spec.get("ordered", False)),
        require_unique=bool(spec.get("require_unique", True)),
        ignore_value=spec.get("ignore_value"),
        tie_scores_input=spec.get("tie_scores_input"),
        tie_atol=float(spec.get("tie_atol", 0.0)),
        tie_rtol=float(spec.get("tie_rtol", 1e-5)),
        valid_last=valid_last,
    )


def verifier_from_spec(
    output_names: Sequence[str],
    output_specs: Mapping[str, Mapping[str, Any]],
    *,
    default: OutputCheck | None = None,
    default_class: str | None = "allclose",
    annotate_output_name: bool = True,
) -> PerOutputVerifier:
    """Build a :class:`PerOutputVerifier` from declared output names and JSON specs."""
    unknown = set(output_specs) - set(output_names)
    if unknown:
        raise ValueError(f"verifier names unknown outputs {sorted(unknown)}")
    mapping: dict[str, OutputCheck] = {}
    fallback_names: set[str] = set()
    for name in output_names:
        if name in output_specs:
            mapping[name] = check_from_spec(
                output_specs[name], name=name, default_class=default_class
            )
        elif default is not None:
            mapping[name] = default
            fallback_names.add(name)
        else:
            raise KeyError(f"missing verification spec for output {name!r}")
    return PerOutputVerifier(
        MappingProxyType(mapping),
        annotate_output_name=annotate_output_name,
        default_outputs=frozenset(fallback_names),
    )


def compare_outputs(
    candidate: Any,
    baseline: Any,
    atol: float,
    rtol: float,
    required_matched_ratio: float | None,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    comparison: str = "absolute_or_relative",
    *,
    output_names: Sequence[str] | None = None,
) -> CheckResult:
    """Default pooled elementwise + relative-L2 correctness gate over tensors."""
    if comparison not in ("absolute_or_relative", "additive"):
        raise ValueError(f"unknown comparison: {comparison}")
    if isinstance(candidate, torch.Tensor):
        cand = [candidate]
    elif isinstance(candidate, (tuple, list)):
        cand = list(candidate)
    else:
        return False, float("inf"), float("inf"), 0.0, "invalid output type"
    base = normalize_outputs(baseline)
    if len(cand) != len(base):
        return False, float("inf"), float("inf"), 0.0, "wrong number of outputs"

    names = (
        list(output_names)
        if output_names is not None and len(output_names) == len(base)
        else [f"output[{i}]" for i in range(len(base))]
    )
    annotate = output_names is not None
    event = accuracy.begin()
    required = 1.0 if required_matched_ratio is None else required_matched_ratio

    max_abs = 0.0
    max_rel = 0.0
    total = 0
    bad = 0
    bad_names: list[str] = []
    for name, got, ref in zip(names, cand, base, strict=True):
        stats = accuracy.output(event, name, "pooled")
        early_err, t_abs, t_rel, t_bad, t_total = _eval_numeric_tensor(
            got,
            ref,
            atol=atol,
            rtol=rtol,
            max_rel_l2=max_rel_l2,
            scale_atol_by_rms=scale_atol_by_rms,
            comparison=comparison,
            required=required,
            stats=stats,
        )
        if stats is not None and not early_err:
            stats["matched_ratio"] = 1.0 - t_bad / t_total if t_total else 1.0
        if early_err is not None:
            note = f"{early_err} [{name}]" if annotate else early_err
            return False, float("inf"), float("inf"), 0.0, note
        if not _is_floating_tensor(ref) and t_bad > 0:
            t_matched = 1.0 - t_bad / t_total if t_total else 0.0
            note = f"numerical mismatch [{name}]" if annotate else "numerical mismatch"
            return False, t_abs, t_rel, t_matched, note
        max_abs = max(max_abs, t_abs)
        max_rel = max(max_rel, t_rel)
        total += t_total
        bad += t_bad
        if t_bad > 0:
            bad_names.append(name)

    matched_ratio = 1.0 - bad / total if total else 1.0
    ok = matched_ratio >= required
    if event is not None:
        event.update(matched_ratio=matched_ratio, passed=ok)
    if ok:
        return True, max_abs, max_rel, matched_ratio, "ok"
    note = (
        f"numerical mismatch [{', '.join(bad_names)}]"
        if annotate and bad_names
        else "numerical mismatch"
    )
    return False, max_abs, max_rel, matched_ratio, note


_ENTRY_OVERRIDE_KEYS = (
    "atol",
    "rtol",
    "max_rel_l2",
    "required_matched_ratio",
    "scale_atol_by_rms",
    "comparison",
    "outputs",
)


def normalize_verifier(
    verifier: PerOutputVerifier
    | OutputCheck
    | Mapping[str, OutputCheck]
    | Sequence[OutputCheck]
    | None,
) -> PerOutputVerifier | None:
    if verifier is None:
        return None
    if isinstance(verifier, PerOutputVerifier):
        return verifier
    return per_output(verifier)


def entry_verifier_overrides(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: entry[key] for key in _ENTRY_OVERRIDE_KEYS if key in entry}


def make_verify_fn(
    *,
    verifier: PerOutputVerifier | None = None,
    compare_outputs_fn: Callable = compare_outputs,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    required_matched_ratio: float | None = None,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    comparison: str = "absolute_or_relative",
    input_names: tuple[str, ...] | None = None,
    output_names: tuple[str, ...] | None = None,
) -> Callable[..., CheckResult]:
    """Build the single shared verification closure used across Stages 1-4."""

    def verify_pair(
        got: Any,
        ref: Any,
        *,
        entry: Mapping[str, Any],
        inputs: tuple[Any, ...] | None = None,
        is_rebind: bool = False,
    ) -> CheckResult:
        if verifier is not None:
            effective = verifier.with_overrides(entry_verifier_overrides(entry))
            return effective.check(
                got,
                ref,
                inputs=inputs,
                input_names=input_names,
                entry=entry,
                is_rebind=is_rebind,
                perturbed_rebind=bool(entry.get("perturbed_rebind")),
            )
        entry_atol = entry.get("atol", atol)
        entry_rtol = entry.get("rtol", rtol)
        entry_max_rel_l2 = entry.get("max_rel_l2", max_rel_l2)
        entry_scale_atol_by_rms = bool(
            entry.get("scale_atol_by_rms", scale_atol_by_rms)
        )
        entry_matched_ratio = entry.get(
            "required_matched_ratio", required_matched_ratio
        )
        entry_comparison = entry.get("comparison", comparison)
        if is_rebind and entry.get("perturbed_rebind"):
            entry_matched_ratio = min(
                DEFAULT_REBIND_MATCHED_RATIO,
                1.0 if entry_matched_ratio is None else entry_matched_ratio,
            )
        if output_names is not None:
            return compare_outputs_fn(
                got,
                ref,
                entry_atol,
                entry_rtol,
                entry_matched_ratio,
                entry_max_rel_l2,
                entry_scale_atol_by_rms,
                entry_comparison,
                output_names=output_names,
            )
        return compare_outputs_fn(
            got,
            ref,
            entry_atol,
            entry_rtol,
            entry_matched_ratio,
            entry_max_rel_l2,
            entry_scale_atol_by_rms,
            entry_comparison,
        )

    return verify_pair


__all__ = [
    "CORRECTNESS_FAIL_NOTES",
    "DEFAULT_ATOL",
    "DEFAULT_MAX_REL_L2",
    "DEFAULT_REBIND_MATCHED_RATIO",
    "DEFAULT_RTOL",
    "DEFAULT_SCALE_ATOL_BY_RMS",
    "AllCloseCheck",
    "BoundedCheck",
    "CheckResult",
    "CompositeCheck",
    "CustomCheck",
    "ExactCheck",
    "Fp32RelCheck",
    "NearExactCheck",
    "OutputCheck",
    "PerOutputVerifier",
    "TopKCheck",
    "VerifierError",
    "VerifyContext",
    "all_of",
    "allclose",
    "bounded",
    "check_from_spec",
    "check_tensor_structure",
    "compare_outputs",
    "custom",
    "entry_verifier_overrides",
    "exact",
    "fp32_rel",
    "is_correctness_failure",
    "make_verify_fn",
    "near_exact",
    "normalize_outputs",
    "normalize_verifier",
    "per_output",
    "topk",
    "verifier_from_spec",
]
