# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metrics and verdict for a baseline / changed / FP64 precision bench (reference/lossless-validation.md §6).

Per case run three things on the same input: the baseline path (the baseline code and the library kernel the baseline
dispatches to at this shape), the changed path, and an FP64 reference that follows the BASELINE MODULE SEMANTICS, keeping
the model's rounding points (module output rounded to bf16, KV cache quantized to fp8, NVFP4 weights dequantized
exactly). Then:

    new, base = Acc("bf16"), Acc("bf16")
    for x in inputs:
        ref = reference_fp64(x)                # torch.float64, with the semantic rounding points
        new.add(changed_kernel(x), ref); base.add(baseline_kernel(x), ref)
    case = make_case("gemv", "M=8 N=8192 K=1024", new.summary(), base.summary(),
                     bitwise=bitwise_equal(o, b))   # o, b: changed / baseline outputs of the same input
    verdict([case, ...])                       # per kernel family: PASS / FLAG / FAIL / NO DATA
(make_case takes the changed summary first and the baseline summary second; its result keys are "change" / "baseline".)

Metrics (pooled over every element of a case; n = elements measured, 0 when the path never ran):
  relL2       ||out - ref||_2 / ||ref||_2, or inf when the reference is all zero and the output is not (a zero-norm
              reference cannot hide error)
  max_rowrms  max |out - ref| / RMS(ref row)
  off_nearest share of elements != the nearest representable value of ref (bf16 for bf16 outputs, fp32 for fp32)
  gt1ulp      share of elements with |out - ref| > 1 ulp(ref) of that format
Paths that are not run-to-run deterministic (e.g. ready-order reductions): repeat the same input >= 20 times, report the
distribution.

Verdict per kernel family, on changed / baseline ratios (screening values from one set of kernel families; re-derive
them for yours). A case only counts when BOTH paths measured elements; an unrun case reports NO DATA instead of a ratio:
  PASS  median relL2 ratio <= 1.02 and max relL2 ratio <= 1.15 and median off_nearest ratio <= 1.10
        (the off_nearest term is skipped when both sides are < 1e-4)
  FAIL  median relL2 ratio > 1.05, or median off_nearest ratio > 1.5 with the changed path's off_nearest > 1e-3
  FLAG  otherwise: say which cases and whether it looks systematic.
  NO DATA  no case in the family measured anything (n = 0, n_no_data = how many cases were dropped).
A FAIL is a screen, not a ruling. "Lower precision" needs BOTH: the error is systematically larger, AND the cause is a
lower-precision dtype, an approximation, or more values landing in a lower-precision representation. Same dtype with a
different accumulation order and same-order error is a reordering.

Inputs must include, besides random data: a synthetic attention sink (position 0 scoring ~10 logits above the other keys;
the effect starts around 8), deep-layer REAL activations dumped from the engine (to size the effect), for fused
residual + norm a branch that nearly cancels the residual (to 1/10, 1/100), ties / NaN / +-inf / +-0 rows for argmax-type
ops, and for FP8 paths values beyond +-448 (PyTorch's float8_e4m3fn cast gives NaN there, a satfinite PTX cvt clamps).
A sink-type regression was first missed because the FP64 reference skipped the baseline's e4m3 rounding of q.
Bitwise checks: use bitwise_equal (same shape and dtype, raw bytes). torch.equal treats +0 == -0 and NaN != NaN.
"""
import hashlib
import math
import statistics as st

PASS_MED, PASS_MAX, PASS_OFF = 1.02, 1.15, 1.10
FAIL_MED, FAIL_OFF, FAIL_OFF_ABS, OFF_FLOOR = 1.05, 1.5, 1e-3, 1e-4


def bf16_rne(x):
    """Round a float64 tensor to the nearest bf16 value (ties to even), staying in float64 (no double rounding).
    Normal range only: subnormal / overflow outputs need their own handling."""
    import torch

    ax = x.abs()
    e = torch.floor(torch.log2(torch.where(ax > 0, ax, torch.ones_like(ax))))
    ulp = torch.exp2(e - 7)
    return torch.where(ax > 0, torch.round(x / ulp) * ulp, x)


def ulp_of(x, mant_bits):
    import torch

    ax = x.abs()
    return torch.exp2(torch.floor(torch.log2(torch.where(ax > 0, ax, torch.full_like(ax, 1e-30)))) - mant_bits)


def nearest(x, kind):
    if kind == "bf16":
        return bf16_rne(x)
    if kind == "fp32":
        return x.float().double()  # IEEE double -> float is round-to-nearest-even
    raise ValueError(kind)


MANT = {"bf16": 7, "fp32": 23}


class Acc:
    """Pooled metrics of one output over many calls (rows are the last-dim vectors)."""

    def __init__(self, kind="bf16"):
        self.kind = kind
        self.se = self.sr = self.maxrow = 0.0
        self.off = self.gt1 = self.n = 0

    def add(self, out, ref):
        o, r = out.double(), ref.double()
        d = o - r
        self.se += d.pow(2).sum().item()
        self.sr += r.pow(2).sum().item()
        rms = r.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-300)
        self.maxrow = max(self.maxrow, (d.abs() / rms).max().item())
        self.off += (o != nearest(r, self.kind)).sum().item()
        self.gt1 += (d.abs() > ulp_of(r, MANT[self.kind]) * (1 + 1e-9)).sum().item()
        self.n += d.numel()

    def summary(self):
        return {"relL2": _rel_l2(self.se, self.sr), "max_rowrms": self.maxrow,
                "off_nearest": self.off / max(self.n, 1), "gt1ulp": self.gt1 / max(self.n, 1), "n": self.n}


def bitwise_equal(a, b):
    """Bit-for-bit equality: same shape and dtype, identical bytes (+0 vs -0 differ, identical NaN payloads match)."""
    import torch

    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.detach().contiguous(), b.detach().contiguous()
    return torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


class Hash:
    """Order-sensitive digest of a sequence of output tensors (bitwise equality across trees / processes)."""

    def __init__(self):
        self.h = hashlib.sha1()

    def add(self, t):
        import torch

        t = t.detach().contiguous()
        self.h.update(t.view(-1).view(torch.uint8).cpu().numpy().tobytes())

    def hex(self):
        return self.h.hexdigest()[:20]


def _rel_l2(se, sr):
    if sr > 0:
        return math.sqrt(se / sr)
    return 0.0 if se == 0 else float("inf")  # an all-zero reference cannot hide a nonzero error


def _ratio(a, b):
    if b == 0:
        return 1.0 if a == 0 else float("inf")
    return a / b


def _measured(case):
    """True when both paths of this case pooled elements: an unrun Acc reports relL2 0.0, not a small error."""
    return all(case[side].get("n", 1) for side in ("change", "baseline"))


def make_case(family, shape, change, baseline, bitwise=False, **extra):
    """change / baseline: Acc.summary() dicts. Bitwise-equal cases count as ratio 1."""
    if bitwise:
        r_l2 = r_off = 1.0
    else:
        r_l2 = _ratio(change["relL2"], baseline["relL2"])
        r_off = _ratio(change["off_nearest"], baseline["off_nearest"])
    return {"family": family, "shape": shape, "change": change, "baseline": baseline, "ratio_relL2": r_l2, "ratio_off": r_off,
            "bitwise_equal_to_baseline": bool(bitwise), **extra}


def verdict(cases):
    fams = {}
    for c in cases:
        fams.setdefault(c["family"], []).append(c)
    out = {}
    for fam, all_cs in fams.items():
        cs = [c for c in all_cs if _measured(c)]
        no_data = len(all_cs) - len(cs)
        if not cs:
            # Nothing was measured: reporting ratios here would read as a clean pass.
            out[fam] = {"n": 0, "n_no_data": no_data, "call": "NO DATA", "median_ratio_relL2": None,
                        "max_ratio_relL2": None, "median_ratio_off": None, "n_worse_5pct": 0, "worse_cases": []}
            continue
        rl = [c["ratio_relL2"] for c in cs]
        offs = [c for c in cs if max(c["change"]["off_nearest"], c["baseline"]["off_nearest"]) >= OFF_FLOOR]
        ro = [c["ratio_off"] for c in offs]
        med_l2, max_l2 = st.median(rl), max(rl)
        med_off = st.median(ro) if ro else 1.0
        change_off = st.median(c["change"]["off_nearest"] for c in offs) if offs else 0.0
        worse = [c["shape"] for c in cs if c["ratio_relL2"] > FAIL_MED]
        if med_l2 > FAIL_MED or (med_off > FAIL_OFF and change_off > FAIL_OFF_ABS):
            call = "FAIL"
        elif med_l2 <= PASS_MED and max_l2 <= PASS_MAX and med_off <= PASS_OFF:
            call = "PASS"
        else:
            call = "FLAG"
        out[fam] = {"n": len(cs), "n_no_data": no_data, "median_ratio_relL2": med_l2, "max_ratio_relL2": max_l2,
                    "median_ratio_off": med_off, "n_worse_5pct": len(worse), "worse_cases": worse[:20], "call": call}
    return out
