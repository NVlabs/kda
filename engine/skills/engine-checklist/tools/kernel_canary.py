#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""kernel_canary.py --target file.py:factory [--part int|num|all] [--ms 1,2,...]: sentinel / canary unit test for a kernel
that writes M output rows (GEMV, norm, MoE finalize, ...). Single GPU.

What it checks, for every M of the sweep, eager and CUDA graph:
  * every output row is written: the output buffer is pre-filled with NaN (float) or a sentinel (int), never 0, so an
    unwritten row shows; rows that must be exactly zero (zero input) are asserted == 0;
  * no tail overrun: the kernel writes into a view b[:M] of a buffer with --canary extra rows (default 64; use the kernel's
    largest tile height when it is bigger); canary rows must keep their fill value;
  * graph: capture may execute nothing, so the buffer is re-filled before EVERY replay, and inputs change between replays
    (a stale correct result from the previous replay must not pass: --part num fails every row closer to the reference of
    the inputs before the change than to the reference of the new ones);
  * numerics (--part num): random / zero / alternating +-1 inputs and rows with NaN / +Inf / -Inf; the NaN / Inf mask must
    match the reference and rows without a bad input must stay finite. Error against the reference is reported for the
    row with the largest error (its max and RMS, and the baseline op's at that row when the target has `baseline`) as a
    diagnostic only: it fails nothing. Numerical acceptance is the task comparator's (kernel-task-contract §5).

The target factory returns an object with:
  n_out(m) -> int                         output columns
  out_dtype -> torch.dtype
  make_inputs(m, kind, gen) -> inputs     kind in {"ones", "randn", "zero", "alt", "specials"}
  run(inputs, out_view) -> None           writes out_view (shape [m, n_out]) in place; must be graph-capturable
  reference(inputs) -> tensor [m, n_out]  float64 / float32 reference
  exact_ones(m) -> float or None          exact value of every element for kind "ones" (integer-exact test), optional
  baseline(inputs) -> tensor or None      the baseline op on the same inputs (its error is reported beside), optional
  bad_rows(m) -> list[int]                rows that got NaN / Inf in "specials" (for reporting), optional
`--target builtin:mm` runs a torch.mm self-test.

Shape sweep (shape_sweep()): M 1..600 one by one, 2^k +- 2 up to --cap, every config boundary +- 1 (--bounds), and
1 mod 8 values; trim with --ms.
"""
import argparse
import importlib.util
import json
import sys

import torch


def shape_sweep(max_dense=600, cap=32768, bounds=()):
    s = set(range(1, max_dense + 1))
    p = 4
    while p <= cap:
        s |= {p - 2, p - 1, p, p + 1, p + 2}
        p *= 2
    for b in bounds:
        s |= {b - 1, b, b + 1}
    s |= {8 * k + 1 for k in range(0, cap // 8, max(1, cap // 8 // 64))}
    return sorted(x for x in s if 1 <= x <= cap)


class _BuiltinMM:
    """Self-test target: out = x @ w.T in bf16."""
    out_dtype = torch.bfloat16

    def __init__(self, n=512, k=1024):
        self.n, self.k = n, k
        self.w = None

    def n_out(self, m):
        return self.n

    def make_inputs(self, m, kind, gen):
        if self.w is None:
            self.w = (torch.randn(self.n, self.k, generator=gen, device="cuda") * self.k ** -0.5).bfloat16()
        if kind == "ones":
            return torch.ones(m, self.k, device="cuda", dtype=torch.bfloat16), torch.ones_like(self.w)
        if kind == "zero":
            return torch.zeros(m, self.k, device="cuda", dtype=torch.bfloat16), self.w
        if kind == "alt":
            return (torch.arange(self.k, device="cuda") % 2 * 2 - 1).bfloat16().expand(m, self.k).contiguous(), self.w
        x = torch.randn(m, self.k, generator=gen, device="cuda").bfloat16()
        if kind == "specials":
            rows = self.bad_rows(m)
            for r, v in zip(rows, (float("nan"), float("inf"), float("-inf"))):
                x[r, 3 + r % 5] = v
        return x, self.w

    def bad_rows(self, m):
        return sorted({0, m // 2, m - 1})

    def run(self, inputs, out):
        x, w = inputs
        torch.mm(x, w.t(), out=out)

    def reference(self, inputs):
        x, w = inputs
        return x.double() @ w.double().t()

    def exact_ones(self, m):
        return float(self.k)

    def baseline(self, inputs):
        return None


def load_target(spec):
    if spec == "builtin:mm":
        return _BuiltinMM()
    path, _, fac = spec.rpartition(":")
    sp = importlib.util.spec_from_file_location("canary_target", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, fac)()


def fill_value(dtype):
    return float("nan") if dtype.is_floating_point else -13


def call(t, inputs, b, m, graph, fresh_inputs=None):
    """Run once (eager) or capture + replay twice with a refill and new inputs before each replay; returns final inputs."""
    fv = fill_value(b.dtype)
    if not graph:
        t.run(inputs, b[:m])
        torch.cuda.synchronize()
        return inputs
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # warm-up outside capture (lazy init, autotune)
        t.run(inputs, b[:m])
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        t.run(inputs, b[:m])
    for rep in range(2):
        if rep == 1 and fresh_inputs is not None:
            for dst, src in zip(inputs if isinstance(inputs, (list, tuple)) else [inputs],
                                fresh_inputs if isinstance(fresh_inputs, (list, tuple)) else [fresh_inputs]):
                dst.copy_(src)
        b.fill_(fv)
        g.replay()
        torch.cuda.synchronize()
    return inputs


def canary_touched(b, m):
    """Number of canary rows (after row m) that no longer hold only the fill value."""
    tail = b[m:]
    if b.dtype.is_floating_point:
        return int((~tail.isnan()).any(-1).sum())
    return int((tail != fill_value(b.dtype)).any(-1).sum())


def part_int(t, ms, canary, gen, log):
    fail = n = 0
    for m in ms:
        exp = t.exact_ones(m) if hasattr(t, "exact_ones") else None
        if exp is None:
            continue
        for graph in (False, True):
            inputs = t.make_inputs(m, "ones", gen)
            b = torch.full((m + canary, t.n_out(m)), fill_value(t.out_dtype), device="cuda", dtype=t.out_dtype)
            call(t, inputs, b, m, graph)
            n += 1
            vbad = int((b[:m].double() != exp).any(-1).sum())
            cbad = canary_touched(b, m)
            if vbad or cbad:
                fail += 1
                log(dict(part="int", m=m, graph=graph, value_rows_bad=vbad, canary_rows_touched=cbad))
    log(dict(part="int", summary=True, cases=n, fail=fail))
    return fail


def row_errors(out, ref, rows, base=None):
    """Diagnostic, not a verdict: of the given rows, the one with the largest absolute error; its max and RMS error,
    and the baseline op's at the same row."""
    if not bool(rows.any()):
        return dict(row=None, max_err=0.0, rms_err=0.0)
    idx = rows.nonzero()[:, 0]
    r = int(idx[int((out[idx] - ref[idx]).abs().amax(-1).argmax())])
    e = (out[r] - ref[r]).abs()
    rec = dict(row=r, max_err=float(e.max()), rms_err=float(e.pow(2).mean().sqrt()))
    if base is not None:
        eb = (base[r] - ref[r]).abs()
        rec.update(max_err_baseline=float(eb.max()), rms_err_baseline=float(eb.pow(2).mean().sqrt()))
    return rec


def part_num(t, ms, canary, gen, log):
    fail = n = 0
    worst = {}
    fv = fill_value(t.out_dtype)
    for m in ms:
        for kind in ("randn", "zero", "alt", "specials"):
            for graph in ((False, True) if kind == "randn" else (False,)):
                inputs = t.make_inputs(m, kind, gen)
                fresh = t.make_inputs(m, kind, gen) if graph else None
                b = torch.full((m + canary, t.n_out(m)), fv, device="cuda", dtype=t.out_dtype)
                old = t.reference(inputs).double().clone() if graph else None  # what a replay on stale inputs gives
                inputs = call(t, inputs, b, m, graph, fresh)
                n += 1
                out = b[:m].double()
                ref = t.reference(inputs).double()
                rows_ok = torch.isfinite(ref).all(-1)
                mask_ok = bool((out.isnan() == ref.isnan()).all() and (out.isinf() == ref.isinf()).all()
                               and (out[ref.isinf()] == ref[ref.isinf()]).all())
                # an unwritten element is still NaN while the reference is finite: caught by mask_ok
                cbad = canary_touched(b, m)
                stale = int((((out - old).norm(dim=-1) < (out - ref).norm(dim=-1)) & rows_ok).sum()) if graph else 0
                st = t.baseline(inputs) if hasattr(t, "baseline") else None
                rec = dict(part="num", m=m, x=kind, graph=graph, mask_ok=mask_ok, canary_rows_touched=cbad,
                           stale_rows=stale, **row_errors(out, ref, rows_ok, None if st is None else st.double()))
                bad = (not mask_ok) or cbad or stale or (kind == "zero" and bool((out != 0).any()))
                if kind not in worst or rec["max_err"] > worst[kind]["max_err"]:
                    worst[kind] = rec
                if bad:
                    fail += 1
                    log(rec)
    keys = ("m", "row", "max_err", "rms_err", "max_err_baseline", "rms_err_baseline")
    log(dict(part="num", summary=True, cases=n, fail=fail,
             worst={k: {key: v[key] for key in keys if key in v} for k, v in worst.items()}))
    return fail


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True)
    ap.add_argument("--part", default="all", choices=["int", "num", "all"])
    ap.add_argument("--ms", default="", help="comma list of M (default: shape_sweep)")
    ap.add_argument("--cap", type=int, default=32768)
    ap.add_argument("--bounds", default="", help="config boundaries (dispatch-table / tile / threshold edges)")
    ap.add_argument("--canary", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    torch.cuda.set_device(0)
    t = load_target(a.target)
    ms = [int(v) for v in a.ms.split(",") if v] or shape_sweep(cap=a.cap, bounds=[int(v) for v in a.bounds.split(",") if v])
    gen = torch.Generator(device="cuda").manual_seed(a.seed)

    def log(d):
        print(json.dumps(d), flush=True)

    tot = 0
    if a.part in ("int", "all"):
        tot += part_int(t, ms, a.canary, gen, log)
    if a.part in ("num", "all"):
        tot += part_num(t, ms, a.canary, gen, log)
    log(dict(done=True, fail=tot))
    sys.exit(1 if tot else 0)


if __name__ == "__main__":
    main()
