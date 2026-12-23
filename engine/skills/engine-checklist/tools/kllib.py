# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Truncated top-K KL / TV between two engines' logprob rows (pure Python, no deps).

A row is a list of (token_id, logprob) pairs, highest first (K entries). SGLang's raw top-logprob entries are
(logprob, token_id, text-or-None): convert them first (kl_check.py `score` does).
The two top-K lists define a shared partition. Each common token has its own cell.
One tail cell contains the remaining mass on each side. The resulting KL bounds the
full KL from below, up to rounding. A small lower bound does not imply a small full KL.

Reported logprobs are rounded. For tail mass at or below MASS_EPS, dropping the
first distribution's tail term can raise the estimate by about 1.4e-5 per position.
Clamping the second distribution's tail mass to MASS_EPS can only lower it.
The TV bounds assign the tail mass to shared or disjoint tokens.
"""
import math

MASS_EPS = 1e-6


def _clean(row):
    return [(int(t), float(lp)) for t, lp in (row or []) if lp is not None and t is not None]


def kl_tail(pa, pb):
    """Coarse KL(A || B) over common top-K tokens + one OTHER bucket. Returns None if a row is empty."""
    pa, pb = _clean(pa), _clean(pb)
    if not pa or not pb:
        return None
    qa, qb = dict(pa), dict(pb)
    common = [t for t in qa if t in qb]
    kl, sa, sb = 0.0, 0.0, 0.0
    for t in common:
        p, q = math.exp(qa[t]), math.exp(qb[t])
        sa += p
        sb += q
        kl += p * (qa[t] - qb[t])
    po, qo = max(0.0, 1.0 - sa), max(0.0, 1.0 - sb)
    # Returned logprobs are rounded: a top-K that covers ~all mass can sum to 1 +- 1e-7. Treat masses below MASS_EPS as
    # rounding, otherwise an OTHER cell of 1e-7 against 0 would add a spurious ~1e-6 term. Cost: dropping A's tiny OTHER
    # term can overstate the coarse KL by up to ~1.4e-5 per position (see the module docstring).
    if po > MASS_EPS:
        kl += po * (math.log(po) - math.log(max(qo, MASS_EPS)))
    return max(kl, 0.0)  # tiny negatives only from rounding of returned logprobs


def tv_bounds(pa, pb):
    pa, pb = _clean(pa), _clean(pb)
    if not pa or not pb:
        return None
    qa, qb = dict(pa), dict(pb)
    common = [t for t in qa if t in qb]
    d = sum(abs(math.exp(qa[t]) - math.exp(qb[t])) for t in common)
    po = max(0.0, 1.0 - sum(math.exp(qa[t]) for t in common))
    qo = max(0.0, 1.0 - sum(math.exp(qb[t]) for t in common))
    return 0.5 * (d + abs(po - qo)), 0.5 * (d + po + qo)


def truncated_mass(row):
    row = _clean(row)
    return max(0.0, 1.0 - sum(math.exp(lp) for _, lp in row)) if row else None


def top2_gap(row):
    row = _clean(row)
    return row[0][1] - row[1][1] if len(row) >= 2 else None


def top1_dlp(pa, pb):
    """|logprob_A(top1_A) - logprob_B(top1_A)|. If A's top-1 is not in B's top-K, returns (lower bound, True):
    B's logprob is <= B's K-th, so the gap is at least lpA - lpB_K. Never invent a value like -99."""
    pa, pb = _clean(pa), _clean(pb)
    if not pa or not pb:
        return None, False
    t, lpa = pa[0]
    qb = dict(pb)
    if t in qb:
        return abs(lpa - qb[t]), False
    return max(0.0, lpa - min(lp for _, lp in pb)), True


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def summarize(xs):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "p50": quantile(xs, 0.5), "p99": quantile(xs, 0.99), "max": max(xs)}
