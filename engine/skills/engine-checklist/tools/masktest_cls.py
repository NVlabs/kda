#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""masktest_cls.py <records.jsonl>: tree-mask leak test (descendant perturbation), per node class.

Measurement (you write it as a debug overlay on the verify step; see tools/README.md): on some tree-verify steps run the
verify forward three times -- control (the same input again), perturbed (in SOME request rows, e.g. the even ones, pick
a node v and replace its STRICT descendants with random tokens; leave the other rows untouched as the same-forward
control), real -- and log one JSON line per test:
  {"kind": "decode"|"mixed", "R": <rows in the batch>, "cls": [class per node], "mean_p": [...], "maxd_p": [...],
   "am_p": [0/1 argmax changed], "mean_c": [...], "maxd_c": [...], "am_c": [...]}
where *_p compare perturbed vs real and *_c control vs real, per node (mean / max |delta logit|, argmax changed).

Classes: 0 a node of an UNPERTURBED request row, 1 the perturbed node v, 2 an ancestor of v, 3 another non-descendant
of v in the same tree, 4 a descendant of v (must change: the positive control).
A mask leak (a node attends to a non-ancestor) shows as classes 1 / 2 / 3 changing clearly more than class 0 in the same
forwards; batch-composition numerics move every class alike, so never test against "bitwise unchanged". The paired test
per forward compares mean |d| over class-1 (and 1 + 2, and 3) nodes against class-0 nodes of the same forward; forwards
without an unperturbed row (R == 1, or every row perturbed) cannot be paired and are skipped.
Expected for a correct mask: paired differences ~0 within a few standard errors (the sample standard error; a single
paired forward has none, so its line reads "std err n/a" rather than 0.00000) ("no leak detected on these samples"); class 4 changes
(that only shows the perturbation took effect). To show the test CAN detect a leak, also run a deliberately broken mask
(one wrong attention edge) and check it is flagged.
Prints a report and applies no threshold. Exit code 2 if the input has no records with "cls".
"""
import json
import statistics as st
import sys
from collections import defaultdict



def bad(msg):
    print(f"[masktest] ERROR {msg}")
    sys.exit(2)


if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
    sys.exit(__doc__)
rs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rs = [r for r in rs if "cls" in r]
if not rs:
    bad(f"no records with 'cls' in {sys.argv[1]}")
print(f"{len(rs)} tests (decode {sum(r['kind'] == 'decode' for r in rs)}, mixed {sum(r['kind'] == 'mixed' for r in rs)}), "
      f"R {min(r['R'] for r in rs)}..{max(r['R'] for r in rs)}")
NAMES = {0: "other request", 1: "perturbed node v", 2: "ancestor of v", 3: "other non-desc", 4: "descendant (must change)"}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


for scope, sel in (("all tests", lambda r: True), ("R >= 2", lambda r: r["R"] >= 2), ("R == 1", lambda r: r["R"] == 1),
                   ("mixed", lambda r: r["kind"] == "mixed")):
    agg = defaultdict(lambda: {"mp": [], "mc": [], "xp": [], "xc": [], "ap": 0, "ac": 0, "eq": 0, "eqc": 0})
    for r in rs:
        if not sel(r):
            continue
        for k, c in enumerate(r["cls"]):
            a = agg[c]
            a["mp"].append(r["mean_p"][k]); a["mc"].append(r["mean_c"][k]); a["xp"].append(r["maxd_p"][k]); a["xc"].append(r["maxd_c"][k])
            a["ap"] += r["am_p"][k]; a["ac"] += r["am_c"][k]; a["eq"] += r["maxd_p"][k] == 0; a["eqc"] += r["maxd_c"][k] == 0
    print(f"\n== {scope}")
    print(f"{'class':26} {'nodes':>6} | {'pert: =bits':>11} {'mean|d| med':>11} {'p90':>7} {'max|d| med':>10} {'argmax chg':>10} | "
          f"{'ctrl: =bits':>11} {'mean|d| med':>11} {'argmax chg':>10}")
    for c in sorted(agg):
        a = agg[c]; n = len(a["mp"])
        print(f"{NAMES[c]:26} {n:6d} | {a['eq'] / n:11.1%} {st.median(a['mp']):11.5f} {q(a['mp'], .9):7.4f} {st.median(a['xp']):10.3f} {a['ap'] / n:10.2%} | "
              f"{a['eqc'] / n:11.1%} {st.median(a['mc']):11.5f} {a['ac'] / n:10.2%}")

# paired, per forward with other-request rows
pairs1, pairs12, pairs3 = [], [], []
for r in rs:
    if r["R"] < 2:
        continue
    by = defaultdict(list)
    for k, c in enumerate(r["cls"]):
        by[c].append(r["mean_p"][k])
    if by[0] and by[1]:
        pairs1.append(st.mean(by[1]) - st.mean(by[0]))
    if by[0] and (by[1] or by[2]):
        pairs12.append(st.mean(by[1] + by[2]) - st.mean(by[0]))
    if by[0] and by[3]:
        pairs3.append(st.mean(by[3]) - st.mean(by[0]))
for name, ps in (("v - other request", pairs1), ("(v + ancestors) - other request", pairs12), ("other non-desc - other request", pairs3)):
    if ps:
        m = st.mean(ps)
        # The docstring's verdict is "within a few standard errors", so this number is read as a confidence. pstdev
        # understates it (by 29% at n 2), and with a single forward it is exactly 0.0 -- report n/a instead.
        sem = st.stdev(ps) / len(ps) ** 0.5 if len(ps) > 1 else None
        sem_s = "n/a   " if sem is None else f"{sem:.5f}"
        print(f"paired mean|d| {name:34}: {m:+.5f} (std err {sem_s}, n {len(ps)}, positive {sum(p > 0 for p in ps)})")
