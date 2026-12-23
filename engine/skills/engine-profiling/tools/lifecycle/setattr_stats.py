# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-window counts of lazy-load stalls after the engine is ready (measurement only).

Reads events_after_up.tsv written by jit_analyze.py and prints, per load window (window names from phases.txt; events
outside every window are grouped as "gap"): the number and per-GPU total of slow cuKernelSetAttribute calls (> 5 ms;
this is how cuBLASLt's lazy kernel loading shows up, because the call waits for the GPU to drain), the longest one, how
many took > 100 ms, new nvjet kernels, Triton compiles and the longest module load. Then totals per window-name prefix
(e.g. p1 = cold pass, p2 = warm pass).
API time is a host-side upper bound and is mostly hidden behind running GPU work: read the wall-clock cost from the
cold-minus-warm difference of the same window, not from these sums.

usage: setattr_stats.py [--tp 8] <run dir> [<run dir> ...]
"""
import collections, os, sys

av = sys.argv[1:]
if not av or "-h" in av or "--help" in av:
    print(__doc__.strip())
    sys.exit(0)
TP = 8
if "--tp" in av:
    i = av.index("--tp"); TP = int(av[i + 1]); del av[i:i + 2]
for L in av:
    p = os.path.join(L, "events_after_up.tsv")
    if not os.path.exists(p):
        print(f"## {L}: no events"); continue
    sa = collections.defaultdict(lambda: [0, 0.0, 0.0, 0])  # n>5ms, sum ms, max ms, n>100ms
    nj = collections.defaultdict(set)
    tri = collections.Counter()
    load = collections.defaultdict(float)
    for ln in open(p):
        f = ln.rstrip("\n").split("\t")
        ph, kind, cat, dur, name = f[1], f[5], f[6], float(f[7]), f[8]
        rung = ph if ph[:1] == "p" else "gap"
        if kind == "ATTR" and name == "cuKernelSetAttribute" and dur > 5:
            e = sa[rung]; e[0] += 1; e[1] += dur; e[2] = max(e[2], dur); e[3] += dur > 100
        elif kind == "FIRST" and name.startswith("nvjet"):
            nj[rung].add(name)
        elif kind == "triton_compile":
            tri[rung] += 1
        elif kind == "triton_load" or (kind == "API" and name == "cuModuleLoadData"):
            load[rung] = max(load[rung], dur)
    print(f"## {L}")
    print("| window | setattr >5ms (all ranks) | per rank ms | max ms | >100ms | new nvjet kernels | triton compiles | max module load ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    rungs = sorted(set(sa) | set(nj) | set(tri) | set(load), key=lambda r: (r[:2], int(r[3:]) if r[3:].isdigit() else 0))
    tot = collections.defaultdict(lambda: [0, 0.0])
    for r in rungs:
        n, s, m, h = sa[r]
        print(f"| {r} | {n} | {s / TP:.0f} | {m:.0f} | {h} | {len(nj[r])} | {tri[r]} | {load[r]:.0f} |")
        tot[r[:2]][0] += n; tot[r[:2]][1] += s
    for k, (n, s) in sorted(tot.items()):
        print(f"- {k}: setattr >5 ms {n} events, {s / TP:.0f} ms per rank")
