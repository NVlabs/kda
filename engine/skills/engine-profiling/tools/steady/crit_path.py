#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Critical-path attribution of GPU work in a window (one graph replay, one step on one rank, ...).

idle      = window span - |union of all activity intervals| (time nothing ran at all).
crit path = walk back from the activity that ends last. At each activity X, charge X for [eff_start(X), end of the
            segment] and step to its predecessor: the previous activity on X's stream when X started right as that one
            ended (same-stream order; a PDL kernel launched early and waiting is clamped to its predecessor's end, so the
            wait goes to the predecessor), otherwise the activity that ended last at or before eff_start(X). A gap between
            the predecessor's end and eff_start(X) is charged to '[gap: idle]' where nothing ran and to
            '[gap: off-path busy]' where only off-path work ran. On-path charges + gap charges = window span.
Work fully hidden under a longer activity (e.g. a side-stream kernel inside a long main-stream kernel) is off the path
and gets 0; 'raw' still shows its own duration.
This is a heuristic on start / end times only: cross-stream dependencies (events, graph edges) are guessed as "whatever
finished last before I started", and the path does not prove how much removing a kernel saves (measure that with a
paired run). Single device only: a cross-rank wait shows up as a long collective, not as the remote cause.
Without a stream column / 4th JSON field every activity is treated as its own stream (no PDL clamping).

  crit_path.py FILE [FILE ...] [--group it,rank] [--names kernel_names.csv] [--filter COL=VAL ...] [--top 40]

FILE: CSV (.csv / .csv.gz) with columns name (or name_id + --names), start_ns, dur_ns [, stream]; or JSON
{"seq": [[name, start, dur(, stream)], ...]}. With --group, each distinct value of the group columns is one window and
results are averaged over windows (e.g. --group it,rank on nsys_step_reduce.py's kernels_sample.csv.gz with
--filter kind=decode --filter rank=0).
Self-test: {"seq": [["main", 0, 100], ["side", 20, 10]]} -> span 100, idle 0, main 100, side 0.
"""
import argparse, bisect, collections, csv, gzip, json, re


def short(n):
    n = re.sub(r"^void ", "", str(n))
    n = re.sub(r"\(.*", "", n)
    return n[:100]


def windows(path, a, names):
    """Yield lists of (start, end, name, stream); stream None = unknown."""
    if path.endswith(".json"):
        d = json.load(open(path))
        yield [(float(x[1]), float(x[1]) + float(x[2]), x[0], x[3] if len(x) > 3 else None) for x in d["seq"]]
        return
    op = gzip.open if path.endswith(".gz") else open
    flt = [f.split("=", 1) for f in a.filter]
    G = collections.defaultdict(list)
    with op(path, "rt") as f:
        for r in csv.DictReader(f):
            if any(r.get(k) != v for k, v in flt):
                continue
            nm = r.get("name") or names.get(r.get("name_id"), r.get("name_id"))
            st, du = float(r["start_ns"]), float(r["dur_ns"])
            G[tuple(r.get(g) for g in a.group)].append((st, st + du, nm, r.get(a.stream_col)))
    for k in sorted(G):
        yield G[k]


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


class Cover:
    """Length of the union of intervals inside [a, b), via merged intervals + prefix sums."""
    def __init__(self, iv):
        self.m = merge(iv); self.st = [x[0] for x in self.m]; self.cum = [0.0]
        for s, e in self.m:
            self.cum.append(self.cum[-1] + e - s)
        self.total = self.cum[-1]

    def upto(self, t):
        i = bisect.bisect_right(self.st, t)  # intervals starting at or before t
        if i == 0:
            return 0.0
        s, e = self.m[i - 1]
        return self.cum[i - 1] + (min(t, e) - s)

    def within(self, a, b):
        return self.upto(b) - self.upto(a)


def attribute(ks):
    """ks: [(start, end, name, stream)]. Returns (span, idle, {name: on-path time}, gap_idle, gap_busy)."""
    n = len(ks)
    t0 = min(k[0] for k in ks); t1 = max(k[1] for k in ks)
    cov = Cover([(k[0], k[1]) for k in ks])
    idle = (t1 - t0) - cov.total
    # same-stream predecessor and effective start (clamped to the predecessor's end)
    prev = [None] * n; eff = [k[0] for k in ks]
    bys = collections.defaultdict(list)
    for i, k in enumerate(ks):
        if k[3] is not None:
            bys[k[3]].append(i)
    for idx in bys.values():
        idx.sort(key=lambda i: (ks[i][0], ks[i][1]))
        for p, i in zip(idx, idx[1:]):
            prev[i] = p
            eff[i] = min(max(ks[i][0], ks[p][1]), ks[i][1])
    order = sorted(range(n), key=lambda i: ks[i][1])
    ends = [ks[i][1] for i in order]
    used = [False] * n
    charge = collections.defaultdict(float)
    g_idle = g_busy = 0.0

    def gap(a, b):  # time in [a, b) with nothing running vs. only off-path work running
        c = cov.within(a, b)
        return (b - a) - c, c

    cur = order[-1]; seg_end = ks[cur][1]
    while cur is not None:
        used[cur] = True
        s = eff[cur]
        charge[ks[cur][2]] += max(0.0, seg_end - s)
        p = prev[cur]
        if p is None or used[p] or ks[p][1] < s:  # no same-stream hand-off: whatever finished last before s
            j = bisect.bisect_right(ends, s) - 1
            while j >= 0 and used[order[j]]:
                j -= 1
            p = order[j] if j >= 0 else None
        lo = ks[p][1] if p is not None else t0
        if s > lo:
            gi, gb = gap(lo, s); g_idle += gi; g_busy += gb
        cur, seg_end = p, min(lo, s)
    return t1 - t0, idle, charge, g_idle, g_busy


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--group", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--stream-col", dest="stream_col", default="stream")
    ap.add_argument("--filter", action="append", default=[])
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    a.group = [g for g in a.group.split(",") if g]
    names = {}
    if a.names:
        with open(a.names) as f:
            names = {r["name_id"]: r.get("short") or r.get("demangled") for r in csv.DictReader(f)}
    crit = collections.defaultdict(float); raw = collections.defaultdict(float); cnt = collections.defaultdict(float)
    spans, idle = [], []
    for path in a.files:
        for ks in windows(path, a, names):
            if not ks:
                continue
            span, idl, ch, gi, gb = attribute(ks)
            for st, en, nm, _ in ks:
                raw[short(nm)] += en - st; cnt[short(nm)] += 1
            for nm, v in ch.items():
                crit[short(nm)] += v
            crit["[gap: idle]"] += gi; crit["[gap: off-path busy]"] += gb
            spans.append(span); idle.append(idl)
    n = len(spans)
    if not n:
        print("no windows"); return
    S = sum(spans) / n
    unit = 1e3 if a.files[0].endswith((".csv", ".gz")) else 1.0  # ns tables -> us
    print(f"windows {n}: span {S / unit:.1f} us, idle {sum(idle) / n / unit:.1f} us (means; idle = span - union of activities)")
    print("%9s %9s %6s %7s  %s" % ("crit us", "raw us", "%", "count", "kernel"))
    for k, v in sorted(crit.items(), key=lambda kv: -kv[1])[:a.top]:
        print("%9.1f %9.1f %5.1f%% %7.1f  %s" % (v / n / unit, raw.get(k, 0.0) / n / unit, 100 * v / n / S if S else 0.0, cnt.get(k, 0) / n, k))


if __name__ == "__main__":
    main()
