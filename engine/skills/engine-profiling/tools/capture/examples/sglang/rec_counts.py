#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn the recorder's step rows into kcap counts, for axes that change per graph replay (context lengths).

    rec_counts.py KCAP_DIR [--point step] [--rank R] [--key 'mode=mode' 'bs=bs' 'ctx_max_p2=p2(max(ctx))' ...]

A Python hook runs when a graph is captured, not when it is replayed, so kcap's keys under graphs hold only what is
fixed per graph. The recorder (recorder.py) logs every step, replayed or not, with each request's context. This
writes KCAP_DIR/counts.rec.json in kcap's format: one call per step inside kcap's windows, under a key built from
the row, so kcap_read.py and package.py treat it as one more point. An op called once per layer per step has the
same shares as the steps.

Key expressions see the row's fields and: ctx (per request: prefix + ext on extend steps, seq otherwise),
new (per request new tokens: ext, or 1), p2 (next power of 2), sum, max, min, len.

Ranks: tensor-parallel ranks log the same steps, so one rank is read: the step log (rec_<pid>.jsonl) and the kcap
windows of the same process (pid), by default the lowest rank's. Its counts are written as that rank's.
"""

import argparse
import glob
import json
import math
import os
from collections import defaultdict


def p2(n):
    return 0 if n <= 0 else 1 << math.ceil(math.log2(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--point", default="step")
    ap.add_argument("--rank", type=int, default=None, help="default: the lowest rank with a step log")
    ap.add_argument("--key", nargs="*", default=["mode=mode", "bs=bs", "ctx_max_p2=p2(max(ctx) if ctx else 0)"])
    a = ap.parse_args()
    procs = {}  # pid -> (rank, closed windows) of every kcap process with a step log
    for f in glob.glob(os.path.join(a.dir, "counts.*.json")):
        if f.endswith("counts.rec.json"):
            continue
        c = json.load(open(f))
        rec = os.path.join(a.dir, "rec", f"rec_{c.get('pid')}.jsonl")
        if os.path.exists(rec):
            procs[c["pid"]] = (c.get("rank"), [(w0, w1) for w0, w1 in c.get("windows", []) if w1 is not None])
    if not procs:
        raise SystemExit(f"need rec/rec_<pid>.jsonl beside a kcap counts.<pid>.json in {a.dir}")
    ranks = sorted(r for r, _ in procs.values() if r is not None)
    want = a.rank if a.rank is not None else (ranks[0] if ranks else None)
    pids = [pid for pid, (r, _) in procs.items() if r == want]
    if len(pids) != 1:
        raise SystemExit(f"rank {want}: {len(pids)} processes with a step log (ranks {ranks}); pass --rank")
    pid = pids[0]
    windows = sorted(set(procs[pid][1]))
    wsum = sum(w1 - w0 for w0, w1 in windows)
    recs = [os.path.join(a.dir, "rec", f"rec_{pid}.jsonl")]
    if not windows:
        raise SystemExit(f"no closed kcap window for pid {pid} in {a.dir}")
    exprs = dict(k.split("=", 1) for k in a.key)
    calls = defaultdict(int)
    for line in open(recs[0]):
        r = json.loads(line)
        if not any(w0 <= r.get("t", 0) <= w1 for w0, w1 in windows):
            continue
        ext = r.get("ext")
        ctx = [p + e for p, e in zip(r["prefix"], ext)] if ext is not None else r.get("seq", [])
        env = {**r, "ctx": ctx, "new": ext if ext is not None else [1] * len(ctx),
               "p2": p2, "sum": sum, "max": max, "min": min, "len": len}
        key = {k: eval(e, {"__builtins__": {}}, env) for k, e in exprs.items()}
        calls[json.dumps(key, sort_keys=True, separators=(",", ":"))] += 1
    out = {"version": 1, "pid": "rec", "rank": want, "window_s": wsum, "patched": [a.point],
           "points": {a.point: {k: {"calls": n, "graph": 0, "eager": n} for k, n in calls.items()}},
           "props": {}, "graphs": {}, "errors": {}, "source": recs[0]}
    json.dump(out, open(os.path.join(a.dir, "counts.rec.json"), "w"))
    print(f"{a.dir}: {sum(calls.values())} steps in {len(windows)} windows ({wsum:.0f} s), {len(calls)} keys")


if __name__ == "__main__":
    main()
