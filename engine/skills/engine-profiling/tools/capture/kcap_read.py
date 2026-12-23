#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read kcap output: a report per point, or one snapshot over the load levels for the packager.

    kcap_read.py report DIR [--rank R|all] [--top N]
    kcap_read.py snapshot --counts LEVEL=DIR ... [--dumps LEVEL=DIR ...] [--share LEVEL=X ...] [--rank R|all] -o OUT

DIR is one KCAP_DIR. `--counts` dirs come from the as-served pass (graphs on), `--dumps` dirs from the eager pass.
Calls are turned into a rate per level (calls / window seconds) and mixed by the levels' time shares (equal unless
--share is given), so a level with a longer window does not count for more. Ranks: the lowest rank found in a dir
unless --rank says otherwise (tensor-parallel ranks repeat the same calls); counts, windows and dumps all come from
that rank, and a rank that is not there is an error. A snapshot whose counts hit kcap's key limit ("__overflow__")
is refused: raise MAX_KEYS or narrow the key, and capture again.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict


def pick_rank(files: list[dict], rank="min"):
    """The rank to read: None for all (no rank recorded, or --rank all); an error if the asked rank is missing."""
    ranks = sorted({f["rank"] for f in files if f.get("rank") is not None})
    if rank == "all" or not ranks:
        return None
    want = ranks[0] if rank == "min" else int(rank)
    if want not in ranks:
        raise SystemExit(f"rank {want} not found (ranks: {ranks})")
    return want


def load_counts(d: str, rank="min") -> list[dict]:
    files = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "counts.*.json")))]
    files = [f for f in files if f.get("points") or f.get("patched")]
    want = pick_rank(files, rank) if files else None
    return files if want is None else [f for f in files if f.get("rank") == want]


def merge(files: list[dict]) -> tuple[dict, float, dict]:
    pts = defaultdict(lambda: defaultdict(lambda: {"calls": 0, "graph": 0, "eager": 0}))
    props = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    errors = defaultdict(int)
    window = 0.0
    for f in files:
        window = max(window, f.get("window_s", 0.0))
        for p, keys in f.get("points", {}).items():
            for k, v in keys.items():
                for a in ("calls", "graph", "eager"):
                    pts[p][k][a] += v.get(a, 0)
        for p, keys in f.get("props", {}).items():
            for k, vals in keys.items():
                for pv, n in vals.items():
                    props[p][k][pv] += n
        for e, n in f.get("errors", {}).items():
            errors[e] += n
    return pts, window, {"props": props, "errors": dict(errors)}


def load_dumps(d: str, rank="min") -> dict:
    out = defaultdict(lambda: defaultdict(list))
    rows = [json.loads(line) for f in glob.glob(os.path.join(d, "dumps", "index.*.jsonl")) for line in open(f)]
    want = pick_rank(rows, rank) if rows else None
    for r in rows:
        if want is not None and r.get("rank") != want:
            continue
        out[r["point"]][r["key"]].append({"file": os.path.join(d, r["file"]), "props": r.get("props"),
                                          "shared": {k: (os.path.join(d, v) if isinstance(v, str) else v)
                                                     for k, v in r.get("shared", {}).items()},
                                          "dtypes": r.get("dtypes", {})})
    return out


def report(args):
    pts, window, extra = merge(load_counts(args.dir, args.rank))
    dumps = load_dumps(args.dir, args.rank)
    print(f"{args.dir}: window {window:.1f} s")
    for p in sorted(set(pts) | set(dumps)):
        keys = pts.get(p, {})
        total = sum(v["calls"] for v in keys.values()) or 1
        print(f"\n## {p}: {sum(v['calls'] for v in keys.values())} calls, {len(keys)} keys, "
              f"{sum(len(v) for v in dumps.get(p, {}).values())} dumps")
        for k, v in sorted(keys.items(), key=lambda kv: -kv[1]["calls"])[: args.top]:
            print(f"  {v['calls'] / total:7.2%}  {v['calls']:>9}  graph {v['graph']:>9}  eager {v['eager']:>7}"
                  f"  dumps {len(dumps.get(p, {}).get(k, [])):>3}  {k}")
    if extra["errors"]:
        print("\nerrors:", json.dumps(extra["errors"], indent=1))


def snapshot(args):
    def pairs(items):
        return dict(i.split("=", 1) for i in items or [])

    counts, dumps, share = pairs(args.counts), pairs(args.dumps), {k: float(v) for k, v in pairs(args.share).items()}
    levels = list(counts)
    if not share:
        share = {lv: 1.0 / len(levels) for lv in levels}
    s = sum(share.get(lv, 0.0) for lv in levels)
    share = {lv: share.get(lv, 0.0) / s for lv in levels}
    points = defaultdict(lambda: defaultdict(lambda: {"rate": 0.0, "graph": 0, "eager": 0, "by_level": {}}))
    meta = {"levels": {}, "errors": {}}
    for lv in levels:
        pts, window, extra = merge(load_counts(counts[lv], args.rank))
        meta["levels"][lv] = {"dir": os.path.abspath(counts[lv]), "window_s": window, "share": share[lv]}
        meta["errors"][lv] = extra["errors"]
        over = sorted(p for p, keys in pts.items() if "__overflow__" in keys)
        if over:
            raise SystemExit(f"{counts[lv]}: calls past kcap's key limit at {over}: narrow the key or raise MAX_KEYS")
        for p, keys in pts.items():
            for k, v in keys.items():
                e = points[p][k]
                rate = v["calls"] / window if window else 0.0
                e["rate"] += share[lv] * rate
                e["graph"] += v["graph"]
                e["eager"] += v["eager"]
                e["by_level"][lv] = {"calls": v["calls"], "rate": rate}
    for p, keys in points.items():
        tot = sum(e["rate"] for e in keys.values()) or 1.0
        for e in keys.values():
            e["share"] = e["rate"] / tot
    dump_keys = defaultdict(lambda: defaultdict(lambda: {"dumps": [], "props": defaultdict(int)}))
    for lv, d in dumps.items():
        _, _, extra = merge(load_counts(d, args.rank))
        for p, keys in load_dumps(d, args.rank).items():
            for k, rows in keys.items():
                for r in rows:
                    dump_keys[p][k]["dumps"].append({**r, "level": lv})
        for p, keys in extra["props"].items():
            for k, vals in keys.items():
                for pv, n in vals.items():
                    dump_keys[p][k]["props"][pv] += n
    out = {"version": 1, **meta, "points": points, "dump_keys": dump_keys}
    with open(args.o, "w") as f:
        json.dump(out, f, indent=1, default=lambda x: dict(x))
    print(f"{args.o}: {len(points)} points over {len(levels)} levels; dumps for {len(dump_keys)} points")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("dir")
    r.add_argument("--rank", default="min")
    r.add_argument("--top", type=int, default=20)
    s = sub.add_parser("snapshot")
    s.add_argument("--counts", nargs="+", required=True, metavar="LEVEL=DIR")
    s.add_argument("--dumps", nargs="*", metavar="LEVEL=DIR")
    s.add_argument("--share", nargs="*", metavar="LEVEL=X")
    s.add_argument("--rank", default="min")
    s.add_argument("-o", required=True)
    a = ap.parse_args()
    report(a) if a.cmd == "report" else snapshot(a)


if __name__ == "__main__":
    main()
