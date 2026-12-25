#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analyze a torch.cuda.memory._snapshot() pickle without torch (plain dicts / lists).

Replays device_traces (allocations recorded since _record_memory_history started):
  - peak of live allocated bytes inside the window, and the live allocations at that peak grouped by call site;
  - segment_alloc events (reserved growth) grouped by call site;
  - current segments: total reserved, allocated, by pool (graph pools vs the caching allocator).
Call site = the innermost frames under the package path (default "sglang"; falls back to the first frame).
usage: snap_analyze.py snap.pkl [top_n] [--pkg sglang] [--device 0]
Take the snapshot on the rank you care about: torch.cuda.memory._record_memory_history(max_entries=...) before the
phase (e.g. before graph capture, or before the first big request after a flush), torch.cuda.memory._dump_snapshot(path)
after it. Diff two snapshots (before / after a change) to find who grew the graph pool or the reserved peak.
"""
import collections
import pickle
import sys


PKG = "sglang"


def site(frames, depth=3):
    sg = [f for f in frames if PKG in f.get("filename", "") and "/torch/" not in f.get("filename", "")]
    use = sg[:depth] if sg else frames[:1]
    return " <- ".join(f"{f['filename'].split(PKG + '/')[-1]}:{f['line']}({f['name']})" for f in use)


def main():
    global PKG
    av = sys.argv[1:]
    opt = {k: av[av.index(k) + 1] for k in ("--pkg", "--device") if k in av}
    pos = [x for i, x in enumerate(av) if not x.startswith("--") and (i == 0 or av[i - 1] not in ("--pkg", "--device"))]
    if not pos:
        print(__doc__.strip())
        sys.exit(2)
    PKG = opt.get("--pkg", PKG)
    dev = int(opt.get("--device", 0))
    # engine-checklist/tools/README.md:8-13 documents the split: exit 1 when a check flags something, exit 2 for
    # empty / unreadable / mismatched input, and the reader is asked to verify the code with broken inputs. A
    # missing path, a truncated download and a non-snapshot pickle were tracebacks with exit 1, i.e.
    # indistinguishable from a check that failed on its own merits.
    try:
        with open(pos[0], "rb") as fh:
            snap = pickle.load(fh)
    except OSError as exc:
        print(f"ERROR: cannot read snapshot {pos[0]}: {exc}")
        sys.exit(2)
    except Exception as exc:
        print(f"ERROR: {pos[0]} is not a memory snapshot pickle ({type(exc).__name__}: {exc})")
        sys.exit(2)
    if not isinstance(snap, dict):
        print(f"ERROR: {pos[0]} unpickled to {type(snap).__name__}, not the snapshot dict")
        sys.exit(2)
    top = int(pos[1]) if len(pos) > 1 else 12
    segs = snap.get("segments", [])
    by_pool = collections.Counter()
    for s in segs:
        by_pool[(str(s.get("segment_pool_id")), s.get("segment_type"))] += s["total_size"]
    tot = sum(s["total_size"] for s in segs)
    alloc = sum(s.get("allocated_size", 0) for s in segs)
    print(f"segments {len(segs)}: reserved {tot / 2**30:.2f} GiB, allocated {alloc / 2**30:.2f} GiB")
    for (pool, typ), b in by_pool.most_common(8):
        print(f"  pool {pool} {typ}: {b / 2**30:.2f} GiB")
    traces = snap.get("device_traces", [[]])
    # A device index the snapshot does not have used to fall through to an empty trace, so the report printed
    # "trace events 0; window peak of live allocations 0.00 GiB" -- the same words a genuinely empty recording
    # window produces. capture/kcap_read.py:34 names the same class of problem ("rank N not found (ranks: ...)")
    # instead of returning a blank read.
    if not isinstance(traces, list) or len(traces) <= dev:
        n = len(traces) if isinstance(traces, list) else 0
        print(f"ERROR: no trace for device {dev}: the snapshot has {n} device trace(s)")
        sys.exit(2)
    tr = traces[dev]
    # The live set at the peak is rebuilt once from the recorded events instead of copied on every new peak:
    # a trace whose live set only grows (graph capture, warmup) is a new peak at every event, so dict(live)
    # made the pass O(n^2) on exactly the large windows this tool exists to read.
    live, cur, peak, peak_at, seg_sites = {}, 0, 0, -1, collections.Counter()
    alloc_rec = {}
    for i, e in enumerate(tr):
        a = e.get("action")
        if a == "alloc":
            rec = (e["size"], site(e.get("frames", [])))
            live[e["addr"]] = rec
            alloc_rec[i] = rec
            cur += e["size"]
            if cur > peak:
                peak, peak_at = cur, i
        elif a in ("free_completed",):
            if e["addr"] in live:
                cur -= live.pop(e["addr"])[0]
        elif a == "segment_alloc":
            seg_sites[site(e.get("frames", []))] += e["size"]
    peak_live = None
    if peak_at >= 0:
        at_peak = {}
        for i, e in enumerate(tr[:peak_at + 1]):
            a = e.get("action")
            if a == "alloc":
                at_peak[e["addr"]] = alloc_rec[i]
            elif a in ("free_completed",):
                at_peak.pop(e["addr"], None)
        peak_live = at_peak
    print(f"trace events {len(tr)}; window peak of live allocations (since recording) {peak / 2**30:.2f} GiB")
    if peak_live:
        g = collections.Counter()
        n = collections.Counter()
        for sz, st in peak_live.values():
            g[st] += sz
            n[st] += 1
        print("live at peak, by call site:")
        for st, b in g.most_common(top):
            print(f"  {b / 2**20:9.1f} MiB  x{n[st]:<4d} {st}")
    if seg_sites:
        print(f"segment_alloc (reserved growth) in window: {sum(seg_sites.values()) / 2**30:.2f} GiB")
        for st, b in seg_sites.most_common(top):
            print(f"  {b / 2**20:9.1f} MiB  {st}")


if __name__ == "__main__":
    main()
