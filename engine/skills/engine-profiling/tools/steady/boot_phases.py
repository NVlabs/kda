#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Startup phase breakdown of SGLang engines from their logs (read-only, no GPU).

  boot_phases.py srv1.log [srv2.log ...] [--per-boot]

Each log = one launch. Phases come from SGLang's own log lines (v0.5.23 wording; re-check on another version):
  first timestamped line -> "Init parallel begin" -> "Load weight begin" -> "Load weight end" (target; a second
  begin / end pair = draft) -> "CUDA graph begin" ... last "CUDA graph end" -> first "hierarchical KV host pool"
  (HiCache pinned host pools) -> "fired up". Also: "Engine startup timings" line, safetensors shard progress
  (50 % / 100 % seconds; a flat rate across the two halves means a throughput-limited cold read), Traceback.
Prints p10 / median / p90 over launches; --per-boot prints one row per log.
Timestamps are the log's whole seconds; launcher / container time before the first log line is not visible here
(measure it from your job scheduler's step start).
"""
import datetime, re, statistics as S, sys

TS = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?: TP(\d+))?")
SHARD = re.compile(r"loading shards:\s+(\d+)% Completed \| (\d+)/(\d+) \[(\d+):(\d+)<")


def t(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def parse(p):
    ev, prog = {}, []

    def first(k, v):
        ev.setdefault(k, v)

    with open(p, errors="replace") as f:
        for line in f:
            if "loading shards" in line:
                for m in SHARD.finditer(line):
                    n, tot, mm, ss = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
                    if tot > 1:
                        prog.append((n, tot, 60 * mm + ss))
            m = TS.search(line)
            if not m:
                continue
            tt = t(m.group(1))
            first("log0", tt)
            if "Init parallel begin" in line:
                first("par_b", tt)
            elif "Load weight begin" in line:
                first("load_b", tt) if "load_e" not in ev else first("dload_b", tt)
            elif "Load weight end" in line:
                draft = "load_e" in ev and ("DFlash" in line or "Draft" in line or "draft" in line or "dload_b" in ev)
                ev["dload_e" if draft else "load_e"] = tt
                m2 = re.search(r"mem usage=([\d.]+) GB", line)
                if m2 and not draft:
                    ev["w_gb"] = float(m2.group(1))
            elif "CUDA graph begin" in line:
                first("cg_b", tt)
            elif "CUDA graph end" in line:
                ev["cg_e"] = tt
                m2 = re.search(r"mem usage=([\d.]+) GB", line)
                if m2 and m.group(2) in (None, "0"):  # TP0 lines only
                    ev["cg_gb"] = ev.get("cg_gb", 0.0) + float(m2.group(1))
            elif "hierarchical KV host pool" in line:
                first("hc_b", tt)
            elif "Engine startup timings" in line:
                ev["est"] = line.split("timings (s):", 1)[-1].strip()[:300]
            elif "fired up" in line:
                first("up", tt)
            elif "Traceback" in line:
                first("tb", tt)
    if prog:
        tot = prog[-1][1]; q = {}
        for n, _, sec in prog:
            for frac in (0.5, 1.0):
                if n >= frac * tot and frac not in q:
                    q[frac] = sec
        ev["shard_s"] = q
    return ev


PH = [("first log -> Init parallel", "log0", "par_b"),
      ("Init parallel -> Load weight begin", "par_b", "load_b"),
      ("target weights", "load_b", "load_e"),
      ("-> draft weights end", "load_e", "dload_e"),
      ("-> CUDA graph begin (KV pools etc.)", "dload_e", "cg_b"),
      ("CUDA graph capture (all)", "cg_b", "cg_e"),
      ("graph end -> HiCache host pools", "cg_e", "hc_b"),
      ("HiCache host pools -> fired up", "hc_b", "up"),
      ("TOTAL first log -> fired up", "log0", "up")]


def start(e, a):
    """phase start; without a draft model the draft phase starts and ends at the target load end."""
    return e.get("load_e") if a == "dload_e" and "dload_e" not in e else e.get(a)


def q(xs):
    xs = sorted(xs); m = len(xs)
    if not m:
        return "n=0"
    return f"n={m:3d} p10={xs[int(.1 * (m - 1))]:6.0f} med={S.median(xs):6.0f} p90={xs[int(.9 * (m - 1))]:6.0f}"


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    B = [(p, parse(p)) for p in files]
    up = [(p, e) for p, e in B if "up" in e]
    print(f"launches {len(B)}, reached 'fired up' {len(up)}, with Traceback {sum('tb' in e for _, e in B)}")
    for name, a, z in PH:
        xs = [e[z] - start(e, a) for _, e in up if start(e, a) is not None and e.get(z) is not None]
        print(f"  {name:40s} {q(xs)}")
    r = [e["shard_s"] for _, e in up if e.get("shard_s", {}).get(1.0)]
    if r:
        print("  target shards: 50 % at", q([x[0.5] for x in r if 0.5 in x]), "| 100 % at", q([x[1.0] for x in r]))
    g = [e["cg_gb"] for _, e in up if "cg_gb" in e]
    if g:
        print("  graph capture memory (sum of 'mem usage' on TP0 lines, GB):", q(g))
    if "--per-boot" in sys.argv:
        for p, e in B:
            cols = []
            for name, a, z in PH:
                a_ = start(e, a)
                cols.append(f"{e[z] - a_:.0f}" if a_ is not None and e.get(z) is not None else "-")
            print(p, " ".join(cols), e.get("est", ""))


if __name__ == "__main__":
    main()
