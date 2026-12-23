#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate per-PC stall samples into per-source-line hotspots.

Requires:
    - a report (.ncu-rep / .ncu-repz) with the SourceCounters section (`--set full` has it, or
      `--section SourceCounters` alone)
    - kernel compiled with `-lineinfo` (or `--generate-line-info`)

Produces in `--out` (default ./ncu-analysis), per profiled kernel:
    stall_hotspots_<tag>.txt — top lines ranked by total stall samples,
                               with per-stall-type breakdown, per-stall top
                               lines, and the lines that executed the most
                               instructions (the evidence for an issue-bound
                               kernel).

ncu maps most PCs to their innermost inlined frame, so in CUTLASS/CuTe-style code
most samples land on library header lines. `--binary` (the executable, .so or
cubin that was profiled) adds a ranking by the line in the kernel function itself,
from `nvdisasm -gi`.

`--roles ROLES.json` adds, for a warp-specialized kernel, the samples of each warp
role split into working and waiting, and where each role waits (an mbarrier wait,
a named barrier). The spec names each role's source lines (the kernel function's
own lines with `--binary`) or SASS offsets:

    {"roles": {"producer": {"lines": [[44, 54]], "warps": 1, "file": "my_kernel\\.cu$"},
               "consumer": {"lines": [[56, 65]], "warps": 4, "file": "my_kernel\\.cu$"},
               "epilogue": {"offsets": [["0x1a00", "0x1f80"]], "warps": 1}}}

`lines`: inclusive [first, last] ranges, with `file` a regex their source path must
match (default: any); `offsets`: [start, end) SASS offsets from the kernel's first
instruction, as `cuobjdump -sass` prints them; `warps`: the role's warps per CTA.
Roles are tried in the spec's order; the first whose offsets or lines contain an
instruction takes it. See ../reference/ncu.md, section 3.

A report that holds several kernels gives one file per kernel, tagged
`<tag>.<i>_<function>`; `--kernel REGEX` keeps the matching ones.

Usage:
    python3 extract_stall_hotspots.py --report full_<tag>.ncu-rep --tag <tag> [--out DIR] \\
            [--binary path/to/the/profiled/library.so] [--roles roles.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ncu_utils import (  # noqa: E402
    BinaryError, action_tags, inline_chains, kernel_name, metric_value_at, select_actions,
)


STALL_METRICS = [
    "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
    "smsp__pcsamp_warps_issue_stalled_short_scoreboard",
    "smsp__pcsamp_warps_issue_stalled_wait",
    "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle",
    "smsp__pcsamp_warps_issue_stalled_mio_throttle",
    "smsp__pcsamp_warps_issue_stalled_lg_throttle",
    "smsp__pcsamp_warps_issue_stalled_not_selected",
    "smsp__pcsamp_warps_issue_stalled_dispatch_stall",
    "smsp__pcsamp_warps_issue_stalled_drain",
    "smsp__pcsamp_warps_issue_stalled_no_instructions",
    "smsp__pcsamp_warps_issue_stalled_selected",
    "smsp__pcsamp_warps_issue_stalled_branch_resolving",
    "smsp__pcsamp_warps_issue_stalled_barrier",
    "smsp__pcsamp_warps_issue_stalled_tex_throttle",
    "smsp__pcsamp_warps_issue_stalled_sleeping",
    "smsp__pcsamp_warps_issue_stalled_misc",
    "smsp__pcsamp_warps_issue_stalled_membar",
]


def collect_per_pc(action):
    """Return dict[pc] -> dict[stall_name -> count]."""
    per_pc = defaultdict(lambda: defaultdict(int))
    for sn in STALL_METRICS:
        try:
            m = action[sn]
        except Exception:
            continue
        try:
            n = m.num_instances()
        except Exception:
            continue
        if n == 0 or not m.has_correlation_ids():
            continue
        cor = m.correlation_ids()
        for i in range(n):
            try:
                pc = cor.as_uint64(i)
            except Exception:
                try:
                    pc = int(cor.as_double(i))
                except Exception:
                    continue
            v = metric_value_at(m, i)
            if v:
                per_pc[pc][sn] += int(v)
    return per_pc


def _source_line(action, pc):
    try:
        si = action.source_info(pc)
        return ("?", 0) if si is None else (si.file_name(), si.line())
    except Exception:
        return ("?", 0)


def aggregate_by_source_line(action, per_pc):
    per_line = defaultdict(lambda: defaultdict(int))
    for pc, stalls in per_pc.items():
        try:
            si = action.source_info(pc)
            if si is None:
                file_, line = "?", 0
            else:
                file_, line = si.file_name(), si.line()
        except Exception:
            file_, line = "?", 0
        for sn, v in stalls.items():
            per_line[(file_, line)][sn] += v
    return per_line


def aggregate_by_kernel_line(per_pc, chains):
    """Per (file, line) of the outermost inline frame: the kernel function's own line."""
    per_line = defaultdict(lambda: defaultdict(int))
    for pc, stalls in per_pc.items():
        chain = chains.get(pc)
        key = chain[-1] if chain else ("?", 0)
        for sn, v in stalls.items():
            per_line[key][sn] += v
    return per_line


def executed_by_line(action, key_of_pc):
    """Warp-level instructions executed per line (per-PC `inst_executed`), {key: count}."""
    out = defaultdict(int)
    try:
        m = action["inst_executed"]
        n = m.num_instances()
    except Exception:
        return out
    if n == 0 or not m.has_correlation_ids():
        return out
    cor = m.correlation_ids()
    for i in range(n):
        out[key_of_pc(cor.as_uint64(i))] += int(metric_value_at(m, i) or 0)
    return out


def _write_executed(f, executed, top_n):
    total = sum(executed.values())
    if not total:
        return
    f.write(f"\n\n===== Executed instructions per line (inst_executed, {total} warp-level) =====\n")
    for (fn, ln), v in sorted(executed.items(), key=lambda x: -x[1])[:top_n]:
        short = Path(str(fn)).name if fn and fn != "?" else "?"
        f.write(f"  {v:>12}  {100 * v / total:5.1f}%  {short}:{ln}\n")


def short_stall_name(full):
    return full.replace("smsp__pcsamp_warps_issue_stalled_", "")


# --- Warp roles (--roles) ------------------------------------------------------

INST_BYTES = 16  # every SASS instruction since Volta


def load_roles(path):
    spec = json.loads(Path(path).read_text())
    roles = []
    for name, r in spec["roles"].items():
        for key in ("lines", "offsets"):
            if any(not isinstance(x, list) or len(x) != 2 for x in r.get(key, [])):
                raise SystemExit(f"{path}: role {name!r}: {key} must be a list of pairs "
                                 f"(lines: [first, last]; offsets: [start, end))")
        warps = r.get("warps")
        if warps is not None and (not isinstance(warps, int) or warps < 1):
            raise SystemExit(f"{path}: role {name!r}: warps must be a positive integer")
        roles.append({
            "name": name,
            "file": re.compile(r["file"]) if r.get("file") else None,
            "lines": [(int(a), int(b)) for a, b in r.get("lines", [])],
            "offsets": [(int(str(a), 0), int(str(b), 0)) for a, b in r.get("offsets", [])],
            "warps": warps,
        })
    return roles


def _role_of(roles, offset, file_, line):
    for r in roles:
        if any(a <= offset < b for a, b in r["offsets"]):
            return r["name"]
        if (any(a <= line <= b for a, b in r["lines"])
                and (r["file"] is None or r["file"].search(str(file_)))):
            return r["name"]
    return "(no role)" if roles else "all warps"


def _wait_op(sass):
    """The kind of wait an instruction is, or None."""
    if "SYNCS.PHASECHK" in sass or "NANOSLEEP.SYNCS" in sass:
        return "mbarrier wait"
    if "NANOSLEEP" in sass:
        return "sleep"
    return None


def _wait_kind(action, pc, reason):
    """(kind, site pc) when the sample waits, else None.

    An mbarrier wait is a try-wait (`SYNCS.PHASECHK`) or its sleep (`NANOSLEEP.SYNCS`):
    the try-wait's result returns through the long scoreboard, so the branch that loops
    on it collects `long_scoreboard` samples. A sample counts as an mbarrier wait when it
    is on such an instruction, or on a branch one or two instructions after one. A
    `barrier` sample lands after its `BAR.SYNC`: the site is the nearest preceding
    `BAR.SYNC` / `BAR.RED` in the same straight-line block.
    """
    sass = action.sass_by_pc(pc) or ""
    kind = _wait_op(sass)
    if kind:
        return kind, pc
    if re.search(r"\bBRA\b", sass):
        for back in (1, 2):
            kind = _wait_op(action.sass_by_pc(pc - back * INST_BYTES) or "")
            if kind:
                return kind, pc - back * INST_BYTES
    if reason == "barrier":
        site = pc
        while True:
            site -= INST_BYTES
            prev = action.sass_by_pc(site) or ""
            if re.search(r"\bBAR\.(SYNC|RED)", prev):
                return "barrier", site
            if not prev or re.search(r"\b(BRA|EXIT|RET|JMP|CALL)\b", prev) or pc - site > 64 * INST_BYTES:
                return "barrier", pc
    if reason in ("sleeping", "membar"):
        return reason, pc
    return None


def role_report(action, per_pc, key_of_pc, roles):
    """Text: samples per role, working vs waiting, and the sites each role waits at."""
    base = int(metric_value_at(action["launch__function_pcs"], 0))
    total = sum(sum(s.values()) for s in per_pc.values()) or 1
    stats = defaultdict(lambda: {"n": 0, "wait": 0, "work": defaultdict(int)})
    sites = defaultdict(int)  # (role, kind, site key) -> samples
    site_sass = {}
    for pc, stalls in per_pc.items():
        for metric, n in stalls.items():
            reason = short_stall_name(metric)
            w = _wait_kind(action, pc, reason)
            # a wait counts in the role of its wait instruction (a retry loop can sit out of line)
            at = pc if w is None else w[1]
            role = _role_of(roles, at - base, *key_of_pc(at))
            st = stats[role]
            st["n"] += n
            if w is None:
                st["work"][reason] += n
                continue
            kind, site = w
            st["wait"] += n
            file_, line = key_of_pc(site)
            # one row per source line, or per instruction without line info
            key = (role, kind, file_, line, None if line else site)
            sites[key] += n
            site_sass.setdefault(key, (site - base, action.sass_by_pc(site)))

    title = "Warp roles: working vs waiting" if roles else "Working vs waiting (--roles splits it by warp role)"
    out = [f"===== {title} =====",
           "Waiting = at an mbarrier wait or a sleep (any stall reason), or a barrier / sleeping / membar stall.",
           "A role's share of the samples follows how many warps share its sub-partitions, not how busy",
           "it is: read working vs waiting within a role. See reference/ncu.md, section 3.", "",
           f"{'role':<16}{'warps':>6}{'samples':>10}{'share':>8}{'/warp':>8}{'working':>9}{'waiting':>9}"
           "   working on (top reasons, share of the role's working samples)"]
    names = [r["name"] for r in roles] + ["(no role)"] if roles else ["all warps"]
    warps = {r["name"]: r["warps"] for r in roles}
    for name in names:
        st = stats.get(name)
        if not st or not st["n"]:
            continue
        work = st["n"] - st["wait"]
        share = 100 * st["n"] / total
        per_warp = f"{share / warps[name]:7.1f}%" if warps.get(name) else f"{'':>8}"
        top = ", ".join(f"{r} {100 * v / work:.0f}%"
                        for r, v in sorted(st["work"].items(), key=lambda x: -x[1])[:4]) if work else ""
        out.append(f"{name:<16}{warps.get(name) or '':>6}{st['n']:>10}{share:7.1f}%{per_warp}"
                   f"{100 * work / st['n']:8.1f}%{100 * st['wait'] / st['n']:8.1f}%   {top}")
    unattributed = stats.get("(no role)", {"n": 0})["n"]
    if roles and unattributed:
        out.append(f"\n{100 * unattributed / total:.1f}% of the samples fall in no role: if that is more than "
                   "a few, widen the spec (or pass --binary so inlined helpers count at their call sites)")
    out += ["", "Waiting, by site (share of all samples):",
            f"  {'role':<16}{'kind':<15}{'samples':>9}{'share':>8}  {'line':<28}{'offset':>8}  SASS"]
    for key, n in sorted(sites.items(), key=lambda x: -x[1])[:20]:
        role, kind, file_, line, _ = key
        offset, sass = site_sass[key]
        where = f"{Path(str(file_)).name}:{line}" if line else "?"
        out.append(f"  {role:<16}{kind:<15}{n:>9}{100 * n / total:7.1f}%  {where:<28}{offset:#8x}  {sass}")
    return "\n".join(out) + "\n\n"


def _write_ranking(f, per_line, top_n):
    totals = []
    for (f_, ln), stalls in per_line.items():
        total = sum(stalls.values())
        totals.append((total, f_, ln, dict(stalls)))
    totals.sort(key=lambda x: -x[0])

    f.write(f"Total distinct (file, line) entries: {len(totals)}\n\n")
    f.write(f"{'Rank':>4} {'Total':>10} {'File':<30} {'Line':>5}  Breakdown (stall: count)\n")
    f.write("-" * 150 + "\n")
    for i, (total, fn, ln, stalls) in enumerate(totals[:top_n]):
        short = Path(str(fn)).name if fn and fn != "?" else "?"
        breakdown = ", ".join(
            f"{short_stall_name(k)}: {v}"
            for k, v in sorted(stalls.items(), key=lambda x: -x[1]) if v
        )
        f.write(f"{i:>4} {total:>10} {short:<30} {ln:>5}  {breakdown}\n")

    f.write("\n\n===== Per-stall-type top lines =====\n")
    for sn in STALL_METRICS:
        items = [((fn, ln), s.get(sn, 0)) for (fn, ln), s in per_line.items()]
        items = [it for it in items if it[1] > 0]
        items.sort(key=lambda x: -x[1])
        if not items:
            continue
        f.write(f"\n--- {short_stall_name(sn)} ---\n")
        for (fn, ln), v in items[:10]:
            short = Path(str(fn)).name if fn and fn != "?" else "?"
            f.write(f"  {v:>8}  {short}:{ln}\n")


def by_instruction(action, per_pc, top_n):
    """Stall samples per SASS instruction, for a kernel without line info (a JIT-compiled DSL kernel)."""
    try:
        base = int(metric_value_at(action["launch__function_pcs"], 0))
    except Exception:
        base = 0
    rows = sorted(((sum(st.values()), pc, st) for pc, st in per_pc.items()), key=lambda r: -r[0])
    total = sum(r[0] for r in rows) or 1
    out = ["===== By SASS instruction (no line info; offsets as cuobjdump -sass prints them) =====",
           f"{'Offset':>8} {'Samples':>9} {'Share':>6}  SASS  |  top reasons"]
    for n, pc, st in rows[:top_n]:
        try:
            sass = action.sass_by_pc(pc) or "?"
        except Exception:
            sass = "?"
        reasons = ", ".join(f"{short_stall_name(k)} {v}" for k, v in sorted(st.items(), key=lambda x: -x[1])[:3])
        out.append(f"{pc - base:>#8x} {n:>9} {100 * n / total:>5.1f}%  {sass}  |  {reasons}")
    return "\n".join(out) + "\n\n"


def write_report(per_line, out_path, tag, kernel, top_n=30, kernel_lines=None, alignment=None,
                 executed=None, kernel_executed=None, roles_text="", instr_text=""):
    with open(out_path, "w") as f:
        f.write(f"===== Stall hotspots for {tag} =====\nKernel: {kernel}\n\n")
        f.write(roles_text)
        f.write(instr_text)
        if kernel_lines is not None:
            checked, mismatched = alignment
            f.write(f"\n===== By line in the kernel function (outermost inline frame, from --binary; "
                    f"SASS of {checked - mismatched}/{checked} sampled PCs matched the report) =====\n")
            _write_ranking(f, kernel_lines, top_n)
            _write_executed(f, kernel_executed or {}, top_n)
            f.write("\n\n===== By innermost source line (ncu's own attribution) =====\n")
        _write_ranking(f, per_line, top_n)
        _write_executed(f, executed or {}, top_n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("ncu-analysis"),
                    help="Directory for the outputs (default: ./ncu-analysis)")
    ap.add_argument("--report", type=Path, action="append", required=True,
                    help="Path(s) to source-level .ncu-rep file(s). Pass multiple with repeated flag.")
    ap.add_argument("--tag", type=str, action="append", required=True)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--kernel", type=str, default=None,
                    help="Regex on the kernel's function or demangled name: keep only matching kernels.")
    ap.add_argument("--binary", type=Path, default=None,
                    help="The executable, .so or cubin that was profiled: also rank by the "
                         "kernel function's own lines (needs cuobjdump and nvdisasm).")
    ap.add_argument("--roles", type=Path, default=None,
                    help="JSON spec of the kernel's warp roles (source lines or SASS offsets): add each "
                         "role's working / waiting samples and where it waits.")
    args = ap.parse_args()
    roles = load_roles(args.roles) if args.roles else None

    if len(args.report) != len(args.tag):
        ap.error("--report and --tag counts must match")
    if len(set(args.tag)) != len(args.tag):
        ap.error("each --tag must be different: outputs are named after it")

    analysis_dir = args.out
    analysis_dir.mkdir(parents=True, exist_ok=True)

    done = 0
    for rep, tag in zip(args.report, args.tag):
        if not rep.exists():
            print(f"[skip] {rep} not found", file=sys.stderr)
            continue
        _report, acts = select_actions(rep, args.kernel)
        if not acts:
            print(f"[skip] {rep}: no kernel matches {args.kernel!r}", file=sys.stderr)
            continue
        if roles and len(acts) > 1:
            print(f"[{tag}] warning: {len(acts)} kernels in {rep.name}; the --roles spec applies to each: "
                  f"pick one with --kernel", file=sys.stderr)
        for action, t in zip(acts, action_tags(tag, acts)):
            per_pc = collect_per_pc(action)
            if not per_pc:
                print(f"[{t}] no per-PC stall samples: collect with --set full or "
                      f"--section SourceCounters", file=sys.stderr)
                continue
            per_line = aggregate_by_source_line(action, per_pc)
            instr_text = ""
            if set(per_line) == {("?", 0)}:
                print(f"[{t}] no source lines: the kernel has no line info (built without "
                      f"-lineinfo); ranking SASS instructions instead", file=sys.stderr)
                instr_text = by_instruction(action, per_pc, args.top)
            kernel_lines = alignment = None
            if args.binary:
                try:
                    chains, checked, mismatched = inline_chains(action, args.binary)
                except BinaryError as e:
                    print(f"[{t}] --binary: {e}", file=sys.stderr)
                    chains = None
                if chains is None:
                    pass
                elif not chains:
                    print(f"[{t}] {args.binary} holds no SASS for this kernel", file=sys.stderr)
                else:
                    if mismatched:
                        print(f"[{t}] warning: SASS of {mismatched}/{checked} sampled PCs differs from "
                              f"the report or lies outside the kernel's own code (a non-inlined call): "
                              f"is {args.binary} the binary that was profiled?", file=sys.stderr)
                    kernel_lines = aggregate_by_kernel_line(per_pc, chains)
                    alignment = (checked, mismatched)
            executed = executed_by_line(action, lambda pc: _source_line(action, pc))
            kernel_executed = (executed_by_line(action, lambda pc: (chains.get(pc) or [("?", 0)])[-1])
                               if kernel_lines is not None else None)
            key_of_pc = ((lambda pc: (chains.get(pc) or [("?", 0)])[-1]) if kernel_lines is not None
                         else (lambda pc: _source_line(action, pc)))
            roles_text = role_report(action, per_pc, key_of_pc, roles or [])
            out = analysis_dir / f"stall_hotspots_{t}.txt"
            write_report(per_line, out, t, kernel_name(action, 'function'), args.top, kernel_lines, alignment,
                         executed, kernel_executed, roles_text, instr_text)
            print(f"[{t}] -> {out} ({len(per_line)} distinct lines)")
            done += 1
    if not done:
        sys.exit("nothing written: no report, no matching kernel, or no per-PC stall samples in it")


if __name__ == "__main__":
    main()
