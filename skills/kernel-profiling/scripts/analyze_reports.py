#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Extract and compare key metrics and NCU's rule results from ncu reports (.ncu-rep / .ncu-repz).

Produces in `--out` (default ./ncu-analysis), per profiled kernel:
    metrics_all_<tag>.json     — every metric, archival
    metrics_key_<tag>.txt/json — curated key metrics, led by derived values (wave quantization,
                                 SM imbalance, tensor pipe inside active time, busiest pipes,
                                 stall shares, sectors per request, local memory, i-cache misses)
    rules_<tag>.txt            — NCU rule-engine results, highest estimated speedup first
    compare_<tag1>_vs_<tag2>.txt (when >= 2 kernels) — side-by-side, metrics some kernel has
                               (compare_<tag1>_and_<n>_more.txt for many kernels)

A report that holds several kernels (no `-k`/`-c 1` at collection) gives one set per
kernel, tagged `<tag>.<i>_<function>`; `--kernel REGEX` keeps the matching ones.

Usage examples:
    # Single report
    python3 analyze_reports.py --report full_<tag>.ncu-rep --tag <tag> [--out DIR]

    # Multiple reports → side-by-side compare
    python3 analyze_reports.py --report full_<tag1>.ncu-rep --tag <tag1> \\
            --report full_<tag2>.ncu-rep --tag <tag2>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

# Make ncu_utils importable whether we're invoked from the skill dir or a run dir
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ncu_utils import (  # noqa: E402
    KEY_METRICS, action_tags, dump_all_metrics, kernel_name, key_metric, rule_speedups, select_actions,
)


# Pipe utilization, % of peak over active cycles: a pipe near peak bounds the kernel.
PIPES = {
    "tensor": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "fma": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "alu": "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "xu (MUFU)": "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "lsu": "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
    "fp64": "sm__inst_executed_pipe_fp64.avg.pct_of_peak_sustained_active",
    "uniform": "sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_active",
    "adu": "sm__inst_executed_pipe_adu.avg.pct_of_peak_sustained_active",
    "tma": "sm__pipe_tma_cycles_active.avg.pct_of_peak_sustained_active",
}
STALL_PREFIX = "smsp__pcsamp_warps_issue_stalled_"


def derived(key: dict) -> list[tuple[str, str]]:
    """(name, value) rows computed from the key metrics; a row whose inputs are missing is left out.

    How to read each: ../reference/ncu.md, section 2.
    """
    def num(m):
        v = key.get(m)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    rows = []
    clock = num("sm__cycles_elapsed.avg.per_second")
    if clock:
        rows.append(("SM clock", f"{clock / 1e9:.3f} GHz"))
    waves = num("launch__waves_per_multiprocessor")
    if waves and waves < 1:
        rows.append(("CTA slots the grid fills (waves < 1)", f"{100 * waves:.1f}% ({waves:.2f} waves)"))
    elif waves:
        rows.append(("CTA slots idle from wave quantization (1 - waves / ceil(waves), equal-length CTAs)",
                     f"{100 * (1 - waves / math.ceil(waves)):.1f}% ({waves:.2f} waves)"))
    act, act_min, act_max = (num(f"sm__cycles_active.{a}") for a in ("avg", "min", "max"))
    elapsed = num("sm__cycles_elapsed.avg")
    if act and act_max is not None and act_min is not None:
        rows.append(("SM active cycles, min / max over the average",
                     f"{act_min / act:.2f} / {act_max / act:.2f}"))
    if act and elapsed:
        rows.append(("SM active share of elapsed cycles (average SM)", f"{100 * act / elapsed:.1f}%"))
    t_active = num("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active")
    t_elapsed = num("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed")
    if t_active and t_elapsed is not None:
        rows.append(("tensor pipe busy: of active cycles / of elapsed", f"{t_active:.1f}% / {t_elapsed:.1f}%"))
    pipes = sorted(((p, num(m)) for p, m in PIPES.items() if num(m) is not None), key=lambda x: -x[1])
    if pipes:
        rows.append(("busiest pipes, % of peak over active cycles",
                     ", ".join(f"{p} {v:.1f}%" for p, v in pipes[:4])))
    issue = num("smsp__issue_active.avg.pct_of_peak_sustained_active")
    if issue is not None:
        rows.append(("issue slots used (smsp__issue_active)", f"{issue:.1f}%"))
    threads = num("smsp__thread_inst_executed_per_inst_executed.ratio")
    if threads is not None:
        rows.append(("active threads per executed instruction (of 32)", f"{threads:.1f}"))
    samples = num("smsp__pcsamp_sample_count")
    if samples:
        shares = sorted(((m[len(STALL_PREFIX):], num(m)) for m in key
                         if m.startswith(STALL_PREFIX) and num(m)), key=lambda x: -x[1])
        rows.append(("stall samples (share of all samples)",
                     ", ".join(f"{r} {100 * v / samples:.1f}%" for r, v in shares[:5])))
    sectors = num("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum")
    requests = num("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
    if sectors and requests:
        rows.append(("global load sectors per request (ideal: a warp's load bytes / 32, 1 to 32 for 1- to 32-B loads)",
                     f"{sectors / requests:.2f}"))
    local = sum(num(f"smsp__sass_inst_executed_op_local_{op}.sum") or 0 for op in ("ld", "st"))
    if num("smsp__sass_inst_executed_op_local_ld.sum") is not None:
        rows.append(("local-memory instructions executed (spills, stack arrays)", f"{local:.0f}"))
    inst = num("smsp__inst_executed.sum")
    icc, gcc = num("sm__icc_requests.sum"), num("gcc__cache_requests_type_instruction.sum")
    if inst and icc is not None and gcc is not None:
        rows.append(("instruction-cache misses per executed instruction: first level / second level",
                     f"{icc / inst:.4f} / {gcc / inst:.4f}"))
    return rows


def collect(action, source: str, tag: str, analysis_dir: Path) -> dict:
    name = kernel_name(action)
    print(f"[{tag}] {source}: {len(action.metric_names())} metrics, kernel {kernel_name(action, 'function')}")

    # Full archive
    n = dump_all_metrics(action, analysis_dir / f"metrics_all_{tag}.json")
    print(f"  -> metrics_all_{tag}.json ({n} metrics)")

    # Curated key metrics
    key = {m: key_metric(action, m) for m in KEY_METRICS}
    rows = derived(key)
    key["__kernel_name__"] = name
    key["__derived__"] = dict(rows)

    (analysis_dir / f"metrics_key_{tag}.json").write_text(
        json.dumps(key, indent=2, default=str)
    )
    with open(analysis_dir / f"metrics_key_{tag}.txt", "w") as f:
        f.write(f"===== {tag} =====\nKernel: {name}\n\n")
        f.write("--- Derived (how to read them: reference/ncu.md, section 2) ---\n")
        for label, v in rows:
            f.write(f"{label:95s} = {v}\n")
        f.write("\n--- Key metrics ---\n")
        for m, v in key.items():
            if m.startswith("__"):
                continue
            f.write(f"{m:95s} = {v}\n")
    print(f"  -> metrics_key_{tag}.{{json,txt}}")

    # NCU's rule engine
    rules = rule_speedups(action)
    with open(analysis_dir / f"rules_{tag}.txt", "w") as f:
        f.write(f"===== NCU rules for {tag}, highest estimated speedup first =====\n")
        f.write("Kernel: " + name + "\n")
        f.write("speedup: est. % of the kernel's time (global) or of the part the rule is about (local)\n")
        for r in rules:
            sp = f"{r['speedup']:6.2f}% ({r['speedup_type']})" if r["speedup"] is not None else "     -"
            f.write(f"\n[{r['severity']}] {sp}  {r['section']} / {r['rule']}"
                    + (f": {r['title']}" if r["title"] else "") + "\n")
            f.write(textwrap.fill(r["message"], 110, initial_indent="    ",
                                  subsequent_indent="    ") + "\n")
    print(f"  -> rules_{tag}.txt ({len(rules)} results)")
    return key


def compare(collected: dict, analysis_dir: Path):
    tags = list(collected.keys())
    if len(tags) < 2:
        return
    name = "_vs_".join(tags)
    if len(name) > 150:
        name = f"{tags[0]}_and_{len(tags) - 1}_more"
    out_path = analysis_dir / f"compare_{name}.txt"
    with open(out_path, "w") as f:
        col_w = max(20, max(len(t) for t in tags) + 2)
        f.write(f"{'Metric':<95}")
        for t in tags:
            f.write(f"{t:>{col_w}}")
        f.write("\n" + "-" * (95 + col_w * len(tags)) + "\n")
        for m in KEY_METRICS:
            if all(collected[t].get(m) is None for t in tags):
                continue  # collected for none of them (a survey report has only a few metrics)
            f.write(f"{m:<95}")
            for t in tags:
                v = collected[t].get(m, "N/A")
                if isinstance(v, (int, float)):
                    v = f"{v:.4g}"
                f.write(f"{str(v):>{col_w}}")
            f.write("\n")
    print(f"compare -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Extract key NCU metrics and rule results, and compare.")
    ap.add_argument("--out", type=Path, default=Path("ncu-analysis"),
                    help="Directory for the outputs (default: ./ncu-analysis)")
    ap.add_argument("--report", type=Path, action="append", required=True,
                    help="Path to a .ncu-rep file. Can be passed multiple times.")
    ap.add_argument("--tag", type=str, action="append", required=True,
                    help="Short tag for each report. Must be passed once per --report.")
    ap.add_argument("--kernel", type=str, default=None,
                    help="Regex on the kernel's function or demangled name: keep only matching kernels.")
    args = ap.parse_args()

    if len(args.report) != len(args.tag):
        ap.error("--report and --tag counts must match")
    if len(set(args.tag)) != len(args.tag):
        ap.error("each --tag must be different: outputs are named after it")

    analysis_dir = args.out
    analysis_dir.mkdir(parents=True, exist_ok=True)

    collected = {}
    skipped = 0
    for rep, tag in zip(args.report, args.tag):
        if not rep.exists():
            print(f"[skip] {rep} does not exist", file=sys.stderr)
            skipped += 1
            continue
        _report, acts = select_actions(rep, args.kernel)
        if not acts:
            print(f"[skip] {rep}: no kernel matches {args.kernel!r}", file=sys.stderr)
            skipped += 1
            continue
        for action, t in zip(acts, action_tags(tag, acts)):
            collected[t] = collect(action, rep.name, t, analysis_dir)

    if not collected:
        sys.exit("nothing analyzed: no report was found or no kernel matched")
    compare(collected, analysis_dir)
    if skipped:
        sys.exit(f"{skipped} of {len(args.report)} reports skipped: the comparison is incomplete")


if __name__ == "__main__":
    main()
