# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""keydiff.py must report rank coverage as ranks, not as compile events.

Subprocess only (no GPU, no engine): writes sitecustomize-shaped py.*.log records for a TP=8 run and parses the
`## <window> <kernel> <ms> ms ranks=...` header keydiff prints per (kernel, key) variant.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "keydiff.py"
PIDS = list(range(1000, 1008))
UP = 1000.0
HDR = re.compile(r"^## (\S+)\s+(\S+)\s+(\d+) ms\s+ranks=(\d+)(?: compiles=(\d+) windows=(\S+))?"
                 r"\s+boot variants=(\d+)")


def build(tmp_path, variants, with_phases=True):
    """variants: list of (name, key, [(epoch_offset_after_up, pids), ...]); one boot compile per variant too."""
    probe = tmp_path / "probe"
    probe.mkdir(exist_ok=True)
    for pid in PIDS:
        with (probe / f"py.{pid}.log").open("w", newline="\n") as f:
            for name, key, times in variants:
                recs = [(UP - 5.0, PIDS, 1200e6)] + [(UP + dt, pids, 900e6) for dt, pids in times]
                for t, pids, dur in recs:
                    if pid not in pids:
                        continue
                    # sitecustomize.py writes both t (its own clock stamp) and t0 (the call start)
                    f.write(json.dumps({"t": int(t * 1e9), "pid": pid, "tid": pid, "k": "triton_compile",
                                        "t0": int(t * 1e9), "dur": int(dur), "name": name, "key": key,
                                        "stack": ["gate.py:12 < kernel.py:33"]}) + "\n")
    phases = tmp_path / "phases.txt"
    if with_phases:
        phases.write_text(f"boot {UP - 60.0:.6f}\nup {UP:.6f}\n"
                          f"start p1c4 {UP:.6f}\nend p1c4 {UP + 10.0:.6f}\n"
                          f"start p2c4 {UP + 13.0:.6f}\nend p2c4 {UP + 23.0:.6f}\n", encoding="utf-8")
    return probe, (phases if with_phases else None)


def run(tmp_path, variants, with_phases=True):
    probe, phases = build(tmp_path, variants, with_phases)
    cmd = [sys.executable, str(TOOL), str(probe), str(UP)] + ([str(phases)] if with_phases else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = []
    for ln in r.stdout.split("\n"):
        m = HDR.match(ln)
        if m:
            out.append({"window": m.group(1), "name": m.group(2), "ranks": int(m.group(4)),
                        "compiles": m.group(5) and int(m.group(5)), "windows": m.group(6),
                        "boot_variants": int(m.group(7))})
    return out, r.stdout


KEY = "[('n', 8192, 'constexpr')]"
KEY2 = "[('n', 4096, 'constexpr')]"


def test_a_recompiled_variant_does_not_double_the_rank_count(tmp_path):
    """8 ranks, same key compiled once per pass: the variant covers 8 ranks, not 16."""
    rows, _ = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS), (14.0, PIDS)])])
    assert [r["ranks"] for r in rows] == [8]


def test_partial_rank_repeat_is_not_reported_as_wider_coverage(tmp_path):
    """2 of 8 ranks recompile in pass 2: coverage is still 8, and the repeat must be the visible part."""
    rows, _ = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS), (14.0, PIDS[:2])])])
    assert rows[0]["ranks"] == 8
    assert rows[0]["compiles"] == 10


def test_the_windows_of_a_repeat_are_listed(tmp_path):
    rows, _ = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS), (14.0, PIDS)])])
    assert rows[0]["windows"] == "p1c4,p2c4"


def test_rank_count_without_phases_txt(tmp_path):
    """The overcount is not a window-label problem: keydiff still must not claim 16 ranks on a TP=8 run."""
    rows, _ = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS), (14.0, PIDS)])], with_phases=False)
    assert rows[0]["ranks"] == 8


def test_one_compile_per_rank_is_unchanged(tmp_path):
    """Keep-control: a variant compiled once per rank reads 8 before and after, and the boot diff is untouched."""
    rows, out = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS)])])
    assert rows[0]["ranks"] == 8
    assert rows[0]["boot_variants"] == 1
    assert "differs from closest boot variant in 0 arg(s)" in out


def test_distinct_keys_stay_in_separate_blocks(tmp_path):
    """Keep-control: dedupe is per (name, key); two keys must not merge into one block."""
    rows, _ = run(tmp_path, [("fused_gate_mul", KEY, [(5.0, PIDS)]), ("fused_gate_mul", KEY2, [(6.0, PIDS[:3])])])
    assert [r["ranks"] for r in rows] == [8, 3]
