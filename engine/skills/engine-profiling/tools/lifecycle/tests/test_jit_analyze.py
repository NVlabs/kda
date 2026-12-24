# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""jit_analyze.py must keep the load window in the post-up group key.

Runs the analyzer on a synthetic TP=8 probe dir (subprocess only, no GPU, no engine) and reads summary.json /
summary.md. A Triton compile that repeats in a later window under the 5 s merge must still get its own row: the
cold-vs-warm split is what the report exists to show.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "jit_analyze.py"
PIDS = list(range(1000, 1008))
KEY = "sig=*bf16,n=8192"
UP = 1000.0
W1 = ("p1c4", UP, UP + 10.0)
W2 = ("p2c4", UP + 13.0, UP + 23.0)


def build(tmp_path, events):
    """events: (epoch_offset_after_up, name, key, kind, pids) written to every listed rank's py log."""
    probe, out = tmp_path / "probe", tmp_path / "out"
    probe.mkdir()
    out.mkdir()
    (tmp_path / "phases.txt").write_text(
        f"boot {UP - 60.0:.6f}\nup {UP:.6f}\n"
        f"start {W1[0]} {W1[1]:.6f}\nend {W1[0]} {W1[2]:.6f}\n"
        f"start {W2[0]} {W2[1]:.6f}\nend {W2[0]} {W2[2]:.6f}\n", encoding="utf-8")
    for pid in PIDS:
        with (probe / f"py.{pid}.log").open("w", newline="\n") as f:
            for dt, name, key, kind, pids in events:
                if pid not in pids:
                    continue
                f.write(json.dumps({"k": kind, "t": (UP + dt) * 1e9, "pid": pid, "name": name, "key": key,
                                    "dur": 900e6, "stack": ["gate.py:12 < kernel.py:33"]}) + "\n")
    return probe, tmp_path / "phases.txt", out


def analyze(tmp_path, events):
    probe, phases, out = build(tmp_path, events)
    r = subprocess.run([sys.executable, str(TOOL), "--probe", str(probe), "--phases", str(phases),
                        "--out", str(out), "--label", "t"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((out / "summary.json").read_text()), (out / "summary.md").read_text()


def by_phase(js):
    return {row[0]: row[3] for row in js["post_triton"]}


def test_same_window_rank_events_stay_one_row(tmp_path):
    """The merge that must keep working: 8 ranks of one compile inside one window collapse into a single row."""
    js, _ = analyze(tmp_path, [(9.0 + 0.1 * i, "fused_gate_mul", KEY, "triton_compile", PIDS) for i in range(8)])
    assert by_phase(js) == {"p1c4": 8}
    assert js["post_groups_by_cat"]["triton"] == 1


def test_recompile_in_a_later_window_gets_its_own_row(tmp_path):
    """4 s apart but in different windows: still two compiles, and the pass-2 one may not disappear."""
    js, md = analyze(tmp_path, [(9.5, "fused_gate_mul", KEY, "triton_compile", PIDS),
                                (13.5, "fused_gate_mul", KEY, "triton_compile", PIDS)])
    assert by_phase(js) == {"p1c4": 8, "p2c4": 8}
    rows = [ln for ln in md.split("\n") if "fused_gate_mul" in ln and ln.startswith("|")]
    assert [ln.split("|")[1].strip() for ln in rows] == ["p1c4", "p2c4"]


def test_a_late_window_row_is_timed_from_its_own_window(tmp_path):
    js, _ = analyze(tmp_path, [(9.5, "fused_gate_mul", KEY, "triton_compile", PIDS),
                               (13.5, "fused_gate_mul", KEY, "triton_compile", PIDS)])
    rel = {row[0]: row[1] for row in js["post_triton"]}
    assert rel["p2c4"] == 0.5


def test_partial_rank_recompile_is_not_folded_into_the_cold_row(tmp_path):
    """Two ranks recompile in pass 2: the report must say so, not report one cold-pass row of 8 ranks."""
    late = PIDS[:2]
    js, _ = analyze(tmp_path, [(9.5, "fused_gate_mul", KEY, "triton_compile", PIDS),
                               (13.5, "fused_gate_mul", KEY, "triton_compile", late)])
    assert by_phase(js) == {"p1c4": 8, "p2c4": 2}


def test_gap_event_is_not_attributed_to_the_previous_window(tmp_path):
    """Same merge across a window boundary for a non-Triton category (the alloc / graph tables use it too)."""
    js, _ = analyze(tmp_path, [(9.5, "cuMemAlloc", "", "API", PIDS), (11.5, "cuMemAlloc", "", "API", PIDS)])
    phases = sorted({row[0] for row in js["post_alloc"]})
    assert phases == ["gap", "p1c4"]
    assert js["post_groups_by_cat"]["alloc"] == 2


def test_events_past_the_merge_window_are_unaffected(tmp_path):
    """8 s apart already split the group upstream; the fix must not change that."""
    js, _ = analyze(tmp_path, [(9.5, "fused_gate_mul", KEY, "triton_compile", PIDS),
                               (17.5, "fused_gate_mul", KEY, "triton_compile", PIDS)])
    assert by_phase(js) == {"p1c4": 8, "p2c4": 8}
