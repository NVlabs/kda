# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input handling for snap_analyze.py: an unreadable snapshot or an absent device is an input problem.

The tool reads a pickle produced on another machine (the rank whose snapshot was dumped), so a wrong path, a
truncated file and a --device index the snapshot does not contain are the ordinary failure modes. All three
used to look like something else: the first two were a traceback with exit 1, and the third printed the same
"trace events 0; window peak of live allocations 0.00 GiB" that a genuinely empty recording window prints.
"""

import pickle
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parents[1] / "snap_analyze.py"

FRAMES = [
    {"filename": "/opt/venv/lib/python3.12/site-packages/sglang/srt/model_executor.py",
     "line": 700, "name": "forward"},
    {"filename": "/opt/venv/lib/python3.12/site-packages/sglang/srt/mem_cache.py", "line": 88, "name": "alloc"},
]


def _alloc(addr, size):
    return {"action": "alloc", "addr": addr, "size": size, "frames": FRAMES}


def snapshot(tmp_path, traces):
    path = tmp_path / "snap.pkl"
    snap = {
        "segments": [{"total_size": 32 * 2**20, "allocated_size": 4 * 2**20, "segment_type": "large",
                      "segment_pool_id": ("cuda", 0)}] * 2,
        "device_traces": traces,
    }
    path.write_bytes(pickle.dumps(snap))
    return path


def run(*args):
    return subprocess.run([sys.executable, "-IB", str(TOOL), *[str(a) for a in args]],
                          check=False, text=True, capture_output=True)


def test_missing_snapshot_is_an_input_problem(tmp_path):
    res = run(tmp_path / "nope.pkl")
    assert res.returncode == 2, (res.returncode, res.stderr[-400:])
    assert "cannot read snapshot" in res.stdout, res.stdout


def test_truncated_file_is_an_input_problem(tmp_path):
    bad = tmp_path / "junk.bin"
    bad.write_bytes(b"not a pickle, probably a partial download\n")
    res = run(bad)
    assert res.returncode == 2, (res.returncode, res.stderr[-400:])
    assert "not a memory snapshot pickle" in res.stdout, res.stdout


def test_pickle_that_is_not_a_snapshot(tmp_path):
    other = tmp_path / "other.pkl"
    other.write_bytes(pickle.dumps([1, 2, 3]))
    res = run(other)
    assert res.returncode == 2, (res.returncode, res.stderr[-400:])
    assert "not the snapshot dict" in res.stdout, res.stdout


def test_no_path_prints_usage_and_exits_2(tmp_path):
    res = run("--pkg", "vllm")
    assert res.returncode == 2, (res.returncode, res.stderr[-400:])
    assert "usage: snap_analyze.py" in res.stdout, res.stdout[:300]


def test_absent_device_is_not_reported_as_an_empty_window(tmp_path):
    snap = snapshot(tmp_path, [[_alloc(0x1000, 4 * 2**20)]])
    res = run(snap, "--device", "1")
    assert res.returncode == 2, (res.returncode, res.stdout, res.stderr[-400:])
    assert "no trace for device 1" in res.stdout, res.stdout
    assert "trace events 0" not in res.stdout, res.stdout


def test_device_zero_report_is_unchanged(tmp_path):
    snap = snapshot(tmp_path, [[_alloc(0x1000, 4 * 2**20), _alloc(0x2000, 2 * 2**20)],
                               [_alloc(0x3000, 1 * 2**20)]])
    res = run(snap)
    assert res.returncode == 0, res.stderr[-400:]
    assert "segments 2: reserved 0.06 GiB, allocated 0.01 GiB" in res.stdout, res.stdout
    assert "trace events 2; window peak of live allocations (since recording) 0.01 GiB" in res.stdout, res.stdout
    assert "6.0 MiB" in res.stdout and "x2" in res.stdout, res.stdout
    assert "model_executor.py:700(forward)" in res.stdout, res.stdout


def test_requested_device_selects_its_own_trace(tmp_path):
    snap = snapshot(tmp_path, [[_alloc(0x1000, 4 * 2**20), _alloc(0x2000, 2 * 2**20)],
                               [_alloc(0x3000, 1 * 2**20)]])
    res = run(snap, "--device", "1")
    assert res.returncode == 0, res.stderr[-400:]
    assert "trace events 1;" in res.stdout, res.stdout


def _frames(tag):
    return [{"filename": f"/venv/lib/python3.12/site-packages/sglang/srt/{tag}.py", "line": 10, "name": f"run_{tag}"}]


def _a(addr, size, tag):
    return {"action": "alloc", "addr": addr, "size": size, "frames": _frames(tag)}


def _f(addr, size, tag):
    return {"action": "free_completed", "addr": addr, "size": size, "frames": _frames(tag)}


MIB = 2**20


def test_live_at_peak_is_the_peak_set_not_the_end_of_the_window(tmp_path):
    # Both allocations are freed before the window ends and a smaller one follows, so the grouped "live at
    # peak" rows must come from the peak moment and must not contain the allocation made after it.
    snap = snapshot(tmp_path, [[_a(0xA, 4 * MIB, "mem_cache"), _a(0xB, 4 * MIB, "model_runner"),
                               _f(0xA, 4 * MIB, "mem_cache"), _f(0xB, 4 * MIB, "model_runner"),
                               _a(0xC, 1 * MIB, "scratch")]])
    res = run(snap)
    assert res.returncode == 0, res.stderr[-400:]
    assert "trace events 5; window peak of live allocations (since recording) 0.01 GiB" in res.stdout, res.stdout
    assert "run_mem_cache" in res.stdout and "run_model_runner" in res.stdout, res.stdout
    assert "run_scratch" not in res.stdout, res.stdout


def test_reused_address_is_reported_with_its_size_at_the_peak(tmp_path):
    # 0xA is allocated, freed and allocated again at a different size, all after the peak. A peak set rebuilt
    # from a per-address map of the last record would print the 1 MiB allocation here instead of the 20 MiB one.
    snap = snapshot(tmp_path, [[_a(0xA, 20 * MIB, "mem_cache"), _a(0xB, 20 * MIB, "model_runner"),
                               _f(0xA, 20 * MIB, "mem_cache"), _a(0xA, 1 * MIB, "scratch")]])
    res = run(snap)
    assert res.returncode == 0, res.stderr[-400:]
    assert "window peak of live allocations (since recording) 0.04 GiB" in res.stdout, res.stdout
    assert "run_scratch" not in res.stdout, res.stdout
    assert res.stdout.count("20.0 MiB") == 2, res.stdout


def test_window_of_only_frees_has_a_zero_peak(tmp_path):
    snap = snapshot(tmp_path, [[_f(0xA, 4 * MIB, "mem_cache"), _f(0xB, 4 * MIB, "model_runner")]])
    res = run(snap)
    assert res.returncode == 0, res.stderr[-400:]
    assert "trace events 2; window peak of live allocations (since recording) 0.00 GiB" in res.stdout, res.stdout
    assert "live at peak" not in res.stdout, res.stdout
