# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic overlap and classification cases for inventory.py."""

import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).parents[1] / "inventory.py"


def event(ts, dur, name, cat="kernel", device=0, stream=3):
    return {
        "ts": ts,
        "pid": 0,
        "tid": 1,
        "dur": dur,
        "name": name,
        "cat": cat,
        "ph": "X",
        "args": {"device": device, "stream": stream},
    }


def run(tmp_path, rows, spans="", repeat=False):
    src = tmp_path / "impl"
    src.mkdir()
    (src / "ops.py").write_text("@triton.jit\ndef a(): pass\n")
    trace = tmp_path / "run.json.gz"
    trace.write_bytes(gzip.compress(json.dumps({"traceEvents": rows}).encode()))
    windows = tmp_path / "windows.csv"
    windows.write_text("label,device,start_us,end_us,phase\n" + spans)
    cmd = [
        sys.executable,
        "-IB",
        str(TOOL),
        "--out",
        str(tmp_path / "result"),
        "--source",
        str(src),
        "--windows",
        str(windows),
        "--trace",
        f"a={trace}",
    ]
    if repeat:
        cmd += ["--trace", f"b={trace}"]
    return subprocess.run(cmd, check=False, text=True, capture_output=True)


def read(tmp_path, key):
    with (tmp_path / "result" / f"{key}.csv").open() as f:
        return list(csv.DictReader(f))


def test_exact_union_phases_and_streams(tmp_path):
    status = run(
        tmp_path,
        [
            event(0, 6, "a"),
            event(1, 6, "b", stream=5),
            event(7, 1, "copy", "gpu_memcpy"),
            event(8, 1, "a"),
            event(9, 1, "c"),
            event(10, 3, "b"),
            event(11, 3, "triton_poi_thing", stream=8),
            event(12, 3, "d", device=1),
            event(5, 30, "CPU", "cpu_op"),
        ],
        "a,0,0,10,verify\na,0,10,13,extend\n",
    )
    assert status.returncode == 0, status.stderr
    first, second = read(tmp_path, "traces")
    assert (
        first["calls"],
        first["busy_union_us"],
        first["activity_us"],
        first["kernel_us"],
    ) == ("7", "14.0", "21.0", "20.0")
    assert second["calls"] == "1"
    kernels = read(tmp_path, "kernels")
    a = next(row for row in kernels if row["name"] == "a")
    assert a["source_candidates"] == "ops.py:2" and a["calls"] == "2"
    assert float(a["kernel_pct"]) == 50
    assert sum(float(row["sum_us"]) for row in read(tmp_path, "activity")) == 24
    assert {r["name"] for r in kernels if r["phase"] == "unassigned"} == {
        "triton_poi_thing",
        "d",
    }
    assert [(r["before"], r["after"]) for r in read(tmp_path, "edges")] == [("a", "c")]


def test_duplicate_input_fails(tmp_path):
    assert "duplicate trace" in run(tmp_path, [event(0, 1, "a")], repeat=True).stderr


def test_window_overlap_fails(tmp_path):
    assert (
        "Overlapping windows"
        in run(tmp_path, [event(0, 1, "a")], "a,0,1,3,A\na,0,2,4,B\n").stderr
    )


def test_cpu_only_fails(tmp_path):
    assert "No GPU kernel" in run(tmp_path, [event(0, 1, "a", "cpu_op")]).stderr


def test_async_launch_attribution(tmp_path):
    trace = tmp_path / "prof.json"
    rows = [
        event(1, 8, "AX/target/verify", "user_annotation"),
        event(12, 8, "AX/draft/verify", "user_annotation"),
    ]
    for ts, cat, corr in [
        (2, "cuda_runtime", 1),
        (5, "cuda_runtime", 2),
        (13, "cuda_runtime", 2),
        (14, "cuda_driver", 3),
        (60, "kernel", 1),
        (61, "kernel", 2),
        (62, "kernel", 3),
        (63, "kernel", 1),
    ]:
        e = event(ts, 1, str(ts), cat)
        e.update(pid=0, tid=1)
        e["args"]["correlation"] = corr
        rows.append(e)
    trace.write_text(json.dumps({"traceEvents": rows}))
    subprocess.run(
        [
            sys.executable,
            "-IB",
            str(TOOL),
            "--out",
            str(tmp_path / "result"),
            "--trace",
            f"a={trace}",
            "--scope",
            "AX/(?P<phase>.*)",
        ],
        check=True,
    )
    phases = {x["name"]: x["phase"] for x in read(tmp_path, "kernels")}
    assert phases == {
        "60": "target/verify",
        "61": "unassigned",
        "62": "draft/verify",
        "63": "target/verify",
    }
