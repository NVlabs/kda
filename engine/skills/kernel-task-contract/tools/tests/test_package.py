# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Snapshot -> package.py -> to_kda.py on the toy engine of engine-profiling's kcap tests."""

import json
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
CAPTURE = os.path.join(TOOLS, "../../engine-profiling/tools/capture")
TOY = os.path.join(CAPTURE, "tests")


def kcap_run(tmp, name, body, dump):
    spec = tmp / f"{name}.spec.json"
    spec.write_text(json.dumps({"points": {"op": {"target": "toymod:op", "quota": 2}}}))
    env = dict(os.environ, PYTHONPATH=f"{CAPTURE}:{TOY}", KCAP_SPEC=str(spec), KCAP_DIR=str(tmp / name),
               KCAP_DUMP="1" if dump else "0")
    (tmp / f"{name}.py").write_text(textwrap.dedent(body) + "\nimport kcap; kcap.flush()\n")
    r = subprocess.run([sys.executable, str(tmp / f"{name}.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return tmp / name


def write_task(task):
    """What the coordinator writes before to_kda.py: task.toml with hidden scoring and a complete trace.json."""
    (task / "task.toml").write_text('name = "toy_op"\n\n[eval]\nrunner = "trace"\n\n[scoring]\nmode = "hidden"\n')
    (task / "trace.json").write_text(json.dumps({"name": "toy_op", "definition": "definition.json",
                                                 "baseline": {"module": "baseline.py"},
                                                 "timing": {"warmup": 1, "iters": 5, "trials": 1},
                                                 "tolerance": {"atol": 1e-3, "rtol": 1e-3}}))
    (task / "definition.json").write_text(json.dumps({
        "name": "toy_op", "axes": {"M": {"type": "var"}, "N": {"type": "const", "value": 16}},
        "inputs": {"x": {"shape": ["M", "N"], "dtype": "float32"}, "w": {"shape": ["N", "N"], "dtype": "float32"},
                   "scale": {"shape": None, "dtype": "float32"}},
        "outputs": {"y": {"shape": ["M", "N"], "dtype": "float32"}}}))


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_snapshot_to_kda(tmp_path):
    served = kcap_run(tmp_path, "served", """
        import torch, toymod
        m = toymod.Model(device="cuda")
        gs = {}
        for bs in (4, 8, 16):
            x = torch.randn(bs, 16, device="cuda"); m(x)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                m(x)
            gs[bs] = g
        import kcap; kcap._state["kept"].clear()
        for bs, n in ((4, 60), (8, 30), (16, 10)):
            for _ in range(n): gs[bs].replay()
        m(torch.randn(100, 16, device="cuda"))
        torch.cuda.synchronize()
    """, dump=False)
    eager = kcap_run(tmp_path, "eager", """
        import torch, toymod
        m = toymod.Model(device="cuda")
        for bs in (3, 4, 6, 7, 12, 100):
            m(torch.randn(bs, 16, device="cuda"))
    """, dump=True)
    snap = tmp_path / "snap.json"
    subprocess.run([sys.executable, os.path.join(CAPTURE, "kcap_read.py"), "snapshot", "--counts", f"a={served}",
                    "--dumps", f"a={eager}", "-o", str(snap)], check=True)
    spec = {"task": "toy_op", "point": "op", "axes": {"M": "x[0]"},
            "served": {"M": "bucket(M, [4, 8, 16]) if M <= 16 else M"},
            "regimes": [{"id": "R1", "name": "small", "when": "M <= 8"},
                        {"id": "R2", "name": "large", "when": "M > 8"}],
            "public": 1, "hidden": 2, "correctness": 1,
            "constructed": [{"axes": {"M": 1}, "role": "public", "note": "graph-capture placeholder"}]}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    subprocess.run([sys.executable, os.path.join(TOOLS, "package.py"), str(tmp_path / "spec.json"), "--snapshot",
                    str(snap), "-o", str(tmp_path / "rows")], check=True)
    summ = json.load(open(tmp_path / "rows" / "summary.json"))
    r1, r2 = summ["regimes"]
    assert abs(r1["call_share"] - 0.9 * 400 / 401) < 1e-6 or r1["call_share"] > 0.8
    assert r1["public_timed"] == 1 and r1["hidden_timed"] == 2 and r2["hidden_timed"] >= 1
    assert abs(summ["weight_sum"] - 1.0) < 1e-6
    task = tmp_path / "toy_op"
    task.mkdir()
    write_task(task)
    subprocess.run([sys.executable, os.path.join(TOOLS, "to_kda.py"), str(tmp_path / "rows"), "--task-dir",
                    str(task), "--dataset", "toy", "--root", str(tmp_path / "datasets"), "--to-inputs",
                    "toy_task:to_inputs"], check=True, cwd=HERE)
    pub = [json.loads(line) for line in open(task / "workloads.jsonl")]
    hid = [json.loads(line) for line in open(task / "workloads.hidden.jsonl")]
    assert {r["workload"]["axes"]["M"] for r in pub} >= {1, 4}
    assert abs(sum(r.get("weight", 0) for r in hid) - 1.0) < 1e-6
    from safetensors.torch import load_file
    for r in pub + hid:
        x = r["workload"]["inputs"]["x"]
        t = load_file(str(tmp_path / "datasets" / x["path"]))["tensor"]
        assert t.shape[0] == r["workload"]["axes"]["M"]
        assert r["workload"]["inputs"]["scale"] == {"type": "scalar", "value": 0.5}
    man = json.load(open(task / "manifest.json"))
    assert all(os.path.exists(tmp_path / "datasets" / "toy" / f) for f in man["files"])
    assert 'judge_datasets = ["toy-hidden"]' in (task / "task.toml").read_text()
    assert json.load(open(task / "trace.json"))["entry"] == "run"
