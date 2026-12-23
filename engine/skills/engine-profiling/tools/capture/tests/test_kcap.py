# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""kcap end to end, each case in a fresh interpreter armed the way an engine would be (sitecustomize)."""

import glob
import json
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURE = os.path.dirname(HERE)


def run(tmp_path, spec, body, dump=False):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=f"{CAPTURE}:{HERE}", KCAP_SPEC=str(spec_path), KCAP_DIR=str(out),
               KCAP_DUMP="1" if dump else "0")
    script = tmp_path / "main.py"
    script.write_text(textwrap.dedent(body))
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    files = glob.glob(str(out / "counts.*.json"))
    assert len(files) == 1, (files, r.stderr)
    return json.loads(open(files[0]).read()), out


def calls(data, point):
    return {tuple(json.loads(k)["x"]): v for k, v in data["points"][point].items()}


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_graph_replays_are_counted_per_shape(tmp_path):
    window = tmp_path / "window"
    spec = {"window": str(window), "points": {"op": {"target": "toymod:op"}}}
    data, _ = run(tmp_path, spec, f"""
        import os, time, torch, toymod
        m = toymod.Model(device="cuda")
        graphs = {{}}
        for bs in (4, 8):
            x = torch.randn(bs, 16, device="cuda")
            m(x)                                   # warm-up, before the window: not counted
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                m(x)
            graphs[bs] = g
        open({str(window)!r}, "w").close(); time.sleep(0.5)
        for _ in range(3): graphs[4].replay()
        for _ in range(5): graphs[8].replay()
        for _ in range(2): m(torch.randn(3, 16, device="cuda"))   # eager calls in the window
        torch.cuda.synchronize()
        os.remove({str(window)!r}); time.sleep(0.6)
        graphs[8].replay()                         # after the window: not counted
    """)
    c = calls(data, "op")
    assert {k: v["calls"] for k, v in c.items()} == {(4, 16): 6, (8, 16): 10, (3, 16): 4}
    assert c[(8, 16)]["graph"] == 10 and c[(3, 16)]["eager"] == 4
    assert data["window_s"] > 0.3 and not data["errors"]


def test_dumps_keep_a_quota_per_key_and_parameters_once(tmp_path):
    spec = {"points": {
        "op": {"target": "toymod:op", "quota": 2, "props": "toymod:experts_touched"},
        "ip": {"target": "toymod:op_inplace", "quota": 1, "inplace": ["out"]},
        "ex": {"target": "toymod:Expert.forward", "quota": 1, "self_attrs": ["w"], "meta_attrs": ["layer_id"]},
        "tb": {"target": "toymod:op_table", "quota": 8, "quota_by": "key"},
    }}
    data, out = run(tmp_path, spec, """
        import torch, toymod
        m = toymod.Model()
        for bs in (1, 2, 3):
            for _ in range(3):
                m(torch.randn(bs, 16))
        buf = torch.zeros(4)
        toymod.op_inplace(torch.ones(4), buf)
        toymod.Expert()(torch.ones(3, 4), toymod.Routing(torch.zeros(3, 2, dtype=torch.int32), torch.ones(3, 2), 2))
        table = torch.zeros(1024, 512)                       # 2 MB, the same contents in every call
        for n in (1, 2, 3):
            toymod.op_table(torch.ones(n, 512), table)
        table += 1                                           # same storage, new contents: written again
        toymod.op_table(torch.ones(4, 512), table)
        import kcap; kcap.flush()
    """, dump=True)
    assert sum(v["calls"] for v in data["points"]["op"].values()) == 18
    index = [json.loads(line) for f in glob.glob(str(out / "dumps/index.*.jsonl")) for line in open(f)]
    per_key = {}
    for row in index:
        per_key[(row["point"], row["key"])] = per_key.get((row["point"], row["key"]), 0) + 1
    assert sorted(v for (p, _), v in per_key.items() if p == "op") == [2, 2, 2]
    assert len(glob.glob(str(out / "shared/op/*.safetensors"))) == 2          # two layers' weights, once each
    from safetensors.torch import load_file
    ip = [r for r in index if r["point"] == "ip"][0]
    t = load_file(str(out / ip["file"]))
    assert t["in.x"].tolist() == [1.0] * 4 and t["out.out"].tolist() == [2.0] * 4
    assert sum(sum(v.values()) for v in data["props"]["op"].values()) == 18
    ex = [r for r in index if r["point"] == "ex"][0]
    t = load_file(str(out / ex["file"]))
    assert set(t) == {"in.x", "in.routing.ids", "in.routing.weights", "out.out.0", "out.out.1"}
    assert ex["attrs"] == {"layer_id": 7} and set(ex["shared"]) == {"self.w"}
    assert len([r for r in index if r["point"] == "tb"]) == 4
    assert len(glob.glob(str(out / "shared/tb/*.safetensors"))) == 2


def test_large_inputs_are_stored_as_they_were_before_the_call(tmp_path):
    spec = {"points": {"acc": {"target": "toymod:op_accum", "quota": 4, "quota_by": "key"}}}
    _, out = run(tmp_path, spec, """
        import torch, toymod
        acc = torch.zeros(512, 512)                          # 1 MiB: shared, updated in place by the call
        toymod.op_accum(torch.ones(512, 512), acc)           # stored as zeros, not ones
        a = torch.zeros(512, 512); a[0, 0], a[0, 1] = 1.0, 1.0
        b = torch.zeros(512, 512); b[0, 0], b[0, 1] = 0.5, 1.5   # the same weighted checksum as a
        toymod.op_accum(torch.zeros(512, 512), a)
        toymod.op_accum(torch.zeros(512, 512), b)
        import kcap; kcap.flush()
    """, dump=True)
    from safetensors.torch import load_file
    index = [json.loads(line) for f in glob.glob(str(out / "dumps/index.*.jsonl")) for line in open(f)]
    first = load_file(str(out / index[0]["shared"]["acc"]))["tensor"]
    assert float(first.abs().sum()) == 0.0
    assert len({r["shared"]["acc"] for r in index}) == 3                    # zeros, a, b: three contents


def test_the_byte_cap_counts_shared_files(tmp_path):
    spec = {"points": {"acc": {"target": "toymod:op_accum", "quota": 8, "quota_by": "key",
                               "max_total_bytes": 1.5 * (1 << 20)}}}
    _, out = run(tmp_path, spec, """
        import torch, toymod
        for i in range(4):
            toymod.op_accum(torch.zeros(512), torch.full((512, 512), float(i)))   # four distinct 1 MiB inputs
        import kcap; kcap.flush()
        assert kcap._state["bytes"]["acc"] <= 1.5 * (1 << 20), kcap._state["bytes"]
    """, dump=True)
    assert len(glob.glob(str(out / "shared/acc/*.safetensors"))) == 1


def test_read_takes_one_rank_and_refuses_a_missing_one(tmp_path):
    sys.path.insert(0, CAPTURE)
    import kcap_read

    d = tmp_path / "cap"
    (d / "dumps").mkdir(parents=True)
    for rank, calls in ((0, 10), (1, 10)):
        (d / f"counts.{100 + rank}.json").write_text(json.dumps(
            {"rank": rank, "window_s": 10.0, "points": {"op": {"k": {"calls": calls, "graph": 0, "eager": calls}}}}))
    (d / "dumps" / "index.1.jsonl").write_text("\n".join(json.dumps(
        {"file": f"dumps/op/{r}.safetensors", "point": "op", "key": "k", "rank": r}) for r in (0, 1)) + "\n")
    pts, _, _ = kcap_read.merge(kcap_read.load_counts(str(d), "1"))
    assert pts["op"]["k"]["calls"] == 10
    assert [r["file"].endswith("/1.safetensors") for r in kcap_read.load_dumps(str(d), "1")["op"]["k"]] == [True]
    with pytest.raises(SystemExit, match="rank 3 not found"):
        kcap_read.load_counts(str(d), "3")


def test_step_counts_use_one_rank_and_its_own_windows(tmp_path):
    d = tmp_path / "cap"
    (d / "rec").mkdir(parents=True)
    for pid, rank, w0 in ((100, 0, 0.0), (101, 1, 0.1)):
        (d / f"counts.{pid}.json").write_text(json.dumps(
            {"pid": pid, "rank": rank, "windows": [[w0, w0 + 10.0]], "points": {"op": {}}}))
        (d / "rec" / f"rec_{pid}.jsonl").write_text("".join(
            json.dumps({"t": w0 + 0.05 * i + 0.01, "mode": "decode", "bs": 1, "seq": [10]}) + "\n"
            for i in range(100)))
    r = subprocess.run([sys.executable, os.path.join(CAPTURE, "examples/sglang/rec_counts.py"), str(d)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = json.load(open(d / "counts.rec.json"))
    assert c["rank"] == 0 and abs(c["window_s"] - 10.0) < 1e-9
    assert sum(v["calls"] for v in c["points"]["step"].values()) == 100
