# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""package.py and to_kda.py on a synthetic snapshot, CPU only."""

import json
import os
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

from test_package import HERE, TOOLS, write_task


def snapshot(tmp, rates, dumps_per_key=1):
    """A kcap snapshot of one point whose key is {"x": [M, 16]}: `rates` maps M to calls per second."""
    d = tmp / "cap"
    d.mkdir(exist_ok=True)
    w = d / "w.safetensors"
    save_file({"tensor": torch.ones(16, 16)}, str(w))
    dump_keys = {}
    for m in rates:
        key = json.dumps({"x": [m, 16]}, sort_keys=True, separators=(",", ":"))
        rows = []
        for i in range(dumps_per_key):
            f = d / f"{m}_{i}.safetensors"
            save_file({"in.x": torch.full((m, 16), float(i + 1))}, str(f))
            rows.append({"file": str(f), "shared": {"w": str(w)}, "dtypes": {}, "props": None, "level": "a"})
        dump_keys[key] = {"dumps": rows, "props": {}}
    points = {json.dumps({"x": [m, 16]}, sort_keys=True, separators=(",", ":")): {"rate": r} for m, r in rates.items()}
    snap = tmp / "snap.json"
    snap.write_text(json.dumps({"points": {"op": points}, "dump_keys": {"op": dump_keys}}))
    return snap


def package(tmp, snap, public=1, hidden=1, extra=(), **policy):
    spec = {"task": "toy_op", "point": "op", "axes": {"M": "x[0]"},
            "regimes": [{"id": "R1", "name": "all", "when": "M > 0"}], "public": public, "hidden": hidden,
            "weighting": "nearest", **policy}
    (tmp / "spec.json").write_text(json.dumps(spec))
    return subprocess.run([sys.executable, os.path.join(TOOLS, "package.py"), str(tmp / "spec.json"), "--snapshot",
                           str(snap), "-o", str(tmp / "rows"), *extra], capture_output=True, text=True)


def rows(tmp):
    return [json.loads(line) for line in open(tmp / "rows" / "rows.jsonl")]


def test_the_heaviest_traffic_is_scored_and_public_rows_use_other_shapes(tmp_path):
    r = package(tmp_path, snapshot(tmp_path, {1: 90.0, 2: 8.0, 3: 2.0}))
    assert r.returncode == 0, r.stderr
    hid = [x for x in rows(tmp_path) if x["role"] == "hidden" and x["timed"]]
    pub = [x for x in rows(tmp_path) if x["role"] == "public"]
    assert [x["axes"]["M"] for x in hid] == [1] and [x["axes"]["M"] for x in pub] == [2]
    assert abs(sum(x["weight"] for x in hid) - 1.0) < 1e-9


def test_two_heavy_shapes_with_one_dump_each_are_both_scored(tmp_path):
    r = package(tmp_path, snapshot(tmp_path, {1: 50.0, 2: 40.0, 3: 10.0}), public=2, hidden=2)
    assert r.returncode == 0, r.stderr
    hid = sorted(x["axes"]["M"] for x in rows(tmp_path) if x["role"] == "hidden" and x["timed"])
    assert hid == [1, 2]


def test_a_regime_without_a_public_row_is_refused(tmp_path):
    r = package(tmp_path, snapshot(tmp_path, {4: 1.0}), hidden=1)
    assert r.returncode != 0 and "no public timed row" in r.stderr and not (tmp_path / "rows").exists()
    r = package(tmp_path, snapshot(tmp_path, {4: 1.0}, dumps_per_key=2), hidden=1)
    assert r.returncode == 0, r.stderr  # another dump of the same graph bucket


def test_an_overflowed_snapshot_is_refused(tmp_path):
    snap = snapshot(tmp_path, {1: 1.0, 2: 1.0})
    d = json.load(open(snap))
    d["points"]["op"]["__overflow__"] = {"rate": 5.0}
    snap.write_text(json.dumps(d))
    r = package(tmp_path, snap)
    assert r.returncode != 0 and "key limit" in r.stderr


def to_kda(tmp, task, *extra):
    return subprocess.run([sys.executable, os.path.join(TOOLS, "to_kda.py"), str(tmp / "rows"), "--task-dir", str(task),
                           "--dataset", "toy", "--root", str(tmp / "datasets"), "--to-inputs", "toy_task:to_inputs",
                           *extra], capture_output=True, text=True, cwd=HERE)


def test_to_kda_needs_the_task_settings_and_keeps_small_weights(tmp_path):
    assert package(tmp_path, snapshot(tmp_path, {1: 1e9, 2: 1.0, 3: 1.0}), hidden=2).returncode == 0
    task = tmp_path / "toy_op"
    task.mkdir()
    (task / "task.toml").write_text('name = "toy_op"\n\n[eval]\nrunner = "trace"\n')
    r = to_kda(tmp_path, task)
    assert r.returncode != 0 and "trace.json" in r.stderr
    write_task(task)
    r = to_kda(tmp_path, task)
    assert r.returncode == 0, r.stderr
    w = [json.loads(line).get("weight") for line in open(task / "workloads.hidden.jsonl")]
    assert all(x and x > 0 for x in w if x is not None) and min(x for x in w if x) < 1e-8


def test_to_kda_refuses_stale_files_and_declares_no_empty_hidden_dataset(tmp_path):
    assert package(tmp_path, snapshot(tmp_path, {1: 9.0, 2: 1.0})).returncode == 0
    task = tmp_path / "toy_op"
    task.mkdir()
    write_task(task)
    assert to_kda(tmp_path, task).returncode == 0, "first export"
    (tmp_path / "datasets" / "toy" / "old.safetensors").write_bytes(b"x")
    r = to_kda(tmp_path, task)
    assert r.returncode != 0 and "--replace" in r.stderr
    assert to_kda(tmp_path, task, "--replace").returncode == 0
    assert not (tmp_path / "datasets" / "toy" / "old.safetensors").exists()
    toml = (task / "task.toml").read_text()
    hidden_files = os.path.exists(task / "manifests" / "toy-hidden.json")
    assert ('judge_datasets = ["toy-hidden"]' in toml) == hidden_files


def test_missing_traffic_is_reported_for_review(tmp_path):
    snap = snapshot(tmp_path, {1: 4.0, 2: 3.0, 3: 2.0, 4: 1.0})
    d = json.load(open(snap))
    d["points"]["op"][json.dumps({"x": [5, 16]}, sort_keys=True, separators=(",", ":"))] = {"rate": 90.0}
    snap.write_text(json.dumps(d))
    r = package(tmp_path, snap, public=1, hidden=2)
    assert r.returncode == 0, r.stderr
    summary = json.loads((tmp_path / "rows/summary.json").read_text())["regimes"][0]
    assert summary["missing_call_share"] == pytest.approx(.9)
    assert summary["hidden_cover"] == pytest.approx(.07)


def test_a_tiny_shape_between_two_heavy_ones_takes_no_weight(tmp_path):
    """Hidden rows go to the shapes that carry the calls, not to whatever sits at a call quantile: here a
    quantile pick would land on M=3 (0.1 % of calls), which would then take M=4's weight."""
    r = package(tmp_path, snapshot(tmp_path, {1: 40.0, 2: 9.9, 3: 0.1, 4: 40.0, 5: 10.0}), public=1, hidden=2)
    assert r.returncode == 0, r.stderr
    hid = {x["axes"]["M"]: x["weight"] for x in rows(tmp_path) if x["role"] == "hidden" and x["timed"]}
    assert set(hid) == {1, 4}, hid


def test_cost_moves_hidden_rows_to_where_the_time_is(tmp_path):
    spec_extra = {"cost": "M", "weighting": "nearest"}
    snap = snapshot(tmp_path, {1: 60.0, 2: 30.0, 64: 10.0})
    spec = {"task": "toy_op", "point": "op", "axes": {"M": "x[0]"}, "regimes": [{"id": "R1", "when": "M > 0"}],
            "public": 1, "hidden": 1, "correctness": 0, **spec_extra}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "package.py"), str(tmp_path / "spec.json"), "--snapshot",
                        str(snap), "-o", str(tmp_path / "rows")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert [x["axes"]["M"] for x in rows(tmp_path) if x["role"] == "hidden"] == [64]


def test_explicit_min_cover_is_enforced(tmp_path):
    r = package(tmp_path, snapshot(tmp_path, {m: 10.0 for m in range(1, 11)}), public=1, hidden=2, min_cover=.5)
    assert r.returncode != 0 and "min_cover" in r.stderr


def test_to_kda_refuses_a_row_built_at_another_shape_than_its_axes(tmp_path, monkeypatch):
    """A row weighted as M=4 must be timed at M=4: here to_inputs forgets to pad an M=3 dump to its bucket."""
    snap = snapshot(tmp_path, {3: 1.0, 4: 9.0})
    spec = {"task": "toy_op", "point": "op", "axes": {"M": "x[0]"}, "served": {"M": "bucket(M, [4])"},
            "regimes": [{"id": "R1", "when": "M > 0"}], "public": 1, "hidden": 1, "correctness": 0}
    d = json.loads(snap.read_text())
    d["points"]["op"] = {json.dumps({"x": [4, 16]}, sort_keys=True, separators=(",", ":")): {"rate": 10.0}}
    d["dump_keys"]["op"].pop(json.dumps({"x": [4, 16]}, sort_keys=True, separators=(",", ":")))
    snap.write_text(json.dumps(d))
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "package.py"), str(tmp_path / "spec.json"), "--snapshot",
                        str(snap), "-o", str(tmp_path / "rows"), "--allow-problems"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    task = tmp_path / "toy_op"
    task.mkdir()
    write_task(task)
    (tmp_path / "bad_task.py").write_text("def to_inputs(t, axes, row):\n    return {'x': t['in.x'], 'w': t['in.w']}\n")
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "to_kda.py"), str(tmp_path / "rows"), "--task-dir",
                        str(task), "--dataset", "toy", "--root", str(tmp_path / "datasets"), "--to-inputs",
                        "bad_task:to_inputs"], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode != 0 and "x is [3, 16], the definition at these axes says [4, 16]" in r.stderr, r.stderr
    assert not (task / "workloads.jsonl").exists()

def test_agent_selects_shapes_and_weighting(tmp_path):
    snap = snapshot(tmp_path, {1: 90.0, 2: 8.0, 3: 2.0})
    policy = {"hidden": [{"M": 3}], "public": [{"M": 1}], "correctness": [{"M": 2}]}
    exact = package(tmp_path, snap, weighting="exact", **policy)
    assert exact.returncode and "unrepresented calls" in exact.stderr
    chosen = package(tmp_path, snap, **policy)
    assert chosen.returncode == 0, chosen.stderr
    assert [(r["axes"]["M"], r["role"], r["timed"]) for r in rows(tmp_path)] == [
        (1, "public", True), (3, "hidden", True), (2, "hidden", False)
    ]
    s = json.loads((tmp_path / "rows/summary.json").read_text())["regimes"][0]
    assert s["unmatched_call_share"] == pytest.approx(.98)
    assert s["hidden_cover"] == pytest.approx(.02)


def test_explicit_rows_are_never_silently_substituted(tmp_path):
    snap = snapshot(tmp_path, {1: 2., 4: 1.})
    for chosen, reason in [([{"M": 3}], "unserved"), ([{"M": 1}, {"M": 1}], "no unused dump"), (None, "specify hidden")]:
        r = package(tmp_path, snap, hidden=chosen)
        assert r.returncode and reason in r.stderr


def test_checker_reads_to_kda_datasets(tmp_path):
    assert package(tmp_path, snapshot(tmp_path, {2: 1., 4: 1.})).returncode == 0
    task = tmp_path / "toy_op"
    task.mkdir()
    write_task(task)
    (task / "baseline.py").write_text("raise RuntimeError('checker should never import the task')")
    assert to_kda(tmp_path, task).returncode == 0
    cmd = [sys.executable, os.path.join(TOOLS, "task_check.py"), str(task), "--root", str(tmp_path / "datasets")]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["distinct_inputs"] == {"x": 2, "w": 1, "scale": 1}
    assert data["baseline"] is None


def test_ranking_respects_explicit_public_and_correctness_choices(tmp_path):
    snap = snapshot(tmp_path, {4: 6., 8: 2., 16: 1.})
    r = package(tmp_path, snap, public=[{"M": 4}], hidden=1, correctness=[{"M": 8}])
    assert r.returncode == 0, r.stderr
    assert [v["axes"]["M"] for v in rows(tmp_path)] == [4, 16, 8]

def test_public_constructed_row_cannot_derive_from_a_private_dump(tmp_path):
    snap = snapshot(tmp_path, {8: 10.0}, dumps_per_key=3)
    r = package(tmp_path, snap, public=[{"M":8}], hidden=[{"M":8}], correctness=1, weighting="exact",
                constructed=[{"axes":{"M":16},"role":"public"}])
    assert r.returncode == 0, r.stderr
    public,hidden,probe,constructed=rows(tmp_path)
    assert not probe["timed"] and probe["role"]=="hidden"
    assert constructed["dump"] == public["dump"]
    assert len({row["dump"]["file"] for row in (public,hidden,probe)})==3


def test_missing_requested_probe_is_visible(tmp_path):
    snap=snapshot(tmp_path,{8:1.0},dumps_per_key=2)
    r=package(tmp_path,snap,correctness=1,weighting="exact")
    assert r.returncode and "requested correctness" in r.stderr
