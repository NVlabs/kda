#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write package.py's rows as a KDA task's workloads and datasets.

    to_kda.py ROWS_DIR --task-dir TASK --dataset NAME --root DATASETS_ROOT --to-inputs module:function
              [--dev N] [--repo-id ID] [--description TEXT] [--dry-run]

to_inputs(tensors, axes, row) -> {input name: tensor | int | float | bool} builds one row's inputs in the task's
interface from a dump: `tensors` holds the dump's "in.<arg>" and "out.<name>" tensors and its shared ones under
"in.<arg>" as well; `axes` are the row's served axes, so padding to the graph bucket, or the size of a constructed
row, happens there. Tensors go to DATASETS_ROOT/NAME/<sha256>.safetensors (one file per distinct content, key
"tensor"); files only hidden rows read go to NAME-hidden, which only the judge mounts.

Writes in TASK: workloads.jsonl (public rows), workloads.hidden.jsonl (hidden rows, with weights), manifest.json,
manifests/NAME-hidden.json, and in trace.json the dataset, the dev rows (the first N public timed rows) and
"entry": "run" (the judge, like the engine, calls run only; kernel-task-contract 6.4); sets
datasets / judge_datasets in task.toml. Manifest revisions are stand-ins (sha1 over the files' sha256, sorted by
path) until the datasets are uploaded. Each dataset folder gets a .ready file holding its revision.

The task folder must already hold task.toml with [scoring] mode = "hidden" and a complete trace.json (definition,
baseline, timing, the checker): this tool fills in rows and datasets, not the judge's settings. A dataset folder that
holds files the new manifest does not list (an earlier export) is refused, since an agent's runs see the whole public
folder: pass --replace to clear it first. With no hidden-only file, no hidden dataset is declared. A row whose inputs
differ from the definition at the row's served axes and the const axes (shape or dtype) is refused: the row would be
timed at one shape and weighted as another.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import shutil
import sys
import tempfile


def load_fn(ref):
    mod, _, attr = ref.partition(":")
    sys.path.insert(0, os.getcwd())
    obj = importlib.import_module(mod)
    for p in attr.split("."):
        obj = getattr(obj, p)
    return obj


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def revision(files):
    return hashlib.sha1("".join(files[r]["sha256"] for r in sorted(files)).encode()).hexdigest()


def _restore(t, dt):
    """kcap stores formats safetensors lacks (FP4 pairs, E8M0 scales) as uint8: view them back."""
    import torch

    if str(t.dtype) == "torch.uint8" and dt and dt != "uint8" and hasattr(torch, dt):
        return t.view(getattr(torch, dt))
    return t


def load_dump(d):
    from safetensors import safe_open
    from safetensors.torch import load_file

    t = load_file(d["file"])
    for name, dt in d.get("dtypes", {}).items():
        if name in t:
            t[name] = _restore(t[name], dt)
    for name, ref in d.get("shared", {}).items():
        if isinstance(ref, str):
            with safe_open(ref, "pt") as f:
                t["in." + name] = _restore(f.get_tensor("tensor"), (f.metadata() or {}).get("dtype"))
    return t


def check_task_dir(td):
    """The judge's settings come from the task, not from this tool: refuse a task folder that lacks them."""
    import tomllib

    tt, tp = os.path.join(td, "task.toml"), os.path.join(td, "trace.json")
    if not os.path.exists(tt) or not os.path.exists(tp):
        raise SystemExit(f"{td}: write task.toml and trace.json first (kernel-task-contract §1, §5, §7)")
    mode = tomllib.load(open(tt, "rb")).get("scoring", {}).get("mode")
    if mode != "hidden":
        raise SystemExit(f"{tt}: [scoring] mode must be \"hidden\" (the score comes from the hidden rows), not {mode!r}")
    trace = json.load(open(tp))
    missing = [k for k in ("definition", "baseline", "timing") if k not in trace]
    if not any(k in trace for k in ("verify", "tolerance", "outputs", "members", "use_definition_acceptance")):
        missing.append("a checker (verify, tolerance or outputs)")
    if missing:
        raise SystemExit(f"{tp}: missing {', '.join(missing)}")


def shape_errors(definition, axes, inputs):
    """Where a row's inputs differ from the definition at the row's own served axes and the const axes: a row
    timed at one shape and weighted as another is refused (kernel-task-contract 3.2)."""
    bound = {k: v["value"] for k, v in (definition.get("axes") or {}).items()
             if isinstance(v, dict) and v.get("type") == "const" and isinstance(v.get("value"), int)}
    bound.update({k: v for k, v in axes.items() if isinstance(v, int)})
    errors = []
    for name, spec in (definition.get("inputs") or {}).items():
        v, shape = inputs.get(name), (spec or {}).get("shape")
        if not hasattr(v, "shape") or not isinstance(shape, list):
            continue
        want = [d if isinstance(d, int) else bound.get(d) for d in shape]
        if len(v.shape) != len(want) or any(w is not None and w != g for w, g in zip(want, v.shape)):
            errors.append(f"{name} is {list(v.shape)}, the definition at these axes says "
                          f"{[w if w is not None else d for w, d in zip(want, shape)]}")
        dtype = (spec or {}).get("dtype")
        if isinstance(dtype, str) and str(v.dtype) != f"torch.{dtype}":
            errors.append(f"{name} is {v.dtype}, declared {dtype}")
    return errors


def set_toml_list(s, key, value):
    """Set `key = ["value"]` in a task.toml (a list over several lines included), or drop the key for None."""
    pat = re.compile(rf"^{key}\s*=\s*\[[^\]]*\]\s*\n?", re.M)
    line = f'{key} = ["{value}"]\n' if value else ""
    if pat.search(s):
        return pat.sub(line, s, count=1)
    if not value:
        return s
    m = re.search(r"^\[", s, re.M)  # top-level keys go before the first table
    return s + ("" if s.endswith("\n") or not s else "\n") + line if not m else s[: m.start()] + line + s[m.start():]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows_dir")
    ap.add_argument("--task-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--to-inputs", required=True)
    ap.add_argument("--dev", type=int, help="limit the quick dev list, otherwise use the public timed rows")
    ap.add_argument("--repo-id", default="humanfia-lab/kda-datasets")
    ap.add_argument("--description", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--replace", action="store_true", help="clear the dataset folders before writing")
    a = ap.parse_args()
    check_task_dir(a.task_dir)

    from safetensors.torch import save_file

    to_inputs = load_fn(a.to_inputs)
    task = os.path.basename(os.path.normpath(a.task_dir))
    rows = [json.loads(line) for line in open(os.path.join(a.rows_dir, "rows.jsonl"))]
    if any(r.get("constructed") and r["timed"] for r in rows):
        raise SystemExit("constructed inputs are correctness-only")
    ds, dsh = a.dataset, a.dataset + "-hidden"
    stage = tempfile.mkdtemp(prefix="to_kda_")
    readers = {}  # file name -> set of roles
    out_rows = {"public": [], "hidden": []}
    trace = json.load(open(os.path.join(a.task_dir, "trace.json")))
    definition = json.load(open(os.path.join(a.task_dir, trace["definition"])))
    wrong = []
    for r in rows:
        inputs = to_inputs(load_dump(r["dump"]), r["axes"], r)
        wrong += [f"row {r['id'][:8]} {r['axes']}: {e}" for e in shape_errors(definition, r["axes"], inputs)]
        spec = {}
        for name, v in inputs.items():
            if isinstance(v, (bool, int, float)):
                spec[name] = {"type": "scalar", "value": v}
                continue
            tmp = os.path.join(stage, "t.safetensors")
            save_file({"tensor": v.detach().cpu().contiguous()}, tmp)
            fname = sha256(tmp) + ".safetensors"
            dst = os.path.join(stage, fname)
            if not os.path.exists(dst):
                os.replace(tmp, dst)
            readers.setdefault(fname, set()).add(r["role"])
            spec[name] = {"type": "safetensors", "path": f"{ds}/{fname}", "tensor_key": "tensor"}
        row = {"definition": task, "source_definition": task,
               "workload": {"axes": r["axes"], "inputs": spec, "uuid": r["id"]},
               "suite": "official", "comment": r["note"], "timed": bool(r["timed"])}
        if r.get("constructed"):
            row["constructed"] = True
        if r["role"] == "hidden" and r["timed"]:
            row["weight"] = float(r["weight"])  # full precision: a small share is not 0
        out_rows[r["role"]].append(row)
    if wrong:
        shutil.rmtree(stage, ignore_errors=True)
        raise SystemExit(f"refused, nothing written: {len(wrong)} inputs differ from the definition at their row's "
                         "axes (to_inputs must build the served shape): " + "; ".join(wrong[:8]))
    hidden_only = {f for f, roles in readers.items() if roles == {"hidden"}}
    for row in out_rows["hidden"]:
        for v in row["workload"]["inputs"].values():
            if v.get("type") == "safetensors" and os.path.basename(v["path"]) in hidden_only:
                v["path"] = f"{dsh}/{os.path.basename(v['path'])}"

    def manifest(name, files):
        entries = {f: {"sha256": f[: -len(".safetensors")], "size": os.path.getsize(os.path.join(stage, f))}
                   for f in sorted(files)}
        for f, e in entries.items():  # the name is the digest of the file itself
            assert len(e["sha256"]) == 64, f
        return {"name": name, "description": a.description, "repo_id": a.repo_id, "repo_type": "dataset",
                "revision": revision(entries), "folder": name, "files": entries,
                "note": "NOT YET UPLOADED: revision is a stand-in digest (sha1 over the files' sha256, sorted)."}

    pub_files = set(readers) - hidden_only
    m_pub, m_hid = manifest(ds, pub_files), manifest(dsh, hidden_only)
    n_timed = sum(r["timed"] for r in out_rows["public"])
    print(f"{task}: {len(out_rows['public'])} public rows ({n_timed} timed), {len(out_rows['hidden'])} hidden rows "
          f"({sum(r['timed'] for r in out_rows['hidden'])} timed, weight sum "
          f"{sum(r.get('weight', 0) for r in out_rows['hidden']):.4f}); files {len(pub_files)} public, "
          f"{len(hidden_only)} hidden-only")
    if a.dry_run:
        shutil.rmtree(stage)
        return
    sets = [(ds, pub_files, m_pub)] + ([(dsh, hidden_only, m_hid)] if hidden_only else [])
    for name, files, _ in sets:
        d = os.path.join(a.root, name)
        if a.replace and os.path.isdir(d):
            shutil.rmtree(d)
        stale = sorted(set(f for f in os.listdir(d) if f.endswith(".safetensors")) - set(files)) if os.path.isdir(d) else []
        if stale:
            shutil.rmtree(stage)
            raise SystemExit(f"{d}: {len(stale)} files from an earlier export (e.g. {stale[0]}); pass --replace")
    for name, files, man in sets:
        d = os.path.join(a.root, name)
        os.makedirs(d, exist_ok=True)
        for f in files:
            if not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(stage, f), os.path.join(d, f))
        open(os.path.join(d, ".ready"), "w").write(man["revision"])
    shutil.rmtree(stage)
    td = a.task_dir
    with open(os.path.join(td, "workloads.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out_rows["public"])
    with open(os.path.join(td, "workloads.hidden.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out_rows["hidden"])
    json.dump(m_pub, open(os.path.join(td, "manifest.json"), "w"), indent=2)
    mh = os.path.join(td, "manifests", f"{dsh}.json")
    if hidden_only:
        os.makedirs(os.path.dirname(mh), exist_ok=True)
        json.dump(m_hid, open(mh, "w"), indent=2)
    elif os.path.exists(mh):
        os.remove(mh)
    tp = os.path.join(td, "trace.json")
    trace = json.load(open(tp))
    trace.update(workloads=["workloads.jsonl"], dataset=ds,
                 dev=[r["workload"]["uuid"] for r in out_rows["public"] if r["timed"]][: a.dev], entry="run")
    json.dump(trace, open(tp, "w"), indent=2)
    import tomllib

    tt = os.path.join(td, "task.toml")
    s = set_toml_list(open(tt).read(), "datasets", ds)
    s = set_toml_list(s, "judge_datasets", dsh if hidden_only else None)
    got = tomllib.loads(s)  # read back: a broken rewrite must not be written
    assert got.get("datasets") == [ds] and got.get("judge_datasets", [None]) == ([dsh] if hidden_only else [None]), got
    open(tt, "w").write(s)


if __name__ == "__main__":
    main()
