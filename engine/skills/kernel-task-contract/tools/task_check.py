#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect a local KDA trace task on CPU. Never import the task or run a candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tomllib
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from to_kda import check_task_dir


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inside(root, relative):
    path = (root / relative).resolve(strict=True)
    require(path.is_relative_to(root), f"path outside root: {relative}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def positive(value):
    return finite(value) and value > 0


def baseline_report(path, task, expected, holdout, fingerprint, outputs):
    """Compare the packager's local KDA self-run with the exported development rows."""
    if not path:
        return None
    record = read(path)
    require(record.get("package_sha256") == fingerprint, "stale or missing baseline package_sha256")
    require(positive(record.get("seconds")), "missing or invalid judge duration")
    receipt = record["judge"]
    require(receipt["op"] == task, "baseline task mismatch")
    observed = set()
    expected_checks = set()
    ratios = []
    probe = False
    for row in receipt["rows"]:
        key = row["id"]
        if key == "holdout" and holdout:
            require(not probe and row["passed"] is True, "duplicate or failing holdout")
            probe = True
            continue
        require(key in expected and key not in observed, f"unexpected baseline row {key}")
        observed.add(key)
        axes, hidden, timed, weight = expected[key]
        # Public Judge rows omit the timing flag. The manifest determines which timings to expect.
        require(
            row["axes"] == axes and row["hidden"] is hidden and row.get("timed", timed) is timed,
            f"baseline row mismatch: {key}",
        )
        require(row["passed"] is True, f"baseline failed: {key}")
        expected_checks.add(f"{row['source_definition']}:{row['uuid']}" if "source_definition" in row else key)
        if timed:
            require(positive(row["baseline_ms"]) and positive(row["kernel_ms"]), f"missing timing: {key}")
            if hidden:
                require(row.get("weight", 1) == weight, f"baseline weight mismatch: {key}")
            ratios.append(row["baseline_ms"] / row["kernel_ms"])
        else:
            require(row["baseline_ms"] is None and row["kernel_ms"] is None, f"unexpected timing: {key}")
    require(observed == expected.keys() and probe == holdout, "incomplete baseline run")
    return {
        "seconds": record["seconds"],
        "holdout": probe,
        "passed": len(observed),
        "timed": len(ratios),
        "zero_error_with_tolerance": check_accuracy(receipt, expected_checks, outputs, holdout),
        "self_ratio_range": [min(ratios), max(ratios)],
    }


def check_accuracy(receipt, expected_checks, outputs, holdout):
    """Validate original checks and flag positive tolerances with no observed error."""
    # Only the original inputs establish coverage. A perturbed replay may have different limits.
    require(outputs, "no declared outputs")
    names = {f"output[{i}]": name for i, name in enumerate(outputs)}
    checked = set()
    zero_with_slack = set()
    nonzero = set()
    for row in receipt.get("accuracy", []):
        key = row["workload_id"]
        if holdout and key == "holdout":
            continue
        require(key in expected_checks, f"unexpected accuracy row: {key}")
        for check in row["checks"]:
            if check["phase"] != "eager":
                continue
            require(check["passed"] is True, f"failed original check: {key}")
            seen = set()
            for out in check["outputs"]:
                name = names.get(out["output"], out["output"])
                require(out.get("passed") is True, f"failed output: {key}/{name}")
                metrics = out.get("metrics", {})
                mismatch = metrics.get("mismatches", {})
                if "limit" in mismatch:
                    count, limit = mismatch.get("value"), mismatch["limit"]
                    require(
                        finite(count) and finite(limit) and 0 <= count <= limit,
                        f"mismatches exceed declared limit: {key}/{name}",
                    )
                error = out.get("max_abs_error")
                values = [error, out.get("mismatches"), *(m.get("value") for m in metrics.values())]
                require(any(map(finite, values)), f"incomplete output measurements: {key}/{name}")
                require(name not in seen, f"duplicate output: {key}/{name}")
                seen.add(name)
                limits = out.get("limits", {})
                if finite(error):
                    if error > 0:
                        nonzero.add(name)
                    elif positive(limits.get("effective_atol")) or positive(limits.get("rtol")):
                        zero_with_slack.add(name)
            require(seen == outputs.keys(), f"incomplete output measurements: {key}")
            checked.add(key)
    for key in expected_checks:
        require(key in checked, f"incomplete output measurements: {key}")
    return sorted(zero_with_slack - nonzero)


def workload_rows(directory, config, private):
    """Match the hidden scorer's companion-file convention."""
    for rel in config["workloads"]:
        public = inside(directory, rel)
        require(
            public == directory / rel and not public.name.endswith(".hidden.jsonl"),
            "hidden companion listed as public",
        )
        require(not any(public.is_relative_to(prefix) for prefix in private), "public rows marked private")
        for hidden, path in [(False, public), (True, public.with_suffix(".hidden.jsonl"))]:
            if hidden and not path.exists():
                continue
            for line in inside(directory, path).read_text().splitlines():
                if not line.strip():
                    continue
                yield hidden, json.loads(line)


def tensor_info(path, key, stats):
    """Hash a logical tensor once, including when the export shares model weights."""
    with safe_open(path, framework="pt", device="cpu") as f:
        x = f.get_tensor(key)
        digest = hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy()).digest()
        bounds = None
        if stats and x.numel():
            lo, hi = torch.aminmax(x if x.dtype in (torch.float64, torch.int64) else x.float())
            bounds = [float(lo), float(hi)]
            if not all(map(math.isfinite, bounds)):
                bounds = []
        return tuple(x.shape), str(x.dtype), digest.hex(), bounds


def package_digest(directory, config, signatures):
    """Bind direct sources and row files to the already computed logical input fingerprints."""
    files = {"task.toml", "trace.json", config["definition"], config["baseline"]["module"]}
    files.update(str(p.relative_to(directory)) for p in directory.rglob("*.py"))
    for rel in config["workloads"]:
        files.add(rel)
        companion = Path(rel).with_suffix(".hidden.jsonl")
        if (directory / companion).is_file():
            files.add(str(companion))
    hashes = {k: hashlib.sha256(inside(directory, k).read_bytes()).hexdigest() for k in sorted(files)}
    data = json.dumps([hashes, signatures], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def inspect(task, *, root=None, final=None, baseline=None, final_baseline=None, stats=False):
    require(task.is_dir(), "expected a task directory")
    check_task_dir(task)
    task = task.resolve()
    trace = read(inside(task, "trace.json"))
    definition = read(inside(task, trace["definition"]))
    name = trace["name"]
    inputs = definition["inputs"]
    axes = definition.get("axes", {})
    dynamic = {k for k, v in axes.items() if v["type"] == "var"}
    require(trace.get("entry") == "run", "expected the engine's run entry")
    require(set(trace.get("rebind", {})) <= inputs.keys(), "unknown rebind input")
    require(not final_baseline or final, "--final-baseline needs --final")

    splits = defaultdict(list)
    values = defaultdict(set)
    ranges = {}
    nonfinite = set()
    cache = {}
    seen = {}
    ids = set()
    public_files = set()
    exposed = set()

    def scan(directory, holdout):
        expected, signatures = {}, {}
        config = read(inside(directory, "trace.json"))
        meta = tomllib.loads(inside(directory, "task.toml").read_text())
        require(config["name"] == name == meta["name"], "task name mismatch")
        require(read(inside(directory, config["definition"])) == definition, "definition mismatch")
        if holdout:
            require(
                {k: v for k, v in config.items() if k not in ("dev", "workloads", "dataset")}
                == {k: v for k, v in trace.items() if k not in ("dev", "workloads", "dataset")},
                "final trace mismatch",
            )
        module = config["baseline"]["module"]
        require(inside(directory, module).is_file(), f"missing baseline: {module}")
        if holdout:
            require(
                inside(directory, module).read_bytes() == inside(task, module).read_bytes(),
                "final baseline mismatch",
            )
        require(meta["scoring"]["mode"] == "hidden", "expected hidden scoring")
        private = {
            p for pattern in meta.get("workspace", {}).get("judge_only", []) for p in directory.rglob(pattern)
        }
        datasets = {k: False for k in meta.get("datasets", [])}
        for ds in meta.get("judge_datasets", []):
            require(ds not in datasets, "dataset declared public and private")
            datasets[ds] = True

        manifests = {}
        if holdout:
            require(trace.get("dataset") not in datasets, "final data in public development dataset")
        if datasets:
            require(
                root is not None and set(datasets) == {config["dataset"], *meta.get("judge_datasets", [])},
                "supply --root and match the exported dataset names",
            )
            for ds in datasets:
                manifest = directory / "manifests" / f"{ds}.json"
                data = read(inside(directory, manifest if manifest.exists() else "manifest.json"))
                require(data["name"] == data["folder"] == ds, "expected to_kda.py dataset layout")
                manifests[ds] = data["files"]

        def tensor(arg, slot, hidden):
            rel = Path(slot["path"])
            require(
                not rel.is_absolute() and ".." not in rel.parts and rel.parts, f"invalid tensor path: {rel}"
            )
            if datasets:
                require(root and rel.parts[0] in datasets, f"missing --root or undeclared dataset: {rel}")
                ds = rel.parts[0]
                require(rel.relative_to(ds).as_posix() in manifests[ds], f"unlisted tensor path: {rel}")
                restricted = datasets[ds]
                path = inside(root.resolve(), rel)
                require(path.is_relative_to(root.resolve() / rel.parts[0]), f"dataset alias: {rel}")
            else:
                path = inside(directory, rel)
                require(path == directory / rel, f"tensor symlink: {rel}")
                restricted = any(path.is_relative_to(prefix) for prefix in private)
            key = (path, slot["tensor_key"])
            if not holdout:
                if hidden and not restricted:
                    exposed.add(key)
                if not hidden:
                    require(not restricted, f"public row reads private input: {arg}")
                    public_files.add(key)
            if key not in cache:
                cache[key] = tensor_info(*key, stats)
            shape, dtype, digest, bounds = cache[key]
            if bounds == []:
                nonfinite.add(arg)
            if bounds:
                old = ranges.get(arg, bounds)
                ranges[arg] = [min(bounds[0], old[0]), max(bounds[1], old[1])]
            return (shape, dtype, digest)

        for hidden, row in workload_rows(directory, config, private):
            split = "final" if holdout else "hidden" if hidden else "public"
            w = row["workload"]
            uid, shape = w["uuid"], w["axes"]
            require(
                isinstance(uid, str) and uid and uid != "holdout" and uid not in ids,
                f"duplicate workload id: {uid}",
            )
            ids.add(uid)
            require(row["definition"] == definition["name"], f"wrong definition: {uid}")
            require(
                set(shape) == dynamic and all(type(v) is int and v >= 0 for v in shape.values()),
                f"invalid axes: {uid}",
            )
            require(w["inputs"].keys() == inputs.keys(), f"input names differ: {uid}")
            timed = row.get("timed", True)
            require(type(timed) is bool, "timed must be a boolean")
            require(not (row.get("constructed") and timed), f"constructed row timed: {uid}")
            weight = row.get("weight", 1)
            require(
                "weight" not in row or (hidden and timed and positive(weight)),
                f"invalid scoring weight: {uid}",
            )
            signature = []
            for arg, spec in inputs.items():
                slot = w["inputs"][arg]
                if slot["type"] == "scalar":
                    v = slot["value"]
                    require(
                        spec.get("shape") is None and type(v) in (bool, float, int) and math.isfinite(v),
                        f"bad scalar: {arg}",
                    )
                    value = (type(v).__name__, v)
                else:
                    require(slot["type"] == "safetensors", f"unsupported input type: {arg}")
                    value = tensor(arg, slot, hidden)
                    require(isinstance(spec["shape"], list), f"tensor in scalar slot: {arg}")
                    sizes = [
                        d if isinstance(d, int) else shape[d] if d in shape else axes[d]["value"]
                        for d in spec["shape"]
                    ]
                    require(
                        tuple(sizes) == value[0] and value[1] == "torch." + spec["dtype"],
                        f"shape or dtype mismatch: {uid}/{arg}",
                    )
                values[arg].add(value)
                signature.append(value)
            prior = seen.setdefault(tuple(signature), split)
            require(prior == split, f"complete inputs reused across {prior} and {split}: {uid}")
            splits[split].append((shape, timed))
            signatures[uid] = signature
            expected[uid] = (shape, hidden, timed, weight)
        return expected, package_digest(directory, config, signatures)

    expected, package_sha = scan(task, False)
    require(not exposed - public_files, "hidden-only tensor accessible from public storage")
    require(
        set(trace.get("dev", [])) <= {k for k, v in expected.items() if not v[1]}, "invalid public dev IDs"
    )
    final_sha = None
    checked_final = None
    if final:
        final = final.resolve()
        require(not final.is_relative_to(task), "keep final data outside the development task")
        final_rows, final_sha = scan(final, True)
        checked_final = baseline_report(
            final_baseline,
            name,
            final_rows,
            (final / "holdout.py").is_file(),
            final_sha,
            definition["outputs"],
        )
        require(splits["final"], "empty final split")
    for split in ["public", "hidden"]:
        require(any(timed for _, timed in splits[split]), f"no timed {split} row")
    return {
        "task": name,
        "splits": {
            s: {
                "rows": len(rows),
                "timed": sum(t for _, t in rows),
                "axes": {a: sorted({x[a] for x, _ in rows}) for a in sorted(dynamic)},
            }
            for s, rows in splits.items()
        },
        "distinct_inputs": {k: len(v) for k, v in values.items()},
        "ranges": ranges if stats else None,
        "nonfinite": sorted(nonfinite) if stats else None,
        "rebind": list(trace.get("rebind", {})),
        "package_sha256": package_sha,
        "final_sha256": final_sha,
        "baseline": baseline_report(
            baseline, name, expected, (task / "holdout.py").is_file(), package_sha, definition["outputs"]
        ),
        "final_baseline": checked_final,
        "configured_budget_s": tomllib.loads((task / "task.toml").read_text())["scoring"].get(
            "time_budget_s"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--root", type=Path, help="dataset root for to_kda.py exports")
    parser.add_argument("--final", type=Path, help="separate acceptance task directory")
    parser.add_argument(
        "--baseline", type=Path, help="trusted self-run JSON with package_sha256, seconds and judge"
    )
    parser.add_argument("--final-baseline", type=Path, help="independent self-run JSON for --final")
    parser.add_argument("--stats", action="store_true", help="scan tensor ranges as well")
    args = parser.parse_args()
    try:
        torch.set_num_threads(1)
        print(json.dumps(inspect(**vars(args)), sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, SafetensorError) as exc:
        parser.exit(1, f"{args.task}: {exc}\n")


if __name__ == "__main__":
    main()
