# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark a candidate on a FlashInfer Trace task described by one config.

The config is JSON inside the task directory (resolved relative to
``config_path.parent``, i.e. ``TASK_ROOT``)::

    {
      "name": "<benchmark name>",
      "definition": "definition.json",
      "workloads": ["workloads.jsonl"],
      "dataset": "<dataset whose task-local manifest folder holds the tensor paths>",
      "baseline": {"solution": "<solution .json>"} or {"module": "baseline.py"},
      "inputs": {"<input>": {"dist": "normal", "std": 0.1}},
      "tolerance": {"atol": <RMS multiplier>, "rtol": <relative limit>},
      "group_axis": "<axis>",
      "dev": ["<workload uuid>"],
      "timing": {"mode": "cuda_graph", "warmup": 10, "iters": 50, "trials": 3, "placements": 8},
      "rebind": {"<input>": "sign" | "roll" | {"xor": <mask>, "payload": <bytes>}},
      "entry": "run",
      "contiguous_outputs": false
    }

The definition's own reference is the truth and the baseline is re-timed live
on every workload. A module baseline runs in its own isolated worker and is
timed exactly as the candidate is. The only supported entry is ``run(*inputs)``.
The task selects ``timing.mode`` for both sides, either ``cuda_graph`` (default)
or ``eager``. Setup for a fixed layout can run during untimed warmup.
``inputs`` sets the draw of the ``random`` inputs
(see ``acceptance.materialize_inputs``); ``dataset`` and ``inputs`` are
optional. ``timing.placements`` (default 1) times every measurement on that
many fresh allocations and averages them: a short kernel's time depends on
where its inputs land. A ``<workloads>.hidden.jsonl`` next to a workload file adds
judge-only rows. ``--dev`` keeps the ``dev`` rows only. ``--fast`` is shorthand
for ``--dev --warmup 1 --iters 10 --trials 1`` (explicit timing flags still
override it). ``--prewarm`` runs the reference and the baseline once per
workload, without a candidate, to fill the JIT caches.

``rebind`` names the data inputs that change after timing in both modes.
The check copies fresh values into the same buffers and verifies the output.
File-backed inputs would otherwise return byte-identical values. Each row gets
one perturbation, seeded with the input secret, and every value stays valid:
``"sign"`` flips the sign of a random half of a floating input's elements;
``"roll"`` rolls the input along its first axis, so each row is still a real
one -- for outputs compared exactly (top-k selections), where new values could
bring near ties the real ones do not have; ``{"xor": mask, "payload": n}``
XORs random bits of ``mask`` into the first ``n`` bytes per record (last axis)
of each page (first axis) -- the packed payload ahead of the page's scales --
or into every byte without ``payload``, never making a byte 0xFF. Unnamed
inputs (indices, weights, parameters) stay unchanged.
Timing and the correctness gate use the real inputs.

An optional ``members`` mapping selects a tolerance policy by each workload
row's ``source_definition`` without creating extra optimization tasks. Its
``comparison`` is ``additive`` or ``absolute_or_relative``; absent comparison
retains the harness's absolute-or-relative default.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import tomllib
import types
from pathlib import Path

import torch

from . import size_policy as _size_policy
from .acceptance import materialize_inputs
from .bench_common import (
    TASK_ROOT,
    choose_device,
    dataset_root,
    env_str,
    load_candidate,
    load_json,
    load_solution_json,
    load_task_manifest,
    make_entries,
    run_benchmark,
    seed_for_entry,
)
from .output_contract import OutputContract
from .pipeline import load_holdout_fn
from .verify import (
    DEFAULT_ATOL,
    DEFAULT_MAX_REL_L2,
    DEFAULT_RTOL,
    DEFAULT_SCALE_ATOL_BY_RMS,
)
from .workloads import workload_rows

_FAST_TIMING = {"warmup": 1, "iters": 10, "trials": 1}
_TOLERANCE_KEYS = frozenset(
    {
        "atol",
        "rtol",
        "required_matched_ratio",
        "comparison",
        "max_rel_l2",
        "scale_atol_by_rms",
    }
)


def _validate_tolerance(tol: object, *, where: str, require_both: bool = True) -> dict:
    if not isinstance(tol, dict):
        raise TypeError(f"{where} must be a JSON object")
    unknown = set(tol) - _TOLERANCE_KEYS
    if unknown:
        raise ValueError(f"{where} has unknown tolerance keys {sorted(unknown)}")
    if require_both and ("atol" not in tol or "rtol" not in tol):
        raise ValueError(f"{where} must declare both 'atol' and 'rtol'")
    return tol


def _resolve_task_path(task_root: Path, raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else task_root / path


def _reference(definition: dict):
    module = types.ModuleType(f"trace_reference_{definition['name']}")
    # Definitions are trusted packaged benchmark resources.
    exec(compile(definition["reference"], definition["name"], "exec"), module.__dict__)  # noqa: S102
    return module.run


def _defines_prepare(path: Path) -> bool:
    """Whether a module's source binds ``prepare`` at top level (def, import or assignment)."""
    import ast

    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "prepare"
        ):
            return True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (alias.asname or alias.name.split(".")[0]) == "prepare"
            for alias in node.names
        ):
            return True
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "prepare" for t in targets):
                return True
    return False


def _baseline(spec: dict, task_root: Path):
    if "solution" in spec:
        return load_solution_json(
            _resolve_task_path(task_root, spec["solution"]), "trace_baseline"
        )
    module = _load_task_module(
        _resolve_task_path(task_root, spec["module"]), "trace_baseline"
    )
    return module.run


def _perturb(tensor: torch.Tensor, how, gen: torch.Generator) -> None:
    """Perturb one rebind input in place (see the module docstring)."""
    if how == "roll":
        if tensor.shape[0] > 1:
            shift = 1 + int(
                torch.randint(
                    tensor.shape[0] - 1, (1,), generator=gen, device=tensor.device
                )
            )
            tensor.copy_(torch.roll(tensor, shift, 0))
        return
    if how == "sign":
        bits = {1: torch.int8, 2: torch.int16, 4: torch.int32}[tensor.element_size()]
        view = tensor.view(bits)
        flip = torch.randint(0, 2, view.shape, generator=gen, device=view.device)
        view.bitwise_xor_((flip << (8 * tensor.element_size() - 1)).to(bits))
        return
    pages = tensor.view(torch.uint8).view(tensor.shape[0], -1)
    width = tensor.shape[-1]
    region = pages[:, : pages.shape[1] // width * how.get("payload", width)]
    flip = torch.randint(
        0, 256, region.shape, generator=gen, device=region.device, dtype=torch.uint8
    ).bitwise_and_(how["xor"])
    flip[(region ^ flip) == 0xFF] = 0
    region.bitwise_xor_(flip)


def _task_toml(config_dir: Path) -> Path | None:
    """The task's own ``task.toml``: the nearest at or above its trace config."""
    for directory in (config_dir, *config_dir.parents):
        if (directory / "task.toml").is_file():
            return directory / "task.toml"
    return None


def _rows(config: dict, task_root: Path, dev: bool, judge_datasets=()) -> list:
    """The config's rows; a tensor path names a file in the folder of ``dataset`` or
    of one of the task's ``judge_datasets``, the one whose manifest lists it."""
    rows = workload_rows(task_root, config["workloads"], dev=dev)
    if dev:
        keep = set(config["dev"])
        rows = [row for row in rows if row["workload"]["uuid"] in keep]
    names = [config["dataset"]] if "dataset" in config else []
    manifests = {
        name: load_task_manifest(name, task_root=task_root)
        for name in (*names, *judge_datasets)
    }
    roots: dict[str, Path] = {}
    for row in rows if manifests else ():
        for spec in row["workload"]["inputs"].values():
            if spec.get("type") != "safetensors":
                continue
            path = Path(spec["path"])
            # Of several datasets, the one whose manifest lists the file.
            owners = [
                name
                for name, manifest in manifests.items()
                if path.is_relative_to(manifest["folder"])
                and (
                    len(manifests) == 1
                    or path.relative_to(manifest["folder"]).as_posix()
                    in manifest["files"]
                )
            ]
            if len(owners) != 1:
                raise ValueError(f"{path} is in no single dataset of the task")
            (name,) = owners
            if name not in roots:
                roots[name] = dataset_root(name, task_root=task_root)
            spec["path"] = str(
                roots[name] / path.relative_to(manifests[name]["folder"])
            )
    return rows


def _resolve_timing(config: dict, args: argparse.Namespace) -> dict[str, int]:
    defaults = _FAST_TIMING if args.fast else config["timing"]
    return {
        key: defaults[key] if value is None else value
        for key, value in (
            ("warmup", args.warmup),
            ("iters", args.iters),
            ("trials", args.trials),
        )
    }


def _load_task_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _build_trace_verifier(definition: dict, config: dict, task_root: Path):
    """Build an optional per-output verifier from explicit config keys.

    A trace config opts into per-output verification via ``verify``, ``outputs``,
    or ``"use_definition_acceptance": true``. Definitions' ``acceptance`` blocks
    are never activated implicitly so existing tolerance configs keep their exact
    gate.
    """
    from .verify import allclose, verifier_from_spec

    if "verify" in config:
        verify_path = _resolve_task_path(task_root, config["verify"])
        module = _load_task_module(verify_path, f"trace_verify_{config['name']}")
        if hasattr(module, "build_verifier"):
            return module.build_verifier(definition, config)
        if hasattr(module, "VERIFIER"):
            return module.VERIFIER
        raise RuntimeError(
            f"{verify_path} must define build_verifier(definition, config) or VERIFIER"
        )

    if "outputs" in config:
        output_specs = config["outputs"]
        default_class = "allclose"
    elif config.get("use_definition_acceptance"):
        output_specs = (definition.get("acceptance") or {}).get("outputs")
        if not output_specs:
            raise ValueError(
                "use_definition_acceptance is true, but definition has no acceptance.outputs"
            )
        # An output naming no class is an allclose, at the trace's tolerance if any;
        # near_exact is never assumed.
        tolerance = config.get("tolerance") or {}
        output_specs = {
            name: spec if spec.get("class") else {**tolerance, **spec}
            for name, spec in output_specs.items()
        }
        default_class = None
    else:
        return None

    tol = config.get("tolerance")
    default_check = None
    if tol is not None:
        _validate_tolerance(tol, where="trace config 'tolerance'", require_both=True)
        default_check = allclose(
            atol=float(tol["atol"]),
            rtol=float(tol["rtol"]),
            required_matched_ratio=tol.get("required_matched_ratio"),
            max_rel_l2=float(tol.get("max_rel_l2", 0.25)),
            scale_atol_by_rms=bool(
                tol.get("scale_atol_by_rms", DEFAULT_SCALE_ATOL_BY_RMS)
            ),
            comparison=str(tol.get("comparison", "absolute_or_relative")),
        )
    return verifier_from_spec(
        list(definition["outputs"]),
        output_specs,
        default=default_check,
        default_class=default_class,
        annotate_output_name=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--prewarm", action="store_true")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--trials", type=int)
    args = parser.parse_args(argv)
    if not args.prewarm and args.candidate is None:
        parser.error("--candidate is required unless --prewarm")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    config_path = _resolve_task_path(TASK_ROOT, args.config).resolve()
    task_root = config_path.parent
    config = load_json(config_path)
    definition = copy.deepcopy(
        load_json(_resolve_task_path(task_root, config["definition"]))
    )
    for name, draw in config.get("inputs", {}).items():
        definition["inputs"][name]["random"] = draw
    rebind = config.get("rebind", {})
    timing_mode = config["timing"].get("mode", "cuda_graph")
    if timing_mode == "eager" and "module" not in config["baseline"]:
        raise ValueError("eager trace timing requires a module baseline")
    if config.get("entry", "run") != "run":
        raise ValueError("trace tasks support only entry='run'")
    if "module" in config["baseline"] and _defines_prepare(
        _resolve_task_path(task_root, config["baseline"]["module"])
    ):
        raise ValueError("the baseline module must expose run only, remove prepare")
    names = list(definition["inputs"])
    if unknown := set(rebind) - set(names):
        raise ValueError(f"rebind names unknown inputs {sorted(unknown)}")
    device = choose_device(env_str("BENCH_DEVICE", "auto"))
    reference = _reference(definition)
    # A module baseline is timed in its own worker; it runs in this process only
    # to prewarm the JIT caches.
    in_process = args.prewarm or "module" not in config["baseline"]
    baseline = _baseline(config["baseline"], task_root) if in_process else None
    dev_mode = args.dev or args.fast
    task_toml = _task_toml(task_root)
    policy = (
        _size_policy.SizePolicy.load_from_task_toml(task_toml)
        if task_toml is not None
        else None
    )
    task_config = (
        tomllib.loads(task_toml.read_text(encoding="utf-8"))
        if task_toml is not None
        else {}
    )
    hidden_scoring = task_config.get("scoring", {}).get("mode") == "hidden"
    rows = _rows(
        config,
        task_root,
        dev_mode,
        task_config.get("judge_datasets", ()),
    )
    if hidden_scoring:
        # Every public row is timed before any hidden one, by a worker that has
        # not run a hidden row since its Stage 4 respawn.
        rows.sort(key=lambda row: row["hidden"])
    entries = make_entries(rows, size_policy=policy, task_name=config["name"])
    for entry, row in zip(entries, rows, strict=True):
        if hidden_scoring and row["hidden"]:
            entry["weight"] = row.get("weight", 1)
        row_tol = row.get("tolerance")
        if row_tol is not None:
            _validate_tolerance(
                row_tol,
                where=f"workload {entry['id']!r} 'tolerance'",
                require_both=False,
            )
        if "members" in config:
            if "source_definition" in row:
                source = row["source_definition"]
                entry["source_definition"] = source
                member_tol = _validate_tolerance(
                    config["members"][source]["tolerance"],
                    where=f"member {source!r} 'tolerance'",
                    require_both=True,
                )
                entry.update(member_tol)
                if row_tol:
                    entry.update(row_tol)
            elif entry.get("timed", True):
                raise ValueError(
                    f"workload {entry['id']!r} is missing 'source_definition' "
                    "required by 'members'"
                )
        # Inputs that are all read from files (or fixed scalars) are the same on
        # every call, so run_benchmark evaluates the reference once per row.
        inputs = (entry["raw"] or {}).get("inputs") or {}
        entry["deterministic_inputs"] = all(
            inputs.get(name, {}).get("type") in ("safetensors", "scalar", "none")
            for name in definition["inputs"]
        )
        if (
            timing_mode == "eager"
            and entry["deterministic_inputs"]
            and entry.get("timed", True)
        ):
            if not any(
                inputs.get(name, {}).get("type") == "safetensors" for name in rebind
            ):
                raise ValueError(
                    "eager timing of fixed trace inputs requires a tensor rebind rule"
                )
        entry["perturbed_rebind"] = bool(rebind)
        # Graph rebinds copy floating inputs only, unless named here.
        entry["rebind_refresh"] = tuple(
            names.index(name)
            for name in rebind
            if not definition["inputs"][name]["dtype"].startswith(("float", "bfloat"))
        )
    consts = {
        name: axis["value"]
        for name, axis in definition["axes"].items()
        if axis["type"] == "const"
    }

    def make_inputs(entry, device):
        entry = {**entry, "axes": {**consts, **entry["axes"]}}
        args = materialize_inputs(definition, entry, device, config["name"])
        fresh = (
            timing_mode == "eager"
            and entry.get("deterministic_inputs")
            and entry.get("_sample_index")
        )
        if (entry.get("_rebind") or fresh) and rebind:
            gen = torch.Generator(device=device)
            # File-backed eager samples must differ in content as well as storage.
            seed_entry = entry if fresh else {**entry, "_sample_index": 0}
            gen.manual_seed(seed_for_entry(f"{config['name']}:rebind", seed_entry))
            for name, how in rebind.items():
                if args[names.index(name)] is not None:
                    _perturb(args[names.index(name)], how, gen)
        return args

    if args.prewarm:
        # The callables timing uses, so their JIT artifacts are the ones cached.
        with torch.no_grad():
            for entry in entries:
                reference(*make_inputs(entry, device))
                baseline(*make_inputs(entry, device))
        torch.cuda.synchronize(device)
        return

    timing = _resolve_timing(config, args)
    placements = config["timing"].get("placements", 1)
    # Zero iterations or trials would report every workload as passed unrun.
    if (
        timing["warmup"] < 0
        or timing["iters"] < 1
        or timing["trials"] < 1
        or placements < 1
    ):
        raise ValueError(f"invalid timing {timing}, placements {placements}")
    baseline_worker = (
        None
        if in_process
        else load_candidate(
            _resolve_task_path(task_root, config["baseline"]["module"]),
            "trace_baseline",
            device,
            trusted=True,
        )
    )
    verifier = _build_trace_verifier(definition, config, task_root)
    tolerance = config.get("tolerance")
    if tolerance is not None:
        _validate_tolerance(
            tolerance, where="trace config 'tolerance'", require_both=True
        )
    else:
        if verifier is None and "members" not in config:
            raise ValueError(
                "trace config must declare 'tolerance', 'members', 'outputs', or 'verify'"
            )
        tolerance = {}
    if verifier is None and not tolerance:
        missing = [e["id"] for e in entries if "atol" not in e or "rtol" not in e]
        if missing:
            raise ValueError(
                f"trace config is missing 'atol'/'rtol' tolerance for workloads {missing!r}"
            )
    contiguous = config.get("contiguous_outputs", False)
    if not isinstance(contiguous, bool):
        raise ValueError("trace config 'contiguous_outputs' must be true or false")
    candidate = load_candidate(
        Path(args.candidate),
        "trace_candidate",
        device,
        output_contract=OutputContract.from_definition(
            definition, contiguous=contiguous
        ),
    )
    holdout_fn = None if dev_mode else load_holdout_fn(task_root, reference)
    smoke_ids = None if dev_mode else config.get("dev")
    run_benchmark(
        name=config["name"],
        workloads=entries,
        make_inputs=make_inputs,
        baseline_fn=None,
        candidate_fn=candidate,
        reference_fn=reference,
        timing_baseline_fn=baseline,
        timing_mode=timing_mode,
        device=device,
        **timing,
        atol=tolerance.get("atol", DEFAULT_ATOL),
        rtol=tolerance.get("rtol", DEFAULT_RTOL),
        required_matched_ratio=tolerance.get("required_matched_ratio"),
        max_rel_l2=float(tolerance.get("max_rel_l2", DEFAULT_MAX_REL_L2)),
        scale_atol_by_rms=bool(
            tolerance.get("scale_atol_by_rms", DEFAULT_SCALE_ATOL_BY_RMS)
        ),
        comparison=tolerance.get("comparison", "absolute_or_relative"),
        group_axis=config["group_axis"],
        verifier=verifier,
        input_names=tuple(names),
        output_names=tuple(definition["outputs"]),
        placements=placements,
        timing_baseline_worker=baseline_worker,
        size_policy=policy,
        holdout_fn=holdout_fn,
        smoke_ids=smoke_ids,
        advisory_summary=hidden_scoring and not any(row["hidden"] for row in rows),
    )


if __name__ == "__main__":
    main()
