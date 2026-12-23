# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each built-in task evaluates, pinned without a GPU or torch.

Every task's real entry point runs over a stub torch with ``run_benchmark`` and the
private holdout recorded, and what it would have measured (workloads, size classes,
tolerances, timing counts, references, the holdout gate) must equal
``task_semantics.json``. After an intended change, regenerate that file and review
its diff:

    python tests/kda/tasks/test_task_semantics.py > tests/kda/tasks/task_semantics.json
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from kda.tasks import BUILTIN_JUDGE_ONLY_PATTERNS, Task, TaskSpec, discover_tasks

TASKS = discover_tasks().all()
PINNED = Path(__file__).with_name("task_semantics.json")


def _judge_only_files(spec: TaskSpec) -> list[Path]:
    correct_reference = (
        [spec.task_dir / spec.workspace.correct_reference]
        if spec.workspace.correct_reference
        else []
    )
    return correct_reference + [
        path
        for pattern in (*BUILTIN_JUDGE_ONLY_PATTERNS, *spec.workspace.judge_only)
        for path in spec.task_dir.rglob(pattern)
    ]


# ------------------------------------------ recording (runs in a subprocess)


def _plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            type(value).__name__: {
                f.name: _plain(getattr(value, f.name))
                for f in dataclasses.fields(value)
            }
        }
    if callable(value):
        return getattr(value, "__name__", type(value).__name__)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(_plain(item) for item in value)
    return (
        [_plain(item) for item in value] if isinstance(value, list | tuple) else value
    )


def _workload(entry: dict, policy, datasets: Path) -> str:
    """One readable line: suite, id, size class, axes, settings, input digest."""
    entry = dict(entry)
    axes = entry.pop("axes")
    size = policy.classify(axes, row_size_class=entry.get("size_class"))
    raw = json.dumps(entry.pop("raw"), sort_keys=True).replace(str(datasets), "")
    fields = [f"{entry.pop('suite')} {entry.pop('id')} {size}"]
    fields += [f"{key}={_plain(value)}" for key, value in (axes | entry).items()]
    if raw != "null":
        fields.append(f"inputs={hashlib.sha256(raw.encode()).hexdigest()[:8]}")
    return " ".join(fields)


def _run(spec: TaskSpec, datasets: Path, *argv: str, holdout_passes=True) -> list[dict]:
    """The benchmark and Stage-3 holdout calls one evaluation of ``spec`` makes."""
    from kda.harness import bench_common as common
    from kda.harness import pipeline, trace_judge

    calls: list[dict] = []
    signature = inspect.signature(common.run_benchmark)

    @functools.wraps(common.run_benchmark)
    def run_benchmark(**kwargs):
        bound = signature.bind(**kwargs)
        bound.apply_defaults()
        args = bound.arguments
        policy = args.pop("size_policy")
        holdout_fn = args.pop("holdout_fn")
        candidate_fn = args.pop("candidate_fn")
        device = args.pop("device")
        args["workloads"] = [_workload(e, policy, datasets) for e in args["workloads"]]
        args.pop("make_inputs")
        calls.append({k: _plain(v) for k, v in args.items() if v is not None})
        if holdout_fn is not None:
            row = holdout_fn(candidate_fn, device)
            if row is not None and not row.get("passed"):
                calls.append({"timing_skipped": True})

    def fake_load_holdout_fn(task_dir, reference_fn, /, *extra_args, **tolerance):
        del extra_args

        def _run_holdout(_candidate, _device):
            if not (Path(task_dir) / "holdout.py").is_file():
                return None
            calls.append(
                {"holdout": {"reference_fn": reference_fn.__name__, **tolerance}}
            )
            return {"passed": holdout_passes}

        return _run_holdout

    for module in (common, trace_judge):
        module.run_benchmark = run_benchmark
        module.choose_device = lambda setting: "cuda:0"
        module.dataset_root = lambda name, task_root=None: datasets / name
        module.load_candidate = lambda path, name, device, **_: (
            f"worker {Path(path).name}"
        )
    common._emit_output_jsonl = lambda name, rows: None
    pipeline.load_holdout_fn = fake_load_holdout_fn
    trace_judge.load_holdout_fn = fake_load_holdout_fn

    entry = spec.task_dir / spec.eval.entry
    if spec.eval.runner == "trace":
        trace_judge.main(["--config", str(entry), *argv])
    else:
        module_spec = importlib.util.spec_from_file_location(spec.name, entry)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        module.main(list(argv))
    return calls


def _describe(spec: TaskSpec, datasets: Path) -> dict:
    for name in spec.datasets:
        manifest = json.loads(spec.manifest_path(name).read_text(encoding="utf-8"))
        for rel in manifest["files"]:
            if rel.endswith("meta.json"):  # kda_forward's real samples
                (datasets / name / rel).parent.mkdir(parents=True)
                (datasets / name / rel).write_text('{"seq_lens": [5000]}')
    candidate = ("--candidate", "kernel.py")
    toml = tomllib.loads((spec.task_dir / "task.toml").read_text(encoding="utf-8"))
    described = {
        "size_policy": toml["size_policy"],
        "judge_only_files": sorted(p.name for p in _judge_only_files(spec)),
        "full": _run(spec, datasets, *candidate),
        "fast": [
            {key: call[key] for key in ("warmup", "iters", "trials")}
            | {"workloads": [" ".join(w.split()[:3]) for w in call["workloads"]]}
            for call in _run(spec, datasets, *candidate, "--fast")
        ],
    }
    if (spec.task_dir / "holdout.py").is_file():
        described["after_rejection"] = [
            list(call)
            for call in _run(spec, datasets, *candidate, holdout_passes=False)
        ]
    if spec.eval.runner == "trace":
        config = json.loads((spec.task_dir / spec.eval.entry).read_text("utf-8"))
        described["rebind"] = config["rebind"]
    return described


def _main() -> None:
    torch = MagicMock(name="torch")
    for name in ("", ".nn", ".nn.functional", ".multiprocessing"):
        sys.modules[f"torch{name}"] = torch
    with tempfile.TemporaryDirectory() as datasets:
        described = {n: _describe(s, Path(datasets)) for n, s in sorted(TASKS.items())}
    json.dump(described, sys.stdout, indent=1)
    print()


# ---------------------------------------------------------------------- tests


@pytest.fixture(scope="module")
def described() -> dict:
    # A subprocess, so that the stub torch never meets another test's modules.
    done = subprocess.run(
        [sys.executable, __file__], check=False, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.mark.parametrize("name", TASKS)
def test_task_evaluates_what_is_pinned(described, name) -> None:
    assert described[name] == json.loads(PINNED.read_text(encoding="utf-8"))[name]


@pytest.mark.parametrize("name", TASKS)
def test_judge_only_files_are_never_staged(tmp_path, name) -> None:
    Task.load(name).setup(tmp_path)
    staged = {
        p.read_bytes(): p.name for p in (tmp_path / "repo").rglob("*") if p.is_file()
    }
    for secret in _judge_only_files(TASKS[name]):
        assert secret.name not in staged.values()
        assert secret.read_bytes() not in staged


if __name__ == "__main__":
    _main()
