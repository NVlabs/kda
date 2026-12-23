# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative ``task.toml`` loader and multi-root task discovery engine."""

from __future__ import annotations

import json
import math
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from kda.harness.size_policy import SizePolicy
from kda.harness.workloads import workload_rows

from .spec import (
    KDA_RUNTIME_IMAGE,
    SUPPORTED_SCHEMA_VERSION,
    VALID_LANGUAGES,
    VALID_RUNNERS,
    VALID_SCORING_MODES,
    EvalSpec,
    RuntimeSpec,
    ScoringSpec,
    TaskSpec,
    WorkspaceSpec,
)

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "pack",
        "definition",
        "languages",
        "gpu_count",
        "datasets",
        "judge_datasets",
        "runtime",
        "eval",
        "size_policy",
        "workspace",
        "scoring",
    }
)
_RUNTIME_RESERVED_KEYS = frozenset({"default", "agent_image", "cpu", "memory_mb"})
_EVAL_KEYS = frozenset({"runner", "entry", "prewarm", "prewarm_timeout_s", "timeout_s"})
_WORKSPACE_KEYS = frozenset({"baseline", "judge_only", "correct_reference"})
_SCORING_KEYS = frozenset({"mode", "time_budget_s"})
_REQUIRED_MANIFEST_KEYS = frozenset({"name", "repo_id", "revision", "folder", "files"})


def default_tasks_root() -> Path | None:
    """Built-in ``<repo>/tasks`` directory when running from a checkout, else None."""
    candidate = Path(__file__).resolve().parents[3] / "tasks"
    return candidate if candidate.is_dir() else None


def _require_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _require_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer, got {value!r}")
    return value


def _validate_relpath_syntax(raw: Any, field: str) -> str:
    value = _require_non_empty_str(raw, field)
    if "\x00" in value or "\\" in value:
        raise ValueError(f"{field} contains invalid path characters: {value!r}")
    posix = PurePosixPath(value)
    if value.startswith("/") or posix.is_absolute() or Path(value).is_absolute():
        raise ValueError(f"{field} must be a relative path: {value!r}")
    if not posix.parts or posix.parts == (".",):
        raise ValueError(f"{field} must not be empty or '.': {value!r}")
    if ".." in posix.parts:
        raise ValueError(f"{field} must not contain '..': {value!r}")
    return value


def _validate_internal_file(task_dir: Path, raw: Any, field: str) -> str:
    rel = _validate_relpath_syntax(raw, field)
    resolved = (task_dir / rel).resolve()
    if not resolved.is_relative_to(task_dir):
        raise ValueError(f"{field} escapes task directory: {rel!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{field} does not exist as a file: {resolved}")
    return rel


def judge_only_paths(task_dir: Path, patterns: Iterable[str]) -> set[Path]:
    """What judge-only ``patterns`` name at any depth below ``task_dir``.

    A pattern is a relative pathlib glob (``*`` stays within one path component,
    ``**`` spans them, a trailing ``/`` names directories only); naming a
    directory covers everything below it.
    """
    return {path for pattern in patterns for path in task_dir.rglob(pattern)}


def _validate_manifest(task_dir: Path, dataset_name: str) -> None:
    multi = task_dir / "manifests" / f"{dataset_name}.json"
    single = task_dir / "manifest.json"
    if multi.is_file():
        path = multi
    elif single.is_file():
        path = single
    else:
        raise FileNotFoundError(
            f"{task_dir.name}: declares dataset {dataset_name!r} without "
            f"manifest.json or manifests/{dataset_name}.json"
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise TypeError(f"{path}: manifest must be a JSON object")
    missing = _REQUIRED_MANIFEST_KEYS - set(manifest)
    if missing:
        raise ValueError(f"{path}: manifest missing required keys {sorted(missing)}")
    if manifest["name"] != dataset_name:
        raise ValueError(
            f"{path}: manifest name {manifest['name']!r} != declared dataset "
            f"{dataset_name!r}"
        )
    for key in ("repo_id", "revision", "folder"):
        _require_non_empty_str(manifest[key], f"{path}:{key}")
    files = manifest["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{path}: manifest 'files' must be a non-empty object")
    for rel in (manifest["folder"], *files):
        _validate_relpath_syntax(rel, f"{path}:folder/files")


def timed_hidden_rows(config_path: Path, where: Path | str) -> int:
    """How many judge-only rows a hidden-scored trace config times, validating them:
    no listed file is a judge-only companion, a judge-only row's ``timed`` is a bool
    and its ``weight`` a positive number."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    workloads = config.get("workloads", [])
    if any(str(rel).endswith(".hidden.jsonl") for rel in workloads):
        raise ValueError(f"{where}: workloads lists a judge-only *.hidden.jsonl")
    timed = 0
    for row in workload_rows(config_path.parent, workloads):
        if not row["hidden"]:
            continue
        if not isinstance(row.get("timed", True), bool):
            raise TypeError(f"{where}: a judge-only row's timed must be true or false")
        weight = row.get("weight", 1)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight <= 0
        ):
            raise ValueError(
                f"{where}: a judge-only row's weight must be a positive number, "
                f"got {weight!r}"
            )
        timed += row.get("timed", True)
    return timed


def load_task_toml(task_dir: Path) -> TaskSpec:
    """Load and strictly validate a self-contained task directory's ``task.toml``."""
    root = Path(task_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"task directory does not exist: {task_dir}")
    toml_path = root / "task.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"task directory missing task.toml: {root}")
    if not (root / "TASK.md").is_file():
        raise FileNotFoundError(f"task directory missing TASK.md: {root}")

    data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    unknown_top = set(data) - _TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(f"{toml_path}: unknown top-level keys {sorted(unknown_top)}")

    schema_version = data.get("schema_version", SUPPORTED_SCHEMA_VERSION)
    if isinstance(schema_version, bool) or schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"{toml_path}: unsupported schema_version {schema_version!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )

    name = _require_non_empty_str(data.get("name"), f"{toml_path}:name")
    if not _NAME_RE.match(name):
        raise ValueError(
            f"{toml_path}: invalid task name {name!r} (must match {_NAME_RE.pattern})"
        )
    if name != root.name:
        raise ValueError(
            f"{toml_path}: task name {name!r} must match directory name {root.name!r}"
        )

    pack = (
        _require_non_empty_str(data["pack"], f"{toml_path}:pack")
        if "pack" in data
        else root.parent.name
    )
    definition = (
        _require_non_empty_str(data["definition"], f"{toml_path}:definition")
        if "definition" in data
        else name
    )

    raw_languages = data.get("languages")
    if not isinstance(raw_languages, list) or not raw_languages:
        raise ValueError(f"{toml_path}: languages must be a non-empty list")
    languages: list[str] = []
    for lang in raw_languages:
        if not isinstance(lang, str) or lang not in VALID_LANGUAGES:
            raise ValueError(
                f"{toml_path}: unsupported language {lang!r} "
                f"(valid: {', '.join(VALID_LANGUAGES)})"
            )
        if lang in languages:
            raise ValueError(f"{toml_path}: duplicate language {lang!r}")
        languages.append(lang)
    languages_tuple = tuple(languages)

    gpu_count = _require_positive_int(
        data.get("gpu_count", 1), f"{toml_path}:gpu_count"
    )

    declared: dict[str, list[str]] = {"datasets": [], "judge_datasets": []}
    for key, names in declared.items():
        raw_datasets = data.get(key, [])
        if not isinstance(raw_datasets, list):
            raise TypeError(f"{toml_path}: {key} must be a list of strings")
        for ds in raw_datasets:
            ds_name = _require_non_empty_str(ds, f"{toml_path}:{key}[]")
            if not _NAME_RE.match(ds_name):
                raise ValueError(f"{toml_path}: invalid dataset name {ds_name!r}")
            if ds_name in (*declared["datasets"], *names):
                raise ValueError(f"{toml_path}: duplicate dataset {ds_name!r}")
            # A judge-only manifest has a file of its own, which staging leaves out.
            if (
                key == "judge_datasets"
                and not (root / "manifests" / f"{ds_name}.json").is_file()
            ):
                raise FileNotFoundError(
                    f"{toml_path}: judge-only dataset {ds_name!r} needs "
                    f"manifests/{ds_name}.json"
                )
            _validate_manifest(root, ds_name)
            names.append(ds_name)

    raw_runtime = data.get("runtime", {})
    if not isinstance(raw_runtime, Mapping):
        raise TypeError(f"{toml_path}: [runtime] must be a table")
    language_images: dict[str, str] = {}
    for key, value in raw_runtime.items():
        if key in _RUNTIME_RESERVED_KEYS:
            continue
        if key not in languages_tuple:
            raise ValueError(
                f"{toml_path}: unknown [runtime] key {key!r} "
                f"(not in reserved keys or task languages {list(languages_tuple)})"
            )
        language_images[key] = _require_non_empty_str(
            value, f"{toml_path}:runtime.{key}"
        )

    default_image = (
        _require_non_empty_str(raw_runtime["default"], f"{toml_path}:runtime.default")
        if "default" in raw_runtime
        else KDA_RUNTIME_IMAGE
    )
    agent_image = (
        _require_non_empty_str(
            raw_runtime["agent_image"], f"{toml_path}:runtime.agent_image"
        )
        if "agent_image" in raw_runtime
        else None
    )
    cpu = _require_positive_int(raw_runtime.get("cpu", 4), f"{toml_path}:runtime.cpu")
    memory_mb = _require_positive_int(
        raw_runtime.get("memory_mb", 16384), f"{toml_path}:runtime.memory_mb"
    )
    runtime_spec = RuntimeSpec(
        default_image=default_image,
        language_images=MappingProxyType(language_images),
        agent_image=agent_image,
        cpu=cpu,
        memory_mb=memory_mb,
    )

    if "eval" not in data:
        raise ValueError(f"{toml_path}: missing required [eval] table")
    raw_eval = data["eval"]
    if not isinstance(raw_eval, Mapping):
        raise TypeError(f"{toml_path}: [eval] must be a table")
    unknown_eval = set(raw_eval) - _EVAL_KEYS
    if unknown_eval:
        raise ValueError(f"{toml_path}: unknown [eval] keys {sorted(unknown_eval)}")
    runner = raw_eval.get("runner")
    if runner not in VALID_RUNNERS:
        raise ValueError(
            f"{toml_path}: invalid [eval].runner {runner!r} "
            f"(valid: {', '.join(VALID_RUNNERS)})"
        )
    entry = _validate_internal_file(
        root, raw_eval.get("entry"), f"{toml_path}:eval.entry"
    )
    prewarm = raw_eval.get("prewarm", False)
    if not isinstance(prewarm, bool):
        raise TypeError(f"{toml_path}: [eval].prewarm must be a bool, got {prewarm!r}")
    prewarm_timeout_s = _require_positive_int(
        raw_eval.get("prewarm_timeout_s", 1800), f"{toml_path}:eval.prewarm_timeout_s"
    )
    timeout_s = _require_positive_int(
        raw_eval.get("timeout_s", 1800), f"{toml_path}:eval.timeout_s"
    )
    eval_spec = EvalSpec(
        runner=runner,
        entry=entry,
        prewarm=prewarm,
        prewarm_timeout_s=prewarm_timeout_s,
        timeout_s=timeout_s,
    )

    raw_scoring = data.get("scoring", {})
    if not isinstance(raw_scoring, Mapping):
        raise TypeError(f"{toml_path}: [scoring] must be a table")
    unknown_scoring = set(raw_scoring) - _SCORING_KEYS
    if unknown_scoring:
        raise ValueError(
            f"{toml_path}: unknown [scoring] keys {sorted(unknown_scoring)}"
        )
    mode = raw_scoring.get("mode", "size_policy")
    if mode not in VALID_SCORING_MODES:
        raise ValueError(
            f"{toml_path}: invalid [scoring].mode {mode!r} "
            f"(valid: {', '.join(VALID_SCORING_MODES)})"
        )
    if mode == "hidden" and runner != "trace":
        raise ValueError(
            f"{toml_path}: [scoring] mode = 'hidden' is only for runner = 'trace'"
        )
    scoring_spec = ScoringSpec(
        mode=mode,
        time_budget_s=_require_positive_int(
            raw_scoring.get("time_budget_s", 600), f"{toml_path}:scoring.time_budget_s"
        ),
    )
    if mode == "hidden" and not timed_hidden_rows(root / entry, toml_path):
        raise ValueError(
            f"{toml_path}: [scoring] mode = 'hidden' needs at least one timed row "
            "in a workloads *.hidden.jsonl"
        )

    if "size_policy" in data:
        size_policy = SizePolicy.from_toml_dict(data["size_policy"])
    elif mode == "hidden":
        # Hidden scoring ranks by no size class: every row counts as large.
        size_policy = SizePolicy(all_large=True)
    else:
        raise ValueError(f"{toml_path}: missing required [size_policy] table")

    raw_workspace = data.get("workspace", {})
    if not isinstance(raw_workspace, Mapping):
        raise TypeError(f"{toml_path}: [workspace] must be a table")
    unknown_ws = set(raw_workspace) - _WORKSPACE_KEYS
    if unknown_ws:
        raise ValueError(f"{toml_path}: unknown [workspace] keys {sorted(unknown_ws)}")
    baseline = _validate_relpath_syntax(
        raw_workspace.get("baseline", "baseline.py"), f"{toml_path}:workspace.baseline"
    )
    # A directory holds the module as kernel.py beside the files it reads.
    bundle = (root / baseline).is_dir()
    _validate_internal_file(
        root,
        f"{baseline}/kernel.py" if bundle else baseline,
        f"{toml_path}:workspace.baseline",
    )
    if bundle and name != "kernel" and (root / baseline / f"{name}.py").exists():
        raise ValueError(
            f"{toml_path}:workspace.baseline holds {name}.py, the name kernel.py is "
            f"staged under (baseline_kernels/{name}.py); rename that file"
        )
    raw_judge_only = raw_workspace.get("judge_only", [])
    if not isinstance(raw_judge_only, list):
        raise TypeError(f"{toml_path}: [workspace].judge_only must be a list")
    judge_only = tuple(
        _validate_relpath_syntax(pat, f"{toml_path}:workspace.judge_only[]")
        for pat in raw_judge_only
    )
    for pattern in judge_only:
        if not judge_only_paths(root, (pattern,)):
            raise ValueError(
                f"{toml_path}: [workspace].judge_only pattern {pattern!r} matches "
                "nothing in the task directory"
            )
    correct_reference = raw_workspace.get("correct_reference")
    if correct_reference is not None:
        correct_reference = _validate_internal_file(
            root, correct_reference, f"{toml_path}:workspace.correct_reference"
        )
    workspace_spec = WorkspaceSpec(
        baseline=baseline, judge_only=judge_only, correct_reference=correct_reference
    )

    return TaskSpec(
        name=name,
        pack=pack,
        definition=definition,
        task_dir=root,
        languages=languages_tuple,
        gpu_count=gpu_count,
        datasets=tuple(declared["datasets"]),
        runtime=runtime_spec,
        eval=eval_spec,
        size_policy=size_policy,
        workspace=workspace_spec,
        scoring=scoring_spec,
        judge_datasets=tuple(declared["judge_datasets"]),
    )


@dataclass(frozen=True)
class TaskCatalog:
    """Immutable index of discovered tasks mapped by name."""

    tasks: Mapping[str, TaskSpec]
    search_roots: tuple[Path, ...]

    def all(self) -> Mapping[str, TaskSpec]:
        return self.tasks

    def __contains__(self, name: str) -> bool:
        return name in self.tasks

    def __iter__(self) -> Iterator[str]:
        return iter(self.tasks)

    def __len__(self) -> int:
        return len(self.tasks)

    def get(self, name: str) -> TaskSpec:
        try:
            return self.tasks[name]
        except KeyError as exc:
            roots = ", ".join(str(r) for r in self.search_roots) or "(none)"
            raise ValueError(
                f"unknown task {name!r} (searched: {roots}; available: "
                f"{', '.join(sorted(self.tasks))})"
            ) from exc

    def resolve(self, ref: str | Path) -> TaskSpec:
        """Resolve either a direct task directory path or a discovered task name."""
        path = Path(ref)
        if path.is_dir() and (path / "task.toml").is_file():
            return load_task_toml(path.resolve())
        raw = str(ref)
        if raw.startswith(("/", "./", "../")) or "/" in raw:
            raise FileNotFoundError(f"task directory missing task.toml: {path}")
        return self.get(raw)


def discover_tasks(
    tasks_dirs: Sequence[Path | str] = (),
    *,
    include_builtin: bool = True,
) -> TaskCatalog:
    """Scan built-in ``tasks/`` and any ``--tasks-dir`` roots for ``**/task.toml``.

    Each root may itself be a single task directory (containing ``task.toml``) OR
    a tree of task packs (e.g. ``tasks/mlsys26/*/task.toml``). Duplicate task
    names across different resolved directories fail closed with ``ValueError``.
    """
    roots: list[Path] = []
    if include_builtin:
        builtin = default_tasks_root()
        if builtin is not None:
            roots.append(builtin.resolve())
    for raw in tasks_dirs:
        p = Path(raw).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"--tasks-dir does not exist: {raw}")
        if p not in roots:
            roots.append(p)

    found: dict[str, TaskSpec] = {}
    for root in roots:
        toml_files = (
            [root / "task.toml"]
            if (root / "task.toml").is_file()
            else sorted(root.rglob("task.toml"))
        )
        for toml_path in toml_files:
            if any(part.startswith(".") for part in toml_path.relative_to(root).parts):
                continue
            spec = load_task_toml(toml_path.parent)
            existing = found.get(spec.name)
            if existing is not None and existing.task_dir != spec.task_dir:
                raise ValueError(
                    f"duplicate task name {spec.name!r}: "
                    f"{existing.task_dir} vs {spec.task_dir}"
                )
            found[spec.name] = spec
    return TaskCatalog(tasks=MappingProxyType(found), search_roots=tuple(roots))


def resolve_task(
    ref: str | Path,
    *,
    tasks_dirs: Sequence[Path | str] = (),
    include_builtin: bool = True,
) -> TaskSpec:
    """Resolve a direct task directory path or a task name across search roots."""
    path = Path(ref)
    if path.is_dir() and (path / "task.toml").is_file():
        return load_task_toml(path.resolve())
    return discover_tasks(tasks_dirs, include_builtin=include_builtin).resolve(ref)
