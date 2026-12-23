# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-agnostic agent workspace staging from self-contained ``task.toml`` dirs."""

from __future__ import annotations

import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

from kda.datasets import datasets_root
from kda.file_utils import copy_files
from kda.resources import (
    SNAPSHOT_KDA_INIT,
    agent_workspace_root,
    gpu_environment_root,
    harness_root,
)

from .loader import judge_only_paths
from .spec import BUILTIN_JUDGE_ONLY_PATTERNS, TaskSpec

_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        "bench_results",
        ".cache",
        ".nv",
        "submission",
        "datasets",
    }
)
_EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})

# A task's optional reference/ folder: material its author chose for the agent to consult
# (the source behind the baseline, kernels of the same family). Staged as repo/reference/;
# a task without one stages none, and AGENTS.md then does not mention it.
_REFERENCE = "reference"
_REFERENCE_NOTE = """
## Reference

`reference/` holds material chosen for this task, such as the source of the kernel the
baseline calls or of related kernels. Read, adapt or ignore it as you see fit. A
submission carries only `solution/`, so copy into it whatever your kernel needs.
"""


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(f"{k} = {_toml_value(v)}" for k, v in value.items())
        return "{ " + items + " }"
    raise TypeError(f"unsupported TOML value: {value!r}")


def _sanitize_task_toml(task_toml_path: Path) -> str:
    """The agent's copy of ``task.toml``, without ``judge_datasets`` or
    ``[workspace].judge_only`` and ``correct_reference``."""
    data = tomllib.loads(task_toml_path.read_text(encoding="utf-8"))
    lines: list[str] = []
    for key in (
        "schema_version",
        "name",
        "pack",
        "definition",
        "languages",
        "gpu_count",
        "datasets",
    ):
        if key in data:
            lines.append(f"{key} = {_toml_value(data[key])}")

    if runtime := data.get("runtime"):
        lines.append("")
        lines.append("[runtime]")
        for key, value in runtime.items():
            lines.append(f"{key} = {_toml_value(value)}")

    lines.append("")
    lines.append("[eval]")
    for key, value in data["eval"].items():
        lines.append(f"{key} = {_toml_value(value)}")

    for table in ("size_policy", "scoring"):
        if table in data:
            lines.append("")
            lines.append(f"[{table}]")
            for key, value in data[table].items():
                lines.append(f"{key} = {_toml_value(value)}")

    workspace = {
        k: v
        for k, v in data.get("workspace", {}).items()
        if k not in ("judge_only", "correct_reference")
    }
    if workspace:
        lines.append("")
        lines.append("[workspace]")
        for key, value in workspace.items():
            lines.append(f"{key} = {_toml_value(value)}")

    rendered = "\n".join(lines) + "\n"
    # Verify round-trip validity before writing into the workspace.
    tomllib.loads(rendered)
    return rendered


def _public_files(task: TaskSpec):
    """The task's public files, as ``(path, path relative to the task)``."""
    hidden = judge_only_paths(
        task.task_dir,
        (
            *BUILTIN_JUDGE_ONLY_PATTERNS,
            *task.workspace.judge_only,
            *(f"manifests/{name}.json" for name in task.judge_datasets),
        ),
    )
    if task.workspace.correct_reference:
        hidden.add(task.task_dir / task.workspace.correct_reference)
    for src in sorted(task.task_dir.rglob("*")):
        rel = src.relative_to(task.task_dir)
        # A link is never followed, not even to look at what it names: that could be a
        # hidden file, one outside the task, or a directory it may not read.
        if src.is_symlink() or _EXCLUDED_DIR_NAMES.intersection(rel.parts):
            continue
        if src.is_file() and src.suffix in _EXCLUDED_SUFFIXES:
            continue
        if src.is_dir() or not hidden.isdisjoint((src, *src.parents)):
            continue
        yield src, rel


def copy_baseline(task: TaskSpec, dst: Path, module: str) -> None:
    """Copy the task's baseline module into ``dst`` as ``module``; a directory baseline's
    other public files go beside it, chosen as for the public task tree."""
    baseline = task.task_dir / task.workspace.baseline
    dst.mkdir(parents=True, exist_ok=True)
    if not baseline.is_dir():
        shutil.copy2(baseline, dst / module)
        return
    bundle = Path(task.workspace.baseline)
    for src, rel in _public_files(task):
        if rel.is_relative_to(bundle):
            inner = rel.relative_to(bundle)
            out = dst / (module if inner == Path("kernel.py") else inner)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
    if not (dst / module).is_file():
        raise ValueError(f"{task.name}: the baseline's kernel.py is not a public file")


def _copy_public_task_tree(
    task: TaskSpec, dst_task_dir: Path, reference_dir: Path
) -> None:
    """Copy the task's public files; those under its ``reference/`` go to ``reference_dir``."""
    dst_task_dir.mkdir(parents=True, exist_ok=True)
    for src, rel in _public_files(task):
        if len(rel.parts) > 1 and rel.parts[0] == _REFERENCE:
            out = reference_dir / rel.relative_to(_REFERENCE)
        else:
            out = dst_task_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if rel.as_posix() == "task.toml":
            out.write_text(_sanitize_task_toml(src), encoding="utf-8")
        else:
            shutil.copy2(src, out)


def stage_task_workspace(
    task: TaskSpec, work_dir: Path, agents_extra: str = ""
) -> None:
    """Stage a clean, git-initialized agent workspace for any declarative task."""
    repo = work_dir / "repo"
    repo.mkdir(parents=True)
    copy_files(
        agent_workspace_root(),
        repo,
        (
            ("AGENTS.md", "AGENTS.md"),
            (".gitignore", ".gitignore"),
            # Project settings, so that wherever humanize starts the agent only the
            # cell's kernel skills are listed, not Claude Code's bundled ones (Codex
            # reads a project's config only for a trusted project: cellctl.sh turns
            # its bundled skills off in the cell's own ~/.codex). And no attribution
            # of Claude Code's: it asks for its own trailer on every commit, whichever
            # model wrote it.
            (".claude/settings.json", ".claude/settings.json"),
            ("scripts", "scripts"),
        ),
    )
    copy_files(
        gpu_environment_root(),
        repo,
        (("pyproject.toml", "pyproject.toml"), ("uv.lock", "uv.lock")),
    )
    if agents_extra:
        with (repo / "AGENTS.md").open("a", encoding="utf-8") as agents:
            agents.write(agents_extra)

    copy_baseline(task, repo / "baseline_kernels", f"{task.name}.py")

    dataset = repo / "dataset"
    kda_dir = dataset / "kda"
    kda_dir.mkdir(parents=True)
    (kda_dir / "__init__.py").write_text(SNAPSHOT_KDA_INIT, encoding="utf-8")
    shutil.copytree(
        harness_root(),
        kda_dir / "harness",
        ignore=shutil.ignore_patterns(".*", "__pycache__", "*.pyc", "*.pyo"),
    )
    _copy_public_task_tree(task, dataset / "task", repo / _REFERENCE)
    if (repo / _REFERENCE).is_dir():
        with (repo / "AGENTS.md").open("a", encoding="utf-8") as agents:
            agents.write(_REFERENCE_NOTE)

    if task.datasets:
        # The benchmark reads real workloads from <BENCH_REPO_ROOT>/datasets;
        # the checkout's fetched copy is shared by every cell and never
        # committed (the workspace .gitignore lists /dataset/datasets). The link
        # names the resolved directory, the path the GPU broker binds into jobs.
        (dataset / "datasets").symlink_to(datasets_root().resolve())

    (repo / "solution").mkdir()
    (repo / "profiles").mkdir()

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "kernel-agent"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "config",
            "user.email",
            "kernel-agent@kda.local",
        ],
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    # Whatever the staging user's own excludes say: the base commit carries the agent's
    # instructions and project settings, or a checkout of it runs without them.
    subprocess.run(
        ["git", "-C", str(repo), "add", "-f", "AGENTS.md", ".claude/settings.json"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "KDA workspace"],
        check=True,
    )
    sha = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (work_dir / "repo_base_sha").write_text(sha + "\n", encoding="utf-8")
    (work_dir / ".gitconfig").write_text(
        "[user]\n\tname = kernel-agent\n\temail = kernel-agent@kda.local\n",
        encoding="utf-8",
    )
