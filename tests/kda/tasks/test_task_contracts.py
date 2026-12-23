# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts every discovered task relies on, checked without a GPU.

Each check here guards a seam that a change to the judge, the benchmark
harness or the agent workspace can silently break for tasks it never touched:
a task must stage, its helper script must reach its declared benchmark, its
size policy must parse, the judge must hand the harness the ``BENCH_*`` names
the harness reads, and every call into ``kda.harness.bench_common`` and
``kda.harness.candidate_worker`` must match their signatures.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from kda.harness.size_policy import SizePolicy
from kda.resources import agent_workspace_root, harness_root
from kda.tasks import Task, discover_tasks

HARNESS = harness_root()
REPO_ROOT = Path(__file__).resolve().parents[3]
JUDGE_SOURCES = REPO_ROOT / "src/kda/judge"
LIBRARIES = ("bench_common", "candidate_worker")

CATALOG = discover_tasks()
PAIRS = [
    (name, language)
    for name, spec in CATALOG.all().items()
    for language in spec.languages
]


def _fake_python(root: Path) -> tuple[Path, Path]:
    calls = root / "python-calls"
    python = root / "venv/bin/python"
    python.parent.mkdir(parents=True)
    # Delegate -c (task.toml parsing) to the real interpreter; record the
    # benchmark invocation and skip bench_record.py cleanly.
    python.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = "-c" ]; then exec "{sys.executable}" "$@"; fi\n'
        f"printf '%s\\n' \"$*\" >> '{calls}'\n"
        'if [ -n "${BENCH_OUTPUT_JSONL:-}" ]; then\n'
        '  mkdir -p "$(dirname "$BENCH_OUTPUT_JSONL")"\n'
        '  : > "$BENCH_OUTPUT_JSONL"\n'
        "fi\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    return python.parent.parent, calls


@pytest.mark.parametrize(("name", "language"), PAIRS)
def test_task_stages_and_its_helper_script_reaches_its_benchmark(
    tmp_path, name, language
) -> None:
    spec = CATALOG.get(name)
    work = tmp_path / "cell"
    Task.load(name, language=language).setup(work)

    repo = work / "repo"
    assert (work / "TASK.md").is_file()
    assert "{language." not in (work / "TASK.md").read_text(encoding="utf-8")
    assert (repo / "AGENTS.md").is_file()
    assert (repo / "baseline_kernels" / f"{spec.name}.py").is_file()
    assert (repo / "dataset/task" / spec.eval.entry).is_file()
    assert (repo / "dataset/task/task.toml").is_file()

    venv, calls = _fake_python(tmp_path)
    kernel = repo / "solution/kernel.py"
    kernel.write_text("def run(): pass\n", encoding="utf-8")
    result = subprocess.run(
        ["bash", "scripts/bench_kernel.sh", "solution/kernel.py"],
        check=False,
        cwd=repo,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    lines = calls.read_text(encoding="utf-8").splitlines()
    entry_path = str(repo / "dataset/task" / spec.eval.entry)
    if spec.eval.runner == "script":
        expected = ["-u", entry_path, "--candidate", str(kernel.resolve())]
    else:
        expected = [
            "-u",
            "-m",
            "kda.harness.trace_judge",
            "--config",
            entry_path,
            "--candidate",
            str(kernel.resolve()),
        ]
    assert lines[0] == " ".join(expected)


def test_every_discovered_task_has_a_valid_size_policy() -> None:
    for spec in CATALOG.all().values():
        assert isinstance(spec.size_policy, SizePolicy)
        loaded = SizePolicy.load_from_task_toml(spec.task_dir / "task.toml")
        assert loaded == spec.size_policy


def test_judge_sets_only_bench_variables_the_harness_reads() -> None:
    judge = {
        name
        for path in JUDGE_SOURCES.glob("*.py")
        for name in re.findall(r"BENCH_[A-Z0-9_]+", path.read_text(encoding="utf-8"))
    }
    harness = "\n".join(
        path.read_text(encoding="utf-8") for path in HARNESS.glob("*.py")
    )
    assert judge
    assert not {name for name in judge if name not in harness}


def _signatures(module: ast.Module) -> tuple[set[str], dict[str, ast.arguments]]:
    names: set[str] = set()
    functions: dict[str, ast.arguments] = {}
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            functions[node.name] = node.args
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(
                    leaf.id for leaf in ast.walk(target) if isinstance(leaf, ast.Name)
                )
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(
                (alias.asname or alias.name).split(".")[0] for alias in node.names
            )
        elif isinstance(node, ast.Try):
            for inner in ast.walk(node):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    names.update(
                        (alias.asname or alias.name).split(".")[0]
                        for alias in inner.names
                    )
    return names, functions


def _call_problems(call: ast.Call, args: ast.arguments) -> list[str]:
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(
        keyword.arg is None for keyword in call.keywords
    ):
        return []
    positional = [*args.posonlyargs, *args.args]
    problems = []
    if args.vararg is None and len(call.args) > len(positional):
        problems.append(f"{len(call.args)} positional arguments")
    if args.kwarg is None:
        accepted = {arg.arg for arg in [*args.args, *args.kwonlyargs]}
        problems += [
            f"keyword {keyword.arg!r}"
            for keyword in call.keywords
            if keyword.arg not in accepted
        ]
    return problems


def _match_library(module_name: str | None) -> str | None:
    if module_name is None:
        return None
    for lib in LIBRARIES:
        if module_name == lib or module_name == f"kda.harness.{lib}":
            return lib
    return None


def test_harness_calls_match_bench_common_and_candidate_worker() -> None:
    libraries = {
        name: _signatures(ast.parse((HARNESS / f"{name}.py").read_text()))
        for name in LIBRARIES
    }
    callers = [
        *sorted(HARNESS.glob("*.py")),
        *sorted((agent_workspace_root() / "scripts").glob("*.py")),
        *sorted(
            path
            for spec in CATALOG.all().values()
            for path in spec.task_dir.rglob("*.py")
            if "__pycache__" not in path.parts
        ),
    ]
    problems = []
    for path in callers:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: dict[str, str] = {}
        functions: dict[str, tuple[str, str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    matched = _match_library(alias.name)
                    if matched is not None:
                        modules[alias.asname or alias.name] = matched
            elif isinstance(node, ast.ImportFrom):
                if node.module in ("kda.harness", None) and node.level in (0, 1):
                    for alias in node.names:
                        if alias.name in libraries:
                            modules[alias.asname or alias.name] = alias.name
                    continue
                matched = _match_library(node.module)
                if matched is not None:
                    exported, _ = libraries[matched]
                    for alias in node.names:
                        if alias.name not in exported:
                            problems.append(
                                f"{path.name}: {matched} has no {alias.name}"
                            )
                        functions[alias.asname or alias.name] = (matched, alias.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                library = modules.get(node.value.id)
                if library is not None and node.attr not in libraries[library][0]:
                    problems.append(f"{path.name}: {library} has no {node.attr}")
            if not isinstance(node, ast.Call):
                continue
            target = None
            if isinstance(node.func, ast.Name) and node.func.id in functions:
                target = functions[node.func.id]
            elif (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in modules
            ):
                target = (modules[node.func.value.id], node.func.attr)
            if target is None:
                continue
            signature = libraries[target[0]][1].get(target[1])
            if signature is None:
                continue
            problems += [
                f"{path.name}:{node.lineno}: {target[0]}.{target[1]} takes no {problem}"
                for problem in _call_problems(node, signature)
            ]
    assert not problems
