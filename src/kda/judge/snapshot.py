# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The benchmark resources one evaluation attempt runs against.

A snapshot holds ONLY ``kda/harness/`` (plus a fixed constant ``kda/__init__.py``)
and the target task directory under ``task/`` (including judge-only ``holdout.py``
and ``*.hidden.jsonl``), alongside an empty ``datasets/`` mountpoint.

It is made for one attempt, in the judge's own work root, and removed with it. A
task and its harness are a few hundred kilobytes, so nothing is cached: a cached
copy would have to live somewhere an agent's code can never reach, and be checked
against its digest -- stray bytecode included -- before every reuse.
"""

from __future__ import annotations

import contextlib
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

from kda.backends.executor import DATASETS_DIR
from kda.resources import SNAPSHOT_KDA_INIT, resource_digest
from kda.resources import harness_root as default_harness_root

_HARNESS_IGNORE = shutil.ignore_patterns(".*", "__pycache__", "*.pyc", "*.pyo")
_TASK_IGNORE = shutil.ignore_patterns(
    ".git",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "bench_results",
    "submission",
    "datasets",
    ".cache",
    ".nv",
)


@contextlib.contextmanager
def task_snapshot(
    task_dir: Path,
    work_root: Path,
    *,
    harness_root: Path | None = None,
) -> Iterator[Path]:
    """Yield a fresh copy of the task and harness, named by its ``benchmarks_sha``."""
    work_root = Path(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    # What a native candidate does to its copy must not fail the cleanup.
    with tempfile.TemporaryDirectory(
        prefix=".snapshot-", dir=work_root, ignore_cleanup_errors=True
    ) as tmp:
        tree = Path(tmp) / "tree"
        shutil.copytree(
            harness_root if harness_root is not None else default_harness_root(),
            tree / "kda" / "harness",
            ignore=_HARNESS_IGNORE,
            ignore_dangling_symlinks=True,
        )
        (tree / "kda" / "__init__.py").write_text(SNAPSHOT_KDA_INIT, encoding="utf-8")
        shutil.copytree(
            task_dir,
            tree / "task",
            ignore=_TASK_IGNORE,
            ignore_dangling_symlinks=True,
        )
        (tree / DATASETS_DIR).mkdir()
        yield tree.rename(Path(tmp) / resource_digest(tree))
