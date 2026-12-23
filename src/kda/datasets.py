# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-workload datasets: fetched once per host, verified against a manifest.

A dataset is a folder of a Hugging Face dataset repository pinned to one
revision by a task-local manifest (``<task_dir>/manifest.json`` or
``<task_dir>/manifests/<name>.json``), which lists every file with its size and
SHA-256. The files live outside the benchmark resource tree, in
``<checkout>/datasets/<name>/``, so they are neither copied into every
evaluation nor hashed into ``benchmarks_sha``; the manifest is, so a dataset
change still changes the recorded benchmark identity.

    python -m kda.datasets fetch kda-forward
    python -m kda.datasets fetch --task /path/to/task_dir
    python -m kda.datasets verify kda-forward
    python -m kda.datasets list [--tasks-dir DIR ...]

Benchmarks find the files at ``<BENCH_REPO_ROOT>/datasets/<name>/``: a staged
workspace links ``repo/dataset/datasets`` to this checkout's ``datasets/``, the
judge links or bind-mounts the same directory into its evaluation tree.

Manifests that share a dataset name share its directory, so one directory holds
one revision: ``fetch`` adds a manifest's files to it, never removes another
manifest's, and refuses a directory at another revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kda.tasks.spec import TaskSpec

READY_MARKER = ".ready"


def datasets_root() -> Path:
    return Path(__file__).resolve().parents[2] / "datasets"


def discover_manifests(
    tasks_dirs: Sequence[Path | str] = (),
    *,
    include_builtin: bool = True,
) -> dict[str, Path]:
    """Collect ``{dataset_name: manifest_path}`` from discovered ``task.toml`` trees."""
    from kda.tasks.loader import discover_tasks

    catalog = discover_tasks(tasks_dirs, include_builtin=include_builtin)
    manifests: dict[str, Path] = {}
    parsed: dict[str, dict] = {}
    for task in catalog.all().values():
        for ds in task.all_datasets:
            path = task.manifest_path(ds)
            data = json.loads(path.read_text(encoding="utf-8"))
            if ds in manifests and manifests[ds] != path:
                if parsed[ds] != data:
                    raise ValueError(
                        f"conflicting manifests for dataset {ds!r}: "
                        f"{manifests[ds]} vs {path}"
                    )
                continue
            manifests[ds] = path
            parsed[ds] = data
    return manifests


def _resolve_manifest_path(
    name: str,
    *,
    explicit: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
) -> Path:
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"no dataset manifest for {name!r}: {path}")
        return path
    discovered = discover_manifests(tasks_dirs)
    if name in discovered:
        return discovered[name]
    raise FileNotFoundError(
        f"no dataset manifest for {name!r} (available: "
        f"{', '.join(sorted(discovered)) or 'none'})"
    )


def load_manifest(
    name: str,
    *,
    manifest_path: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
) -> dict:
    path = _resolve_manifest_path(name, explicit=manifest_path, tasks_dirs=tasks_dirs)
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(
    name: str,
    root: Path | None = None,
    *,
    hashes: bool = True,
    manifest_path: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
) -> list[str]:
    """Return the manifest entries the local copy does not satisfy."""
    manifest = load_manifest(name, manifest_path=manifest_path, tasks_dirs=tasks_dirs)
    return _problems((root or datasets_root()) / name, manifest, hashes=hashes)


def _problems(target: Path, manifest: dict, *, hashes: bool = True) -> list[str]:
    problems = []
    for rel, spec in sorted(manifest["files"].items()):
        path = target / rel
        if not path.is_file():
            problems.append(f"missing {rel}")
        elif path.stat().st_size != spec["size"]:
            problems.append(f"size mismatch {rel}")
        elif hashes and _sha256(path) != spec["sha256"]:
            problems.append(f"sha256 mismatch {rel}")
    return problems


def _fetched_revision(target: Path) -> str | None:
    try:
        return (target / READY_MARKER).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def is_ready(
    name: str,
    root: Path | None = None,
    *,
    manifest_path: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
) -> bool:
    """True when ``fetch`` left every file of this manifest at its revision."""
    try:
        manifest = load_manifest(
            name, manifest_path=manifest_path, tasks_dirs=tasks_dirs
        )
    except OSError:
        return False
    target = (root or datasets_root()) / name
    return _fetched_revision(target) == manifest["revision"] and not _problems(
        target, manifest, hashes=False
    )


def fetch(
    name: str,
    root: Path | None = None,
    *,
    manifest_path: Path | None = None,
    tasks_dirs: Sequence[Path | str] = (),
) -> Path:
    """Download and verify the manifest's files, add them to the dataset, mark it ready."""
    from huggingface_hub import snapshot_download

    manifest = load_manifest(name, manifest_path=manifest_path, tasks_dirs=tasks_dirs)
    base = root or datasets_root()
    target = base / name
    revision, folder = manifest["revision"], manifest["folder"]
    held = _fetched_revision(target)
    if held not in (None, revision):
        raise RuntimeError(
            f"{target} holds revision {held}, not {revision}; remove it to fetch "
            "this manifest (or give the manifest its own dataset name)"
        )
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix=f".{name}-") as tmp:
        snapshot_download(
            manifest["repo_id"],
            repo_type=manifest.get("repo_type", "dataset"),
            revision=revision,
            # Only the listed files: a folder may also hold captured outputs.
            allow_patterns=[f"{folder}/{rel}" for rel in manifest["files"]],
            local_dir=tmp,
        )
        downloaded = Path(tmp) / folder
        problems = _problems(downloaded, manifest)
        if problems:
            raise RuntimeError(
                f"dataset {name!r} failed verification: " + "; ".join(problems)
            )
        for rel in manifest["files"]:
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(downloaded / rel, target / rel)
    (target / READY_MARKER).write_text(revision + "\n", encoding="utf-8")
    return target


def require_task_datasets(task: TaskSpec, root: Path | None = None) -> None:
    """Fail closed with an actionable fetch command if any task dataset is not ready."""
    from kda.tasks.loader import default_tasks_root

    missing: list[str] = []
    for ds in task.all_datasets:
        mpath = task.manifest_path(ds)
        if not is_ready(ds, root, manifest_path=mpath):
            missing.append(ds)
    if not missing:
        return
    builtin = default_tasks_root()
    is_builtin = builtin is not None and task.task_dir.is_relative_to(builtin.resolve())
    if is_builtin:
        hint = " && ".join(f"python -m kda.datasets fetch {ds}" for ds in missing)
    else:
        hint = f"python -m kda.datasets fetch --task {task.task_dir}"
    raise RuntimeError(
        f"task {task.name!r} requires dataset(s) {', '.join(missing)} "
        f"(not ready under {root or datasets_root()}); run: {hint}"
    )


def _resolve_targets(
    args: argparse.Namespace,
) -> list[tuple[str, Path | None]]:
    if args.task is not None and args.name is not None:
        raise ValueError("specify either a dataset name or --task, not both")
    if args.task is not None:
        from kda.tasks.loader import resolve_task

        task = resolve_task(args.task, tasks_dirs=args.tasks_dir)
        return [(ds, task.manifest_path(ds)) for ds in task.all_datasets]
    if args.name is None:
        raise ValueError("dataset name or --task is required")
    return [(args.name, None)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fetch", "verify", "list"))
    parser.add_argument("name", nargs="?", help="dataset name, e.g. kda-forward")
    parser.add_argument(
        "--task",
        help="task name or direct task directory path whose datasets to fetch/verify",
    )
    parser.add_argument(
        "--tasks-dir",
        action="append",
        default=[],
        help="additional directory to scan for task.toml manifests (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.command == "list":
        manifests = discover_manifests(args.tasks_dir)
        for name in sorted(manifests):
            print(f"{name}\t{manifests[name]}")
        return 0

    try:
        targets = _resolve_targets(args)
    except ValueError as exc:
        parser.error(str(exc))

    if not targets:
        print(f"{args.task}: no datasets declared")
        return 0

    if args.command == "fetch":
        for ds, mpath in targets:
            target = fetch(ds, manifest_path=mpath, tasks_dirs=args.tasks_dir)
            print(f"{ds}: ready at {target}")
        return 0

    exit_code = 0
    for ds, mpath in targets:
        problems = verify(ds, manifest_path=mpath, tasks_dirs=args.tasks_dir)
        ready = is_ready(ds, manifest_path=mpath, tasks_dirs=args.tasks_dir)
        if problems or not ready:
            for problem in problems:
                print(problem, file=sys.stderr)
            if not ready:
                print(
                    f"{ds}: not marked ready for the pinned revision",
                    file=sys.stderr,
                )
            exit_code = 1
        else:
            print(f"{ds}: ok")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
