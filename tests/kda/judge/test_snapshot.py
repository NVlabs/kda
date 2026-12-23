# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from kda.judge.snapshot import SNAPSHOT_KDA_INIT, task_snapshot
from kda.resources import resource_digest


def _make_task_dir(base: Path, name: str, eval_body: bytes = b"v1") -> Path:
    task_dir = base / name
    for rel, data in (
        ("task.toml", f'name = "{name}"\n'.encode()),
        ("eval.py", eval_body),
        ("holdout.py", b"SECRET_HOLDOUT = 1\n"),
        ("workloads.hidden.jsonl", b'{"hidden": true}\n'),
        (".git/HEAD", b"ref: refs/heads/main\n"),
        ("__pycache__/eval.cpython-312.pyc", b"volatile"),
        ("bench_results/old.jsonl", b"stale"),
    ):
        p = task_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return task_dir


def _digest(task_dir: Path, work_root: Path) -> str:
    with task_snapshot(task_dir, work_root) as snap:
        return snap.name


def test_task_snapshot_layout_includes_holdout_and_matches_digest(tmp_path: Path):
    task_dir = _make_task_dir(tmp_path / "tasks", "task_a")
    work_root = tmp_path / "work"

    with task_snapshot(task_dir, work_root) as snap:
        assert snap.is_relative_to(work_root)
        assert snap.name == resource_digest(snap)
        assert (snap / "kda" / "__init__.py").read_text(
            encoding="utf-8"
        ) == SNAPSHOT_KDA_INIT
        assert (snap / "kda" / "harness" / "bench_common.py").is_file()
        assert (snap / "kda" / "harness" / "size_policy.py").is_file()
        assert (snap / "task" / "eval.py").read_bytes() == b"v1"
        # Judge snapshots MUST preserve judge-only holdout and hidden files.
        assert (snap / "task" / "holdout.py").read_bytes() == b"SECRET_HOLDOUT = 1\n"
        assert (
            snap / "task" / "workloads.hidden.jsonl"
        ).read_bytes() == b'{"hidden": true}\n'
        assert not (snap / "task" / ".git").exists()
        assert not (snap / "task" / "__pycache__").exists()
        assert not (snap / "task" / "bench_results").exists()
        assert (snap / "datasets").is_dir()
        assert not any((snap / "datasets").iterdir())


def test_task_snapshot_digest_follows_only_its_own_task(tmp_path: Path):
    tasks_root = tmp_path / "tasks"
    work_root = tmp_path / "work"
    task_a = _make_task_dir(tasks_root, "task_a", b"eval-a-v1")
    task_b = _make_task_dir(tasks_root, "task_b", b"eval-b-v1")
    digest_a, digest_b = _digest(task_a, work_root), _digest(task_b, work_root)
    assert digest_a != digest_b

    (task_b / "eval.py").write_bytes(b"eval-b-v2")
    assert _digest(task_b, work_root) != digest_b
    assert _digest(task_a, work_root) == digest_a

    (task_a / "eval.py").write_bytes(b"eval-a-v2")
    assert _digest(task_a, work_root) != digest_a


def test_task_snapshot_lives_in_the_work_root_and_never_in_home(
    tmp_path: Path, monkeypatch
):
    # A dedicated cell's judge runs with the agent's HOME, whose .cache the agent writes.
    home = tmp_path / "workspace"
    (home / ".cache").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    task_dir = _make_task_dir(tmp_path / "tasks", "task_a")
    work_root = tmp_path / "judge" / "work"

    with task_snapshot(task_dir, work_root) as snap:
        assert snap.is_relative_to(work_root)
    assert list(home.rglob("*")) == [home / ".cache"]
    assert not any(work_root.iterdir())


def test_a_tampered_snapshot_is_never_reused(tmp_path: Path):
    task_dir = _make_task_dir(tmp_path / "tasks", "task_a")
    work_root = tmp_path / "work"
    with task_snapshot(task_dir, work_root) as snap:
        harness = snap / "kda" / "harness"
        name, trusted = snap.name, (harness / "bench_common.py").read_bytes()
        (harness / "bench_common.py").write_text("# tampered\n")
        # Not part of the digest, but imported in place of the source.
        (harness / "__pycache__").mkdir()
        (harness / "__pycache__" / "bench_common.cpython-312.pyc").write_bytes(b"x")

    with task_snapshot(task_dir, work_root) as again:
        assert again.name == name
        harness = again / "kda" / "harness"
        assert (harness / "bench_common.py").read_bytes() == trusted
        assert not (harness / "__pycache__").exists()


def test_concurrent_evaluations_have_their_own_snapshots(tmp_path: Path):
    task_dir = _make_task_dir(tmp_path / "tasks", "task_concurrent")
    work_root = tmp_path / "work"

    def use(_):
        with task_snapshot(task_dir, work_root) as snap:
            return snap, (snap / "task" / "eval.py").read_bytes()

    with ThreadPoolExecutor(8) as pool:
        seen = list(pool.map(use, range(8)))
    assert len({snap for snap, _body in seen}) == 8
    assert {(snap.name, body) for snap, body in seen} == {(seen[0][0].name, b"v1")}
    assert not any(work_root.iterdir())


def test_failed_task_snapshot_make_leaves_nothing(tmp_path: Path, monkeypatch):
    task_dir = _make_task_dir(tmp_path / "tasks", "task_fail")
    work_root = tmp_path / "work"
    expected = _digest(task_dir, work_root)
    copyfile = shutil.copyfile

    def fail_on_holdout(src, dst, **kwargs):
        if os.fspath(src).endswith("holdout.py"):
            raise OSError(28, "No space left on device")
        return copyfile(src, dst, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", fail_on_holdout)
    with (
        pytest.raises(OSError, match="No space left"),
        task_snapshot(task_dir, work_root),
    ):
        pass
    assert not any(work_root.iterdir())
    monkeypatch.setattr(shutil, "copyfile", copyfile)
    assert _digest(task_dir, work_root) == expected
