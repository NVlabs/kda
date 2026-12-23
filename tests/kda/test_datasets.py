# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-workload datasets: manifest verification, readiness, fetch, and which tasks need them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import huggingface_hub
import pytest

from kda import datasets
from kda.tasks import resolve_task

FILES = {
    "a/layer00.safetensors": b"tensor-a",
    "params/layer00.safetensors": b"params",
    "README.md": b"# doc",
}


def _manifest(tmp_path: Path, files=FILES, revision="rev1") -> Path:
    manifest = {
        "name": "kda-forward",
        "repo_id": "org/repo",
        "repo_type": "dataset",
        "revision": revision,
        "folder": "kda-forward",
        "files": {
            rel: {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            for rel, body in files.items()
        },
    }
    path = tmp_path / "manifests/kda-forward.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _write(root: Path, files) -> None:
    for rel, body in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def test_verify_reports_missing_wrong_size_and_wrong_hash(tmp_path: Path) -> None:
    mpath = _manifest(tmp_path)
    root = tmp_path / "datasets"
    _write(
        root / "kda-forward",
        {**FILES, "params/layer00.safetensors": b"PARAMS", "README.md": b"# other"},
    )
    (root / "kda-forward/a/layer00.safetensors").unlink()

    assert datasets.verify("kda-forward", root, manifest_path=mpath) == [
        "size mismatch README.md",
        "missing a/layer00.safetensors",
        "sha256 mismatch params/layer00.safetensors",
    ]
    _write(root / "kda-forward", FILES)
    assert datasets.verify("kda-forward", root, manifest_path=mpath) == []


def test_ready_means_fetched_at_the_manifest_revision(tmp_path: Path) -> None:
    mpath = _manifest(tmp_path)
    root = tmp_path / "datasets"
    _write(root / "kda-forward", FILES)
    marker = root / "kda-forward" / datasets.READY_MARKER

    assert not datasets.is_ready("kda-forward", root, manifest_path=mpath)
    marker.write_text("rev0\n", encoding="utf-8")
    assert not datasets.is_ready("kda-forward", root, manifest_path=mpath)
    marker.write_text("rev1\n", encoding="utf-8")
    assert datasets.is_ready("kda-forward", root, manifest_path=mpath)


def test_fetch_downloads_the_pinned_folder_verifies_and_marks_ready(
    tmp_path: Path, monkeypatch
) -> None:
    mpath = _manifest(tmp_path)
    calls = {}

    def fake_snapshot_download(
        repo_id, *, repo_type, revision, allow_patterns, local_dir
    ):
        calls.update(
            repo_id=repo_id,
            repo_type=repo_type,
            revision=revision,
            allow_patterns=allow_patterns,
        )
        _write(Path(local_dir) / "kda-forward", FILES)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    root = tmp_path / "datasets"

    target = datasets.fetch("kda-forward", root, manifest_path=mpath)

    assert target == root / "kda-forward"
    assert calls == {
        "repo_id": "org/repo",
        "repo_type": "dataset",
        "revision": "rev1",
        # Only the manifest's files, never the rest of the folder.
        "allow_patterns": [f"kda-forward/{rel}" for rel in FILES],
    }
    assert (target / "a/layer00.safetensors").read_bytes() == b"tensor-a"
    assert datasets.is_ready("kda-forward", root, manifest_path=mpath)
    assert datasets.verify("kda-forward", root, manifest_path=mpath) == []
    assert [p.name for p in root.iterdir()] == ["kda-forward"]


def test_fetch_rejects_a_corrupt_download(tmp_path: Path, monkeypatch) -> None:
    mpath = _manifest(tmp_path)

    def fake_snapshot_download(
        repo_id, *, repo_type, revision, allow_patterns, local_dir
    ):
        _write(Path(local_dir) / "kda-forward", {**FILES, "README.md": b"# doc!"})

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    root = tmp_path / "datasets"

    with pytest.raises(RuntimeError, match="size mismatch README.md"):
        datasets.fetch("kda-forward", root, manifest_path=mpath)
    assert not datasets.is_ready("kda-forward", root, manifest_path=mpath)


def _serve(monkeypatch, files) -> None:
    def fake_snapshot_download(
        repo_id, *, repo_type, revision, allow_patterns, local_dir
    ):
        wanted = {
            rel: b for rel, b in files.items() if f"kda-forward/{rel}" in allow_patterns
        }
        _write(Path(local_dir) / "kda-forward", wanted)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)


def test_ready_requires_the_manifests_own_files(tmp_path: Path, monkeypatch) -> None:
    full = _manifest(tmp_path / "full")
    subset = _manifest(tmp_path / "subset", {"README.md": FILES["README.md"]})
    _serve(monkeypatch, FILES)
    root = tmp_path / "datasets"

    datasets.fetch("kda-forward", root, manifest_path=subset)
    assert datasets.is_ready("kda-forward", root, manifest_path=subset)
    # Same name, same revision, but the rest of the files are not there.
    assert not datasets.is_ready("kda-forward", root, manifest_path=full)

    datasets.fetch("kda-forward", root, manifest_path=full)
    assert datasets.is_ready("kda-forward", root, manifest_path=full)
    (root / "kda-forward/a/layer00.safetensors").write_bytes(b"short")
    assert not datasets.is_ready("kda-forward", root, manifest_path=full)
    assert datasets.is_ready("kda-forward", root, manifest_path=subset)


def test_fetch_keeps_the_files_of_another_manifest(tmp_path: Path, monkeypatch) -> None:
    full = _manifest(tmp_path / "full")
    subset = _manifest(tmp_path / "subset", {"README.md": FILES["README.md"]})
    other = _manifest(tmp_path / "other", {"README.md": b"# rev2"}, revision="rev2")
    root = tmp_path / "datasets"
    _serve(monkeypatch, FILES)
    datasets.fetch("kda-forward", root, manifest_path=full)

    # A subset under the same name adds to the dataset instead of replacing it.
    datasets.fetch("kda-forward", root, manifest_path=subset)
    assert datasets.is_ready("kda-forward", root, manifest_path=full)
    assert datasets.verify("kda-forward", root, manifest_path=full) == []

    # Another revision cannot share the directory.
    _serve(monkeypatch, {"README.md": b"# rev2"})
    with pytest.raises(RuntimeError, match="holds revision rev1, not rev2"):
        datasets.fetch("kda-forward", root, manifest_path=other)
    assert datasets.verify("kda-forward", root, manifest_path=full) == []
    assert datasets.is_ready("kda-forward", root, manifest_path=full)


def test_a_corrupt_download_never_reaches_the_dataset(
    tmp_path: Path, monkeypatch
) -> None:
    mpath = _manifest(tmp_path)
    root = tmp_path / "datasets"
    _serve(monkeypatch, FILES)
    datasets.fetch("kda-forward", root, manifest_path=mpath)

    _serve(monkeypatch, {**FILES, "README.md": b"# bad"})
    with pytest.raises(RuntimeError, match="sha256 mismatch README.md"):
        datasets.fetch("kda-forward", root, manifest_path=mpath)
    assert datasets.verify("kda-forward", root, manifest_path=mpath) == []
    assert datasets.is_ready("kda-forward", root, manifest_path=mpath)


def test_cli_verify_exit_codes(tmp_path: Path, monkeypatch, capsys) -> None:
    mpath = _manifest(tmp_path)
    root = tmp_path / "datasets"
    monkeypatch.setattr(datasets, "datasets_root", lambda: root)
    monkeypatch.setattr(
        datasets,
        "discover_manifests",
        lambda tasks_dirs=(), *, include_builtin=True: {"kda-forward": mpath},
    )

    assert datasets.main(["verify", "kda-forward"]) == 1
    _write(root / "kda-forward", FILES)
    (root / "kda-forward" / datasets.READY_MARKER).write_text("rev1\n")
    assert datasets.main(["verify", "kda-forward"]) == 0
    assert "kda-forward: ok" in capsys.readouterr().out


def test_builtin_tasks_declare_expected_datasets() -> None:
    assert resolve_task("kda_forward").datasets == ("kda-forward",)
    assert resolve_task("moe").datasets == ("moe-fp8-block-scale",)
    assert resolve_task("kda_backward").datasets == ()
    assert resolve_task("gdn_prefill").datasets == ()
    assert resolve_task("dsa_attention").datasets == ()
    assert resolve_task("gdn2_backward").datasets == ()
    assert resolve_task("sparse_mla_prefill_h64_d512").datasets == (
        "sparse-mla-prefill",
    )
    assert resolve_task("mixed_mla_decode_h64_d512_k8128_k4512").datasets == (
        "mixed-mla-decode",
    )


def test_shipped_manifests_pin_revisions_and_hash_every_file() -> None:
    manifests = datasets.discover_manifests()
    assert set(manifests) == {
        "kda-forward",
        "moe-fp8-block-scale",
        "sparse-mla-prefill",
        "mixed-mla-decode",
    }
    for name in manifests:
        manifest = datasets.load_manifest(name)
        assert manifest["repo_id"] in {
            "humanfia-lab/kda-datasets",
            "flashinfer-ai/flashinfer-trace",
        }
        assert len(manifest["revision"]) == 40
        assert manifest["folder"]
        assert manifest["files"]
        assert all(
            len(spec["sha256"]) == 64 and spec["size"] > 0
            for spec in manifest["files"].values()
        )


def _make_task_with_manifest(
    root: Path,
    task_name: str,
    ds_name: str,
    *,
    folder: str,
    files: dict[str, bytes],
    revision: str = "rev_nested_1",
    use_subdir: bool = False,
) -> Path:
    task_dir = root / task_name
    task_dir.mkdir(parents=True)
    (task_dir / "TASK.md").write_text("# task\n", encoding="utf-8")
    (task_dir / "eval.py").write_text("# eval\n", encoding="utf-8")
    (task_dir / "baseline.py").write_text("def run(): pass\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(
        f"""
name = "{task_name}"
languages = ["cute"]
datasets = ["{ds_name}"]

[eval]
runner = "script"
entry = "eval.py"

[size_policy]
all_large = true
""".strip()
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "name": ds_name,
        "repo_id": "flashinfer-ai/flashinfer-trace",
        "repo_type": "dataset",
        "revision": revision,
        "folder": folder,
        "files": {
            rel: {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            for rel, body in files.items()
        },
    }
    mpath = (
        task_dir / "manifests" / f"{ds_name}.json"
        if use_subdir
        else task_dir / "manifest.json"
    )
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    return task_dir


def test_task_local_manifest_discovery_and_nested_folder_fetch(
    tmp_path: Path, monkeypatch
) -> None:
    tasks_root = tmp_path / "ext_tasks"
    nested_folder = "blob/workloads/moe/moe_fp8_block_scale"
    moe_files = {"w0.safetensors": b"moe-weights-0", "sub/w1.safetensors": b"moe-1"}
    task_dir = _make_task_with_manifest(
        tasks_root,
        "moe_ext",
        "moe-fp8-ext",
        folder=nested_folder,
        files=moe_files,
    )
    # A second task with an identical manifest for the same dataset is allowed.
    _make_task_with_manifest(
        tasks_root,
        "moe_ext_copy",
        "moe-fp8-ext",
        folder=nested_folder,
        files=moe_files,
        use_subdir=True,
    )

    discovered = datasets.discover_manifests([tasks_root], include_builtin=False)
    assert discovered == {"moe-fp8-ext": task_dir / "manifest.json"}

    def fake_snapshot_download(
        repo_id, *, repo_type, revision, allow_patterns, local_dir
    ):
        assert repo_id == "flashinfer-ai/flashinfer-trace"
        assert repo_type == "dataset"
        assert revision == "rev_nested_1"
        assert allow_patterns == [f"{nested_folder}/{rel}" for rel in moe_files]
        _write(Path(local_dir) / nested_folder, moe_files)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    root = tmp_path / "datasets"

    target = datasets.fetch("moe-fp8-ext", root, tasks_dirs=[tasks_root])
    assert target == root / "moe-fp8-ext"
    assert (target / "w0.safetensors").read_bytes() == b"moe-weights-0"
    assert (target / "sub/w1.safetensors").read_bytes() == b"moe-1"
    assert datasets.is_ready("moe-fp8-ext", root, tasks_dirs=[tasks_root])
    assert datasets.verify("moe-fp8-ext", root, tasks_dirs=[tasks_root]) == []

    # Conflicting manifest contents for the same dataset name must fail closed.
    _make_task_with_manifest(
        tasks_root,
        "moe_conflict",
        "moe-fp8-ext",
        folder=nested_folder,
        files=moe_files,
        revision="different_rev",
    )
    with pytest.raises(ValueError, match="conflicting manifests"):
        datasets.discover_manifests([tasks_root], include_builtin=False)


def test_require_task_datasets_and_cli_task_flag(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from kda.tasks.loader import load_task_toml

    tasks_root = tmp_path / "ext_tasks"
    ds_files = {"layer0.safetensors": b"payload"}
    task_dir = _make_task_with_manifest(
        tasks_root,
        "custom_task",
        "custom-ds",
        folder="custom-ds",
        files=ds_files,
    )
    task = load_task_toml(task_dir)
    ds_root = tmp_path / "datasets"
    monkeypatch.setattr(datasets, "datasets_root", lambda: ds_root)

    with pytest.raises(RuntimeError, match=f"--task {task_dir}"):
        datasets.require_task_datasets(task, ds_root)

    assert datasets.main(["list", "--tasks-dir", str(tasks_root)]) == 0
    assert "custom-ds\t" in capsys.readouterr().out

    assert datasets.main(["verify", "--task", str(task_dir)]) == 1
    capsys.readouterr()

    def fake_snapshot_download(
        repo_id, *, repo_type, revision, allow_patterns, local_dir
    ):
        _write(Path(local_dir) / "custom-ds", ds_files)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert datasets.main(["fetch", "--task", str(task_dir)]) == 0
    assert "custom-ds: ready" in capsys.readouterr().out
    assert datasets.main(["verify", "--task", str(task_dir)]) == 0
    assert "custom-ds: ok" in capsys.readouterr().out
    datasets.require_task_datasets(task, ds_root)
