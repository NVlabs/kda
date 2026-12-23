# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib
import json
import subprocess
import sys
import types
from pathlib import Path, PurePosixPath

import pytest

from kda import harness


def test_each_part_of_the_harness_the_repo_holds_is_mounted(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "uv.lock").write_text("")
    (tmp_path / "solution").mkdir()

    mounts = harness.harness_mounts(tmp_path, PurePosixPath("/workspace/repo"))

    assert mounts == [
        (tmp_path / "scripts", PurePosixPath("/workspace/repo/scripts")),
        (tmp_path / "uv.lock", PurePosixPath("/workspace/repo/uv.lock")),
    ]


def test_harness_cli_volumes_invocation(tmp_path: Path) -> None:
    (tmp_path / "dataset").mkdir()
    (tmp_path / "scripts").mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kda.harness",
            "volumes",
            "--repo",
            str(tmp_path),
            "--target",
            "/workspace/repo",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.strip().splitlines()
    assert lines == [
        "-v",
        f"{tmp_path.resolve() / 'dataset'}:/workspace/repo/dataset:ro",
        "-v",
        f"{tmp_path.resolve() / 'scripts'}:/workspace/repo/scripts:ro",
    ]


def _import_harness_with_fake_torch(monkeypatch, repo_root: Path):
    """Import kda.harness.{bench_common,trace_judge} on CPU-only hosts."""
    fake_torch = types.ModuleType("torch")
    for name in (
        "bfloat16",
        "float32",
        "float16",
        "int64",
        "int32",
        "int8",
        "uint8",
        "float8_e4m3fn",
        "bool",
    ):
        setattr(fake_torch, name, name)
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.device = lambda s: s
    fake_torch.cuda = types.SimpleNamespace(
        init=lambda: None,
        set_device=lambda d: None,
        is_available=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setenv("BENCH_REPO_ROOT", str(repo_root))
    for name in (
        "trace_judge",
        "acceptance",
        "bench_common",
        "pipeline",
        "verify",
    ):
        mod = f"kda.harness.{name}"
        # Set before deleting, so that teardown also drops the stub-bound import
        # and restores package attributes on kda.harness cleanly.
        monkeypatch.setitem(sys.modules, mod, None)
        sys.modules.pop(mod, None)
        monkeypatch.setitem(harness.__dict__, name, None)
        harness.__dict__.pop(name, None)
    bench_common = importlib.import_module("kda.harness.bench_common")
    trace_judge = importlib.import_module("kda.harness.trace_judge")
    return bench_common, trace_judge


def test_bench_common_choose_device_supports_uuid_and_index(
    tmp_path: Path, monkeypatch
) -> None:
    bench_common, _ = _import_harness_with_fake_torch(monkeypatch, tmp_path)
    monkeypatch.setattr(bench_common, "_deny_process_inspection", lambda: None)
    nvidia_rows = (
        "0, GPU-aaaa-0000, 12000, 50\n"
        "1, GPU-bbbb-1111, 100, 0\n"
        "2, GPU-cccc-2222, 50, 0\n"
    )
    monkeypatch.setattr(
        bench_common.subprocess, "check_output", lambda *a, **kw: nvidia_rows
    )

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-0000,GPU-bbbb-1111")
    assert bench_common.choose_device("auto") == "cuda:1"

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    assert bench_common.choose_device("auto") == "cuda:0"


def test_bench_common_task_local_manifest_and_trace_judge_fast(
    tmp_path: Path, monkeypatch
) -> None:
    task_root = tmp_path / "task"
    task_root.mkdir(parents=True)
    manifest = {
        "name": "demo-ds",
        "repo_id": "org/repo",
        "revision": "rev123",
        "folder": "blob/demo",
        "files": {"w0.safetensors": {"size": 4, "sha256": "0" * 64}},
    }
    (task_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ds_dir = tmp_path / "datasets" / "demo-ds"
    ds_dir.mkdir(parents=True)
    (ds_dir / ".ready").write_text("rev123\n", encoding="utf-8")
    (ds_dir / "w0.safetensors").write_bytes(b"1234")

    bench_common, trace_judge = _import_harness_with_fake_torch(monkeypatch, tmp_path)
    assert bench_common.load_task_manifest("demo-ds")["revision"] == "rev123"
    assert bench_common.dataset_root("demo-ds") == ds_dir
    with pytest.raises(ValueError, match="manifest name"):
        bench_common.load_task_manifest("wrong-ds")

    config = {"timing": {"warmup": 10, "iters": 50, "trials": 3}}
    assert trace_judge._resolve_timing(
        config,
        argparse.Namespace(fast=True, warmup=None, iters=None, trials=None),
    ) == {"warmup": 1, "iters": 10, "trials": 1}
    assert trace_judge._resolve_timing(
        config,
        argparse.Namespace(fast=True, warmup=None, iters=5, trials=None),
    ) == {"warmup": 1, "iters": 5, "trials": 1}
    assert trace_judge._resolve_timing(
        config,
        argparse.Namespace(fast=False, warmup=None, iters=None, trials=None),
    ) == {"warmup": 10, "iters": 50, "trials": 3}
