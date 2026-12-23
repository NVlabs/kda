# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from kda.tasks import (
    LANGUAGES,
    Task,
    TaskSpec,
    discover_tasks,
    resolve_task,
    task_utils,
)
from kda.tasks.spec import KDA_RUNTIME_IMAGE

SGLANG_IMAGE = "kda:sglang"


def test_discover_tasks_contains_strictly_the_eight_core_tasks() -> None:
    catalog = discover_tasks()
    assert set(catalog) == {
        "gdn_prefill",
        "dsa_attention",
        "moe",
        "kda_forward",
        "kda_backward",
        "gdn2_backward",
        "sparse_mla_prefill_h64_d512",
        "mixed_mla_decode_h64_d512_k8128_k4512",
    }
    assert all(isinstance(task, TaskSpec) for task in catalog.all().values())
    assert all(set(task.languages) == set(LANGUAGES) for task in catalog.all().values())


def test_resolve_task_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="unknown task"):
        resolve_task("missing")


def test_task_load_uses_task_toml_discovery() -> None:
    task = Task.load("moe")

    assert task.name == "moe"
    assert task.spec == resolve_task("moe")
    assert task.language.name == "cuda"
    assert task.runtime_image == KDA_RUNTIME_IMAGE
    assert task.agent_image == "kda"
    assert task.task_dir == Path(__file__).resolve().parents[3] / "tasks/mlsys26/moe"


def test_task_load_rejects_unknown_language() -> None:
    with pytest.raises(ValueError, match="unknown language"):
        Task.load("kda_forward", language="fortran")


def test_task_setup_copies_docs_and_dispatches_workspace_builder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    task = Task.load("gdn_prefill")
    calls: list[tuple[object, Path, str]] = []
    monkeypatch.setattr(
        task_utils,
        "stage_task_workspace",
        lambda spec, work_dir, agents_extra: calls.append(
            (spec, work_dir, agents_extra)
        ),
    )

    work_dir = tmp_path / "cell"
    task.setup(work_dir)

    assert (work_dir / "TASK.md").read_text() == (
        task.task_dir / "TASK.md"
    ).read_text().format_map({"language": task.language})
    # How to work is the workspace's repo/AGENTS.md, not a document of the task.
    assert not (work_dir / "AGENTS.md").exists()
    assert calls == [(task.spec, work_dir, "")]


def _render(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, language: str):
    monkeypatch.setattr(task_utils, "stage_task_workspace", lambda *args: None)
    work_dir = tmp_path / name / language
    Task.load(name, language=language).setup(work_dir)
    return (work_dir / "TASK.md").read_text()


def test_every_task_renders_for_each_supported_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name, spec in discover_tasks().all().items():
        for language in spec.languages:
            text = _render(monkeypatch, tmp_path, name, language)
            assert "{language." not in text, (name, language)


@pytest.mark.parametrize(
    ("language", "image", "marker"),
    [
        ("cuda", "kda", "compiled with `nvcc`"),
        ("cute", "kda", "developed entirely in CuTe"),
        ("triton", "kda", "@triton.jit"),
        ("tilelang", "kda:tilelang", "@tilelang.jit"),
        ("tirx", "kda:tirx", "python /opt/tirx/check.py"),
    ],
)
def test_task_language_selects_the_agent_and_gpu_image(
    monkeypatch, tmp_path, language, image, marker
):
    for name in discover_tasks():
        task = Task.load(name, language=language)
        expected = SGLANG_IMAGE if "mla_" in name else image
        assert task.agent_image == task.runtime_image == expected
        assert marker in _render(monkeypatch, tmp_path, name, language)


def test_kda_forward_documents_follow_the_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cute_task = _render(monkeypatch, tmp_path, "kda_forward", "cute")
    cuda_task = _render(monkeypatch, tmp_path, "kda_forward", "cuda")
    tirx_task = _render(monkeypatch, tmp_path, "kda_forward", "tirx")

    assert "Blackwell (CuTe-DSL)" in cute_task
    assert "developed entirely in CuTe" in cute_task
    assert "inline PTX asm inside CuTe" in cute_task

    assert "Blackwell (CUDA C++)" in cuda_task
    assert "compiled with `nvcc`" in cuda_task

    assert "Blackwell (TIRx-lite)" in tirx_task
    assert "## Learn the toolchain first" in tirx_task
    assert "authored by you in tirx-lite" in tirx_task
    assert "no network access" in tirx_task and "NumSim" in tirx_task
    assert "tvm_tirx" in tirx_task and "tirx_harness.numsim" in tirx_task
    assert "gpu-run -- python /opt/tirx/check.py --gpu" in tirx_task
    assert "tirx_tools" not in tirx_task
    assert "Learn the toolchain first" not in cute_task
    assert "tirx" not in cute_task.lower() and "tirx" not in cuda_task.lower()


def test_mla_tasks_name_the_cells_kernel_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (
        "sparse_mla_prefill_h64_d512",
        "mixed_mla_decode_h64_d512_k8128_k4512",
    ):
        for language in LANGUAGES:
            text = _render(monkeypatch, tmp_path, name, language)
            profile = Task.load(name, language=language).language
            assert f"({profile.title})" in text.splitlines()[0]
            assert profile.language_rule in text
