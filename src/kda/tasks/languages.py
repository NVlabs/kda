# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernel-language profiles: the text a task document substitutes per language.

A task lists the languages it supports in ``TaskSpec.languages``; ``Task.load``
picks one and renders the task's TASK.md ``{language.<field>}`` placeholders
from the matching profile here.
"""

from __future__ import annotations

from types import MappingProxyType

from .spec import LanguageProfile

_CUTE = LanguageProfile(
    name="cute",
    title="CuTe-DSL",
    objective="CuTe-DSL",
    authoring_scope=(
        "You may use cute/cutlass\n"
        "  templates, but all core logic must be written by you inside this repository."
    ),
    language_rule=(
        "- The kernel must be developed entirely in CuTe; inline PTX asm inside CuTe\n"
        "  kernels is allowed. Other kernel languages such as Triton are not allowed."
    ),
)

_CUDA = LanguageProfile(
    name="cuda",
    title="CUDA C++",
    objective="CUDA C++",
    authoring_scope=(
        "You may use standard\n"
        "  CUDA C++ headers and templates, but all core logic must be written by you\n"
        "  inside this repository."
    ),
    language_rule=(
        "- The kernel must be developed entirely in CUDA C++ compiled with `nvcc`\n"
        "  (e.g. through `torch.utils.cpp_extension`); inline PTX asm is allowed.\n"
        "  Other kernel-authoring languages such as Triton or CuTe-DSL are not\n"
        "  allowed: every GPU kernel that runs must be CUDA C++ written by you."
    ),
)

_TRITON = LanguageProfile(
    name="triton",
    title="Triton",
    objective="Triton",
    authoring_scope="Write your Triton kernels and Python launch code in this repository.",
    language_rule=(
        "- Implement all GPU computation in your own `@triton.jit` kernels. Python may\n"
        "  allocate outputs, select launch configurations and dispatch kernels.\n"
        "  Do not copy or call library kernels or the baseline. Compile and tune before\n"
        "  graph capture, and keep timed calls free of compilation and autotuning."
    ),
)

_TILELANG = LanguageProfile(
    name="tilelang",
    title="TileLang",
    objective="TileLang",
    authoring_scope="Write your TileLang kernels and Python launch code in this repository.",
    language_rule=(
        "- Implement all GPU computation in your own TileLang kernels using\n"
        "  `@tilelang.jit` or `T.prim_func`. Python may allocate outputs and launch\n"
        "  the generated kernels. Do not call library kernels or the baseline.\n"
        "  Complete compilation and tuning before CUDA Graph capture and timing."
    ),
)

_TIRX = LanguageProfile(
    name="tirx",
    title="TIRx-lite",
    objective="TIRx-lite",
    authoring_scope=(
        "All core logic must be\n  written by you inside this repository."
    ),
    language_rule=(
        "- Every GPU kernel that runs must be authored by you in tirx-lite\n"
        "  (`tirx_kernels.tirx_lite`) and compiled through the TIRx pipeline.\n"
        "  PTX-level instructions are spelled through `txl.ptx`/`txl.cuda`/`txl.idioms`\n"
        "  inside tirx-lite.\n"
        "  Other kernel-authoring languages such as CUDA C++, Triton, or CuTe-DSL are\n"
        "  not allowed for production computation."
    ),
    intro="""
## Learn the toolchain first

This container has no network access. The `kda:tirx` image includes the
TIRx-lite authoring guide at `/opt/tirx/tirx_kernels/tirx_lite/README.md`
and a runnable example at `/opt/tirx/check.py`.
Write the kernel in `solution/`.

- Import `tirx_kernels.tirx_lite as txl` and `tvm_tirx`. Use `@txl.kernel()`
  with live annotations. Pass a target to `kernel.compile(target=target)`.
  Match the GPU in `AGENTS.md` (`sm_100a` for B200/GB200, `sm_103a` for B300/GB300).
- Run `python /opt/tirx/check.py` locally to check both targets without a GPU.
  Run `gpu-run -- python /opt/tirx/check.py --gpu` to check execution on the worker.
- Use `tirx_harness.numsim` for CPU simulation and
  `tirx_harness.numsim.checkers` for `synccheck` and `racecheck`. NumSim
  compiles Rust artifacts on first use from the vendored crates.
- Use `tirx_harness.dump_kernel` to inspect the generated CUDA, PTX and SASS.
""",
)

LANGUAGES = MappingProxyType(
    {lang.name: lang for lang in (_CUTE, _CUDA, _TRITON, _TILELANG, _TIRX)}
)


def get_language(name: str) -> LanguageProfile:
    try:
        return LANGUAGES[name]
    except KeyError as exc:
        raise ValueError(f"unknown language: {name}") from exc
