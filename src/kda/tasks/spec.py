# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from kda.harness.size_policy import SizePolicy

KDA_RUNTIME_IMAGE = "kda"

SUPPORTED_SCHEMA_VERSION = 1
VALID_RUNNERS = ("script", "trace")
VALID_LANGUAGES = ("cute", "cuda", "triton", "tilelang", "tirx")
VALID_SCORING_MODES = ("size_policy", "hidden")
BUILTIN_JUDGE_ONLY_PATTERNS = (
    "TASK.md",
    "holdout.py",
    "*_holdout.py",
    "*.hidden.jsonl",
)


@dataclass(frozen=True)
class LanguageProfile:
    """Kernel-language text substituted into a task's TASK.md.

    The document references the fields as ``{language.<field>}`` placeholders;
    a document without placeholders renders unchanged.
    """

    name: str
    # The title suffix, the objective phrase, the sentence after "as
    # self-contained as possible.", and the language's rule bullet.
    title: str
    objective: str
    authoring_scope: str
    language_rule: str
    # Optional: a section after the objective, for what a language's toolchain
    # needs the agent to know first.
    intro: str = ""


@dataclass(frozen=True)
class RuntimeSpec:
    """Declarative container runtime specification loaded from ``task.toml``."""

    default_image: str = KDA_RUNTIME_IMAGE
    language_images: Mapping[str, str] = MappingProxyType({})
    agent_image: str | None = None
    cpu: int = 4
    memory_mb: int = 16384

    def image_for(self, language: str) -> str:
        return self.language_images.get(language, self.default_image)

    def agent_image_for(self, language: str) -> str:
        if self.agent_image in (None, "self"):
            return self.image_for(language)
        return self.agent_image


@dataclass(frozen=True)
class EvalSpec:
    """Declarative evaluation contract loaded from ``task.toml``."""

    runner: Literal["script", "trace"]
    entry: str
    prewarm: bool = False
    prewarm_timeout_s: int = 1800
    timeout_s: int = 1800


@dataclass(frozen=True)
class ScoringSpec:
    """How a task's speed is ranked, loaded from ``task.toml``'s ``[scoring]``.

    ``size_policy`` ranks by the large geomean; ``hidden`` by the hidden score
    over the judge-only rows, whose judge run should finish in ``time_budget_s``.
    """

    mode: Literal["size_policy", "hidden"] = "size_policy"
    time_budget_s: int = 600


@dataclass(frozen=True)
class WorkspaceSpec:
    """Declarative workspace staging hints loaded from ``task.toml``."""

    baseline: str = "baseline.py"
    judge_only: tuple[str, ...] = ()
    # A solution file that meets the gate when the baseline (stock) does not; the
    # self-check judges it in the baseline's place. Never staged to the agent.
    correct_reference: str | None = None


@dataclass(frozen=True)
class TaskSpec:
    """Declarative self-contained task specification loaded from ``task.toml``."""

    name: str
    pack: str
    definition: str
    task_dir: Path
    languages: tuple[str, ...]
    gpu_count: int
    datasets: tuple[str, ...]
    runtime: RuntimeSpec
    eval: EvalSpec
    size_policy: SizePolicy
    workspace: WorkspaceSpec = WorkspaceSpec()
    scoring: ScoringSpec = ScoringSpec()
    # Datasets only the judge mounts, such as the inputs only judge-only rows read.
    judge_datasets: tuple[str, ...] = ()

    @property
    def all_datasets(self) -> tuple[str, ...]:
        return self.datasets + self.judge_datasets

    def supports_language(self, language: str) -> bool:
        return language in self.languages

    def runtime_image(self, language: str) -> str:
        if not self.supports_language(language):
            raise ValueError(
                f"task {self.name!r} does not support language {language!r}"
            )
        return self.runtime.image_for(language)

    def agent_image(self, language: str) -> str:
        if not self.supports_language(language):
            raise ValueError(
                f"task {self.name!r} does not support language {language!r}"
            )
        return self.runtime.agent_image_for(language)

    def manifest_path(self, dataset_name: str) -> Path:
        """Resolve the manifest JSON inside ``task_dir`` for a declared dataset."""
        if dataset_name not in self.all_datasets:
            raise ValueError(
                f"task {self.name!r} does not declare dataset {dataset_name!r}"
            )
        multi = self.task_dir / "manifests" / f"{dataset_name}.json"
        single = self.task_dir / "manifest.json"
        if multi.is_file():
            return multi
        if single.is_file():
            return single
        raise FileNotFoundError(
            f"task {self.name!r} declares dataset {dataset_name!r} but has no "
            f"manifest.json or manifests/{dataset_name}.json"
        )


def build_eval_argv(
    task: TaskSpec,
    *,
    python: str,
    resources_root: str,
    candidate_path: str | None = None,
    prewarm: bool = False,
    fast: bool = False,
) -> list[str]:
    """Return exact argv to execute a task's eval or prewarm inside any executor."""
    if prewarm and fast:
        raise ValueError("prewarm and fast cannot both be True")
    root = resources_root.rstrip("/")
    entry = f"{root}/task/{task.eval.entry}"
    if task.eval.runner == "trace":
        # -P: the cwd is the candidate's, and -m alone would import kda from it first.
        # (A script run by path has its own directory, not the cwd, on sys.path.)
        cmd = [python, "-P", "-u", "-m", "kda.harness.trace_judge", "--config", entry]
    elif task.eval.runner == "script":
        cmd = [python, "-u", entry]
    else:
        raise ValueError(f"unsupported eval runner: {task.eval.runner!r}")
    if prewarm:
        cmd.append("--prewarm")
    else:
        if candidate_path is None:
            raise ValueError("candidate_path is required unless prewarm=True")
        cmd.extend(["--candidate", candidate_path])
    if fast:
        cmd.append("--fast")
    return cmd
