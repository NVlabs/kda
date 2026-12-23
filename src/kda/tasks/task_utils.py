# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from kda.skills import agents_section
from kda.tasks.languages import get_language
from kda.tasks.loader import resolve_task
from kda.tasks.spec import LanguageProfile, TaskSpec
from kda.tasks.workspace import stage_task_workspace


@dataclass(frozen=True)
class Task:
    spec: TaskSpec
    language: LanguageProfile

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def task_dir(self) -> Path:
        return self.spec.task_dir

    @property
    def runtime_image(self) -> str:
        return self.spec.runtime_image(self.language.name)

    @property
    def agent_image(self) -> str:
        return self.spec.agent_image(self.language.name)

    @classmethod
    def load(
        cls,
        ref: str | Path,
        language: str = "cuda",
        *,
        tasks_dirs: Sequence[Path | str] = (),
    ) -> Self:
        spec = resolve_task(ref, tasks_dirs=tasks_dirs)
        profile = get_language(language)
        if not spec.supports_language(language):
            raise ValueError(
                f"task {spec.name!r} does not support language {language!r}"
            )
        return cls(spec=spec, language=profile)

    def setup(self, work_dir: Path, skills: Iterable[str] = ()) -> None:
        # TASK.md says what the task is, rendered with the selected language's
        # {language.*} fragments; how to work (environment, GPU jobs, benchmark
        # and record policy) is the workspace's one repo/AGENTS.md, which also
        # says what each of the cell's skills is for.
        work_dir.mkdir(parents=True, exist_ok=True)
        text = (self.task_dir / "TASK.md").read_text(encoding="utf-8")
        (work_dir / "TASK.md").write_text(
            text.format_map({"language": self.language}), encoding="utf-8"
        )
        stage_task_workspace(self.spec, work_dir, agents_section(skills))
