# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task review -- an independent reviewer checks packaged kernel tasks before agents run on them.

The per-task review after the batch stage of `../engine_to_kernel/README.md`, as a program: each task gets a fresh
session of a reviewer that is not the model that packaged it, three answers (workload, fit with the engine, precision
gate) with evidence, and at most two rounds. A task the reviewer could not review, or answered incompletely, never
counts as passed.

    hmz exec -f "$EDA/workflows/task_review" -a reviewer=codex/<model>:high \\
        -p budget.duration=PT1H,tasks=tasks/a,tasks/b,packager=<model that packaged>,snapshot=snapshot.json ""

The packager fixes what round 1 found, notes what it did in a file, and runs round 2 on the tasks that did not pass:

    ... -p round=2,previous=review/round1.json,notes=FIXES.md ""

Each round writes <out>/round<N>.json and <out>/round<N>.md; after round 2 every open answer goes to the human.
"""

from __future__ import annotations

import asyncio
import json
from typing import Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    BudgetExceeded,
    EnvCollection,
    EnvFileNotFound,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    HarnessError,
    LocalEnv,
    Permission,
    ShellEnvMixin,
    flow,
)
from pydantic import BaseModel, Field

# Read-only by its skill and prompt, not by an OS fence: a fence that cannot be put up leaves a reviewer that cannot
# read (daily_meeting explains the same choice).
UNFENCED = Permission(preset="danger-full-access")
QUESTIONS = {
    1: "Do the timed rows cover the real workload and its hyperparameters?",
    2: "Does the call the judge times run as is at the patch point?",
    3: "Does the gate pass correct kernels and stop wrong ones?",
}


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    """The directory the run was started in: where the tasks, the protocol and the snapshot are."""


class Reviewer(Agent):
    """Reviews one task in a fresh session; writes only under the scratch folder (by its skill and prompt)."""

    _skills = ("task-review",)
    _permission = UNFENCED


class Agents(AgentCollection):
    reviewer: Reviewer


class Envs(EnvCollection):
    workspace: Workspace


class Answer(BaseModel):
    model_config = {"extra": "forbid"}

    question: int = Field(ge=1, le=3, description="1 workload, 2 fit with the engine, 3 precision gate")
    verdict: Literal["pass", "fix", "human"]
    evidence: str = Field(min_length=1, description="file:line, or a recomputed number and how it was computed")
    fix: str = Field(default="", description="for fix: the smallest change; for human: the decision needed")


class TaskReview(BaseModel):
    model_config = {"extra": "forbid"}

    could_not_review: str = Field(default="", description="why the task could not be reviewed; empty otherwise")
    answers: list[Answer] = Field(default_factory=list, description="exactly one answer to each of the 3 questions")


class Params(FlowParams):
    tasks: str = ""
    """Comma-separated task folders, relative to the workspace (round 2: default, those round 1 did not pass)."""
    protocol: str = "PROTOCOL.md"
    """The deployment's protocol (recipe, traffic, objectives, hyperparameter values)."""
    snapshot: str = ""
    """The traffic snapshot the rows were chosen from."""
    sources: str = ""
    """Comma-separated other files the reviewer reads: the task contract, TASKS.md, logs not named in the records."""
    packager: str = ""
    """The model that packaged the tasks (`harness/model:effort` or just the model). The reviewer must differ."""
    same_model_ok: bool = False
    """Allow a reviewer on the packager's model (no other model available); the review says so."""
    out: str = "review"
    """Where round<N>.json, round<N>.md and the reviewer's scratch/ go."""
    round: int = Field(default=1, ge=1, le=2)
    """1, or 2 after the packager's fixes: the last round; what is still open then goes to the human."""
    previous: str = ""
    """Round 2: round 1's round1.json."""
    notes: str = ""
    """Round 2: the packager's notes on what it fixed and which checks it reran."""


REVIEW = """You review one kernel task before kernel-writing agents run on it; you did not package it. Task folder: \
{task}. Read the task (card, rows, baseline, reference, checker, wiring) and its engine-side record, the protocol \
{protocol}, the snapshot {snapshot}, and: {sources}. Follow your task-review skill and answer its three questions \
for this task, each exactly once, with evidence. Change nothing; write scratch files only under {scratch}. {prior}"""

PRIOR = """This is round 2, the last. Round 1's answers for this task were:
{answers}
The packager's notes on what it fixed: {notes}. Check the fixes against the files as they are now."""


def _model(spec: str) -> str:
    """`claude/claude-opus-5-5:xhigh` -> `claude-opus-5-5`."""
    return spec.strip().rsplit("/", 1)[-1].split(":", 1)[0].strip().lower()


def _complete(review: TaskReview) -> str:
    """Why a review is not a complete set of answers; empty when it is."""
    got = sorted(a.question for a in review.answers)
    if got != [1, 2, 3]:
        return f"answered questions {got}, not [1, 2, 3] once each"
    if any(not a.evidence.strip() for a in review.answers):
        return "an answer without evidence"
    return ""


def _unreviewed(why: str) -> list[dict]:
    return [{"question": q, "verdict": "human", "evidence": f"not reviewed: {why}", "fix": ""} for q in QUESTIONS]


async def _review_one(reviewer: Reviewer, prompt: str, env: Workspace) -> list[dict]:
    """A fresh session per try; two tries for a complete set of answers. An incomplete one is never a pass."""
    why = ""
    for _ in range(2):
        try:
            session = await reviewer.spawn()
            found: TaskReview = await reviewer.run(prompt + (f"\n\nYour last answer was rejected: {why}." if why else ""),
                                                   session=session, env=env, output_schema=TaskReview)
        except BudgetExceeded:
            raise
        except HarnessError as error:
            why = " ".join(f"{type(error).__name__}: {error}".split())[:300]
            continue
        if found.could_not_review.strip():
            return _unreviewed(found.could_not_review.strip())
        why = _complete(found)
        if not why:
            return [a.model_dump() for a in sorted(found.answers, key=lambda a: a.question)]
    return _unreviewed(why)


def _table(results: dict[str, list[dict]], header: str) -> str:
    def cell(text: str) -> str:
        return " ".join(str(text).split()).replace("|", "\\|")

    lines = [header, "", "| task | question | verdict | evidence | fix or decision |", "|---|---|---|---|---|"]
    for task, answers in results.items():
        for a in answers:
            lines.append(f"| {task} | {a['question']} | {a['verdict']} | {cell(a['evidence'])} | {cell(a['fix'])} |")
    return "\n".join(lines) + "\n"


@flow(agents=Agents, envs=Envs, params=Params, name="task_review")
async def task_review(task: str, *, agents: Agents, envs: Envs, params: Params, ctx: FlowContext) -> str:
    """Review each task in a fresh session; write the round's answers; say what is open."""
    ws, reviewer, out = envs["workspace"], agents["reviewer"], params.out.rstrip("/")
    packager = _model(params.packager)
    same = bool(packager) and packager == _model(reviewer.model)
    if same and not params.same_model_ok:
        raise ValueError(f"the reviewer runs {reviewer.model}, the model that packaged the tasks: pick another "
                         "-a reviewer=..., or set same_model_ok=true where no other model is available")
    previous: dict[str, list[dict]] = {}
    if params.round == 2:
        try:
            previous = json.loads((await ws.read(params.previous)).decode())["tasks"]
        except (EnvFileNotFound, KeyError, ValueError) as error:
            raise ValueError(f"round 2 needs previous=<round 1's round1.json> ({error})") from error
    tasks = [t.strip().rstrip("/") for t in params.tasks.split(",") if t.strip()]
    if not tasks and params.round == 2:
        tasks = [t for t, answers in previous.items() if any(a["verdict"] != "pass" for a in answers)]
    if not tasks:
        raise ValueError("no task to review: set tasks=<folder>,<folder>")
    await ws.exec(["mkdir", "-p", f"{out}/scratch"])
    sources = ", ".join(s.strip() for s in params.sources.split(",") if s.strip()) or "nothing else"

    def prompt(t: str) -> str:
        prior = ""
        if params.round == 2:
            prior = PRIOR.format(answers=json.dumps(previous.get(t, []), ensure_ascii=False, indent=1),
                                 notes=params.notes or "none given")
        return REVIEW.format(task=t, protocol=params.protocol, snapshot=params.snapshot or "(not given)",
                             sources=sources, scratch=f"{out}/scratch/{t.replace('/', '_')}/", prior=prior)

    answers = await asyncio.gather(*(_review_one(reviewer, prompt(t), ws) for t in tasks))
    results = dict(zip(tasks, answers, strict=True))
    if params.round == 2:  # the last round: whatever is not a pass goes to the human
        for rows in results.values():
            for a in rows:
                if a["verdict"] == "fix":
                    a["verdict"], a["fix"] = "human", f"still open after round 2: {a['fix']}"
    record = {"round": params.round, "reviewer": reviewer.model, "packager": params.packager or "(not given)",
              "same_model": same, "questions": QUESTIONS, "tasks": results}
    await ws.write(f"{out}/round{params.round}.json", json.dumps(record, ensure_ascii=False, indent=1).encode())
    head = (f"# Task review, round {params.round}\n\nReviewer: {reviewer.model}; packager: "
            f"{params.packager or '(not given)'}{' (same model, allowed)' if same else ''}.")
    await ws.write(f"{out}/round{params.round}.md", _table(results, head).encode())
    count = {v: sum(a["verdict"] == v for rows in results.values() for a in rows) for v in ("pass", "fix", "human")}
    open_tasks = [t for t, rows in results.items() if any(a["verdict"] != "pass" for a in rows)]
    return (f"{out}/round{params.round}.md: {len(tasks)} tasks, {count['pass']} pass, {count['fix']} fix, "
            f"{count['human']} human; open: {', '.join(open_tasks) or 'none'}")
