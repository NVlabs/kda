# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One engineer session per stage. Each review gets fresh context."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal

from hmz.flows import (
    Agent,
    AgentCollection,
    EnvCollection,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    LocalEnv,
    Permission,
    ShellEnvMixin,
    flow,
)
from pydantic import BaseModel, Field


class Engineer(Agent):
    """Runs the pilots, measures the engines, chooses and captures the tasks."""

    _permission = Permission(preset="danger-full-access")


class Reviewer(Agent):
    """Inspects local evidence without launching work or changing it."""

    _permission = Permission(preset="read-only", network=False)


class Agents(AgentCollection):
    engineer: Engineer
    reviewer: Reviewer


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    """A fresh directory for one campaign, including local copies of evidence."""


class Envs(EnvCollection):
    workspace: Workspace


class Params(FlowParams):
    after_review: str = ""
    """Resume after a previously passed review, such as review/pilot-1.json."""
    through: Literal["pilot", "scan", "batch"] = "batch"
    """Stop after the chosen reviewed handoff. Scan may end with the inventory alone."""
    repairs: int = Field(default=1, ge=0)
    """How many targeted corrections to allow per review in this invocation."""


class Verdict(BaseModel):
    model_config = {"extra": "forbid"}
    decision: Literal["pass", "fix", "blocked"]
    evidence: str = Field(min_length=1)
    action: str = Field(description="Minimal remedy for a concrete risk, empty on pass")


STAGES = {
    "pilot": (
        (
            "Use the supplied launcher or model entry point. Check access, scripts and output paths. "
            "Trace a small real sample per deployment with dumps off. Report actual execution, shapes, "
            "replay if used, gaps and collection limits. Leave ranking to Scan."
        ),
        "Does this trace cover the requested execution? Is further collection bounded?",
    ),
    "scan": (
        (
            "Start from approved PILOT.md. Reuse its traces. Inventory all kernels once (inventory.py for Kineto). Keep unknowns, phases, "
            "counts, coverage and timing denominators. Investigate sources and overlap where they affect "
            "selection or fusion. Explain material deferrals. "
        ),
        "Check coverage, time attribution and replaceable boundaries against the trace. ",
    ),
    "batch": (
        (
            "Start from approved SCAN.md. Capture only missing cases. Package each interface per kernel-task-contract. Link rows to sources, "
            "weights, bounds and call sites. Resolve deferred variants before freezing. "
            "For each output and state update, measure stock and permitted variants against an independent reference "
            "on real inputs (§5). Justify global and local limits including any slack above measured error. "
            "Check discrete rules and ties directly. Keep probes untimed. "
            "Run a known-correct baseline through the judge on every public and hidden row. Bind raw receipts to "
            "the package fingerprint (task_check.py for hidden KDA traces). Separate queue and execution time. "
            "Do not launch kernel development."
        ),
        (
            "Check promised coverage, replay, baseline and judge cost. Compare each limit with measurements and "
            "verifier behavior. Flag self-comparison alone, unsupported limits (including defaults, multipliers "
            "and floors), unexplained slack after zero error, aggregate checks hiding local errors and contradictory "
            "metrics. Could an incorrect shortcut pass or a correct implementation fail?"
        ),
    ),
}

CAPTURE = (
    (
        "Share a bounded capture across tasks. Check live and padded shapes, dispatch, metadata, aliasing and "
        "stock replay. Distinguish captured variants from those replayed. Plan weights, source isolation and "
        "byte quotas across processes. Stop before scaling."
    ),
    "Check sampled vs replayed variants, split independence and storage. Which gaps matter in Batch?",
)


@flow(agents=Agents, envs=Envs, params=Params, name="engine_to_kernel")
async def engine_to_kernel(
    task: str, *, agents: Agents, envs: Envs, params: Params, ctx: FlowContext
) -> str:
    """Profile, choose, capture. A failed review cannot authorize the next stage."""
    engineer, reviewer, ws = agents["engineer"], agents["reviewer"], envs["workspace"]
    if engineer.model == reviewer.model:
        raise ValueError("Choose an independent reviewer model")
    await ws.exec(["mkdir", "-p", "review"], check=True)
    files = (await ws.exec(["ls", "-1", "review"], check=True)).stdout.splitlines()
    latest = {phase: -1 for phase in STAGES}
    for filename in files:
        if m := re.fullmatch(r"(pilot|scan|batch)-([0-9]+)[.]json", filename):
            latest[m[1]] = max(latest[m[1]], int(m[2]))
    stages = list(STAGES)
    if params.after_review:
        match = re.fullmatch(r"review/(pilot|scan)-[0-9]+[.]json", params.after_review)
        if not match:
            raise ValueError("Expected review/pilot-N.json or review/scan-N.json")
        previous = match[1]
        approval = json.loads(await ws.read(params.after_review))
        prior = await ws.read(f"{previous.upper()}.md")
        if (
            params.after_review != f"review/{previous}-{latest[previous]}.json"
            or (previous == "scan" and approval.get("pilot_review") != latest["pilot"])
            or approval.get("decision") != "pass"
            or not approval.get("evidence", "").strip()
            or not prior.strip()
            or approval.get("reviewer") == approval.get("engineer")
            or not approval.get("reviewer")
            or not approval.get("engineer")
            or (previous == "scan" and approval.get("through") != "batch")
            or approval.get("note_sha256")
            != hashlib.sha256(prior.decode().strip().encode()).hexdigest()
        ):
            raise ValueError("Missing or stale approval for the previous phase")
        stages = stages[stages.index(previous) + 1 :]
        if params.through not in stages:
            raise ValueError("Choose a phase after the recorded review")
        task += f" Resume after the approved {previous} in {params.after_review}. Reuse existing evidence."
    for phase in stages:
        session = await engineer.spawn()
        try:
            await _handoff(task, phase, params, engineer, reviewer, ws, session, latest)
        except BaseException:
            await engineer.run(
                "Cleanup only. Release this campaign's resources. Leave unrelated resources alone. "
                "Record release or outstanding jobs in RELEASE.md. Do not change notes or launch jobs.",
                session=session,
                env=ws,
            )
            raise
        if phase == params.through:
            return f"Reviewed through {phase}. See {phase.upper()}.md and review/."
    raise ValueError("unknown phase")


async def _handoff(task, phase, params, engineer, reviewer, ws, session, latest):
    work, check = STAGES[phase]
    if phase == "scan":
        if params.through == "scan":
            work += "Stop at the inventory. Do not dump tensors."
            check += "No capture is requested."
        else:
            work += CAPTURE[0]
            check += CAPTURE[1]
    if phase == params.through:
        work += " Release all campaign resources before handoff and record what was released or unused."
        check += " Check evidence of resource release."
    note = f"{phase.upper()}.md"
    fix = ""
    for attempt in range(params.repairs + 1):
        latest[phase] += 1
        path = f"review/{phase}-{latest[phase]}.json"
        # An interrupted retry must also supersede an old pass with unchanged note bytes.
        await ws.write(path, b'{"decision":"pending"}')
        prompt = (
            f"Assignment: {task}\nRun through {params.through}. Current phase: {phase}. {work}\n"
            f"Write a short decision in {note} linking local evidence. Read only the relevant skill sections. "
            "Reuse results. Keep large logs in files. On repair, address only the finding. "
            "Record bounded jobs in the workspace. Reserve time for review. "
            "Release jobs if blocked. Never log secrets. No nested agents. Stop here for review. "
            + fix
        )
        await engineer.run(prompt, session=session, env=ws)
        body = (await ws.read(note)).decode().strip()
        if not body:
            raise ValueError(f"Empty evidence in {note}")
        ask = (
            f"Read-only independent review of {phase} through {params.through}. Assignment: {task}\n"
            f"Read {note} and check against local raw files. {check} "
            "No network, writes, subagents, jobs or GPU work. Cite files or a recomputation. "
            "Fix only material risks. Never invent quotas or thresholds. Block missing essential evidence. "
            "On repair recheck the finding and affected conclusions. " + fix
        )
        v: Verdict = await reviewer.run(
            ask, session=await reviewer.spawn(), env=ws, output_schema=Verdict
        )
        record = {
            "through": params.through,
            "note_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "engineer": engineer.model,
            "reviewer": reviewer.model,
            **v.model_dump(),
        }
        if phase == "scan":
            record["pilot_review"] = latest["pilot"]
        await ws.write(
            path,
            json.dumps(record, indent=2, ensure_ascii=False).encode(),
        )
        if v.decision == "pass" and v.evidence.strip():
            break
        fix = f"Review {v.decision}. {v.evidence} {v.action}"
        if v.decision == "blocked" or attempt == params.repairs:
            raise ValueError(f"{phase} cannot advance. {fix}")
