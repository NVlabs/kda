# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flame chase, offline -- the pinned humanize's flame_chase, its chasers granted no network.

    hmz run -f ./workflows/flame_chase_offline -a first_chaser=claude/claude-opus-5:max \
        -a second_chaser=codex/gpt-6.1-sol:max -p budget.duration=24h "the task"

The flow is humanize's own `flame_chase`, unchanged: two agents take turns on the same task,
each turn a fresh session with the plain task and no time limit, so the two share nothing but
the repository; a turn that fails passes to the other chaser. The budget ends it. Unlike
flame_chase_timed_offline, a turn runs until its chaser ends it.

What differs is the chasers' permission, `network=False`, as in ralph_loop_offline.
"""

import asyncio

from hmz.flows import (
    Agent,
    AgentCollection,
    EnvCollection,
    FlowContext,
    FlowParams,
    HarnessError,
    LocalEnv,
    Permission,
    flow,
)

FAILED = 3
PAUSE = 5.0


class Chaser(Agent):
    """An agent that reaches nothing online but its model API."""

    _permission = Permission(network=False)


class Agents(AgentCollection):
    """The two that take turns, first the one and then the other."""

    first_chaser: Chaser
    second_chaser: Chaser


class Envs(EnvCollection):
    """Where both work: the workspace the run was started in."""

    workspace: LocalEnv


@flow(agents=Agents, envs=Envs, params=FlowParams, resumable=True)
async def flame_chase_offline(
    task: str, *, agents: Agents, envs: Envs, params: FlowParams, ctx: FlowContext
) -> None:
    """Two agents take turns on the same task until the budget is spent, offline."""
    state = ctx.state
    assert state is not None  # a resumable flow is always handed its state
    chasers = (agents["first_chaser"], agents["second_chaser"])
    # FlowState promises [] and `in`, not .get
    at = (state["turn"] if "turn" in state else 0) % len(chasers)  # noqa: SIM401
    failed = 0
    while True:
        chaser = chasers[at]
        session = await chaser.spawn()
        try:
            await chaser.run(task, session=session, env=envs["workspace"])
        except HarnessError:
            failed += 1
            if failed >= FAILED:
                raise
        else:
            failed = 0
        at = (at + 1) % len(chasers)
        state["turn"] = at
        if at == 0:
            # FlowState promises [] and `in`, not .get
            state["rounds"] = (state["rounds"] if "rounds" in state else 0) + 1  # noqa: SIM401
        await asyncio.sleep(PAUSE)
