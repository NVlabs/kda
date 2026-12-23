# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Continue loop, offline -- the pinned humanize's continue_loop, its agent granted no network.

    hmz run -f ./workflows/continue_loop_offline -a agent=claude/claude-opus-5-5:max -p budget.duration=24h "the task"

The flow is humanize's own `continue_loop`, unchanged: one session for the whole run, the task
sent once and then "continue" after every turn that answered (one that answered nothing, or
failed, is sent again), until the budget is spent. Unlike ralph_loop_offline, nothing is
cleared between turns: the session keeps its whole conversation. Three failed turns in a row
end it with the last failure.

What differs is the agent's permission, `network=False`, as in ralph_loop_offline.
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


class Looper(Agent):
    """An agent that reaches nothing online but its model API."""

    _permission = Permission(network=False)


class Agents(AgentCollection):
    """The one agent that takes every round."""

    agent: Looper


class Envs(EnvCollection):
    """Where it works: the workspace the run was started in."""

    workspace: LocalEnv


@flow(agents=Agents, envs=Envs, params=FlowParams, resumable=True)
async def continue_loop_offline(
    task: str, *, agents: Agents, envs: Envs, params: FlowParams, ctx: FlowContext
) -> None:
    """Send the task once, then keep nudging "continue" in the same session, offline."""
    state = ctx.state
    assert state is not None  # a resumable flow is always handed its state
    agent = agents["agent"]
    session = await agent.spawn()
    prompt = task
    failed = 0
    while True:
        # FlowState promises [] and `in`, not .get
        state["rounds"] = (state["rounds"] if "rounds" in state else 0) + 1  # noqa: SIM401
        try:
            answered = await agent.run(prompt, session=session, env=envs["workspace"])
        except HarnessError:
            failed += 1
            if failed >= FAILED:
                raise
            answered = ""
        else:
            failed = 0
        if answered:
            prompt = "continue"
        await asyncio.sleep(PAUSE)
