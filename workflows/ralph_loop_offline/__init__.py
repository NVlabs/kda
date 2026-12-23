# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ralph loop, offline -- the pinned humanize's ralph_loop, its agent granted no network.

    hmz run -f ./workflows/ralph_loop_offline -a agent=claude/claude-opus-5:high -p budget.cost=5 "the task"

The flow is humanize's own `ralph_loop`, unchanged: the task again and again, a fresh session
every round, so nothing carries over but the repository. A turn that fails counts as one
answered with nothing. It stops after three rounds in a row answered with nothing, or when the
budget is spent -- the turn that finds it spent raises the budget's `BudgetExceeded` -- and
`--resume` carries on counting rounds. One addition: `first_turn_note`, when given, is added to
the run's first round alone (say, what a starting solution has been judged on).

What differs is the agent's permission, `network=False`: humanize fences every turn so that the
CLI and everything it starts reach the network only through humanize's proxy, which passes the
CLI's model API and sign-in hosts and nothing else, and it withholds the CLI's own web tools
(Claude's WebSearch and WebFetch, Codex's web search and apps), which run on the model vendor's
side of that one open host. A machine that cannot hold the fence refuses the turn rather than
running it online.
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
from pydantic import Field

STALLED = 3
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


class Params(FlowParams):
    """A note for the first round."""

    first_turn_note: str = Field(
        "", description="Added to the task of the run's first round alone."
    )


@flow(agents=Agents, envs=Envs, params=Params, resumable=True)
async def ralph_loop_offline(
    task: str, *, agents: Agents, envs: Envs, params: Params, ctx: FlowContext
) -> None:
    """The task again and again, a fresh offline session every round."""
    state = ctx.state
    assert state is not None  # a resumable flow is always handed its state
    agent = agents["agent"]
    stalled = 0
    while True:
        # FlowState promises [] and `in`, not .get
        state["rounds"] = rounds = (state["rounds"] if "rounds" in state else 0) + 1  # noqa: SIM401
        print(f"round {rounds}")
        session = await agent.spawn()
        prompt = task
        if params.first_turn_note and rounds == 1:
            prompt += f"\n\n{params.first_turn_note}"
        try:
            answered = await agent.run(prompt, session=session, env=envs["workspace"])
        except HarnessError as error:
            print(f"round {rounds} failed: {error}")
            answered = ""
        stalled = 0 if answered else stalled + 1
        if stalled >= STALLED:
            print(f"stopping: {stalled} rounds in a row answered with nothing")
            return
        await asyncio.sleep(PAUSE)
