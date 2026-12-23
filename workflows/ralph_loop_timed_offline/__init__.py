# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ralph loop, offline and timed -- ralph_loop_offline with a time limit on each round.

    hmz run -f ./workflows/ralph_loop_timed_offline -a agent=claude/claude-opus-5:max \
        -p budget.duration=8h -p turn_hours=1 "the task"

The flow is ralph_loop_offline (the pinned humanize's ralph_loop, its agent granted no
network, and its `first_turn_note`), with one addition: each round's turn runs under a budget
of its own, `turn_hours` long and not graceful, so humanize cuts off a round still running
then. A round cut off keeps what it changed in the workspace and counts as a round that
worked, not as one answered with nothing; the next round starts. The run's own budget still
ends the run.
"""

import asyncio
import datetime

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    DurationExceeded,
    EnvCollection,
    FlowContext,
    FlowParams,
    HarnessError,
    LocalEnv,
    Permission,
    flow,
)
from pydantic import Field

STALLED = 10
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
    """A note for the first round, and how long a round may run."""

    first_turn_note: str = Field(
        "", description="Added to the task of the run's first round alone."
    )
    turn_hours: float = Field(
        1.0, gt=0, description="Hours a round may run before it is cut off."
    )


@flow(agents=Agents, envs=Envs, params=Params, resumable=True)
async def ralph_loop_timed_offline(
    task: str, *, agents: Agents, envs: Envs, params: Params, ctx: FlowContext
) -> None:
    """The task again and again, a fresh offline session every round, each round timed."""
    state = ctx.state
    assert state is not None  # a resumable flow is always handed its state
    agent = agents["agent"]
    limit = Budget(duration=datetime.timedelta(hours=params.turn_hours), graceful=False)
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
            answered = await agent.run(
                prompt, session=session, env=envs["workspace"], budget=limit
            )
        except HarnessError as error:
            print(f"round {rounds} failed: {error}")
            answered = ""
        except DurationExceeded as cut:
            if not cut.own:
                raise  # the run's own budget is spent, which ends the run
            print(f"round {rounds} cut off after {params.turn_hours:g} hours")
            answered = "cut off"  # its work kept: a round that worked
        stalled = 0 if answered else stalled + 1
        if stalled >= STALLED:
            print(f"stopping: {stalled} rounds in a row answered with nothing")
            return
        await asyncio.sleep(PAUSE)
