# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flame chase, offline and timed -- flame_chase_offline with a time limit on each turn.

    hmz run -f ./workflows/flame_chase_timed_offline -a first_chaser=claude/claude-opus-5:max \
        -a second_chaser=codex/gpt-6.1-sol:max -p budget.duration=8h -p turn_hours=1 "the task"

The flow is flame_chase_offline (the pinned humanize's flame_chase, its chasers granted no
network), with one addition: each turn runs under a budget of its own, `turn_hours` long and
not graceful, so humanize cuts off a turn still running then. A turn cut off keeps what it
changed in the workspace and is an ordinary turn: the other chaser takes the next one. The
run's own budget still ends the run.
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


class Params(FlowParams):
    """How long a turn may run."""

    turn_hours: float = Field(
        1.0, gt=0, description="Hours a turn may run before it is cut off."
    )


@flow(agents=Agents, envs=Envs, params=Params, resumable=True)
async def flame_chase_timed_offline(
    task: str, *, agents: Agents, envs: Envs, params: Params, ctx: FlowContext
) -> None:
    """Two agents take timed turns on the same task until the budget is spent, offline."""
    state = ctx.state
    assert state is not None  # a resumable flow is always handed its state
    chasers = (agents["first_chaser"], agents["second_chaser"])
    limit = Budget(duration=datetime.timedelta(hours=params.turn_hours), graceful=False)
    # FlowState promises [] and `in`, not .get
    at = (state["turn"] if "turn" in state else 0) % len(chasers)  # noqa: SIM401
    failed = 0
    while True:
        chaser = chasers[at]
        session = await chaser.spawn()
        try:
            await chaser.run(task, session=session, env=envs["workspace"], budget=limit)
        except HarnessError:
            failed += 1
            if failed >= FAILED:
                raise
        except DurationExceeded as cut:
            if not cut.own:
                raise  # the run's own budget is spent, which ends the run
            failed = 0  # cut off at the turn's limit, its work kept: an ordinary turn
        else:
            failed = 0
        at = (at + 1) % len(chasers)
        state["turn"] = at
        if at == 0:
            # FlowState promises [] and `in`, not .get
            state["rounds"] = (state["rounds"] if "rounds" in state else 0) + 1  # noqa: SIM401
        await asyncio.sleep(PAUSE)
