# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Goal, offline -- the pinned humanize's goal, its agent granted no network.

    hmz run -f ./workflows/goal_offline -a worker=claude/claude-opus-5-5:max -p budget.duration=24h "the task"

The flow is humanize's own `goal`, unchanged: one turn, `/goal <task>`, in one session, so the
model keeps working until it says the goal is met, or the budget is spent. Only a harness with a
goal command of its own can take it. It may end well before the budget does.

What differs is the agent's permission, `network=False`, as in ralph_loop_offline: every turn is
fenced so that the CLI reaches the network only through humanize's proxy to its model API, and
the CLI's own web tools are withheld.
"""

from hmz.flows import (
    Agent,
    AgentCollection,
    EnvCollection,
    FlowContext,
    FlowParams,
    GoalCommandAgentMixin,
    LocalEnv,
    Permission,
    flow,
)


class Worker(Agent, GoalCommandAgentMixin):
    """An agent whose harness takes `/goal`, reaching nothing online but its model API."""

    _permission = Permission(network=False)


class Agents(AgentCollection):
    """The one agent that pursues the goal."""

    worker: Worker


class Envs(EnvCollection):
    """Where it works: the workspace the run was started in."""

    workspace: LocalEnv


@flow(agents=Agents, envs=Envs, params=FlowParams)
async def goal_offline(
    task: str, *, agents: Agents, envs: Envs, params: FlowParams, ctx: FlowContext
) -> None:
    """The task set once as the agent's own goal, offline."""
    worker = agents["worker"]
    session = await worker.spawn()
    await worker.run(f"/goal {task}", session=session, env=envs["workspace"])
