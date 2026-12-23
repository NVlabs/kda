# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The offline flows are humanize's own flows, their agents granted no network."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("hmz.flows", reason="needs the Humanize runtime from the KDA image")

from hmz.flows import Budget, OutputTokensExceeded
from hmz.runtime.flowing import harnessing
from hmz.sdk import faking

ROOT = Path(__file__).parents[2]
FLOWS = [
    "ralph_loop_offline",
    "goal_offline",
    "continue_loop_offline",
    "flame_chase_offline",
    "ralph_loop_timed_offline",
    "flame_chase_timed_offline",
]
#: A turn limit of half a second, in the hours the timed flows take it in.
CUT = 0.5 / 3600


def load_flow(name: str) -> ModuleType:
    path = ROOT / "workflows" / name / "__init__.py"
    spec = importlib.util.spec_from_file_location(f"_test_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_the_core_offline_flows_exist() -> None:
    found = sorted(p.name for p in (ROOT / "workflows").iterdir() if p.is_dir())
    assert found == sorted(FLOWS)


@pytest.mark.parametrize("name", FLOWS)
def test_each_flow_says_what_it_is_in_its_manifest(name: str) -> None:
    import tomllib

    said = tomllib.loads((ROOT / "workflows" / name / "hmz.toml").read_text())
    assert (said["format"], said["type"], said["id"]) == ("0", "flow", name)
    assert said["entries"] == {
        name: {"function": f"__init__:{name}", "name": said["name"]}
    }
    assert callable(getattr(load_flow(name), name))


@pytest.mark.parametrize("name", FLOWS)
def test_an_offline_flow_keeps_every_agent_off_the_network(name: str) -> None:
    offline = getattr(load_flow(name), name)
    roles = offline.describe().agents
    assert roles
    for role in roles:
        assert role.permission.network is False
        # What humanize makes of it: the CLI's web tools withheld, the network fenced.
        assert harnessing.searching(role.permission, tellable=True) is False
        fence = harnessing.fenced(
            role.permission,
            workdir="/workspace/repo",
            home="/workspace",
            profile=None,
            environ={},
        )
        assert not fence.online


def test_ralph_loop_offline_repeats_the_task_until_three_rounds_answer_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("ralph_loop_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    answers = iter(["done", "", "", "done", "", "", ""])
    prompts: list[str] = []

    def agent(prompt: str, *, output_schema, session) -> str:
        prompts.append(prompt)
        return next(answers)

    asyncio.run(
        faking.run_fake(flow.ralph_loop_offline, "task", agents={"agent": agent})
    )

    assert prompts == ["task"] * 7


def test_ralph_loop_offline_tells_the_first_round_alone_its_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("ralph_loop_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    prompts: list[str] = []

    def agent(prompt: str, *, output_schema, session) -> str:
        prompts.append(prompt)
        return ""

    asyncio.run(
        faking.run_fake(
            flow.ralph_loop_offline,
            "task",
            agents={"agent": agent},
            params={"first_turn_note": "It passed one shape, M 7552."},
        )
    )

    assert prompts == ["task\n\nIt passed one shape, M 7552.", "task", "task"]


def test_goal_offline_sets_the_task_once_as_the_goal() -> None:
    prompts: list[str] = []

    def worker(prompt: str, *, output_schema, session) -> str:
        prompts.append(prompt)
        return "done"

    asyncio.run(
        faking.run_fake(
            load_flow("goal_offline").goal_offline, "task", agents={"worker": worker}
        )
    )
    assert prompts == ["/goal task"]


def test_continue_loop_offline_says_continue_in_the_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("continue_loop_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    prompts: list[str] = []
    sessions: set[int] = set()

    def agent(prompt: str, *, output_schema, session) -> str:
        prompts.append(prompt)
        sessions.add(id(session))
        return "done"

    with pytest.raises(OutputTokensExceeded):
        asyncio.run(
            faking.run_fake(
                flow.continue_loop_offline,
                "task",
                agents={"agent": agent},
                budget=Budget(output_tokens=3),
            )
        )

    assert prompts[:3] == ["task", "continue", "continue"]
    assert len(sessions) == 1


def test_flame_chase_offline_alternates_fresh_sessions_on_the_plain_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("flame_chase_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    turns: list[tuple[str, str]] = []

    def chaser(name: str):
        def reply(prompt: str, *, output_schema, session) -> str:
            turns.append((name, prompt))
            return "done"

        return reply

    with pytest.raises(OutputTokensExceeded):
        asyncio.run(
            faking.run_fake(
                flow.flame_chase_offline,
                "task",
                agents={
                    "first_chaser": chaser("first"),
                    "second_chaser": chaser("second"),
                },
                budget=Budget(output_tokens=3),
            )
        )

    assert turns[:3] == [("first", "task"), ("second", "task"), ("first", "task")]


def test_ralph_loop_timed_offline_cuts_a_round_off_at_its_limit_and_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("ralph_loop_timed_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    prompts: list[str] = []

    async def agent(prompt: str, *, output_schema, session) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            await session.until_steered()  # works on until its limit cuts it off
        return ""

    asyncio.run(
        faking.run_fake(
            flow.ralph_loop_timed_offline,
            "task",
            agents={"agent": agent},
            params={"first_turn_note": "note", "turn_hours": CUT},
        )
    )

    # A timed-out round keeps its work. The ten empty rounds start after that cut.
    assert prompts == ["task\n\nnote"] + ["task"] * 10


def test_flame_chase_timed_offline_cuts_a_turn_off_at_its_limit_and_passes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flow = load_flow("flame_chase_timed_offline")
    monkeypatch.setattr(flow, "PAUSE", 0)
    turns: list[str] = []

    def chaser(name: str):
        async def reply(prompt: str, *, output_schema, session) -> str:
            turns.append(name)
            if len(turns) <= flow.FAILED:
                await session.until_steered()  # works on until its limit cuts it off
            return "done"

        return reply

    with pytest.raises(OutputTokensExceeded):
        asyncio.run(
            faking.run_fake(
                flow.flame_chase_timed_offline,
                "task",
                agents={
                    "first_chaser": chaser("first"),
                    "second_chaser": chaser("second"),
                },
                params={"turn_hours": CUT},
                budget=Budget(output_tokens=3),
            )
        )

    # As many turns cut off in a row as would end the chase had they failed, and it goes on.
    assert turns[:5] == ["first", "second", "first", "second", "first"]
