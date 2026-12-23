# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the hmz handoffs on local evidence with fake harnesses."""

import json
import sys
from pathlib import Path

import pytest
from hmz.runtime.flowing.environments import local_env
from hmz.runtime.flowing.fakes import FakeAgentDriver, run_fake

sys.path[:0] = [str(Path(__file__).parents[1])]
import engine_to_kernel as e2k


async def execute(path, decisions, **params):
    queue = iter(decisions)

    def build(prompt, **_):
        if prompt.startswith("Cleanup only."):
            (path / "RELEASE.md").write_text("Released on failure")
            return "Cleaned up"
        stage = prompt.split("Current phase: ")[1].split(".")[0]
        if stage == params.get("through", "batch"):
            assert "Release all campaign resources" in prompt
        if stage == "batch":
            assert "task_check.py" in prompt and "known-correct baseline" in prompt
            assert (
                "independent reference" in prompt
                and "global and local limits" in prompt
            )
        if stage == "scan":
            inventory_only = params.get("through") == "scan"
            assert ("Do not dump tensors" in prompt) == inventory_only
            assert (e2k.CAPTURE[0] in prompt) != inventory_only
        if "Review fix" in prompt:
            assert "fix the source" in prompt
        (path / f"{stage.upper()}.md").write_text("A measurement.")
        return "Done"

    def review(prompt, **_):
        assert "No network" in prompt
        if "review of scan" in prompt:
            inventory_only = params.get("through") == "scan"
            assert ("No capture is requested" in prompt) == inventory_only
            assert (e2k.CAPTURE[1] in prompt) != inventory_only
        if "review of batch" in prompt:
            assert "incorrect shortcut" in prompt and "judge cost" in prompt
            assert "self-comparison" in prompt and "unsupported limits" in prompt
        vote = next(queue)
        return json.dumps(
            {
                "decision": vote,
                "evidence": "sample:1",
                "action": "" if vote == "pass" else "fix the source",
            }
        )

    agents = {
        "engineer": FakeAgentDriver("codex", reply=build, model="builder"),
        "reviewer": FakeAgentDriver("claude", reply=review, model="reader"),
    }
    result = await run_fake(
        e2k.engine_to_kernel,
        "profile",
        agents=agents,
        local=local_env(path),
        params=params,
    )
    phases = []
    for session in agents["engineer"].sessions:
        stages = {prompt.split("Current phase: ")[1].split(".")[0] for prompt in session.prompts}
        assert len(stages) == 1
        phases.extend(stages)
    assert len(phases) == len(set(phases))
    return result


@pytest.mark.asyncio
async def test_correction_then_delivery(tmp_path):
    assert "BATCH" in await execute(tmp_path, ["fix", "pass", "pass", "pass"])
    assert len(list((tmp_path / "review").glob("*.json"))) == 4
    assert e2k.Reviewer._permission.preset == "read-only"
    assert not e2k.Reviewer._permission.network


@pytest.mark.asyncio
async def test_scan_can_end(tmp_path):
    assert "SCAN" in await execute(tmp_path, ["pass", "pass"], through="scan")
    assert not (tmp_path / "BATCH.md").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("votes", [["blocked"], ["fix", "fix"]])
async def test_failed_gate_stops_collection(tmp_path, votes):
    with pytest.raises(ValueError, match="cannot advance"):
        await execute(tmp_path, votes)
    assert not (tmp_path / "SCAN.md").exists()
    assert (tmp_path / "RELEASE.md").exists()


@pytest.mark.asyncio
async def test_resume_only_after_approved_content(tmp_path):
    await execute(tmp_path, ["pass"], through="pilot")
    digest = (tmp_path / "review/pilot-0.json").read_bytes()
    assert "BATCH" in await execute(
        tmp_path, ["pass", "pass"], after_review="review/pilot-0.json"
    )
    assert (tmp_path / "review/pilot-0.json").read_bytes() == digest
    (tmp_path / "PILOT.md").write_text("A different recipe")
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, [], after_review="review/pilot-0.json")


@pytest.mark.asyncio
async def test_inventory_cannot_authorize_dump(tmp_path):
    await execute(tmp_path, ["pass", "pass"], through="scan")
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, [], after_review="review/scan-0.json")


@pytest.mark.asyncio
async def test_later_failure_supersedes_pass_even_with_identical_notes(tmp_path):
    with pytest.raises(ValueError, match="batch cannot advance"):
        await execute(tmp_path, ["pass", "fix", "pass", "fix", "fix"])
    old = tmp_path / "review/scan-1.json"
    assert json.loads(old.read_text())["decision"] == "pass"
    with pytest.raises(ValueError, match="scan cannot advance"):
        await execute(tmp_path, ["fix"], repairs=0, after_review="review/pilot-0.json")
    assert (
        json.loads((tmp_path / "review/scan-2.json").read_text())["decision"] == "fix"
    )
    assert json.loads(old.read_text())["decision"] == "pass"
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, [], after_review="review/scan-1.json")


@pytest.mark.asyncio
async def test_new_pilot_invalidates_previous_scan(tmp_path):
    await execute(tmp_path, ["pass", "pass", "pass"])
    assert not (tmp_path / "RELEASE.md").exists()
    await execute(tmp_path, ["pass"], through="pilot")
    with pytest.raises(ValueError, match="stale"):
        await execute(tmp_path, [], after_review="review/scan-0.json")
