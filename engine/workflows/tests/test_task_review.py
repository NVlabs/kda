# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs the task_review flow on hmz's fake agents: no model is called, the files are real.

    uv run --no-project --python 3.13 --with hmz==0.5.0b1 --with pytest-asyncio --with pytest pytest workflows/tests
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from hmz.runtime.flowing.environments import local_env
from hmz.runtime.flowing.fakes import FakeAgentDriver, run_fake

sys.path[:0] = [str(Path(__file__).parents[1])]
import task_review as tr


def answers(*verdicts: str, skip: int = 0) -> str:
    rows = [{"question": q, "verdict": v, "evidence": f"x.py:{q}", "fix": "do y" if v == "fix" else ""}
            for q, v in enumerate(verdicts, 1) if q != skip]
    return json.dumps({"could_not_review": "", "answers": rows})


def reviewer(reply, model: str = "gpt-6.3-astra") -> FakeAgentDriver:
    return FakeAgentDriver("codex", reply=reply, model=model)


def setup(at: Path) -> Path:
    for t in ("tasks/a", "tasks/b"):
        (at / t).mkdir(parents=True)
    return at


async def review(at: Path, rev: FakeAgentDriver, **params: Any) -> str:
    return await run_fake(tr.task_review, "", agents={"reviewer": rev}, local=local_env(at),
                          params={"tasks": "tasks/a,tasks/b", "packager": "claude/claude-sonnet-5-5:high", **params})


async def test_round_one_writes_every_answer(at: Path) -> None:
    def turn(prompt: str, **_: Any) -> str:
        assert "Change nothing" in prompt and "review/scratch/" in prompt
        return answers("pass", "pass", "pass") if "tasks/a" in prompt else answers("pass", "fix", "human")

    said = await review(at, reviewer(turn))
    assert "2 tasks, 4 pass, 1 fix, 1 human; open: tasks/b" in said, said
    record = json.loads((at / "review/round1.json").read_text())
    assert record["reviewer"] == "gpt-6.3-astra" and not record["same_model"]
    assert [a["verdict"] for a in record["tasks"]["tasks/b"]] == ["pass", "fix", "human"]
    assert "| tasks/b | 2 | fix | x.py:2 | do y |" in (at / "review/round1.md").read_text()


async def test_incomplete_answers_are_asked_again_then_go_to_the_human(at: Path) -> None:
    seen: list[str] = []

    def turn(prompt: str, **_: Any) -> str:
        seen.append(prompt)
        if "tasks/a" in prompt:
            return answers("pass", "pass", "pass", skip=3)  # never answers question 3
        return answers("pass", "pass", "pass", skip=2) if "rejected" not in prompt else answers("pass", "pass", "pass")

    await review(at, reviewer(turn))
    record = json.loads((at / "review/round1.json").read_text())["tasks"]
    assert [a["verdict"] for a in record["tasks/a"]] == ["human"] * 3, record["tasks/a"]
    assert "not reviewed" in record["tasks/a"][0]["evidence"]
    assert [a["verdict"] for a in record["tasks/b"]] == ["pass"] * 3  # the second try was complete
    assert sum("rejected" in p for p in seen) == 2


async def test_could_not_review_is_never_a_pass(at: Path) -> None:
    rev = reviewer(lambda prompt, **_: json.dumps({"could_not_review": "no snapshot", "answers": []}))
    said = await review(at, rev)
    assert "0 pass" in said and "6 human" in said, said


async def test_same_model_is_refused_unless_allowed(at: Path) -> None:
    same = reviewer(lambda prompt, **_: answers("pass", "pass", "pass"), model="claude-sonnet-5-5")
    try:
        await review(at, same)
    except Exception as why:  # noqa: BLE001
        assert "the model that packaged the tasks" in str(why), why
    else:
        raise AssertionError("a reviewer on the packager's model must be refused")
    said = await review(at, same, same_model_ok=True)
    assert json.loads((at / "review/round1.json").read_text())["same_model"] and "6 pass" in said


async def test_round_two_reviews_open_tasks_and_ends_in_the_human(at: Path) -> None:
    await review(at, reviewer(lambda prompt, **_: answers("pass", "pass", "pass") if "tasks/a" in prompt
                              else answers("fix", "pass", "pass")))
    (at / "FIXES.md").write_text("tasks/b: hidden rows re-chosen; replay rerun.\n")
    prompts: list[str] = []

    def turn(prompt: str, **_: Any) -> str:
        prompts.append(prompt)
        return answers("fix", "pass", "pass")

    said = await run_fake(tr.task_review, "", agents={"reviewer": reviewer(turn)}, local=local_env(at),
                          params={"round": 2, "previous": "review/round1.json", "notes": "FIXES.md",
                                  "packager": "claude-sonnet-5-5"})
    assert len(prompts) == 1 and "tasks/b" in prompts[0] and "round 2, the last" in prompts[0]
    assert '"verdict": "fix"' in prompts[0] and "FIXES.md" in prompts[0]
    b = json.loads((at / "review/round2.json").read_text())["tasks"]["tasks/b"]
    assert b[0]["verdict"] == "human" and b[0]["fix"].startswith("still open after round 2")
    assert "1 tasks, 2 pass, 0 fix, 1 human" in said, said


async def main() -> None:
    for test in (test_round_one_writes_every_answer, test_incomplete_answers_are_asked_again_then_go_to_the_human,
                 test_could_not_review_is_never_a_pass, test_same_model_is_refused_unless_allowed,
                 test_round_two_reviews_open_tasks_and_ends_in_the_human):
        with tempfile.TemporaryDirectory() as fresh:
            await test(setup(Path(fresh)))
        print(f"PASS {test.__name__}")


def test_task_review() -> None:
    asyncio.run(main())


for _scenario in [f for n, f in list(globals().items()) if n.startswith("test_") and asyncio.iscoroutinefunction(f)]:
    _scenario.__test__ = False  # type: ignore[attr-defined]

if __name__ == "__main__":
    asyncio.run(main())
