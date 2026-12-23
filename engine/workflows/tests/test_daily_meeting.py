# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs the daily_meeting flows on hmz's fake agents: no model is called, the files are real.

    uv run --no-project --python 3.13 --with hmz==0.5.0b1 --with pytest-asyncio --with pytest pytest workflows/tests
"""

from __future__ import annotations

import asyncio
import datetime
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from hmz.flows import Budget, HarnessSandboxed
from hmz.runtime.flowing import harnessing
from hmz.runtime.flowing.environments import local_env
from hmz.runtime.flowing.fakes import FakeAgentDriver, FakeOutworlder, run_fake

sys.path[:0] = [str(Path(__file__).parents[1])]
import daily_meeting as dm  # noqa: E402

ROOT = ".hmz/meeting"

DRAFTED = dm.CHARTER_T.replace("<project name>", "toy").replace(
    "- Q-1: <question>", "- Q-1: Is the target a hard requirement?"
)


def _path(prompt: str, name: str) -> Path:
    m = re.search(rf"(\S*{re.escape(name)})", prompt)
    assert m, (name, prompt[:300])
    return Path(m.group(1).rstrip(".,:;`"))


def kickoff_coordinator(at: Path) -> FakeAgentDriver:
    def turn(prompt: str, **_: Any) -> str:
        if "this is the project's kickoff" in prompt:
            (at / ROOT / "CHARTER.draft.md").write_text(DRAFTED)
        elif "now has the human's answer" in prompt:
            draft = at / ROOT / "CHARTER.draft.md"
            text = draft.read_text()
            assert "Answer (the human" in text
            text = text.split("## Open questions")[0] + "## Open questions\n- None.\n"
            draft.write_text(text.replace("- DEC-1 (<date>)", '- DEC-2: "B"\n- DEC-1 (<date>)'))
        elif "is confirmed. Write" in prompt:
            (at / ROOT / "STATUS.md").write_text(dm.STATUS_T)
        elif "Every question is answered. Write" in prompt:
            assert "You said" in prompt and "What we assumed ourselves" in prompt  # the template
            (at / ROOT / "OVERVIEW.md").write_text("# toy: overview\n\n| You said | We take it to mean |\n")
        elif "Tell the human" in prompt:
            assert "OVERVIEW.md" in prompt
            return "Read-back: please read .hmz/meeting/OVERVIEW.md."
        elif "answered the read-back" in prompt:
            assert "OVERVIEW.md" in prompt
            return "Read-back v2: target changed."
        return "done"

    return FakeAgentDriver(reply=turn)


def reviewer(blocked_once: bool = True) -> FakeAgentDriver:
    seen = {"n": 0}

    def turn(prompt: str, **_: Any) -> str:
        seen["n"] += 1
        if blocked_once and seen["n"] == 1:
            return json.dumps({"blockers": ["C-1 is paraphrased"], "questions_for_human": [], "optional": []})
        return json.dumps({"blockers": [], "questions_for_human": [], "optional": []})

    return FakeAgentDriver(reply=turn)


def git_files(at: Path) -> str:
    return subprocess.run(["git", "-C", str(at / ROOT), "ls-files"], capture_output=True, text=True).stdout


def git_log(at: Path) -> list[str]:
    out = subprocess.run(["git", "-C", str(at / ROOT), "log", "--format=%s"], capture_output=True, text=True)
    return out.stdout.split("\n")


async def test_kickoff_attended(at: Path) -> None:
    replies = iter(["B", "change the target to 5", "确认"])
    human = FakeOutworlder(reply=lambda prompt, **_: next(replies))
    said = await run_fake(dm.kickoff, "ship the toy importer by Friday",
                          agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer()},
                          outworlder=human, local=local_env(at))
    charter = (at / said).read_text()
    assert re.search(r"Confirmed by the human: 20\d\d-", charter), charter[:200]
    assert 'in their words: "确认"' in charter, charter[:200]  # the confirming reply, verbatim
    assert not (at / ROOT / "CHARTER.draft.md").exists()
    assert (at / ROOT / "STATUS.md").exists() and (at / ROOT / "INBOX.md").exists()
    assert "Q-1: Is the target" in human.asked[0]
    assert "kickoff: charter confirmed" in git_log(at)
    assert (at / ROOT / "OVERVIEW.md").exists()
    assert "OVERVIEW.md" in git_files(at)


async def test_kickoff_away_leaves_questions_pending(at: Path) -> None:
    try:
        await run_fake(dm.kickoff, "ship the toy importer",
                       agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)},
                       outworlder=FakeOutworlder(away=True), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "Q-1 still PENDING" in str(why), why
    else:
        raise AssertionError("an away kickoff must not adopt a charter")
    assert (at / ROOT / "CHARTER.draft.md").exists() and not (at / ROOT / "CHARTER.md").exists()


BRIEF = "We need a CSV importer.\nIt must not drop rows.\nDeadline: Friday, and that is firm.\n"


async def test_kickoff_from_input(at: Path) -> None:
    """A brief in a file: drafted from, kept verbatim at the charter's end even if the coordinator drops it."""
    (at / "brief.md").write_text(BRIEF)
    rev = reviewer()
    coord = kickoff_coordinator(at)
    replies = iter(["A", "确认"])
    said = await run_fake(dm.kickoff, "", agents={"coordinator": coord, "reviewer": rev},
                          params={"input": "brief.md"},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    charter = (at / said).read_text()
    _, briefs = dm._split(charter)
    assert briefs.startswith(dm.BRIEFS) and briefs.rstrip().endswith(BRIEF.strip()), briefs
    assert "(brief.md)" in briefs and "kickoff:" not in charter
    assert "quoting the brief word for word" in coord.prompts[0] and "leave it exactly as it is" in coord.prompts[0]
    assert "It must not drop rows." in rev.prompts[0]
    assert "C-1 is paraphrased" in rev.prompts[1] and "The coordinator answered" in rev.prompts[1]


async def test_human_written_draft_is_reviewed(at: Path) -> None:
    """A CHARTER.draft.md the human wrote is their brief: drafted from, and reviewed before they are asked."""
    (at / ROOT).mkdir(parents=True, exist_ok=True)
    (at / ROOT / "CHARTER.draft.md").write_text(BRIEF)
    rev = reviewer(False)
    replies = iter(["B", "ok"])
    said = await run_fake(dm.kickoff, "", agents={"coordinator": kickoff_coordinator(at), "reviewer": rev},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert len(rev.prompts) == 1
    briefs = dm._split((at / said).read_text())[1]
    assert "as the human wrote it" in briefs and "It must not drop rows." in briefs


async def test_resume_after_review_skips_review(at: Path) -> None:
    """The draft an away run left behind was reviewed already: finishing it asks and confirms, nothing more."""
    assert "<!-- kickoff: reviewed -->" in (at / ROOT / "CHARTER.draft.md").read_text()
    rev = reviewer(False)
    replies = iter(["A", "confirm"])
    said = await run_fake(dm.kickoff, "", agents={"coordinator": kickoff_coordinator(at), "reviewer": rev},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert rev.prompts == [] and (at / said).exists()


async def test_daily_keeps_briefs(at: Path) -> None:
    """The coordinator rewrites the charter while recording decisions; the brief at its end survives."""
    base = meeting_turn(at)
    charter = at / ROOT / "CHARTER.md"

    def turn(prompt: str, **kw: Any) -> Any:
        if "Write today's plan" in prompt:
            charter.write_text(dm._split(charter.read_text())[0] + '\n- DEC-3: "import only UTF-8"\n')
            return "plan written"
        if "The work window is over" in prompt:
            assert "CHARTER.md changed today: bring" in prompt and "OVERVIEW.md" in prompt
            return "evening"
        return base(prompt, **kw)

    replies = iter(["import only UTF-8", "go", "confirm"])
    await run_fake(dm.daily_meeting, "",
                   agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False),
                           "worker": worker(at)},
                   params={"brainstorm": "no", "patrol_hours": 0},
                   outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    body, briefs = dm._split(charter.read_text())
    assert "DEC-3" in body and briefs.rstrip().endswith(BRIEF.strip())


async def test_reviewer_that_cannot_read_stops_kickoff(at: Path) -> None:
    """A reviewer whose environment cannot read files must not let the draft pass as reviewed."""
    blind = FakeAgentDriver(reply=json.dumps({"blockers": [], "questions_for_human": [], "optional": [],
                                              "could_not_review": "sandbox unavailable; no file would open"}))
    try:
        await run_fake(dm.kickoff, "ship the toy importer", agents={"coordinator": kickoff_coordinator(at),
                                                                    "reviewer": blind},
                       outworlder=FakeOutworlder(reply="A"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "could not review" in str(why) and "sandbox unavailable" in str(why), why
    else:
        raise AssertionError("an unreadable review must stop the kickoff")
    text = (at / ROOT / "CHARTER.draft.md").read_text()
    assert "<!-- kickoff: drafted -->" in text and "<!-- kickoff: reviewed -->" not in text, text[:300]


async def test_daily_refuses_without_charter(at: Path) -> None:
    try:
        await run_fake(dm.daily_meeting, "go", outworlder=FakeOutworlder(reply=""), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "kickoff first" in str(why), why
    else:
        raise AssertionError("no charter, no meeting")


GOOD_BRIEF = "# w1: the thing\n\n## The human's requirements (hard)\n- none\n\n## The one job\nThe thing.\n"


def meeting_turn(at: Path) -> Any:
    day = __import__("datetime").date.today().isoformat()
    day_file = at / ROOT / "days" / f"{day}.md"

    def turn(prompt: str, **kw: Any) -> str:
        if "Then write the Morning report" in prompt:
            day_file.write_text(dm.DAY_T.replace("<date>", day))
            return "Morning report: ... Proposal: w1, brainstorm yes."
        if "does today's plan" in prompt:
            return json.dumps({"brainstorm": True, "why": "the cause of the failures is not understood"})
        if "Write the brief for a brainstorm round" in prompt:
            out = _path(prompt, "/BRIEF.md")
            (at / out).write_text("brief")
            return "brief written"
        if "The brainstorm is done" in prompt:
            return "act on idea 1"
        if "Write today's plan" in prompt:
            assert "do the thing" in prompt and "inbox note" in prompt, prompt
            return "plan written"
        if "Read today's plan back" in prompt:
            return "Read-back: w1 does the thing."
        if "The plan is confirmed" in prompt:
            w = at / ROOT / "workers" / "w1"
            w.mkdir(parents=True, exist_ok=True)
            (w / "BRIEF.md").write_text(GOOD_BRIEF)
            return json.dumps({"workers": ["w1"]})
        if "The work window is over" in prompt:
            assert "w1: STOP after 2 rounds" in prompt, prompt
            with day_file.open("a") as f:
                f.write("- w1: did the thing\n")
            return "evening report written"
        return "ok"

    return turn


def meeting_coordinator(at: Path) -> FakeAgentDriver:
    return FakeAgentDriver(reply=meeting_turn(at))


def ideator(at: Path) -> FakeAgentDriver:
    def turn(prompt: str, **_: Any) -> str:
        m = re.search(r"Write your report in .+? to (\S+\.md)\.", prompt)
        assert m, prompt
        (at / m.group(1)).write_text("report")
        return "ok"

    return FakeAgentDriver(reply=turn)


def synth(at: Path) -> FakeAgentDriver:
    def turn(prompt: str, **_: Any) -> str:
        (at / _path(prompt, "/SUMMARY.md")).write_text("summary")
        return "ok"

    return FakeAgentDriver(reply=turn)


def worker(at: Path) -> FakeAgentDriver:
    def turn(prompt: str, **_: Any) -> str:
        assert "## Resources held" not in prompt  # the template goes to NOTES.md, not the prompt
        if "round 2." in prompt:
            (at / ROOT / "workers" / "w1" / "STOP").write_text("")
        return "ok"

    return FakeAgentDriver(reply=turn)


async def test_daily_meeting_attended(at: Path) -> None:
    (at / ROOT / "INBOX.md").write_text("inbox note\n")
    replies = iter(["do the thing", "go", "go", "confirm"])
    human = FakeOutworlder(reply=lambda prompt, **_: next(replies))
    said = await run_fake(
        dm.daily_meeting, "today: finish the importer",
        agents={"coordinator": meeting_coordinator(at), "reviewer": reviewer(),
                "ideator_a": ideator(at), "ideator_b": ideator(at), "synth": synth(at), "worker": worker(at)},
        params={"n_per_team": 2, "patrol_hours": 0, "work_hours": 1},
        outworlder=human, local=local_env(at))
    day = (at / said).read_text()
    assert re.search(r"(?m)^Plan confirmed: 20\d\d-", day), day
    bs = sorted(p.name for p in (at / said).parent.glob("*-bs/*"))
    assert bs == ["BRIEF.md", "SUMMARY.md"], bs  # raw reports deleted, kept in git history
    w = at / ROOT / "workers" / "w1"
    assert (w / "STOP").exists() and "## Resources held" in (w / "NOTES.md").read_text()
    assert len((w / "ralph.jsonl").read_text().splitlines()) == 2
    assert (at / ROOT / "INBOX.md").read_text() == ""
    log = git_log(at)
    assert any("brainstorm" in m for m in log) and any("evening report" in m for m in log), log


async def test_daily_meeting_away_refused(at: Path) -> None:
    try:
        await run_fake(dm.daily_meeting, "go", agents={"coordinator": meeting_coordinator(at)},
                       outworlder=FakeOutworlder(away=True), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "unattended=true" in str(why), why
    else:
        raise AssertionError("nobody there, no plan")


async def test_patrol_and_work_window(at: Path) -> None:
    """A worker that never stops: the coordinator patrols beside it, and the window ends the day."""
    (at / ROOT / "INBOX.md").write_text("")
    day = __import__("datetime").date.today().isoformat()
    day_file = at / ROOT / "days" / f"{day}.md"
    if day_file.exists():
        day_file.unlink()
    patrols: list[str] = []
    base = meeting_turn(at)  # the scripted morning, plan and briefs

    def coordinator_turn(prompt: str, **kw: Any) -> Any:
        if "Write today's plan" in prompt:
            return "plan written"
        if prompt.startswith("Patrol ("):
            patrols.append(prompt)
            return "nothing to do"
        if "The work window is over" in prompt:
            assert "work window" in prompt and "stopped at the end" in prompt, prompt[:200]
            return "evening"
        return base(prompt, **kw)

    async def slow(prompt: str, **_: Any) -> str:
        await asyncio.sleep(0.2)
        return "ok"

    replies = iter(["no brainstorm today", "go", "confirm"])
    w = at / ROOT / "workers" / "w1"
    for f in ("STOP", "ralph.jsonl"):
        (w / f).unlink(missing_ok=True)
    said = await run_fake(
        dm.daily_meeting, "today: keep going",
        agents={"coordinator": FakeAgentDriver(reply=coordinator_turn), "reviewer": reviewer(False),
                "worker": FakeAgentDriver(reply=slow)},
        params={"brainstorm": "no", "patrol_hours": 0.5 / 3600, "work_hours": 2.0 / 3600},
        outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert said.endswith(f"{day}.md")
    assert len(patrols) >= 2, len(patrols)
    assert "w1" in patrols[0]


# ----------------------------------------------------------------------------- regressions


def sandboxed(prompt: str, **_: Any) -> str:
    """An agent hmz cannot start here: what a narrow permission met on a machine with no Landlock."""
    raise HarnessSandboxed("cannot be held to its permission on this machine: fencing it needs Landlock")


def day_path(at: Path) -> Path:
    return at / ROOT / "days" / f"{datetime.date.today().isoformat()}.md"


def plain_turn(at: Path) -> Any:
    """The scripted meeting coordinator, without the attended test's checks on today's words."""
    base = meeting_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        return "plan written" if "Write today's plan" in prompt else base(prompt, **kw)

    return turn


async def chartered(at: Path) -> None:
    """A confirmed charter, as an attended kickoff leaves it: DEC-2 is `DEC-2: "B"`, and it has a C-1."""
    replies = iter(["B", "confirm"])
    await run_fake(dm.kickoff, "ship the toy importer",
                   agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)},
                   outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))


async def test_roles_need_no_fence(at: Path) -> None:
    """No role's permission needs an OS fence, which hmz refuses to start an agent without."""
    for role in (dm.Coordinator, dm.Reviewer, dm.Ideator, dm.Synth, dm.Worker):
        p = role._permission
        fence = harnessing.fenced(p, workdir=str(at), home=os.path.expanduser("~"), profile=None, environ={})
        assert fence.open and p.preset == "danger-full-access", role  # open for root as well


async def test_kickoff_review_cannot_run(at: Path) -> None:
    """A reviewer that cannot start never lets a charter through: the draft is kept, marked, unasked."""
    asked: list[str] = []

    def human(prompt: str, **_: Any) -> str:
        asked.append(prompt)
        return "confirm"

    try:
        await run_fake(dm.kickoff, "ship the toy importer",
                       agents={"coordinator": kickoff_coordinator(at), "reviewer": FakeAgentDriver(reply=sandboxed)},
                       outworlder=FakeOutworlder(reply=human), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "could not be done" in str(why) and "HarnessSandboxed" in str(why), why
    else:
        raise AssertionError("a charter nobody reviewed must not be adopted")
    draft = (at / ROOT / "CHARTER.draft.md").read_text()
    assert "<!-- kickoff: drafted -->" in draft and "<!-- not reviewed: review 1" in draft, draft[:400]
    assert "HarnessSandboxed" in draft and not (at / ROOT / "CHARTER.md").exists() and asked == []
    assert "kickoff: draft charter, not reviewed" in git_log(at)


async def test_day_review_cannot_run(at: Path) -> None:
    """A plan nobody could review is said to be so, in the day file and to the human; unattended, it
    starts no worker."""
    await chartered(at)
    shown: list[str] = []
    replies = iter(["go", "confirm"])

    def human(prompt: str, **_: Any) -> str:
        shown.append(prompt)
        return next(replies)

    said = await run_fake(dm.daily_meeting, "",
                          agents={"coordinator": FakeAgentDriver(reply=plain_turn(at)),
                                  "reviewer": FakeAgentDriver(reply=sandboxed), "worker": worker(at)},
                          params={"brainstorm": "no", "patrol_hours": 0}, outworlder=FakeOutworlder(reply=human),
                          local=local_env(at))
    day = (at / said).read_text()
    assert "Flow note: the plan was not reviewed: review 1" in day and "HarnessSandboxed" in day, day
    assert re.search(r'(?m)^Plan confirmed: 20\S+, in their words: "confirm" -- not reviewed -- workers: w1$', day), day
    assert shown[-1].startswith("Note from the flow: the plan was not reviewed"), shown[-1][:200]

    day_path(at).unlink()
    subprocess.run(["rm", "-rf", str(at / ROOT / "workers")], check=True)
    try:
        await run_fake(dm.daily_meeting, "",
                       agents={"coordinator": FakeAgentDriver(reply=plain_turn(at)),
                               "reviewer": FakeAgentDriver(reply=sandboxed), "worker": worker(at)},
                       params={"brainstorm": "no", "patrol_hours": 0, "unattended": True},
                       outworlder=FakeOutworlder(away=True), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "not reviewed" in str(why) and "no worker was started" in str(why), why
    else:
        raise AssertionError("unattended, an unreviewed plan must not run")
    assert not (at / ROOT / "workers" / "w1").exists() and "Plan confirmed: PENDING" in day_path(at).read_text()


async def test_synth_failure_keeps_the_day(at: Path) -> None:
    """A synthesizer that cannot run leaves no summary, says so, keeps the reports, and the day goes on."""
    await chartered(at)
    prompts: list[str] = []
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        prompts.append(prompt)
        return base(prompt, **kw)

    replies = iter(["go", "go", "confirm"])
    said = await run_fake(
        dm.daily_meeting, "",
        agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False), "ideator_a": ideator(at),
                "ideator_b": ideator(at), "synth": FakeAgentDriver(reply=sandboxed), "worker": worker(at)},
        params={"brainstorm": "yes", "n_per_team": 1, "patrol_hours": 0},
        outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    day = (at / said).read_text()
    assert "Flow note: the brainstorm left no summary" in day and "HarnessSandboxed" in day, day
    assert any(p.startswith("The brainstorm produced no summary") for p in prompts)
    assert sorted(p.name for p in (at / said).parent.glob("*-bs/*")) == ["BRIEF.md", "a1.md", "b1.md"]
    assert "evening report" in " ".join(git_log(at))


async def test_talk_passes_every_reply_on(at: Path) -> None:
    """Answers such as "yes" and "好" reach the coordinator and the plan; only `go` ends the talk."""
    await chartered(at)
    prompts: list[str] = []
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        prompts.append(prompt)
        return base(prompt, **kw)

    replies = iter(["yes", "好", "go", "ok"])
    said = await run_fake(dm.daily_meeting, "",
                          agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False),
                                  "worker": worker(at)},
                          params={"brainstorm": "no", "patrol_hours": 0},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert "The human said, verbatim:\n\nyes" in prompts and "The human said, verbatim:\n\n好" in prompts
    plan = next(p for p in prompts if p.startswith("Write today's plan"))
    assert plan.endswith("The human's words today, verbatim:\n\nyes\n\n好"), plan[-200:]
    day = (at / said).read_text()
    assert re.search(r'(?m)^Plan confirmed: 20\S+, in their words: "ok" -- workers: w1$', day), day


async def test_readme_and_terminal_words(at: Path) -> None:
    """What the README has typed into hmz works there; `resume` and `skip` stand in for empty lines.
    The brainstorm roles have neutral names, in the flow and in the README."""
    readme = (Path(__file__).parents[1] / "daily_meeting" / "README.md").read_text()
    typed = [line for line in readme.splitlines() if line.lstrip().startswith("❯ $")]
    assert typed
    for line in typed:
        assert line.split("$", 1)[1].startswith("@"), line  # hmz offers installed flows as @user/... or @local/...
        assert " -p " not in line, line  # after a `$` name, everything is the task: params are set in /flow
    assert not re.search(r"-a (?:claude|codex)=", readme) and "-a ideator_a=" in readme
    assert set(dm.MeetingAgents.__annotations__) >= {"ideator_a", "ideator_b", "synth"}
    assert not {"claude", "codex"} & (set(dm.MeetingAgents.__annotations__) | set(dm.BrainstormAgents.__annotations__))
    (at / "brief.md").write_text(BRIEF)
    coord = kickoff_coordinator(at)
    try:
        await run_fake(dm.kickoff, "resume", agents={"coordinator": coord, "reviewer": reviewer(False)},
                       params={"input": "brief.md"}, outworlder=FakeOutworlder(reply="skip"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "Q-1 still PENDING" in str(why) and "`resume`" in str(why), why
    else:
        raise AssertionError("a skipped question stays open")
    assert coord.prompts[0].endswith("The human's request is the brief at the end of the file."), coord.prompts[0][-200:]


async def test_fleet_fits_the_run_budget(at: Path) -> None:
    """Nothing of the day's work runs into the reserve -- not a worker's turn, not a
    patrol, not the brief fix after it, each held to the window by a hard per-turn budget and a timeout
    behind it -- so the evening report and its commit happen within the run's budget. A patrol runs in a
    session of its own, and none starts with under a quarter of its interval left. With no time left for
    work there is no fleet, and still an evening report."""
    await chartered(at)
    wrapups: list[str] = []
    patrols: list[float] = []
    limits: list[Any] = []
    sessions: dict[str, Any] = {}
    brief = at / ROOT / "workers" / "w1" / "BRIEF.md"
    base = plain_turn(at)

    async def turn(prompt: str, **kw: Any) -> Any:
        session = kw["session"]
        if "Then write the Morning report" in prompt:
            sessions["day"] = session
        if prompt.startswith("Patrol ("):
            patrols.append(time.monotonic())
            sessions["patrol"] = session
            limits.append(session.requests[-1].limits)
            with brief.open("a") as f:
                f.write("- Never touch the parser.\n")  # a rule of its own: the brief check sends a fix
            return "patrolled"
        if prompt.startswith("The flow checked the workers' briefs") and patrols:
            limits.append(session.requests[-1].limits)
            await asyncio.sleep(8.0)  # far past the window's end, and deaf to the turn's deadline
            return "fixed"
        if "The work window is over" in prompt:
            wrapups.append(prompt)
            await asyncio.sleep(0.5)
            with day_path(at).open("a") as f:
                f.write("evening\n")
            return "evening"
        return base(prompt, **kw)

    async def long_turn(prompt: str, **_: Any) -> str:
        await asyncio.sleep(30)  # one worker turn longer than the whole run: only a hard window stops it
        return "ok"

    async def day(budget: float | None, **params: float) -> float:
        replies = iter(["go", "confirm"])
        day_path(at).unlink(missing_ok=True)
        started = time.monotonic()
        await run_fake(dm.daily_meeting, "",
                       agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False),
                               "worker": FakeAgentDriver(reply=long_turn)},
                       params={"brainstorm": "no", **{k: v / 3600 for k, v in params.items()}},
                       budget=None if budget is None else Budget(duration=datetime.timedelta(seconds=budget)),
                       outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
        return time.monotonic() - started

    # A run of 8 s keeping 3: the window ends near 5 s; a patrol at 3 s, then a brief fix that would run to 11 s.
    took = await day(8.0, work_hours=3600, reserve_hours=3.0, patrol_hours=3.0)
    assert took < 8.0 and len(patrols) == 1, (took, patrols)
    assert sessions["patrol"] is not sessions["day"]  # a stopped patrol leaves the day's conversation whole
    assert len(limits) == 2 and all(not lim.deadline_graceful and lim.deadline is not None for lim in limits), limits
    assert "cut from 1 h" in wrapups[0] and "Flow note: the briefs were not fixed: the work window ended" in \
        day_path(at).read_text(), wrapups[0][:300]
    # A window of 3 s and a patrol every 2.6 s: at 2.6 s under a quarter of the interval is left, so no patrol.
    await day(None, work_hours=3.0, patrol_hours=2.6)
    assert len(patrols) == 1, patrols
    # No time left for work: no fleet, and the evening still happens.
    await day(3.0, work_hours=3600, reserve_hours=3600, patrol_hours=0)
    assert "no fleet today" in wrapups[-1], wrapups[-1][:200]
    assert git_log(at).count(f"{datetime.date.today().isoformat()}: evening report") == 3, git_log(at)


async def test_time_params(at: Path) -> None:
    """A reserve of 0 would leave the evening no time, so it is refused; work_hours of 0
    means no fleet, and the evening is told so rather than blamed on the budget."""
    await chartered(at)
    try:
        await run_fake(dm.daily_meeting, "", params={"reserve_hours": 0}, outworlder=FakeOutworlder(reply="go"),
                       local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "reserve_hours" in str(why), why
    else:
        raise AssertionError("a reserve of 0 must be refused")
    wrapups: list[str] = []
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        if "The work window is over" in prompt:
            wrapups.append(prompt)
            return "evening"
        return base(prompt, **kw)

    replies = iter(["go", "confirm"])
    await run_fake(dm.daily_meeting, "", agents={"coordinator": FakeAgentDriver(reply=turn),
                                                 "reviewer": reviewer(False), "worker": worker(at)},
                   params={"brainstorm": "no", "work_hours": 0, "patrol_hours": 0},
                   outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert "no fleet today: work_hours is 0" in wrapups[0], wrapups[0][:200]


RELAY_CHARTER = """# Charter: toy

Confirmed by the human: 2026-11-20T02:00Z

## Constraints
- C-1: "Rows are never dropped" -- spec.md:3

## Resources
- What agents may use: the staging database only.

## Needs the human's approval
- Deploying.

## Decisions
- DEC-1 (2026-11-20): "Ship the importer by Friday.
Keep the old CLI working until then." -- scope: all -- revisit: never
- DEC-2 (2026-11-20): "Use Postgres."

  Said again later: "and only Postgres" -- scope: storage
- **DEC-3** (2026-11-21): "No new dependencies" -- scope: all
- DEC-4 (2026-11-21): "Keep it small" -- scope: all
- DEC-5 (2026-11-22): "Run this before merging:
  ```
  # the full suite
  make test
  ```
  and paste the output." -- scope: all

Entries a later one replaced are removed.
"""

# The head of a brief as the coordinator fills the template in (its preamble paragraph is not template text).
BRIEF_HEAD = ("# w1: importer\n\nWritten 2026-11-23 by the coordinator. Your directory: .hmz/meeting/workers/w1/\n"
              "Read first: .hmz/meeting/CHARTER.md (goal, constraints, invariants, resources, approvals), "
              ".hmz/meeting/STATUS.md,\nthen your NOTES.md and the Coordinator messages at the end of this file.\n\n")


def a_brief(req: str = "- none", job: str = "Make the import faster.", evidence: str = "- logs/usage.csv",
            deliverable: str = "A PR on branch w1.", heading: str = "## The human's requirements (hard)",
            pre: str = "") -> str:
    return (BRIEF_HEAD.replace("end of this file.\n", f"end of this file.{pre}\n") + f"{heading}\n{req}\n\n"
            f"## The one job\n{job}\n\n## Evidence (read first)\n{evidence}\n\n## Method\n1. Establish.\n\n"
            f"## Deliverable and stop condition\n{deliverable}\n\n## Coordinator messages\n")


def relay(required: str = "- none", job: str = "Make the import faster.", **kw: str) -> list[str]:
    src = dm._sources(RELAY_CHARTER, "## Claims\n- CLM-2 (2026-11-19): ...\n- CLM-3 (2026-11-19): ...\n")
    return dm._brief_problems(a_brief(required, job, **kw), src)


# Each: what the brief has, and whether the check must find a problem; every "True" here is an input that
# once passed the check unflagged.
RELAY_CASES: list[tuple[str, dict[str, str], bool]] = [
    # the requirements section: exact copies, and lines that are neither an entry nor "none"
    ("multi-line and bold entries, copied whole",
     {"required": RELAY_CHARTER.split("## Decisions\n")[1].split("\n\nEntries")[0]}, False),
    ("an entry cut to its first line", {"required": '- DEC-1 (2026-11-20): "Ship the importer by Friday.'}, True),
    ("an entry missing its second paragraph", {"required": '- DEC-2 (2026-11-20): "Use Postgres."'}, True),
    ("a bold copy of a plain entry",
     {"required": '- **DEC-4** (2026-11-21): "Keep it small" -- scope: all'}, False),
    ("a paraphrase under a subheading",
     {"required": '### From the charter\n- DEC-4 (2026-11-21): "Keep it tiny" -- scope: all'}, True),
    ("- none", {"required": "- none"}, False),
    ("- None (no decision touches this job)", {"required": "- None (no decision touches this job)"}, False),
    ("- (none)", {"required": "- (none)"}, False),
    ("None.", {"required": "None."}, False),
    ("a rule after None", {"required": "- None. Never push to main."}, True),
    ("a rule starting with Nothing", {"required": "- Nothing may be merged without review."}, True),
    ("a rule after n/a", {"required": "- n/a, but do not touch the parser"}, True),
    ("a curly apostrophe in the heading", {"heading": "## The human’s requirements (hard)"}, False),
    ("a numbered heading", {"heading": "## 1. The human's requirements (hard)"}, False),
    ("a translated heading", {"heading": "## 人的要求（硬性）"}, True),
    # checks, evidence, deliverable: facts and the job's own check are fine; rules in them are rules
    ("a check clause", {"job": "Make it faster.\nChecked by: existing tests pass; the row count must not change."},
     False),
    ("a rule after a check clause",
     {"job": "Make the import faster.\nChecked by: bench runs under 2 s.\nDo not touch the parser."}, True),
    ("a rule labelled Check", {"job": "Make the import faster.\n\nCheck: never use the production database."}, True),
    ("evidence with claims and a cited line",
     {"evidence": "- CLM-2 (verified): most users don't use the --legacy flag\n- the vendor API may only be called "
                  "10 times a second (docs/api.md:4)"}, False),
    ("a rule in Evidence", {"evidence": "- logs/usage.csv\n- Never touch the parser."}, True),
    ("a rule in the Deliverable", {"deliverable": "A PR on branch w1. Do not merge it; never push to main."}, True),
    # sentence by sentence: a source covers its own sentence and the next, a nested item counts as next
    ("one id and an invented rule in one paragraph",
     {"job": "Ship it per DEC-1.\nNever touch the parser; do not modify the schema."}, True),
    ("the source in the next sentence", {"job": "Do not touch the parser. That comes from DEC-1."}, False),
    ("the source on the next line", {"job": "Do not touch the parser,\nper DEC-4."}, False),
    ("the source in a child item", {"job": "- Never modify the schema:\n  - per DEC-2"}, False),
    ("the source in a sibling item", {"job": "- Never modify the schema.\n- DEC-2 is about storage."}, True),
    ("a rule in the preamble", {"pre": " Never touch the parser."}, True),
    ("a rule split over two lines", {"job": "Whatever happens, do not\nmodify the schema."}, True),
    # charter sections, cited as such
    ("CHARTER.md, <section>", {"job": "Never deploy it (CHARTER.md, Needs the human's approval)."}, False),
    ("the <section> section of CHARTER.md",
     {"job": "Never deploy (see the Needs the human's approval section of CHARTER.md)."}, False),
    ("CHARTER.md with no section", {"job": "Never deploy (CHARTER.md)."}, True),
    ("CHARTER.md mentioned", {"job": "Read CHARTER.md first, and never touch the parser."}, True),
    # documents and links: cited as a source, or only named as the rule's object
    ("a prose document with a line", {"job": "Do not use v1 (docs/migration.md:12)."}, False),
    ("a link after a cue", {"job": "Do not raise the limit, see [the limits page](https://example.com/limits)."},
     False),
    ("a code file after a cue", {"job": "Do not change the flags; see src/cli.py:40."}, False),
    ("a link in parentheses", {"job": "Never call the prod API (https://api.prod.example.com)."}, True),
    ("a document in parentheses", {"job": "Never edit the README (README.md)."}, True),
    ("a linked document", {"job": "Do not edit [the changelog](CHANGELOG.md)."}, True),
    ("a config file in parentheses", {"job": "Do not edit the CI config (.github/workflows/ci.yml)."}, True),
    ("a data file in parentheses", {"job": "Never change the lockfile (package-lock.json)."}, True),
    ("a code file in parentheses", {"job": "Do not edit the parser (src/parser.py)."}, True),
    ("a code file as object", {"job": "Never touch src/parser.py."}, True),
    ("defined in", {"job": "Do not change the functions defined in src/api.py."}, True),
    ("required by", {"job": "Never remove code required by src/main.py."}, True),
    ("a meeting day file", {"job": "Do not touch the parser (days/2026-11-23.md)."}, True),
    ("a meeting summary, cued", {"job": "Do not touch the parser (see days/2026-11-22-bs/SUMMARY.md)."}, True),
    ("a meeting brief", {"job": "Do not touch the parser (BRIEF.md)."}, True),
    ("a claim", {"job": "Never use the vendor API faster than CLM-3 allows."}, False),
    ("a constraint", {"job": "Do not touch the schema (C-1)."}, False),
    # code blocks are code: neither headings nor rules
    ("must not in a code block",
     {"job": 'Make it faster.\n\n```python\nassert out == rows, "rows must not be dropped"\n```'}, False),
    ("a # comment in a code block, then a sourced fact",
     {"evidence": "- run:\n```sh\n# never run this on prod\nmake bench\n```\n- Do not use the prod DB: CLM-2 says it is slow"},
     False),
    ("an entry with a code block, copied whole",
     {"required": "- DEC-5" + RELAY_CHARTER.split("- DEC-5")[1].split("\n\nEntries")[0]}, False),
]


async def test_briefs_match_the_charter(at: Path) -> None:
    """A brief quotes the charter's entries byte for byte, every line, and states no
    rule without a source; the coordinator is made to fix it, and what it leaves wrong is noted in the day
    file -- after a patrol too."""
    entries = dm._sources(RELAY_CHARTER).entries
    assert entries["DEC-1"].endswith('until then." -- scope: all -- revisit: never'), entries  # lazy continuation
    assert entries["DEC-2"].endswith('"and only Postgres" -- scope: storage'), entries  # an indented paragraph
    assert entries["DEC-4"] == 'DEC-4 (2026-11-21): "Keep it small" -- scope: all', entries  # not the prose after
    assert entries["DEC-5"].endswith('and paste the output." -- scope: all'), entries  # "# the full suite" is code
    wrong = [(name, found) for name, kw, flagged in RELAY_CASES if bool(found := relay(**kw)) != flagged]
    assert not wrong, "\n".join(f"{name}: {found}" for name, found in wrong)

    await chartered(at)
    brief = at / ROOT / "workers" / "w1" / "BRIEF.md"
    fixes: list[str] = []
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        if "The plan is confirmed" in prompt:
            assert "you add no constraint of your own" in prompt and "headings exactly" in prompt
            brief.parent.mkdir(parents=True, exist_ok=True)
            brief.write_text("# w1: the thing\n\n## The human's requirements (hard)\n- DEC-2: \"b\"\n\n"
                             "## The one job\nDo not touch the parser.\n")
            return json.dumps({"workers": ["w1"]})
        if prompt.startswith("The flow checked the workers' briefs"):
            fixes.append(prompt)  # it fixes the quote, and keeps its own rule
            brief.write_text(brief.read_text().replace('- DEC-2: "b"', '- DEC-2: "B"'))
            return "fixed"
        return base(prompt, **kw)

    replies = iter(["go", "confirm"])
    said = await run_fake(dm.daily_meeting, "",
                          agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False),
                                  "worker": worker(at)},
                          params={"brainstorm": "no", "patrol_hours": 0},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert len(fixes) == 2 and 'The charter has: DEC-2: "B"' in " ".join(fixes[0].split()), fixes
    assert '- DEC-2: "B"' in brief.read_text()
    day = (at / said).read_text()
    assert ("Flow note: brief check failed for w1: a hard rule with no source: Do not touch the "
            "parser.") in day and "DEC-2 is not copied" not in day, day

    # A patrol's Coordinator message is checked the same way (the day restarts straight into the fleet).
    brief.write_text("# w1: the thing\n\n## The human's requirements (hard)\n- DEC-2: \"B\"\n\n## Coordinator messages\n")
    (brief.parent / "STOP").unlink()
    after_patrol: list[str] = []

    def patrolling(prompt: str, **kw: Any) -> Any:
        if prompt.startswith("Patrol ("):
            assert "you add no constraint of your own" in prompt
            if "Never deploy" not in brief.read_text() and not after_patrol:
                with brief.open("a") as f:
                    f.write("- 10:00 Never deploy anything.\n")
            return "patrolled"
        if prompt.startswith("The flow checked the workers' briefs"):
            after_patrol.append(prompt)
            brief.write_text(brief.read_text().replace("Never deploy anything.", "Deploying needs the human's OK "
                                                       "(CHARTER.md, Needs the human's approval)."))
            return "fixed"
        return "evening" if "The work window is over" in prompt else base(prompt, **kw)

    async def slow(prompt: str, **_: Any) -> str:
        await asyncio.sleep(0.2)
        return "ok"

    await run_fake(dm.daily_meeting, "",
                   agents={"coordinator": FakeAgentDriver(reply=patrolling), "reviewer": reviewer(False),
                           "worker": FakeAgentDriver(reply=slow)},
                   params={"brainstorm": "no", "patrol_hours": 0.5 / 3600, "work_hours": 2.0 / 3600},
                   outworlder=FakeOutworlder(reply="go"), local=local_env(at))
    assert after_patrol and "Never deploy anything." in after_patrol[0], after_patrol
    assert "Never deploy" not in brief.read_text()


async def test_resumed_review_has_the_task(at: Path) -> None:
    """A kickoff from a task alone whose review could not be done keeps the task in the draft, so
    the review on `resume` checks the charter against the human's own words."""
    task = "ship the toy importer by Friday; never touch the parser"
    try:
        await run_fake(dm.kickoff, task, agents={"coordinator": kickoff_coordinator(at),
                                                 "reviewer": FakeAgentDriver(reply=sandboxed)},
                       outworlder=FakeOutworlder(reply="confirm"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "`resume`" in str(why) and "`input`" in str(why), why
    else:
        raise AssertionError("no review, no charter")
    rev = reviewer(False)
    replies = iter(["B", "confirm"])
    said = await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at), "reviewer": rev},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert task in rev.prompts[0] and "(nothing new)" not in rev.prompts[0], rev.prompts[0][:600]
    assert task in dm._split((at / said).read_text())[1]  # and the charter keeps it with the briefs

    # An amendment resumed the same way is checked against this kickoff's words only --
    # not against the briefs it carried over from the agreed charter.
    change = "the target is 5 now"
    try:
        await run_fake(dm.kickoff, change, agents={"coordinator": kickoff_coordinator(at),
                                                   "reviewer": FakeAgentDriver(reply=sandboxed)},
                       outworlder=FakeOutworlder(reply="confirm"), local=local_env(at))
    except Exception:  # noqa: BLE001
        pass
    rev = reviewer(False)
    replies = iter(["B", "confirm"])
    await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at), "reviewer": rev},
                   outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    assert change in rev.prompts[0] and task not in rev.prompts[0], rev.prompts[0][:600]


async def test_resume_with_remembered_input(at: Path) -> None:
    """hmz remembers `input`, so `resume` with the same file set goes on; once the charter holds the
    brief, the same `input` with no task is refused rather than added twice."""
    (at / "brief.md").write_text(BRIEF)
    agents = {"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)}
    try:
        await run_fake(dm.kickoff, "resume", agents=agents, params={"input": "brief.md"},
                       outworlder=FakeOutworlder(reply="skip"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "Q-1 still PENDING" in str(why) and "`input`" in str(why), why
    else:
        raise AssertionError("a skipped question stays open")
    replies = iter(["B", "confirm"])
    said = await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at),
                                                        "reviewer": reviewer(False)},
                          params={"input": "brief.md"},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    briefs = dm._split((at / said).read_text())[1]
    assert briefs.count("It must not drop rows.") == 1, briefs
    try:
        await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at),
                                                     "reviewer": reviewer(False)},
                       params={"input": "brief.md"}, outworlder=FakeOutworlder(reply="confirm"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "already among the charter's briefs" in str(why), why
    else:
        raise AssertionError("the same brief must not be added twice")


async def test_kickoff_input_edge_cases(at: Path) -> None:
    """A draft the human wrote is taken as their brief even with the old `input` still
    remembered; and only the very same brief counts as one a kickoff already holds, not a trimmed one."""
    (at / "brief.md").write_text(BRIEF)
    replies = iter(["B", "confirm"])
    await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)},
                   params={"input": "brief.md"}, outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)),
                   local=local_env(at))
    (at / ROOT / "CHARTER.draft.md").write_text("I now want the target at 5.\n")  # an amendment, by hand
    replies = iter(["B", "confirm"])
    said = await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(at),
                                                        "reviewer": reviewer(False)},
                          params={"input": "brief.md"},
                          outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    briefs = dm._split((at / said).read_text())[1]
    assert "I now want the target at 5." in briefs and briefs.count("It must not drop rows.") == 1, briefs

    fresh = at / "fresh"
    fresh.mkdir()
    (fresh / "brief.md").write_text(BRIEF)
    try:
        await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(fresh),
                                                     "reviewer": reviewer(False)},
                       params={"input": "brief.md"}, outworlder=FakeOutworlder(reply="skip"), local=local_env(fresh))
    except Exception:  # noqa: BLE001
        pass  # stopped with Q-1 PENDING
    (fresh / "brief.md").write_text("We need a CSV importer.")  # a trimmed file: in the brief, but not the brief
    try:
        await run_fake(dm.kickoff, "resume", agents={"coordinator": kickoff_coordinator(fresh),
                                                     "reviewer": reviewer(False)},
                       params={"input": "brief.md"}, outworlder=FakeOutworlder(reply="confirm"), local=local_env(fresh))
    except Exception as why:  # noqa: BLE001
        assert "is not a brief it holds" in str(why), why
    else:
        raise AssertionError("a trimmed input file is not the brief the draft holds")


async def test_flow_note_is_one_line(at: Path) -> None:
    """A reason with a newline in it makes one `Flow note:` line, which survives a coordinator that
    keeps such lines and drops the rest."""
    await chartered(at)
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        if "The work window is over" in prompt:
            p = day_path(at)
            p.write_text("\n".join(line for line in p.read_text().splitlines()
                                   if not line.startswith("permission denied")) + "\nevening\n")
            return "evening"
        return base(prompt, **kw)

    replies = iter(["go", "confirm"])
    said = await run_fake(
        dm.daily_meeting, "",
        agents={"coordinator": FakeAgentDriver(reply=turn), "worker": worker(at),
                "reviewer": FakeAgentDriver(reply=json.dumps({"could_not_review": "cat failed:\npermission denied"}))},
        params={"brainstorm": "no", "patrol_hours": 0},
        outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    day = (at / said).read_text()
    assert day.count("Flow note:") == 1 and "cat failed: permission denied" in day, day


async def test_handwritten_draft_kept_until_replaced(at: Path) -> None:
    """A kickoff stopped before it writes its own draft leaves the human's CHARTER.draft.md as they wrote it."""
    (at / ROOT).mkdir(parents=True, exist_ok=True)
    draft = at / ROOT / "CHARTER.draft.md"
    draft.write_text(BRIEF)
    real = dm._with_brief

    def stopped(*_: Any) -> str:
        raise RuntimeError("stopped before the draft was written")

    dm._with_brief = stopped
    try:
        await run_fake(dm.kickoff, "", agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)},
                       outworlder=FakeOutworlder(reply="B"), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "stopped before the draft was written" in str(why), why
    else:
        raise AssertionError("the kickoff was to stop")
    finally:
        dm._with_brief = real
    assert draft.exists() and draft.read_text() == BRIEF


async def test_failed_commit_deletes_nothing(at: Path) -> None:
    """A commit that fails stops the day before anything is deleted: the brainstorm's raw reports stay, and the
    evening's cleanup never runs."""
    await chartered(at)
    prompts: list[str] = []
    base = plain_turn(at)

    def turn(prompt: str, **kw: Any) -> Any:
        prompts.append(prompt)
        return base(prompt, **kw)

    (at / ROOT / ".git" / "index.lock").write_text("")  # git cannot commit while the index is locked
    replies = iter(["go", "go", "confirm"])
    try:
        await run_fake(
            dm.daily_meeting, "",
            agents={"coordinator": FakeAgentDriver(reply=turn), "reviewer": reviewer(False), "ideator_a": ideator(at),
                    "ideator_b": ideator(at), "synth": synth(at), "worker": worker(at)},
            params={"brainstorm": "yes", "n_per_team": 1, "patrol_hours": 0},
            outworlder=FakeOutworlder(reply=lambda prompt, **_: next(replies)), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "git commit failed" in str(why), why
    else:
        raise AssertionError("a failed commit must stop the day")
    bs = day_path(at).with_name(f"{datetime.date.today().isoformat()}-bs")
    assert sorted(p.name for p in bs.iterdir()) == ["BRIEF.md", "SUMMARY.md", "a1.md", "b1.md"]
    assert not any("The work window is over" in p for p in prompts)


async def test_restart_runs_the_confirmed_roster(at: Path) -> None:
    """A day started again writes its briefs if the earlier run stopped before it had, then runs exactly the
    workers its plan named -- not an unfinished worker of an earlier day that the plan left out."""
    await chartered(at)
    old = at / ROOT / "workers" / "old"
    old.mkdir(parents=True)
    (old / "BRIEF.md").write_text(GOOD_BRIEF.replace("w1", "old"))
    ran: list[str] = []
    asked: list[str] = []
    base = plain_turn(at)

    def work(prompt: str, **_: Any) -> str:
        d = re.search(r"your directory is (\S+)/\.", prompt).group(1)
        ran.append(d.rsplit("/", 1)[-1])
        (at / d / "STOP").write_text("")
        return "ok"

    def turn(prompt: str, **kw: Any) -> Any:
        if "The plan is confirmed" in prompt:
            asked.append(prompt)
            if len(asked) == 1:
                return sandboxed(prompt)  # the run stops after the stamp, before any brief is written
            if len(asked) == 2:  # a worker named, its brief never written
                base(prompt, **kw)
                return json.dumps({"workers": ["w1", "ghost"]})
        if "The work window is over" in prompt:
            return "evening"
        return base(prompt, **kw)

    def day(human: FakeOutworlder) -> Any:
        return run_fake(dm.daily_meeting, "", agents={"coordinator": FakeAgentDriver(reply=turn),
                                                      "reviewer": reviewer(False), "worker": FakeAgentDriver(reply=work)},
                        params={"brainstorm": "no", "patrol_hours": 0}, outworlder=human, local=local_env(at))

    replies = iter(["go", "confirm"])
    try:
        await day(FakeOutworlder(reply=lambda prompt, **_: next(replies)))
    except Exception as why:  # noqa: BLE001
        assert "fencing it needs Landlock" in str(why), why
    else:
        raise AssertionError("the run was to stop")
    stamp = re.search(r"(?m)^Plan confirmed: .*$", day_path(at).read_text()).group(0)
    assert "PENDING" not in stamp and "workers:" not in stamp and not ran, (stamp, ran)

    try:  # the plan is confirmed: its briefs are written -- but one is missing
        await day(FakeOutworlder(reply="go"))
    except Exception as why:  # noqa: BLE001
        assert "ghost" in str(why) and "no BRIEF.md" in str(why), why
    else:
        raise AssertionError("a worker without a brief must stop the day")
    assert "workers:" not in day_path(at).read_text() and not ran, ran

    await day(FakeOutworlder(reply="go"))  # written again, then the fleet runs
    assert len(asked) == 3 and ran == ["w1"], (asked, ran)
    assert re.search(r"(?m)^Plan confirmed: 20.* -- workers: w1$", day_path(at).read_text())

    (at / ROOT / "workers" / "w1" / "STOP").unlink()
    ran.clear()
    await day(FakeOutworlder(reply="go"))  # straight to the fleet, with the same worker
    assert len(asked) == 3 and ran == ["w1"] and not (old / "STOP").exists(), (asked, ran)
    # An empty roster is an empty list after the marker, so any name reads back as itself.
    assert dm._roster("Plan confirmed: x -- workers:") == [] and dm._roster("Plan confirmed: x") is None
    assert dm._roster("Plan confirmed: x -- workers: (none), b") == ["(none)", "b"]


async def test_kickoff_commit_failure_says_how_to_recover(at: Path) -> None:
    """A kickoff whose last commit fails has adopted the charter already: it says to commit by hand, not to resume."""
    replies = iter(["B", "confirm"])

    def human(prompt: str, **_: Any) -> str:
        said = next(replies)
        if said == "confirm":
            (at / ROOT / ".git" / "index.lock").write_text("")  # git cannot commit while the index is locked
        return said

    try:
        await run_fake(dm.kickoff, "ship the toy importer",
                       agents={"coordinator": kickoff_coordinator(at), "reviewer": reviewer(False)},
                       outworlder=FakeOutworlder(reply=human), local=local_env(at))
    except Exception as why:  # noqa: BLE001
        assert "do not run the kickoff again" in str(why) and "commit -m 'kickoff: charter confirmed'" in str(why), why
    else:
        raise AssertionError("the last commit was to fail")
    assert (at / ROOT / "CHARTER.md").exists() and not (at / ROOT / "CHARTER.draft.md").exists()


async def main() -> None:
    dm.RETRY_SECONDS = 0.01  # a failure that may pass is tried again at once here
    with (tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b,
          tempfile.TemporaryDirectory() as c, tempfile.TemporaryDirectory() as d,
          tempfile.TemporaryDirectory() as e):
        at, away, fromfile, handwritten, blind = Path(a), Path(b), Path(c), Path(d), Path(e)
        for test, where in [(test_daily_refuses_without_charter, at), (test_kickoff_attended, at),
                            (test_daily_meeting_away_refused, at), (test_daily_meeting_attended, at),
                            (test_patrol_and_work_window, at), (test_kickoff_away_leaves_questions_pending, away),
                            (test_resume_after_review_skips_review, away), (test_kickoff_from_input, fromfile),
                            (test_human_written_draft_is_reviewed, handwritten),
                            (test_daily_keeps_briefs, fromfile),
                            (test_reviewer_that_cannot_read_stops_kickoff, blind)]:
            await test(where)
            print(f"PASS {test.__name__}")
    for test in (test_roles_need_no_fence, test_kickoff_review_cannot_run, test_day_review_cannot_run,
                 test_synth_failure_keeps_the_day, test_talk_passes_every_reply_on, test_readme_and_terminal_words,
                 test_fleet_fits_the_run_budget, test_time_params, test_briefs_match_the_charter,
                 test_resumed_review_has_the_task, test_resume_with_remembered_input, test_kickoff_input_edge_cases,
                 test_flow_note_is_one_line, test_handwritten_draft_kept_until_replaced,
                 test_failed_commit_deletes_nothing, test_restart_runs_the_confirmed_roster,
                 test_kickoff_commit_failure_says_how_to_recover):
        with tempfile.TemporaryDirectory() as fresh:
            await test(Path(fresh))
        print(f"PASS {test.__name__}")


def test_flows() -> None:
    """Every scenario above, in main's order: what pytest runs of this file."""
    asyncio.run(main())


# The scenarios share directories and run in order, so pytest collects only test_flows.
for _scenario in [f for n, f in list(globals().items()) if n.startswith("test_") and inspect.iscoroutinefunction(f)]:
    _scenario.__test__ = False  # type: ignore[attr-defined]


if __name__ == "__main__":
    asyncio.run(main())
