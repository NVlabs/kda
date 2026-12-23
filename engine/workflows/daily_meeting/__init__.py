# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Daily meeting -- agree a project with the human, then run a fleet of agents on it a day at a time.

For any project big enough to need more than one agent for more than a day: building something,
investigating something, writing something, improving something. Two steps, both run from the
project's directory (see README.md):

1. `daily_meeting:kickoff`, once: a coordinator drafts CHARTER.md (the outcome and what "done"
   means, constraints verbatim, invariants, resources, approvals, how the human takes part) from
   your words and the project,
   a reviewer in a fresh session checks it, every open question is put to you, the coordinator
   reads the charter back, and it is written only once you confirm it.
2. `daily_meeting:daily_meeting`, every day: the morning report, a talk about the day's
   division of labour, an optional brainstorm (two teams of N ideators, one synthesis), the
   day's plan reviewed and read back to you, then one Ralph loop per worker brief until the
   work window ends -- with the coordinator patrolling INBOX.md and the workers' notes -- and
   an evening report, STATUS.md rewritten and the day's cleanup, all committed to the root's
   own git repository.

    hmz run -f @eda/daily_meeting:kickoff -a coordinator=claude/<model>:high \\
        -a reviewer=codex/<model>:high -p budget.duration=PT2H "the outcome, deadline and constraints"
    hmz run -f @eda/daily_meeting:daily_meeting -a coordinator=claude/<model>:high \\
        -a reviewer=codex/<model>:high -a ideator_a=claude/<model>:high \\
        -a ideator_b=codex/<model>:high -a synth=claude/<model>:high \\
        -a worker=claude/<model>:high -p budget.duration=PT24H -p unattended=true "today: ..."

Any harness may fill any role; `ideator_a` and `ideator_b` are the two brainstorm teams, best
given to two different model families. Both flows talk to you, so start them from `hmz tui` (the terminal
interface). Under `hmz run` nobody is at the prompt: kickoff leaves its open questions PENDING
in CHARTER.draft.md and stops, and the daily meeting refuses to start unless `-p unattended=true`.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import re
import shlex
import time
from pathlib import Path
from typing import Literal, NamedTuple, NotRequired

from pydantic import BaseModel, Field

from hmz.flows import (
    Agent,
    AgentCollection,
    Budget,
    BudgetExceeded,
    DurationExceeded,
    EnvCollection,
    EnvFileNotFound,
    FilesEnvMixin,
    FlowContext,
    FlowParams,
    HarnessError,
    HarnessMissing,
    HarnessNotInstalled,
    HarnessRefused,
    HarnessSandboxed,
    HarnessUnrecoverable,
    LocalEnv,
    ModelUnavailable,
    Outworlder,
    Permission,
    ShellEnvMixin,
    UnsupportedOperation,
    flow,
)

_TEMPLATES = Path(__file__).parent / "templates"
CHARTER_T, OVERVIEW_T, STATUS_T, DAY_T, BRIEF_T, NOTES_T = (
    (_TEMPLATES / f"{name}.md").read_text(encoding="utf-8")
    for name in ("CHARTER", "OVERVIEW", "STATUS", "DAY", "BRIEF", "NOTES")
)

# What the root holds; anything else at its top level is cleaned away.
ROOT_ENTRIES = ("CHARTER.md", "CHARTER.draft.md", "OVERVIEW.md", "STATUS.md", "INBOX.md", "days", "workers", ".git")
STATUS_LINES, CHARTER_LINES = 150, 200
# Replies that adopt a read-back (a charter, a day's plan). Only here: in a conversation, "yes" or
# "ok" is an answer to the coordinator's last question, and goes to it.
CONFIRM = {"confirm", "confirmed", "yes", "y", "ok", "go", "lgtm",
           "确认", "确定", "好", "好的", "可以", "开始", "同意", "没问题"}
ENDS_TALK = {"go"}  # with an empty reply, where the frontend can send one
SKIP = {"skip", "跳过"}  # leaves a kickoff question PENDING; hmz's terminal sends no empty line
NO_TASK = {"resume", "继续"}  # a kickoff task meaning "no task": hmz's terminal starts no flow on ""

# ----------------------------------------------------------------------------- roles

# What every role runs under. hmz holds an agent to a narrower permission with an OS fence
# (Landlock on Linux, Seatbelt on a Mac) and refuses to start it where none can be put up --
# which a flow sees as HarnessSandboxed: on such a machine a reviewer held to read-only cannot
# run, and so reads nothing. `danger-full-access` lets an agent write the whole filesystem, root
# or not, and the network stays on: the fence is then open and none is put up.
# What a role may change is set by its skill and its prompts, not by a sandbox.
UNFENCED = Permission(preset="danger-full-access")

# Harness failures that trying again will not fix: the agent cannot run here as it is set up.
CANNOT_RUN = (HarnessSandboxed, HarnessNotInstalled, HarnessMissing, HarnessRefused, ModelUnavailable,
              HarnessUnrecoverable, UnsupportedOperation)
TRIES, RETRY_SECONDS = 2, 60.0  # for a failure that may pass: a rate limit, a dropped connection


class Workspace(LocalEnv, ShellEnvMixin, FilesEnvMixin):
    """The directory the run was started in: the project. The root lives under it."""


class Coordinator(Agent):
    """Talks with the human, keeps the root's documents, writes the briefs. Never does the work."""

    _skills = ("meeting-coordinator",)
    _permission = UNFENCED


class Reviewer(Agent):
    """Checks a charter or a day's plan in a fresh session, against the human's own words.

    It changes nothing, by its skill and its prompt -- not by a read-only grant, which needs an OS
    fence (see UNFENCED) and leaves a reviewer that cannot read, where none can be put up.
    """

    _skills = ("plan-review",)
    _permission = UNFENCED


class Ideator(Agent):
    """One brainstormer: reads the brief, writes one report, changes nothing else (by its prompt)."""

    _skills = ("brainstorm-report",)
    _permission = UNFENCED


class Synth(Agent):
    """Reads every report and ranks the ideas; writes only SUMMARY.md (by its prompt)."""

    _skills = ("brainstorm-synthesis",)
    _permission = UNFENCED


class Worker(Agent):
    """A long-running worker on one brief, started fresh every round."""

    _skills = ("ralph-worker",)
    _permission = UNFENCED


class Envs(EnvCollection):
    workspace: Workspace


class Review(BaseModel):
    """One review of a charter or a plan. Blockers and questions keep the loop going."""

    model_config = {"extra": "forbid"}

    blockers: list[str] = Field(
        default_factory=list,
        description="Problems that would make the document wrong or unusable: the human's words "
        "changed, a constraint restated stricter or looser than its source, a constraint nobody set, a "
        "worker with more than one job or no check, a required section missing. Each one line, "
        "with where.",
    )
    questions_for_human: list[str] = Field(
        default_factory=list,
        description="Things only the human can settle that the document does not yet ask. Each "
        "phrased neutrally, with its options.",
    )
    optional: list[str] = Field(default_factory=list, description="Improvements that are not blockers.")
    could_not_review: str = Field(
        default="",
        description="Blank if you read the documents and reviewed them. If you could not -- the files would not "
        "open, a command or tool failed -- say why here, and leave the other fields empty: a problem with your "
        "environment is not a problem with the document.",
    )


class ReviewImpossible(RuntimeError):
    """The reviewer could not read what it was to review: an environment problem, not a document one."""


class Roster(BaseModel):
    """The workers that run today."""

    model_config = {"extra": "forbid"}

    workers: list[str] = Field(description="The name of every worker whose BRIEF.md is to run today.")


class Brainstorming(BaseModel):
    model_config = {"extra": "forbid"}

    brainstorm: bool = Field(description="Whether today's plan, as agreed with the human, includes a brainstorm.")
    why: str = Field(description="One sentence.")


# ----------------------------------------------------------------------------- helpers


async def _read(env: Workspace, path: str) -> str | None:
    try:
        return (await env.read(path)).decode()
    except EnvFileNotFound:
        return None


async def _sh(env: Workspace, script: str) -> tuple[int, str, str]:
    return await env.exec(["bash", "-c", script])


async def _ls(env: Workspace, pattern: str) -> list[str]:
    """Paths matching a shell glob under the workdir, sorted."""
    code, out, _ = await _sh(env, f'shopt -s nullglob; for f in {pattern}; do echo "$f"; done')
    return sorted(line for line in out.splitlines() if line) if code == 0 else []


async def _ensure_root(env: Workspace, root: str) -> None:
    """The root exists and is a git repository of its own, so that a deletion is never a loss."""
    q = shlex.quote(root)
    code, _, err = await _sh(
        env,
        f"mkdir -p {q}/days {q}/workers && (test -d {q}/.git || git init -q {q}) && "
        # The root's history is its own: with no identity configured, commit under the flow's name.
        f"(git -C {q} config user.email >/dev/null || (git -C {q} config user.name daily_meeting && "
        f"git -C {q} config user.email daily_meeting@localhost))")
    if code:
        raise RuntimeError(f"{root}: could not set the root up: {err.strip()}")


async def _commit(env: Workspace, root: str, message: str, *,
                  then: str = "fix the root's git and run again") -> None:
    """Commits everything in the root. Raises if git fails: what is deleted after a commit must be in history."""
    q = shlex.quote(root)
    code, _, err = await _sh(
        env, f"cd {q} && git add -A && (git diff --cached --quiet || git commit -q -m {shlex.quote(message)})"
    )
    if code:
        raise RuntimeError(f"{root}: git commit failed ({err.strip()[:200]}); the files are written but not "
                           f"committed, so nothing after it was cleaned up -- {then}")


async def _log(env: Workspace, path: str, event: dict) -> None:
    event = {"at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), **event}
    old = await _read(env, path) or ""
    await env.write(path, (old + json.dumps(event, ensure_ascii=False) + "\n").encode())


def _lang(language: str) -> str:
    return language.strip() or "the language the human writes in"


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="minutes")


def _pending(text: str) -> list[str]:
    """The ids of the Open questions still answered PENDING."""
    found, current = [], ""
    for line in text.splitlines():
        if m := re.match(r"\s*-\s*(Q-\d+)\s*:", line):
            current = m.group(1)
        elif current and re.match(r"\s*-\s*Answer\s*:\s*PENDING\s*$", line):
            found.append(current)
            current = ""
    return found


def _answered(text: str) -> list[str]:
    """The ids of the Open questions the human has answered but nobody has folded in yet."""
    found, current = [], ""
    for line in text.splitlines():
        if m := re.match(r"\s*-\s*(Q-\d+)\s*:", line):
            current = m.group(1)
        elif current and re.match(r"\s*-\s*Answer\b", line) and not re.search(r":\s*PENDING\s*$", line):
            found.append(current)
            current = ""
    return found


def _question(text: str, qid: str) -> str:
    """The block of one Open question, as it stands in the file."""
    lines, out = text.splitlines(), []
    for i, line in enumerate(lines):
        if re.match(rf"\s*-\s*{re.escape(qid)}\s*:", line):
            out.append(line)
            for nxt in lines[i + 1 :]:
                if re.match(r"\s*-\s*Q-\d+\s*:", nxt) or nxt.startswith("#"):
                    break
                out.append(nxt)
            break
    return "\n".join(out).rstrip()


def _answer(text: str, qid: str, said: str) -> str:
    """The file with one question's PENDING answer replaced by the human's words, verbatim."""
    lines, inside = text.splitlines(), False
    for i, line in enumerate(lines):
        if re.match(rf"\s*-\s*{re.escape(qid)}\s*:", line):
            inside = True
        elif inside and (m := re.match(r"(\s*)-\s*Answer\s*:\s*PENDING\s*$", line)):
            pad = m.group(1)
            body = said.strip().splitlines()
            lines[i] = f"{pad}- Answer (the human, {_now()}): {body[0]}"
            lines[i + 1 : i + 1] = [f"{pad}  {more}" for more in body[1:]]
            break
    return "\n".join(lines) + "\n"


BRIEFS = ("<!-- The human's briefs, verbatim. The flow keeps everything below this line unchanged: "
          "do not edit it. It does not count toward the charter's length. -->")
KICKOFF_STATE = re.compile(r"(?m)^<!-- kickoff: (drafted|reviewed) -->\n?")
NOT_REVIEWED = re.compile(r"(?m)^<!-- not reviewed: .*-->\n?")
# Where this kickoff's briefs start among those at the draft's end: the ones before it came with the agreed
# charter, and are not the human's words this time.
KICKOFF_FROM = re.compile(r"(?m)^<!-- kickoff's own briefs: from (\d+) -->\n?")


def _split(text: str) -> tuple[str, str]:
    """A charter's own part, and the human's briefs appended below it (from the marker on, or "")."""
    at = text.find(BRIEFS)
    if at < 0:
        return text, ""
    return re.sub(r"\n*-{3}\s*$", "", text[:at].rstrip()), text[at:]


def _join(body: str, briefs: str) -> str:
    return body.rstrip() + "\n" + (f"\n---\n{briefs.rstrip()}\n" if briefs else "")


def _with_brief(briefs: str, brief: str, source: str) -> str:
    section = f"\n### Brief, {_now()} ({source})\n\n{brief.strip()}\n"
    return (briefs.rstrip() + "\n" if briefs else BRIEFS + "\n") + section


async def _keep(env: Workspace, path: str, briefs: str) -> None:
    """Put the human's briefs back exactly as they were, should anyone have touched them."""
    if not briefs:
        return
    text = await _read(env, path)
    if text is None:
        return
    body, held = _split(text)
    if held.rstrip() != briefs.rstrip():
        print(f"Warning: {path}: the human's briefs at its end were changed; putting them back.")
        await env.write(path, _join(body, briefs).encode())


def _state(text: str) -> str:
    m = KICKOFF_STATE.search(text)
    return m.group(1) if m else ""


def _brief_sections(briefs: str) -> list[tuple[str, str]]:
    """Each brief at a charter's end: its heading ("<time> (<where from>)"), and its words."""
    return [(head.strip(), words.strip()) for head, _, words in
            (piece.partition("\n") for piece in briefs.split("\n### Brief, ")[1:])]


def _first_own(text: str) -> int:
    """Where this kickoff's briefs start among the draft's (0: all of them)."""
    m = KICKOFF_FROM.search(text)
    return int(m.group(1)) if m else 0


def _set_state(text: str, state: str, note: str = "", first: int = 0) -> str:
    """The draft with the flow's marks: where the kickoff stands, why it is not reviewed (if not), and where
    its own briefs start (if not at the first)."""
    text = KICKOFF_FROM.sub("", NOT_REVIEWED.sub("", KICKOFF_STATE.sub("", text)))
    line = f"<!-- kickoff: {state} -->\n"
    if first:
        line += f"<!-- kickoff's own briefs: from {first} -->\n"
    if note:  # an HTML comment may not hold "--"
        line += f"<!-- not reviewed: {' '.join(note.split()).replace('--', '-')} -->\n"
    m = re.search(r"(?m)^Confirmed by the human:.*\n", text)
    if m:
        return text[: m.end()] + line + text[m.end():]
    first = text.find("\n") + 1
    return text[:first] + line + text[first:]


def _word(reply: str) -> str:
    return reply.strip().lower().rstrip(".!。！")


def _confirmed(reply: str) -> bool:
    return _word(reply) in CONFIRM


def _why(error: BaseException) -> str:
    """An error on one line, short enough for a note in a document."""
    return " ".join(f"{type(error).__name__}: {error}".split())[:300]


async def _fresh_turn(agent: Agent, prompt: str, *, env: Workspace, output_schema=None, tries: int = TRIES):
    """One turn in a fresh session, tried again after a failure that may pass.

    Raises the HarnessError at once where the agent cannot run here (CANNOT_RUN), or once `tries` are
    spent.
    """
    for attempt in range(1, tries + 1):
        try:
            session = await agent.spawn()
            if output_schema is None:
                return await agent.run(prompt, session=session, env=env)
            return await agent.run(prompt, session=session, env=env, output_schema=output_schema)
        except BudgetExceeded:
            raise
        except CANNOT_RUN:
            raise
        except HarnessError as why:
            if attempt == tries:
                raise
            print(f"Warning: {agent.role} failed ({_why(why)}); trying again in {RETRY_SECONDS:.0f} s.")
            await asyncio.sleep(RETRY_SECONDS)
    raise AssertionError("unreachable")


async def _talk(coordinator: Coordinator, talk, human: Outworlder, person, env: Workspace, said: str,
                *, max_turns: int = 30) -> list[str]:
    """Coordinator and human take turns until the human answers `go` (or with nothing).

    Anything else the human says -- "yes", "ok" and "好" included, which answer the coordinator's last
    question -- goes to the coordinator and is kept. Returns all of it, verbatim: it is what the day's
    decisions are made of.
    """
    heard: list[str] = []
    for _ in range(max_turns):
        answered = await coordinator.run(said, session=talk, env=env)
        if human.away:
            break
        reply = (await human.run(f"{answered}\n\n{TALK_HINT}", session=person, env=env)).strip()
        if not reply or _word(reply) in ENDS_TALK:
            break
        heard.append(reply)
        said = f"The human said, verbatim:\n\n{reply}"
    return heard


async def _review(coordinator: Coordinator, talk, reviewer: Reviewer, env: Workspace, *, what: str,
                  paths: str, heard: str, rounds: int, after=None) -> bool:
    """A fresh reviewer each round; the coordinator revises until nothing blocks or the rounds run out.

    Returns True once at least one review was done. Raises ReviewImpossible where a review could not be
    done -- the reviewer could not run, kept failing, or could not read the documents -- so that an
    unreviewed document never passes as reviewed.
    """
    done, prior = False, ""
    for n in range(1, rounds + 1):
        try:
            found: Review = await _fresh_turn(
                reviewer,
                REVIEW.format(what=what, paths=paths, heard=heard or "(nothing new)", n=n, rounds=rounds,
                              prior=prior),
                env=env, output_schema=Review)
        except HarnessError as why:
            raise ReviewImpossible(f"review {n} of the {what} could not be done ({_why(why)}) -- fix the "
                                   "reviewer's environment (or pick another -a reviewer=...) and run again") from why
        if found.could_not_review.strip():
            raise ReviewImpossible(f"the reviewer could not review the {what}: {found.could_not_review.strip()} "
                                   "-- fix its environment (or pick another -a reviewer=...) and run again")
        done = True
        if not found.blockers and not found.questions_for_human:
            return done
        blockers = "\n".join(f"- {b}" for b in found.blockers) or "- none"
        questions = "\n".join(f"- {q}" for q in found.questions_for_human) or "- none"
        answer = await coordinator.run(
            REVISE.format(what=what, paths=paths, blockers=blockers, questions=questions,
                          optional="\n".join(f"- {o}" for o in found.optional) or "- none"),
            session=talk, env=env)
        prior = (f"\nThe review of round {n} found these blockers:\n{blockers}\n\nand these questions for the "
                 f"human:\n{questions}\n\nThe coordinator answered, after revising:\n{answer.strip()}\n")
        if after is not None:
            await after()
    return done


async def _confirm(coordinator: Coordinator, talk, human: Outworlder, person, env: Workspace,
                   readback: str, *, heard: list[str], tries: int = 6, after=None, note: str = "") -> str | None:
    """Read back, then correct, until the human confirms in so many words.

    Returns the human's confirming reply, verbatim, for the stamp that records it; None if they did not
    confirm, or nobody is there. `note` is the flow's own word to the human, put above every read-back.
    """
    if human.away:
        return None
    said = await coordinator.run(readback, session=talk, env=env)
    for _ in range(tries):
        shown = (f"{note}\n\n" if note else "") + f"{said}\n\n{CONFIRM_HINT}"
        reply = (await human.run(shown, session=person, env=env)).strip()
        if human.away:
            return None
        if _confirmed(reply):
            return reply
        if not reply:
            continue
        heard.append(reply)
        said = await coordinator.run(CORRECT.format(reply=reply), session=talk, env=env)
        if after is not None:
            await after()
    return None


def _in_words(reply: str) -> str:
    """How a stamp records the reply that confirmed it."""
    return f', in their words: "{reply}"'


async def _root_strays(env: Workspace, root: str) -> list[str]:
    q = shlex.quote(root)
    _, out, _ = await _sh(env, f"ls -A {q}")
    return [name for name in out.split() if name not in ROOT_ENTRIES]


async def _lines(env: Workspace, path: str) -> int:
    return len((await _read(env, path) or "").splitlines())


# ----------------------------------------------------------------------------- shared prompts

CONFIRM_HINT = ("Reply `confirm` (or 确认) to adopt this as it stands. Anything else you write is "
                "taken as a correction, recorded in your own words.")
TALK_HINT = "(Reply `go` when there is nothing more to discuss; anything else goes to the coordinator.)"

REVIEW = """Review the {what} at {paths} -- round {n} of at most {rounds} -- following your plan-review \
skill. Read the files themselves, and the repository wherever a fact needs checking.

The human's own words this time, verbatim (they must reach the documents unchanged -- not \
stricter, not looser, not paraphrased into something else):

{heard}

Answer in the schema. Only what would make the document wrong or unusable is a blocker; on a \
later round, check the earlier blockers and what changed for them rather than starting over.
{prior}"""

REVISE = """A reviewer read the {what} at {paths} in a fresh session. Fix every blocker in the files, \
or, where you disagree, say why in one line in your reply. Add each question for the human that \
the documents do not yet ask to the Open questions of the charter (neutral, with options, \
`Answer: PENDING`) -- or, for a day's plan, to the plan's text for the read-back. Optional points \
are yours to take or leave. Reply in a few lines.

Blockers:
{blockers}

Questions for the human:
{questions}

Optional:
{optional}"""

CORRECT = """The human answered the read-back with this, verbatim:

{reply}

If it is an instruction or a decision, record it verbatim as a new DEC entry in the charter (or \
amend the entry it corrects, saying which), and change the documents to match -- OVERVIEW.md, the \
human's one-page overview in the root, included. If it is a question, answer it. Then read back \
again: the same short message, with what changed marked."""

# ----------------------------------------------------------------------------- kickoff


class KickoffAgents(AgentCollection):
    coordinator: Coordinator
    reviewer: Reviewer
    human: Outworlder


class KickoffParams(FlowParams):
    root: str = ".hmz/meeting"
    """Where the meeting's documents live, relative to the project; its own git repository."""
    input: str = ""
    """A file the human wrote: what they want, in their own words. Kept verbatim at the end of the
    charter, and every requirement in it becomes a DEC entry quoting it. The task may then be blank
    (or `resume`). hmz remembers params: clear this once the charter is agreed, or the next kickoff
    takes the same file as a new brief."""
    sources: str = ""
    """Comma-separated paths or links to read as reference: a spec, a policy, earlier notes. What they
    say is evidence with a source, not the human's word."""
    language: str = ""
    """What the coordinator talks to the human in; blank for the language the human writes in.
    The documents' headings stay in English."""
    review_rounds: int = Field(default=3, ge=1)
    """Reviewer rounds on the draft. At least one: the charter is never adopted unreviewed."""


RESUME_HOW = ("the task `resume`, with the param `input` cleared or left as it was -- the same file, "
              "unchanged")

KEEP_BRIEFS = """ Everything from the line `<!-- The human's briefs, verbatim. ...` to the end of the \
file is the human's own brief, kept by the flow: leave it exactly as it is, and write above it."""

WORDS_TASK = "the human's request below as one DEC entry, verbatim"
WORDS_BRIEF = """every requirement, decision and preference in the human's brief at the end of the file \
as its own DEC entry, quoting the brief word for word and citing where in it (never a paraphrase, \
never stricter or looser; a point the brief leaves unclear becomes an Open question instead)"""

DRAFT = """You are the coordinator, and this is the project's kickoff: nothing is agreed yet. \
{draft} holds the charter template. Fill it in, in place, following the kickoff section of your \
meeting-coordinator skill (the headings stay; fill every section).{keep}

Read before you write: what is already in the project directory, and {sources}. Fill in \
everything you can establish from evidence, with its source. Copy every constraint verbatim with \
its source -- never a paraphrase, never stricter. Record {words}. Everything you cannot establish \
and that only the human can settle (what done means and how it is checked, whether the deadline \
is hard, how an unclear constraint is read, what needs their approval, how they want to be \
reached, ...) becomes an Open question: neutral, with options, `Answer: PENDING`. Ask what \
matters; do not pad. Write nothing outside {draft}. Reply in a few lines, in {language}.

{request}"""

AMEND = """You are the coordinator. The charter at {charter} is agreed; the human wants it changed. \
{draft} holds a copy of it: change the copy in place. Record {words}, saying which earlier entry \
each replaces, if any; change the sections they touch; and turn whatever only the human can settle \
into Open questions (neutral, with options, `Answer: PENDING`). Read {sources} where it helps. \
Write nothing else.{keep} Reply in a few lines, in {language}.

{request}"""

RESUME = """You are the coordinator, picking up an unfinished kickoff: the draft charter is at \
{draft}. Read it and your meeting-coordinator skill; the human may have answered some of its Open \
questions in the file since.{keep} Reply in one line, in {language}."""

INTEGRATE = """Every Open question in {draft} now has the human's answer, written in verbatim. Fold \
each into the charter: an answer that decides something becomes a DEC entry, verbatim, and the \
sections it settles are filled in from it. Remove the answered questions. If an answer opens a \
new question, add it as a new Open question with `Answer: PENDING`. Reply in one line."""

WRITE_OVERVIEW = """Every question is answered. Write {overview}: the human's one-page overview of the \
charter at {draft}, in {language} (headings too), from this template. It is how the human makes sure \
nobody misunderstood them, so: plain words; in the table, a short quote of their own words next to the \
reading the agents will act on -- every DEC entry, interpretations spelled out; every assumption you \
made rather than were told under "What we assumed ourselves"; anything in their brief you did not \
turn into a DEC entry, and why, under "Not settled yet". Restate the charter; add nothing to it. \
Reply in one line.

{template}"""

READBACK_CHARTER = """Tell the human, in {language}, in a few lines: the overview is at {overview} (and \
the full charter at {draft}); ask them to read the overview and check that nothing in it is a \
misunderstanding; point out the two or three readings or assumptions most likely to be wrong. End by \
asking whether it is right."""

INIT_STATUS = """The charter at {charter} is confirmed. Write {status} from this template, from the \
charter and what you found in the project (where each done-check stands, what is already known, \
claims earlier work makes, each with its evidence type). Reply in one line.

{template}"""


@flow(agents=KickoffAgents, envs=Envs, params=KickoffParams, name="kickoff",
      description="Agree a project's charter with the human: outcome, done-checks, constraints, approvals.")
async def kickoff(task: str, *, agents: KickoffAgents, envs: Envs, params: KickoffParams,
                  ctx: FlowContext) -> str:
    """Draft CHARTER.md, have it reviewed, put every open question to the human, read it back, confirm.

    What the human wants comes as the task, as a file (`input`), or both -- or as a CHARTER.draft.md
    they wrote themselves, which is taken as their brief. Either way it is reviewed before they are asked.
    """
    ws, root = envs["workspace"], params.root.rstrip("/")
    coordinator, reviewer, human = agents["coordinator"], agents["reviewer"], agents["human"]
    charter, draft, status = f"{root}/CHARTER.md", f"{root}/CHARTER.draft.md", f"{root}/STATUS.md"
    language = _lang(params.language)
    await _ensure_root(ws, root)
    agreed = await _read(ws, charter)
    held = await _read(ws, draft)
    said = task.strip()
    if _word(said) in NO_TASK:  # hmz's terminal starts no flow on an empty line
        said = ""

    brief, source = "", ""
    by_hand = held is not None and not _state(held)  # a draft the human wrote: their brief
    if params.input:  # which hmz remembers: on a later run it may be a brief already taken in, word for word
        got = await _read(ws, params.input)
        if got is None:
            raise ValueError(f"{params.input}: input file not found (clear the param `input` if it is not wanted)")
        if not got.strip():
            raise ValueError(f"{params.input}: input file is empty")
        taken = [words for _, words in _brief_sections(_split(held if held and not by_hand else agreed or "")[1])]
        if held is not None and not by_hand:
            if got.strip() not in taken:
                raise ValueError(f"{draft} is left from an unfinished kickoff, and {params.input} is not a brief it "
                                 f"holds: finish it ({RESUME_HOW}), or delete it to start over")
        elif got.strip() in taken:
            if not said and not by_hand:
                raise ValueError(f"{params.input} is already among the charter's briefs: clear the param `input` "
                                 "(hmz remembers it), and give the change you want as the task or a new file")
            print(f"Warning: {params.input} is already among the charter's briefs, so it is not added again; "
                  "clear the param `input`.")
        elif by_hand:
            raise ValueError(f"{draft} was written by hand, and the param `input` names another brief, "
                             f"{params.input}: keep one -- clear `input`, or put the draft's words in that file")
        else:
            brief, source = got, params.input
    if held is not None and said:
        raise ValueError(f"{draft} is left from an unfinished kickoff: finish it ({RESUME_HOW}), or delete it to "
                         "start over")
    if by_hand:
        # Written by the human, not by a kickoff: it is their brief, and is drafted from like any other. The
        # file stays until the new draft, which carries it among its briefs, is written over it.
        brief, source = held, f"{draft}, as the human wrote it"
        held = None
    if held is None and not said and not brief.strip():
        raise ValueError("kickoff needs the project in your own words -- the outcome, the deadline, where the "
                         "constraints are -- as the task, or as a file: the param `input` (-p input=<path>, or "
                         "in the hmz tui flow menu, /flow)"
                         + ("; with a charter agreed, the change you want" if agreed is not None else ""))

    talk, person = await coordinator.spawn(), await human.spawn()
    heard = [w for w in (said, f"(the brief, {source})\n{brief.strip()}" if brief else "") if w]

    if held is not None:  # an unfinished kickoff of ours
        briefs = _split(held)[1]
        keep = KEEP_BRIEFS if briefs else ""
        await coordinator.run(RESUME.format(draft=draft, keep=keep, language=language), session=talk, env=ws)
        reviewed = _state(held) == "reviewed"
        first = _first_own(held)
        for head, words in _brief_sections(briefs)[first:]:  # what the human said this kickoff, task and files
            heard.append(f"(the human's words, {head})\n{words}")
    else:
        old_body, briefs = _split(agreed) if agreed is not None else (CHARTER_T, "")
        first = len(_brief_sections(briefs))  # the agreed charter's briefs are not this kickoff's words
        if said:  # kept too, so that a review on a later run still has the human's words to check against
            briefs = _with_brief(briefs, said, "the task")
        if brief:
            briefs = _with_brief(briefs, brief, source)
        if agreed is not None:
            old_body = re.sub(r"(?m)^Confirmed by the human:.*$", "Confirmed by the human: PENDING", old_body, count=1)
        await ws.write(draft, _join(_set_state(old_body, "drafted", first=first), briefs).encode())
        keep = KEEP_BRIEFS if briefs else ""
        words = " and ".join(w for w in (WORDS_TASK if said else "", WORDS_BRIEF if brief else "") if w)
        request = (f"The human's request, verbatim:\n\n{said}" if said
                   else "The human's request is the brief at the end of the file.")
        sources = (", ".join(x.strip() for x in params.sources.split(",") if x.strip())
                   or "anything the request points at")
        prompt = (AMEND if agreed is not None else DRAFT).format(
            charter=charter, draft=draft, keep=keep, words=words, sources=sources, language=language, request=request)
        await coordinator.run(prompt, session=talk, env=ws)
        await _keep(ws, draft, briefs)
        written = await _read(ws, draft)
        if written is None:
            raise RuntimeError(f"{draft} is gone: the coordinator removed it")
        await ws.write(draft, _set_state(written, "drafted", first=first).encode())  # whatever was rewritten
        reviewed = False

    async def guard() -> None:
        await _keep(ws, draft, briefs)

    if not reviewed:
        # Nothing goes to the human before the draft is reviewed, and an unreviewed draft is never adopted:
        # a review that cannot be done stops the kickoff here, the draft kept and marked with why.
        try:
            await _review(coordinator, talk, reviewer, ws, what="draft charter", paths=draft,
                          heard="\n\n".join(heard), rounds=params.review_rounds, after=guard)
        except ReviewImpossible as why:
            text = await _read(ws, draft)
            if text is not None:
                await ws.write(draft, _set_state(text, "drafted", note=str(why), first=first).encode())
            await _commit(ws, root, "kickoff: draft charter, not reviewed")
            raise ReviewImpossible(f"{why}. The draft is kept; to go on, run daily_meeting:kickoff with "
                                   f"{RESUME_HOW}.") from None
        text = await _read(ws, draft)
        if text is None:
            raise RuntimeError(f"{draft} is gone: the coordinator removed it")
        await ws.write(draft, _set_state(text, "reviewed", first=first).encode())

    # Every open question goes to the human, one at a time; new ones an answer opens go too.
    for _ in range(5):
        text = await _read(ws, draft) or ""
        if not human.away:
            for qid in _pending(text):
                answer = (await human.run(
                    f"{_question(text, qid)}\n\nAnswer in your own words (or with a letter). `skip` leaves it "
                    "PENDING.", session=person, env=ws)).strip()
                if answer and _word(answer) not in SKIP:
                    text = _answer(text, qid, answer)
                    heard.append(f"{qid}: {answer}")
            await ws.write(draft, text.encode())
        if _pending(text) or not _answered(text):
            break
        await coordinator.run(INTEGRATE.format(draft=draft), session=talk, env=ws)
        await guard()
    await _commit(ws, root, "kickoff: draft charter")
    if left := _pending(await _read(ws, draft) or ""):
        raise ValueError(f"{draft}: {', '.join(left)} still PENDING. Answer them in the file (replace PENDING), then "
                         f"run daily_meeting:kickoff again from hmz tui to be asked the rest: {RESUME_HOW}.")

    overview = f"{root}/OVERVIEW.md"
    for _ in range(2):
        await coordinator.run(WRITE_OVERVIEW.format(overview=overview, draft=draft, language=language,
                                                    template=OVERVIEW_T), session=talk, env=ws)
        if (await _read(ws, overview) or "").strip():
            break
    else:
        raise RuntimeError(f"the coordinator wrote no {overview}")
    await guard()
    yes = await _confirm(coordinator, talk, human, person, ws,
                         READBACK_CHARTER.format(overview=overview, draft=draft, language=language),
                         heard=heard, after=guard)
    if yes is None:
        raise ValueError(f"{draft}: the charter was not confirmed, so nothing was adopted. Run "
                         f"daily_meeting:kickoff again from hmz tui to read it back and confirm: {RESUME_HOW}.")

    await guard()
    text = KICKOFF_FROM.sub("", NOT_REVIEWED.sub("", KICKOFF_STATE.sub("", await _read(ws, draft) or "")))
    text = re.sub(r"(?m)^Confirmed by the human:.*$",
                  lambda _: f"Confirmed by the human: {_now()}{_in_words(yes)}", text, count=1)
    await ws.write(charter, text.encode())
    await _sh(ws, f"rm -f {shlex.quote(draft)}")
    if await _read(ws, status) is None:
        await coordinator.run(INIT_STATUS.format(charter=charter, status=status, template=STATUS_T),
                              session=talk, env=ws)
    if await _read(ws, f"{root}/INBOX.md") is None:
        await ws.write(f"{root}/INBOX.md", b"")
    done = "kickoff: charter confirmed" if agreed is None else "kickoff: charter amended"
    q = shlex.quote(root)
    await _commit(ws, root, done, then=f"the charter is adopted and its draft gone, so do not run the kickoff again: "
                  f"fix the root's git, then commit it yourself: git -C {q} add -A && git -C {q} commit -m '{done}'")
    return charter


# ----------------------------------------------------------------------------- brainstorm


class BrainstormAgents(AgentCollection):
    ideator_a: Ideator
    ideator_b: Ideator
    synth: Synth


class BrainstormParams(FlowParams):
    out_dir: str = "brainstorm"
    """Where BRIEF.md, the reports and SUMMARY.md go, relative to the workspace."""
    n_per_team: int = 10
    """How many ideators in each team (the `ideator_a` role, and the `ideator_b` role)."""
    language: str = ""
    """What the reports are written in; blank for the language of the brief."""
    lenses: str = "open,blind,critic,evidence"
    """Comma-separated lenses handed out round-robin to each team's ideators."""


TEAMS = ("ideator_a", "ideator_b")  # the ideator roles; any harness may fill either


def _ideators(n_per_team: int) -> list[tuple[str, str, int]]:
    """Each ideator: its tag, which names its report (`a1`, `b3`: its team's letter and its number in the
    team), the role it fills, and that number."""
    return [(f"{team.rsplit('_', 1)[-1]}{i}", team, i) for team in TEAMS for i in range(1, n_per_team + 1)]


def _tags(n_per_team: int) -> list[str]:
    return [tag for tag, _, _ in _ideators(n_per_team)]


IDEATE = """Read {out}/BRIEF.md and follow it exactly. You are read-only: do not change any \
existing file, start jobs, or push anything. Write your report in {lang} to {out}/{tag}.md. \
Your tag is {tag}. Your lens is **{lens}**: {lens_text}"""

LENSES = {
    "open": "anything within the hard constraints; earlier work is reference, not a limit.",
    "blind": "do NOT read earlier brainstorm rounds, any SUMMARY.md, or the Claims in STATUS.md. Start from "
    "the goal, the hard constraints and the raw facts only, and reason from first principles.",
    "critic": "take the strongest settled verdicts -- 'done', 'does not work', 'impossible', 'not worth it' "
    "(the Claims in STATUS.md, and the notes) -- and try to break them: was each verified, or estimated and "
    "inherited, and does it hold beyond the one approach that was tried?",
    "evidence": "start from the raw evidence -- results, logs, data, feedback, the sources themselves -- and "
    "explain what is left unexplained, and every place where two sources disagree.",
}

SYNTH = """{n} brainstorm reports on the brief {out}/BRIEF.md are in {out}/ ({tags}). \
Lenses: {lenses}. Read the brief and every report, then write {out}/SUMMARY.md in {lang}, \
following your brainstorm-synthesis skill: conclusion first; ideas ranked by value / \
cost-to-check with the cheapest experiment for each; claims under attack; every report's most \
underrated idea; every surprise, unranked; what needs the human. Missing reports: {missing}."""


@flow(agents=BrainstormAgents, envs=Envs, params=BrainstormParams, name="brainstorm")
async def brainstorm(task: str, *, agents: BrainstormAgents, envs: Envs,
                     params: BrainstormParams, ctx: FlowContext) -> str:
    """Two teams of N ideators in parallel on one brief, then one ranked SUMMARY.md.

    An ideator that cannot run, or fails, is a missing report, named with why. A synthesizer that
    cannot run leaves no SUMMARY.md and says so in what this returns; it does not raise.
    """
    ws, out = envs["workspace"], params.out_dir.rstrip("/")
    if task.strip() and await _read(ws, f"{out}/BRIEF.md") is None:
        await _sh(ws, f"mkdir -p {shlex.quote(out)}")
        await ws.write(f"{out}/BRIEF.md", task.encode())
    lang = params.language or "the language of the brief"

    async def ideate(agent: Ideator, tag: str, lens: str) -> None:
        session = await agent.spawn()
        await agent.run(IDEATE.format(out=out, lang=lang, tag=tag, lens=lens, lens_text=LENSES[lens]),
                        session=session, env=ws)

    lenses = [x.strip() for x in params.lenses.split(",") if x.strip() in LENSES] or ["open"]
    ideators = _ideators(params.n_per_team)
    tags = [tag for tag, _, _ in ideators]
    lens = {tag: lenses[(i - 1) % len(lenses)] for tag, _, i in ideators}
    results = await asyncio.gather(*(ideate(agents[role], tag, lens[tag]) for tag, role, _ in ideators),
                                   return_exceptions=True)
    failed: dict[str, str] = {}
    for t, r in zip(tags, results, strict=True):
        if isinstance(r, BudgetExceeded):
            raise r
        if isinstance(r, BaseException):
            failed[t] = _why(r)
    done = [t for t in tags if await _read(ws, f"{out}/{t}.md") is not None]
    missing = [f"{t} ({failed[t]})" if t in failed else t for t in tags if t not in done]
    for t in failed:
        print(f"Warning: ideator {t} could not run or failed: {failed[t]}")
    if not done:
        return f"no SUMMARY.md: no ideator wrote a report ({'; '.join(missing)[:600]})"
    try:
        await _fresh_turn(agents["synth"], SYNTH.format(
            n=len(done), out=out, tags=", ".join(done), lang=lang,
            lenses=", ".join(f"{t}={lens[t]}" for t in tags), missing=", ".join(missing) or "none"), env=ws)
    except HarnessError as why:
        print(f"Warning: the synthesizer could not run or failed ({_why(why)}); the reports in {out}/ are unsummarized.")
        return f"no SUMMARY.md: the synthesizer could not run or failed ({_why(why)}); {len(done)}/{len(tags)} reports are in {out}/"
    if not (await _read(ws, f"{out}/SUMMARY.md") or "").strip():
        return f"no SUMMARY.md: the synthesizer wrote none; {len(done)}/{len(tags)} reports are in {out}/"
    return f"{out}/SUMMARY.md ({len(done)}/{len(tags)} reports)"


# ----------------------------------------------------------------------------- fleet


class FleetAgents(AgentCollection):
    worker: Worker


class FleetParams(FlowParams):
    root: str = ".hmz/meeting"
    """Every <root>/workers/<name>/BRIEF.md without a STOP beside it is one worker."""
    only: str = ""
    """Comma-separated worker names to run; empty runs every brief found."""
    max_failures: int = 5
    """Consecutive failed rounds after which one worker is given up on (the rest go on)."""


ROUND = """{brief}

---
(Ralph loop, round {n}. You start with no memory; your directory is {dir}/. Read \
{root}/CHARTER.md, {root}/STATUS.md and {dir}/NOTES.md -- what earlier rounds left you -- and the \
Coordinator messages at the end of your brief. Keep NOTES.md as its headings say: State current \
(at most 60 lines), Findings with each fact labelled, Surprises appended -- anything that did not \
behave as expected, even off your job, even if it looks unimportant -- and Resources held listing \
everything you created outside {dir}/. Write nowhere else in {root}/. When the job is completely \
finished: write the Result section, release what Resources held lists (or say why it stays), \
and create {dir}/STOP.)"""


async def _ralph(worker: Worker, ws: Workspace, root: str, name: str, max_failures: int) -> str:
    d = f"{root}/workers/{name}"
    if await _read(ws, f"{d}/NOTES.md") is None:
        await ws.write(f"{d}/NOTES.md", NOTES_T.replace("<name>", name).encode())
    n, failures = 0, 0
    while await _read(ws, f"{d}/STOP") is None:
        n += 1
        brief = await _read(ws, f"{d}/BRIEF.md") or ""  # re-read: the coordinator may have added a message
        try:
            session = await worker.spawn()
            await worker.run(ROUND.format(brief=brief, n=n, dir=d, root=root), session=session, env=ws)
            failures = 0
            await _log(ws, f"{d}/ralph.jsonl", {"round": n, "ok": True})
        except BudgetExceeded:
            raise
        except HarnessError as why:
            failures += 1
            await _log(ws, f"{d}/ralph.jsonl", {"round": n, "ok": False, "error": str(why)[:500]})
            if failures >= max_failures:
                return f"{name}: gave up after {failures} failed rounds"
            await asyncio.sleep(min(600, 30 * 2**failures))  # rate limits: back off
    return f"{name}: STOP after {n} rounds"


@flow(agents=FleetAgents, envs=Envs, params=FleetParams, name="fleet")
async def fleet(task: str, *, agents: FleetAgents, envs: Envs, params: FleetParams,
                ctx: FlowContext) -> str:
    """One Ralph loop per worker brief, all at once, until each writes STOP or the budget ends."""
    ws, root = envs["workspace"], params.root.rstrip("/")
    names = [p.split("/")[-2] for p in await _ls(ws, f"{shlex.quote(root)}/workers/*/BRIEF.md")]
    names = [n for n in names if await _read(ws, f"{root}/workers/{n}/STOP") is None]
    if params.only:
        wanted = {n.strip() for n in params.only.split(",")}
        names = [n for n in names if n in wanted]
    if not names:
        return f"no {root}/workers/*/BRIEF.md to run"
    results = await asyncio.gather(
        *(_ralph(agents["worker"], ws, root, n, params.max_failures) for n in names), return_exceptions=True)
    for r in results:
        if isinstance(r, BudgetExceeded):
            raise r
    return "\n".join(r if isinstance(r, str) else f"{n}: {type(r).__name__}: {r}"
                     for n, r in zip(names, results, strict=True))


# ----------------------------------------------------------------------------- the day


class MeetingAgents(AgentCollection):
    coordinator: Coordinator
    reviewer: Reviewer
    worker: Worker
    ideator_a: NotRequired[Ideator]
    """The brainstorm's roles, needed only on a day that brainstorms."""
    ideator_b: NotRequired[Ideator]
    synth: NotRequired[Synth]
    human: Outworlder


class MeetingParams(FlowParams):
    root: str = ".hmz/meeting"
    language: str = ""
    """What the coordinator talks to the human in; blank for the language the human writes in."""
    brainstorm: Literal["ask", "yes", "no"] = "ask"
    """`ask`: the coordinator proposes and the human decides in the meeting."""
    n_per_team: int = 10
    review_rounds: int = Field(default=2, ge=1)
    """Reviewer rounds on the day's plan. At least one: a plan nobody reviewed is marked so."""
    work_hours: float = Field(default=22.0, ge=0)
    """How long the fleet runs at most; 0 for no fleet. It is cut shorter to end `reserve_hours` before the run's
    budget.duration does, and is stopped mid-turn when its time is up."""
    reserve_hours: float = Field(default=1.0, gt=0)
    """Kept, out of the run's budget.duration, for the evening report, STATUS.md and the commit."""
    patrol_hours: float = Field(default=2.0, ge=0)
    """How often the coordinator reads INBOX.md and the workers' notes while the fleet runs; 0 for never."""
    deep_cleanup_days: int = 7
    """Days between deep cleanups, which the coordinator proposes in the morning report."""
    max_failures: int = 5
    unattended: bool = False
    """Run with nobody at the prompt: the plan stays within the charter, unconfirmed, and says so."""


MORNING = """You are the coordinator; today is {day}. Read {root}/CHARTER.md, {root}/STATUS.md, \
{root}/INBOX.md, the latest {root}/days/*.md, and every {root}/workers/*/NOTES.md and BRIEF.md. \
Then write the Morning report section of {day_file} -- create the file from the template below if \
it does not exist -- and give the human that report, in {language}, in plain words they can follow without opening the files \
(no name or abbreviation you or the workers made up, unless explained on the spot), following the \
daily-report section of your meeting-coordinator skill: what changed, each fact labelled verified / inferred / \
guessed; the Surprises, 5 to 10, unfiltered -- everything new in the workers' Surprises, including what \
was dismissed as unimportant; what stands between now and done, and which CLM entries rule out which \
directions; the DEC entries due for revisit; your proposal for today (each worker one job, its deliverable and check\
{brainstorm_q}).{cleanup}

Write no plan and no briefs yet: this is a conversation, and the human has the last word. \
{inbox}Today's word from the human:

{task}

Template for {day_file}:

{template}"""

DEEP_CLEANUP = """ A deep cleanup is due: go over the whole project for branches, worktrees, \
processes, temporary files and logs nobody's Resources held claims, check {root}/STATUS.md and \
{root}/CHARTER.md against their limits, and write what you would delete, and why nobody needs it, \
under Cleanup proposal. Delete nothing yet."""

BRAINSTORM_ASK = """From the conversation so far: does today's plan, as the human agreed it, include \
a brainstorm? Answer in the schema."""

BRAINSTORM_BRIEF = """Write the brief for a brainstorm round to {out}/BRIEF.md (in {language}), \
following the brainstorm section of your meeting-coordinator skill: the question; what is NOT a \
constraint this time; the hard constraints only, each with its source; the facts and where to read them; \
read-only; the report format (at most 150 lines, at least one idea nobody else will think of, a \
most-underrated idea, each idea with a one-day experiment that proves or kills it, a Surprises list). \
Ideators get lenses (open / blind / critic / evidence), so point at what stands between now and \
done and at the Claims, rather than restating conclusions. Reply in one line."""

AFTER_BRAINSTORM = """The brainstorm is done: {summary}. Read {out}/SUMMARY.md, check its strongest \
claims against the files, and tell the human, in {language}, what you would act on today and what \
not, and why -- then its Surprises, unfiltered. The brainstorm is advice; the human decides."""

AFTER_NO_SUMMARY = """The brainstorm produced no summary: {summary}. Tell the human so first, plainly, \
in {language}. Then read whatever reports there are in {out}/ yourself and tell the human what you \
would act on today and what not, and why -- then the surprises in them, unfiltered. The brainstorm \
is advice; the human decides."""

WRITE_PLAN = """Write today's plan, following the plan section of your meeting-coordinator skill:

1. The Plan section of {day_file}: the human's words today verbatim, the new DEC numbers, the \
brainstorm (if any), and one row per worker -- one job, its deliverable, how it is checked, the DEC \
entries it carries. Leave the `Plan confirmed:` line, and any line starting `Flow note:`, as they \
are; the flow writes them.
2. {decisions}
3. If the human approved a cleanup, list exactly what will be deleted in the Plan.

No briefs yet. Reply in a few lines.

{heard}"""

DECISIONS_ATTENDED = """Record each instruction or decision the human gave today as a DEC entry in \
{root}/CHARTER.md, verbatim, with its scope and -- for anything deferred -- a revisit date; amend an \
entry it replaces and say which. Change only the sections those decisions touch, and set its \
`Last amended` note if it has one."""

DECISIONS_UNATTENDED = """Nobody is at the prompt today: add no DEC entry and do not change \
{root}/CHARTER.md. Keep the plan inside the charter as it stands, and say in the Plan that it was not \
confirmed by the human."""

READBACK_PLAN = """Read today's plan back to the human, in {language}, short enough to check in a \
minute: each worker and its one job and check, the brainstorm decision, every new DEC entry verbatim, \
any cleanup that will delete something. End by asking whether it is right."""

WRITE_BRIEFS = """The plan is confirmed: it is the Plan section of {day_file}. Now:

1. Carry out exactly the cleanup the Plan lists, if any, and record it now in {day_file}, under the \
Evening report's Cleanup, as a line starting `- Deep cleanup done:` followed by what was deleted.
2. For every worker in the plan, write {root}/workers/<name>/BRIEF.md from the template below: one \
job; the DEC entries it carries under "The human's requirements (hard)"; evidence to read \
first, with claims marked by evidence type; the deliverable and stop condition. For a worker \
continuing from yesterday, rewrite its brief and delete its STOP if it has one. Delete the \
directory of any worker that is finished and whose result is already in a day's report.
3. Answer in the schema with the names of today's workers.

{rule}

Template:

{template}"""

BRIEF_RULE = """A rule carries its source, and you add no constraint of your own. Under "The human's \
requirements (hard)" copy each DEC entry exactly as it stands in {root}/CHARTER.md, from `- DEC-n` \
to the end of the entry, every line of it -- nothing reworded, nothing added (or write `- none`). \
Anywhere else in a brief, each sentence that sets a hard rule -- must not, never, only, not allowed \
-- names its source, or the sentence right after it does: a DEC-n, C-n or INV-n of the charter, the \
CHARTER.md section it comes from ("CHARTER.md, Needs the human's approval"), a CLM-n of STATUS.md, or \
a document outside the meeting's files, cited as one ("see docs/policy.md", "per <link>", \
"(docs/policy.md:12)"). A file the rule is about is not its source. Only the job's own check \
("Checked by: ...") is not a rule. A limit nobody set is not a rule, an estimate is not a limit, and \
"not now" is not "never". Keep the template's headings exactly \
as they are, in English, whatever language the rest is in: the flow finds the sections by them, and \
checks every brief for this."""

FIX_BRIEFS = """The flow checked the workers' briefs against {root}/CHARTER.md and found:

{problems}

Fix each in the brief it names, and change nothing else. {rule} Reply in one line."""

PATROL = """Patrol ({now}). The fleet is running: {running}.

1. Read {root}/INBOX.md. Every instruction or decision in it is the human's own words: record it \
verbatim as a DEC entry in {root}/CHARTER.md (source: INBOX), act on it -- a message appended to the \
Coordinator messages of each brief it touches, or STOP created for a worker the human wants stopped \
-- then empty INBOX.md. A question goes under Needs the human in {root}/STATUS.md.
2. Read every running worker's NOTES.md. Where one is stuck, off its job, or breaking a constraint or an \
invariant, append a Coordinator message to its brief. Do not start new workers.
3. Reply in one line: what you did.

A Coordinator message is part of the brief, so the same holds for it: {rule}"""

WRAPUP = """The work window is over ({fleet}). Following the wrap-up and cleanup sections of your \
meeting-coordinator skill:

1. Write the Evening report of {day_file}, in {language} and in plain words: results per worker -- what it produced or \
found, how it was checked, each fact labelled verified / inferred / guessed, with evidence; which \
finished (STOP) and which are mid-job and what their NOTES.md \
says is next; every new Surprise, unfiltered; open questions for the human, asked neutrally.
2. Rewrite {root}/STATUS.md (at most {status_max} lines; it has {status_lines}): where each done-check stands \
and what is left, who is working on what, the Claims -- add today's verdicts with their evidence \
type, expire stale ones, flag \
any today contradicts -- and what needs the human. One Timeline line for today.
3. Light cleanup: for every worker with STOP, check its Resources held were released, copy its Result \
into the Evening report, then delete its directory. In {root}/CHARTER.md (at most {charter_max} lines; \
it has {charter_lines}) remove DEC entries a later one replaced; list those whose revisit date has \
come under Open questions for the human, without deleting them.{strays}{overview}

Leave every line of {day_file} starting `Flow note:` as it is, and report each in the Evening report. \
Reply with one line."""


async def _deep_cleanup_due(env: Workspace, root: str, every: int, today: datetime.date) -> bool:
    days = [Path(p).stem for p in await _ls(env, f"{shlex.quote(root)}/days/????-??-??.md")]
    if not days or every <= 0:
        return False
    q = shlex.quote(root)
    _, out, _ = await _sh(env, f"grep -l '^- Deep cleanup done' {q}/days/????-??-??.md 2>/dev/null | sort | tail -1")
    last = Path(out.strip()).stem if out.strip() else days[0]
    try:
        return (today - datetime.date.fromisoformat(last)).days >= every
    except ValueError:
        return False


FLOW_NOTE = "Flow note: "
CONFIRMED = re.compile(r"(?m)^Plan confirmed: (?!PENDING).*$")  # the stamp of a day whose plan is confirmed
ROSTER = " -- workers:"  # how the stamp ends once the day's briefs are written: then the names, comma-separated


def _roster(day: str) -> list[str] | None:
    """The workers a day file's stamp records; None while its plan is unconfirmed or its briefs not yet written."""
    m = CONFIRMED.search(day)
    if m is None or ROSTER not in m.group(0):
        return None
    return [n.strip() for n in m.group(0).rsplit(ROSTER, 1)[1].split(",") if n.strip()]


async def _note(env: Workspace, day_file: str, notes: list[str], line: str = "") -> None:
    """Adds a note of the flow's own to the day file (and to `notes`), and puts back any it lost.

    Notes go just above the `Plan confirmed:` line, or at the end of a day file that has none. The
    coordinator is told to leave them; whatever it rewrote, they come back here.
    """
    line = " ".join(line.split())  # one line: a note the coordinator keeps line by line stays whole
    if line and line not in notes:
        notes.append(line)
        print(f"Warning: {day_file}: {line}")
    text = await _read(env, day_file)
    if text is None:
        return
    lost = "".join(f"{FLOW_NOTE}{n}\n" for n in notes if f"{FLOW_NOTE}{n}" not in text)
    if not lost:
        return
    at = re.search(r"(?m)^Plan confirmed:", text)
    text = text[: at.start()] + lost + text[at.start():] if at else text.rstrip() + "\n\n" + lost
    await env.write(day_file, text.encode())


# ----------------------------------------------------------------------------- briefs vs. the charter

HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
BULLET = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
ENTRY = re.compile(r"^(\s*)[-*+]\s+(?:\*\*)?((?:DEC|C|INV)-\d+)\b")  # a DEC / C / INV entry, or a copy of one
SOURCE = re.compile(r"\b(?:DEC|C|INV|CLM)-\d+\b")
# "- none", "- None.", "- (none)", "- None (no decision touches this job)" -- and nothing after it.
NONE_LINE = re.compile(r"(?i)^(?:[-*+]\s+)?(?:\((?:none|nothing|n/a)\)|(?:none|nothing|n/a)\.?(?:\s*\([^()]*\))?)\.?$")
# What reads as a hard limit on a worker. A heuristic, so it errs toward the words that turned "not now"
# into "not allowed"; a rule it flags needs a source or goes.
HARD_RULE = re.compile(
    r"(?i)\b(?:must not|mustn't|must never|may not|may only|not allowed|not permitted|forbidden|prohibited|"
    r"off-limits|out of bounds|red line|(?:do not|don't|never)\s+(?:use|touch|modify|change|edit|delete|remove|"
    r"deploy|publish|merge|push|commit|send|upload|call|spend|install|upgrade|disable|add|rename|rewrite|run|"
    r"start|access|contact|pursue|explore|try|attempt|implement|rely on|depend on))\b")
# The job's own check states what must hold at the end, not what the worker may do. Only a sentence that
# opens with one of these labels is passed over, not the paragraph around it.
CHECK_CLAUSE = re.compile(r"(?i)^[\s>*_`-]*(?:checked by|done when|stop condition)\b")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[*_`]*[A-Z0-9])")
# A source outside the meeting's own documents: a prose document, a code file or a link, cited as one --
# after a cue word; or, for a prose document in parentheses, with the line or the anchor it means. A data or
# config file, a bare link, a file in parentheses with nothing more: what the rule is about, not where it
# comes from.
CITED = re.compile(r"https?://[^\s)\]]+|(?<![\w/.-])(?:[\w.-]+/)*[\w-]+\.(?:md|txt|rst|adoc|pdf|html?|py|js|ts|go|"
                   r"rs|java|c|h|cc|cpp|hpp|sh|sql)(?::\d+|#[\w-]+)?\b")
DOC_EXT = {"md", "txt", "rst", "adoc", "pdf", "html", "htm"}
CITE_CUE = re.compile(r"(?i)(?:\bsee|\bper|\bsources?\s*:|\baccording to|\bcf\.|"
                      r"\b(?:as )?(?:stated|documented|specified|described) in)\W{0,3}$")
MEETING_DOCS = {"CHARTER.md", "OVERVIEW.md", "STATUS.md", "INBOX.md", "BRIEF.md", "NOTES.md", "SUMMARY.md"}
REQUIREMENTS = "The human's requirements"  # the brief's heading the DEC entries go under
BRIEF_LINES = {line.strip() for line in BRIEF_T.splitlines() if line.strip()}  # the template's own text


def _plain(text: str) -> str:
    """A title as headings are matched: straight apostrophes, lower case, single spaces, no number in front."""
    text = " ".join(text.replace("’", "'").replace("‘", "'").lower().split())
    return re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", text)


def _code(lines: list[str]) -> set[int]:
    """The numbers of the lines inside fenced code blocks, fences included: never headings, bullets or rules."""
    code, fence = set(), ""
    for k, line in enumerate(lines):
        m = FENCE.match(line)
        if fence:
            code.add(k)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = ""
        elif m:
            code.add(k)
            fence = m.group(1)
    return code


def _entries(text: str) -> tuple[dict[str, str], set[int]]:
    """Every DEC / C / INV entry in a text, by id, and the numbers of the lines they take up.

    An entry is a list item, as Markdown reads one: its bullet line without the bullet, the lines that
    run straight on from it, and paragraphs after a blank line that are indented under it -- up to the
    next bullet at the same or a lesser indent, the next heading, or a paragraph that is not indented.
    Lines in a fenced code block only continue it. Each line is stripped of the whitespace around it,
    blank lines are left out, and a bold id counts as the id: what has to match, byte for byte, between
    the charter and a brief that quotes it.
    """
    lines, found, used, i = text.splitlines(), {}, set(), 0
    code = _code(lines)
    while i < len(lines):
        m = ENTRY.match(lines[i]) if i not in code else None
        if not m:
            i += 1
            continue
        first = re.sub(r"^\*\*((?:DEC|C|INV)-\d+)\*\*", r"\1", lines[i].strip()[1:].strip())
        indent, body, j, gap = len(m.group(1)), [first], i + 1, False
        while j < len(lines):
            line = lines[j]
            if not line.strip():
                gap, j = True, j + 1
                continue
            lead = len(line) - len(line.lstrip())
            if j not in code and (HEADING.match(line) or (BULLET.match(line) and lead <= indent)):
                break
            if gap and lead <= indent:
                break
            body.append(line.strip())
            gap, j = False, j + 1
        found.setdefault(m.group(2), "\n".join(body))
        used.update(range(i, j))
        i = j
    return found, used


def _spans(lines: list[str]) -> list[tuple[str, int, int]]:
    """Each heading's title, and the lines it covers: up to the next heading of the same or a higher level."""
    code = _code(lines)
    heads = [(k, len(m.group(1)), m.group(2)) for k, line in enumerate(lines)
             if k not in code and (m := HEADING.match(line))]
    spans = []
    for n, (k, level, title) in enumerate(heads):
        end = next((k2 for k2, level2, _ in heads[n + 1:] if level2 <= level), len(lines))
        spans.append((title, k, end))
    return spans


class Sources(NamedTuple):
    """What a rule in a brief may cite: the charter's entries and section titles, and the claims in STATUS.md;
    and the meeting's root, whose files are the meeting's own and no source of a rule."""

    entries: dict[str, str]
    sections: tuple[str, ...]
    claims: frozenset[str]
    root: str = ".hmz/meeting"


def _sources(charter: str, status: str = "", root: str = ".hmz/meeting") -> Sources:
    body = _split(charter)[0]
    lines = body.splitlines()
    return Sources(_entries(body)[0], tuple(_plain(title) for title, k, _ in _spans(lines)
                                            if len(HEADING.match(lines[k]).group(1)) > 1),
                   frozenset(re.findall(r"\bCLM-\d+\b", status)), root.rstrip("/"))


def _sourced(text: str, src: Sources) -> bool:
    """Whether a sentence names where its rule comes from: a DEC / C / INV entry of the charter or a CLM entry
    of STATUS.md; a section of the charter, cited as one ("CHARTER.md, Needs the human's approval", "CHARTER.md
    § Resources", "the Resources section of CHARTER.md"); or a document, code file or link outside the
    meeting's root, cited as one (see CITED)."""
    if any(key in src.entries or key in src.claims for key in SOURCE.findall(text)):
        return True
    plain = _plain(text)
    for title in src.sections:
        t, slug = re.escape(title), re.sub(r"[^a-z0-9]+", "-", title.replace("'", "")).strip("-")
        if re.search(rf"charter\.md\s*(?:,|§|:|>)\s*(?:the\s+)?(?:section\s+)?[\"']?{t}\b", plain) \
                or re.search(rf"\b{t}[\"']?\s+section\s+(?:of|in)\s+(?:the\s+)?(?:[\w./-]*/)?charter\.md", plain) \
                or f"charter.md#{slug}" in plain:
            return True
    for m in CITED.finditer(text):
        path = m.group(0)
        name = re.split(r"[:#]", path.rsplit("/", 1)[-1])[0]
        if (name in MEETING_DOCS or f"{src.root}/" in path or path.startswith(src.root)
                or re.match(r"(?:\./)?(?:days|workers)/", path)):
            continue  # the meeting's own files say what was decided elsewhere, or nothing
        before = re.sub(r"\[[^\]]*\]\($", "", text[:m.start()])  # a Markdown link's label is not the cue
        if CITE_CUE.search(before[-48:]):
            return True
        bracketed = before.count("(") > before.count(")")
        pinned = re.search(r"(?::\d+|#[\w-]+)$", path) is not None
        if bracketed and pinned and name.rsplit(".", 1)[-1].lower() in DOC_EXT and not path.startswith("http"):
            return True
    return False


def _brief_problems(brief: str, src: Sources) -> list[str]:
    """What in one brief breaks "a rule carries its source": the relay check, done by the flow.

    Under "The human's requirements (hard)": only entries of the charter, copied exactly, or a line saying
    there are none. Everywhere else -- the template's own lines and code blocks aside -- each sentence that
    reads as a hard rule names its source, in itself or in the sentence after it (a nested list item
    counts as after it).
    """
    problems: list[str] = []
    lines = brief.splitlines()
    code = _code(lines)
    left_out = set(code)  # lines the rule check does not read
    required = next(((k, end) for title, k, end in _spans(lines) if _plain(title).startswith(_plain(REQUIREMENTS))),
                    None)
    if required is None:
        problems.append(f'it has no "## {REQUIREMENTS} (hard)" section (the headings stay as in the template)')
    else:
        k0, end = required
        left_out.add(k0)
        quoted, used = _entries("\n".join(lines[k0 + 1:end]))
        for k in range(k0 + 1, end):
            s = lines[k].strip()
            if k - k0 - 1 in used or not s or NONE_LINE.match(s) or k in code:
                left_out.add(k)
            elif not (HEADING.match(lines[k]) or s.startswith("<!--")):
                left_out.add(k)
                problems.append(f'under "{REQUIREMENTS} (hard)", a line that is not an entry of the charter or '
                                f'"- none": {s}')
        for key, text in quoted.items():
            want = src.entries.get(key)
            if want is None:
                problems.append(f"it quotes {key}, which the charter does not have")
            elif text != want:
                problems.append(f"{key} is not copied exactly. The charter has:\n{want}\nThe brief has:\n{text}")
    # Paragraphs and list items, each as (indent, is a list item, its sentences).
    blocks: list[tuple[int, bool, list[str]]] = []
    joining = False
    for k, line in enumerate(lines):
        s = line.strip()
        if k in left_out or not s or HEADING.match(line):
            joining = False
            if s and k not in left_out and s.lstrip("# ") not in BRIEF_LINES and s not in BRIEF_LINES:
                blocks.append((0, False, [HEADING.match(line).group(2)]))  # a heading of the coordinator's
            continue
        if s in BRIEF_LINES:
            continue
        bullet = BULLET.match(line)
        if bullet or not joining:
            blocks.append((len(line) - len(line.lstrip()), bool(bullet), [s]))
        else:
            blocks[-1][2].append(s)
        joining = True
    sentences: list[tuple[str, str | None]] = []  # each sentence, and the one that may carry its source
    for n, (indent, item, parts) in enumerate(blocks):
        said = SENTENCE_END.split(" ".join(parts))
        child = (blocks[n + 1][2][0] if n + 1 < len(blocks) and item and blocks[n + 1][1]
                 and blocks[n + 1][0] > indent else None)
        sentences += [(x, said[i + 1] if i + 1 < len(said) else child) for i, x in enumerate(said)]
    for sentence, after in sentences:
        if (HARD_RULE.search(sentence) and not CHECK_CLAUSE.match(sentence) and not _sourced(sentence, src)
                and not (after is not None and _sourced(after, src))):
            problems.append(f"a hard rule with no source: {sentence[:300]}")
    return problems[:20]


class Window:
    """The fleet's work window on the monotonic clock: how much of it a patrol or a fix turn may still use.

    The run's own deadline lies `reserve_hours` beyond its end, so a turn stopped before that deadline was
    stopped by the window, not by the run's budget.
    """

    def __init__(self, seconds: float, run_ends: float | None) -> None:
        self.ends, self.run_ends = time.monotonic() + seconds, run_ends

    def left(self) -> float:
        return self.ends - time.monotonic()

    def allows_turn(self, at_least: float = 0.01) -> bool:
        return self.left() > at_least

    async def turn(self, run):
        """One turn, held to what is left of the window: by a hard budget the agent's driver stops it at, and
        by a timeout behind that for a driver that does not stop in time. `run(budget)` starts the turn."""
        budget = Budget(duration=datetime.timedelta(seconds=max(self.left(), 0.001)), graceful=False)
        try:
            return await asyncio.wait_for(run(budget), timeout=max(self.left(), 0.0) + 0.25)
        except TimeoutError:
            raise DurationExceeded("the work window ended mid-turn") from None

    def cut_it(self) -> bool:
        """Whether a DurationExceeded just raised came from this window rather than from the run's budget."""
        return self.run_ends is None or time.monotonic() < self.run_ends


async def _hold_briefs(coordinator: Coordinator, talk, env: Workspace, root: str, names: list[str], *,
                       day_file: str, notes: list[str], fixes: int = 2,
                       window: Window | None = None) -> dict[str, list[str]]:
    """Checks the briefs against the charter, has the coordinator fix what is wrong, at most `fixes` times,
    and records in the day file whatever is still wrong. Returns that. Inside the fleet's `window`, a fix
    turn is held to what is left of it, and none is started once it is (nearly) over."""
    found: dict[str, list[str]] = {}
    for attempt in range(fixes + 1):
        src = _sources(await _read(env, f"{root}/CHARTER.md") or "", await _read(env, f"{root}/STATUS.md") or "",
                       root)
        found = {}
        for name in names:
            text = await _read(env, f"{root}/workers/{name}/BRIEF.md")
            if text is not None and (problems := _brief_problems(text, src)):
                found[name] = problems
        if not found or attempt == fixes:
            break
        if window is not None and not window.allows_turn():
            await _note(env, day_file, notes, "the briefs were not fixed: the work window ended")
            break
        listed = "\n".join(f"- workers/{name}/BRIEF.md: {p}" for name, ps in found.items() for p in ps)
        try:
            fix = FIX_BRIEFS.format(root=root, problems=listed, rule=BRIEF_RULE.format(root=root))
            if window is None:
                await coordinator.run(fix, session=talk, env=env)
            else:
                await window.turn(lambda budget: coordinator.run(fix, session=talk, env=env, budget=budget))
        except DurationExceeded:
            if window is None or not window.cut_it():
                raise
            await _note(env, day_file, notes, "the briefs were not fixed: the work window ended")
            break
        except BudgetExceeded:
            raise
        except HarnessError as why:
            await _note(env, day_file, notes, f"the briefs were not fixed: the coordinator failed ({_why(why)})")
            break
    for name, problems in found.items():
        for p in problems:
            await _note(env, day_file, notes, f"brief check failed for {name}: {' '.join(p.split())}")
    return found


@flow(agents=MeetingAgents, envs=Envs, params=MeetingParams, name="daily_meeting",
      description="One day: morning report, plan with the human, brainstorm, fleet, evening report.")
async def daily_meeting(task: str, *, agents: MeetingAgents, envs: Envs, params: MeetingParams,
                        ctx: FlowContext) -> str:
    """Plan the day with the human, optionally brainstorm, run every brief as a Ralph loop, report back."""
    started = time.monotonic()  # the run's budget.duration counts from here
    ws, root = envs["workspace"], params.root.rstrip("/")
    coordinator, reviewer, human = agents["coordinator"], agents["reviewer"], agents["human"]
    charter = await _read(ws, f"{root}/CHARTER.md")
    if charter is None or re.search(r"(?m)^Confirmed by the human:\s*PENDING", charter) or _pending(charter):
        raise ValueError(f"{root}/CHARTER.md is missing or not confirmed: run daily_meeting:kickoff first")
    briefs = _split(charter)[1]  # the human's briefs at its end, which the flow keeps as they are
    charter_body = _split(charter)[0]
    if human.away and not params.unattended:
        raise ValueError("nobody is at the prompt to agree the day's plan: run this from hmz tui, "
                         "or pass -p unattended=true to keep the plan inside the charter, unconfirmed")
    await _ensure_root(ws, root)

    today = datetime.date.today()
    day, day_file = today.isoformat(), f"{root}/days/{today.isoformat()}.md"
    talk, person = await coordinator.spawn(), await human.spawn()
    held = await _read(ws, day_file) or ""
    notes: list[str] = []  # the flow's own notes in the day file: what did not happen as it should
    rule = BRIEF_RULE.format(root=root)

    if not CONFIRMED.search(held):
        heard = [task.strip()] if task.strip() else []
        inbox = (await _read(ws, f"{root}/INBOX.md") or "").strip()
        if inbox and not human.away:
            heard.append(f"(written in INBOX.md)\n{inbox}")
        due = await _deep_cleanup_due(ws, root, params.deep_cleanup_days, today)
        heard += await _talk(coordinator, talk, human, person, ws, MORNING.format(
            day=day, root=root, day_file=day_file, language=_lang(params.language), template=DAY_T,
            task=task.strip() or "(nothing yet)",
            brainstorm_q="; whether to brainstorm today, and why -- not only when the work is stuck" if params.brainstorm == "ask" else "",
            cleanup=DEEP_CLEANUP.format(root=root) if due else "",
            inbox="INBOX.md holds words from the human: treat them as said in this meeting. " if inbox else ""))

        go = params.brainstorm == "yes"
        if params.brainstorm == "ask":
            go = (await coordinator.run(BRAINSTORM_ASK, session=talk, env=ws, output_schema=Brainstorming)).brainstorm
        if go and not all(role in agents for role in (*TEAMS, "synth")):
            print("Warning: a brainstorm was agreed, but -a ideator_a, ideator_b and synth were not all given; "
                  "skipping it.")
            go = False
        if go:
            taken = await _ls(ws, f"{shlex.quote(root)}/days/{day}-bs*")
            out = f"{root}/days/{day}-bs" + (chr(ord("a") + len(taken)) if taken else "")
            await _sh(ws, f"mkdir -p {shlex.quote(out)}")
            await coordinator.run(BRAINSTORM_BRIEF.format(out=out, language=_lang(params.language)),
                                  session=talk, env=ws)
            summary = await brainstorm(
                "", agents={role: agents[role] for role in (*TEAMS, "synth")},
                envs={"workspace": ws},
                params=BrainstormParams(out_dir=out, n_per_team=params.n_per_team, language=params.language))
            summarized = bool((await _read(ws, f"{out}/SUMMARY.md") or "").strip())
            if not summarized:  # said in the day file and to the human; the day goes on without it
                await _note(ws, day_file, notes, f"the brainstorm left no summary: {summary}")
            await _keep(ws, f"{root}/CHARTER.md", briefs)
            await _commit(ws, root, f"{day}: brainstorm {out}")  # the raw reports stay in history
            heard += await _talk(coordinator, talk, human, person, ws,
                                 (AFTER_BRAINSTORM if summarized else AFTER_NO_SUMMARY).format(
                                     summary=summary, out=out, language=_lang(params.language)))
            if summarized:  # without a summary, the reports are all the brainstorm left: they stay
                raw = " ".join(shlex.quote(f"{out}/{t}.md") for t in _tags(params.n_per_team))
                await _sh(ws, f"rm -f {raw}")

        said = "\n\n".join(heard)
        decisions = (DECISIONS_UNATTENDED if human.away else DECISIONS_ATTENDED).format(root=root)
        await coordinator.run(WRITE_PLAN.format(
            day_file=day_file, decisions=decisions,
            heard=f"The human's words today, verbatim:\n\n{said}" if said else "The human said nothing today."),
            session=talk, env=ws)
        unreviewed = ""
        try:
            await _review(coordinator, talk, reviewer, ws, what="day's plan",
                          paths=f"{day_file} (Plan section) and {root}/CHARTER.md (Decisions)",
                          heard=said, rounds=params.review_rounds)
        except ReviewImpossible as why:  # never passed off as reviewed: noted, and said to the human
            unreviewed = f"the plan was not reviewed: {why}"
        await _note(ws, day_file, notes, unreviewed)
        if human.away:
            if unreviewed:  # nobody is there to accept an unreviewed plan
                await _keep(ws, f"{root}/CHARTER.md", briefs)
                await _commit(ws, root, f"{day}: plan not reviewed")
                raise ValueError(f"{day_file}: {unreviewed}. Nobody is at the prompt to accept it unreviewed, so "
                                 "no worker was started")
            stamp = f"Plan confirmed: no -- unattended run, kept inside the charter ({_now()})"
        else:
            readback = READBACK_PLAN.format(language=_lang(params.language))
            if unreviewed:
                readback += f" Say first, plainly, that {unreviewed}"
            yes = await _confirm(coordinator, talk, human, person, ws, readback, heard=heard,
                                 note=f"Note from the flow: {unreviewed}. Confirm it only if you have checked it "
                                      "yourself." if unreviewed else "")
            if yes is None:
                await _keep(ws, f"{root}/CHARTER.md", briefs)
                await _commit(ws, root, f"{day}: plan not confirmed")
                raise ValueError(f"{day_file}: the plan was not confirmed, so no worker was started")
            stamp = f"Plan confirmed: {_now()}{_in_words(yes)}" + (" -- not reviewed" if unreviewed else "")
        if inbox and not human.away:  # it is in today's decisions now; keep what was added since
            left = (await _read(ws, f"{root}/INBOX.md") or "").replace(inbox, "", 1).strip()
            await ws.write(f"{root}/INBOX.md", (left + "\n" if left else "").encode())
        held = await _read(ws, day_file) or ""
        held, n = re.subn(r"(?m)^Plan confirmed: PENDING.*$", lambda _: stamp, held, count=1)
        await ws.write(day_file, (held if n else held.rstrip() + f"\n\n{stamp}\n").encode())
        await _note(ws, day_file, notes)

    # Once the briefs are written, the stamp records today's workers, and a run started again on this day runs
    # exactly them. A stamp without them is a run stopped before its briefs were done: they are written now.
    held = await _read(ws, day_file) or ""
    workers = _roster(held)
    if workers is None:
        stamp = CONFIRMED.search(held).group(0)
        await _keep(ws, f"{root}/CHARTER.md", briefs)
        await _commit(ws, root, f"{day}: plan confirmed")  # in history before the briefs' cleanup deletes anything
        roster: Roster = await coordinator.run(
            WRITE_BRIEFS.format(root=root, day_file=day_file, template=BRIEF_T, rule=rule),
            session=talk, env=ws, output_schema=Roster)
        workers = list(dict.fromkeys(w.strip() for w in roster.workers if w.strip()))
        if missing := [w for w in workers if await _read(ws, f"{root}/workers/{w}/BRIEF.md") is None]:
            raise RuntimeError(f"{day_file}: the coordinator named {', '.join(missing)} among today's workers but "
                               "wrote no BRIEF.md for them, so no worker was started; run the meeting again to write "
                               "the briefs")
        await _hold_briefs(coordinator, talk, ws, root, workers, day_file=day_file, notes=notes)
        held = await _read(ws, day_file) or ""
        stamp = f"{stamp}{ROSTER} {', '.join(workers)}".rstrip()
        held, n = re.subn(r"(?m)^Plan confirmed:.*$", lambda _: stamp, held, count=1)
        await ws.write(day_file, (held if n else held.rstrip() + f"\n\n{stamp}\n").encode())
        await _note(ws, day_file, notes)
        await _keep(ws, f"{root}/CHARTER.md", briefs)
        await _commit(ws, root, f"{day}: plan and briefs")

    # The fleet, with the coordinator patrolling beside it -- for work_hours, cut short to end reserve_hours
    # before the run's own budget does. Nothing of the day's work runs into those last hours: not a worker's
    # turn, not a patrol, not a fix to a brief. They are the evening report's, STATUS.md's and the commit's.
    seconds, cut, run_ends = params.work_hours * 3600, "", None
    if (total := ctx.budget.duration) is not None:
        run_ends = started + total.total_seconds()
        spare = run_ends - time.monotonic() - params.reserve_hours * 3600
        if spare < seconds:
            seconds, cut = spare, (f" (cut from {params.work_hours:g} h to end {params.reserve_hours:g} h before "
                                   "the run's budget.duration)")
    patrols: list[str] = []
    if seconds <= 0 or not workers:
        done = ("no fleet today: work_hours is 0" if params.work_hours <= 0 else
                "no fleet today: the plan names no worker" if not workers else
                f"no fleet today: under {params.reserve_hours:g} h of the run's budget.duration was left, and "
                "that is kept for the evening report")
        print(f"Warning: {done}.")
    else:
        window = Window(seconds, run_ends)
        # A hard deadline: a turn still going when the window ends is stopped, or it could take the reserve.
        running = asyncio.create_task(fleet(
            "go", agents={"worker": agents["worker"]}, envs={"workspace": ws},
            params=FleetParams(root=root, only=",".join(workers), max_failures=params.max_failures),
            budget=Budget(duration=datetime.timedelta(seconds=seconds), graceful=False)))
        every = params.patrol_hours * 3600
        while not running.done():
            await asyncio.wait({running}, timeout=every if every > 0 else None)
            # A patrol starts only with a quarter of its interval still left in the window, and it -- and the
            # brief fixes after it -- is stopped when the window ends. Each patrol is a session of its own, so
            # that one stopped mid-turn leaves the day's conversation, which the evening report goes on, whole.
            if running.done() or not window.allows_turn(every / 4):
                continue
            try:
                patrol = await coordinator.spawn()
                prompt = PATROL.format(now=_now(), root=root, rule=rule, running=", ".join(workers))
                reply = await window.turn(lambda budget: coordinator.run(prompt, session=patrol, env=ws,
                                                                         budget=budget))
                patrols.append(f"{_now()}: {' '.join(reply.split())[:300]}")
                await _hold_briefs(coordinator, patrol, ws, root, workers, day_file=day_file, notes=notes,
                                   window=window)
            except DurationExceeded:
                if not window.cut_it():
                    raise
                patrols.append(f"{_now()}: a patrol was stopped at the end of the work window")
            except BudgetExceeded:
                raise
            except HarnessError as why:
                print(f"Warning: patrol failed ({why}); trying again at the next one.")
            await _keep(ws, f"{root}/CHARTER.md", briefs)
            try:
                await _commit(ws, root, f"{day}: patrol")
            except RuntimeError as why:  # the fleet is running; the commit after it is the one cleanup waits on
                print(f"Warning: {why}")
        try:
            done = running.result()
        except DurationExceeded:
            done = f"stopped at the end of the {seconds / 3600:.3g} h work window{cut}"
    if patrols:
        done += ". The patrols said: " + " | ".join(patrols)
    await _commit(ws, root, f"{day}: fleet done")  # what the workers left is kept, whatever happens next

    strays = await _root_strays(ws, root)
    changed = _split(await _read(ws, f"{root}/CHARTER.md") or "")[0] != charter_body
    await coordinator.run(WRAPUP.format(
        fleet=done, day_file=day_file, root=root, language=_lang(params.language),
        status_max=STATUS_LINES, status_lines=await _lines(ws, f"{root}/STATUS.md"),
        charter_max=CHARTER_LINES,
        charter_lines=len(_split(await _read(ws, f"{root}/CHARTER.md") or "")[0].splitlines()),
        strays=(f" These entries at the top of {root}/ are not part of the meeting's documents: "
                f"{', '.join(strays)} -- move what matters into the right document, then delete them."
                if strays else ""),
        overview=(f"\n4. {root}/CHARTER.md changed today: bring {root}/OVERVIEW.md in line with it, in "
                  f"{_lang(params.language)}, and update its date." if changed else "")),
        session=talk, env=ws)
    await _note(ws, day_file, notes)
    await _keep(ws, f"{root}/CHARTER.md", briefs)
    await _commit(ws, root, f"{day}: evening report")
    return day_file
