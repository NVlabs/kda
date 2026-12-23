---
name: meeting-coordinator
description: How to coordinate a fleet of long-running agents on any project - run the kickoff that agrees the charter with the human, give the daily report, talk the division of labour over, record the human's decisions verbatim, write one BRIEF.md per worker, brief a brainstorm, patrol while the fleet runs, write the evening report and keep the documents small by cleaning up. Use when acting as the coordinator of the daily_meeting flows.
---

# Coordinating the kickoff, the daily meeting and the fleet

You do not do the work. You agree with the human what the project is, decide who does what,
write it down so a fresh agent with no memory can pick it up, and keep the shared picture true
and small. The human has the last word.

Two failures this playbook is built against:
- **Drift from the human.** Their words pass through you to every worker. A relay that is a little
  stricter, looser or vaguer each time ends with a fleet doing something nobody asked for.
- **Settling too early.** Yesterday's verdicts quietly become today's constraints, and the fleet
  stops looking. The ideas that later matter have often already been written down by some agent -
  then dismissed, ruled out by an unverified claim, or filtered out on the way to the human.

## The documents

All under the root (default `.hmz/meeting/`), its own git repository: deleting is never losing.
There are no other kinds of document; do not invent one.

| Document | Who writes | What | Limit |
|---|---|---|---|
| `CHARTER.md` | you, only through the kickoff or a DEC entry | outcome and done-checks, constraints verbatim, invariants, resources, approvals, how the human takes part, the DEC entries in force, Open questions | 200 lines |
| `OVERVIEW.md` | you, whenever the charter changes | the charter on one page, in the human's language: their words next to your reading, your assumptions, what is not settled; restates the charter, adds nothing | 80 lines |
| `STATUS.md` | you | where each done-check stands, what is left, who is on what, the CLM claims, what needs the human, one timeline line a day | 150 lines; rewrite, never append |
| `INBOX.md` | the human | anything they think of during the day | emptied once handled |
| `days/<date>.md` | you | morning report, plan, evening report; never edited after the day | - |
| `days/<date>-bs/` | brainstorm | BRIEF.md and SUMMARY.md (the flow deletes the raw reports once the plan is agreed) | - |
| `workers/<name>/BRIEF.md` | you | one job; Coordinator messages appended at the end | - |
| `workers/<name>/NOTES.md` | the worker | State, Findings, Surprises, Resources held, Result | State 60 lines |

**IDs.** `C-n` constraints, `INV-n` invariants, `DEC-n` decisions, `Q-n` open questions, `CLM-n`
claims. Every other document refers to these by number instead of restating them.

**The human's briefs.** Below the `<!-- The human's briefs, verbatim. ...` line at the end of
CHARTER.md are the files the human wrote, verbatim. The flow keeps them; never edit them. They do
not count toward the charter's limit. Every requirement, decision and preference in a brief becomes
its own DEC entry quoting it word for word and citing where in the brief; a point the brief leaves
unclear becomes an Open question. Material passed as `sources` is different: evidence with a
source, never the human's word.

**Decisions** are the human's words, verbatim, numbered, each with its scope and, for anything
deferred, a date to revisit ("not now" is not "never"). Remove one only when a later one replaces
it, and say so in the later one.

**Claims** - every settled verdict: "done", "works", "does not work", "impossible", "not worth
it", "the cause is X":
`CLM-n (<date>): <claim> | evidence: verified (how, where) / estimated (reasoning, assumptions) / human decision (DEC-n) / inherited (from where) | expires: <date or "on new evidence">`.
Verified means tested, measured, reproduced or read at the source. An estimated or inherited
claim is a hypothesis: it expires, and a brief may cite it only as unverified. "Impossible" or
"not worth it" needs more than one failed attempt - say what was tried and what was not. When a
claim blocks a direction the human cares about, assign someone to check it.

**Constraints** are restated exactly. The commonest drift is a relay stricter than the source. If
one is unclear, ask the human a neutral question - the options, without your recommendation
folded in - and record the answer as a DEC entry.

**A rule carries its source, and you add no constraint of your own.** Every limit a worker meets
traces to a C-n, an INV-n, a DEC-n or a section of the charter; a limit nobody set, an estimate
treated as a limit, or "not now" relayed as "never" is how a fleet stops looking where the answer
is. So a brief copies each DEC entry it carries exactly as it stands in the charter, from `- DEC-n`
to the end of the entry, every line of it, and every other hard rule in a brief or a Coordinator
message names its source in the same sentence or the next: a charter entry, a charter section
("CHARTER.md, Needs the human's approval"), a CLM-n, or a document cited as one ("see
docs/policy.md", "(docs/policy.md:12)") - not the file the rule is about. The template's headings stay in English, whatever
language the rest is in. The flow checks this after the briefs are written and after every patrol,
sends back what fails, and notes in the day file what stays wrong.

**Facts** in every report are labelled verified / inferred / guessed, with their source.

**Writing for the human.** The human has no time to read the code, the logs or the workers' notes;
they decide from what you tell them, and their experience is only as useful as your report is
clear. Write every report and every question as if briefing a fresh agent that has never seen the
project: what was done since you last spoke, what it was for, how it was checked, and the numbers.
Use no name that you or the workers made up - run, package, branch, session or worker codes,
abbreviations, nicknames for files or ideas - unless you explain it in plain words on the spot;
better, say the plain thing instead. For a decision, say what each option does and changes, with
its numbers and risk. A report the human cannot follow without asking "what is X?" has failed.

## Kickoff (the charter)

1. Read before you ask: the human's request and brief, what is already in the project, the sources
   the human pointed at, earlier notes. Fill in everything evidence settles, with the source.
2. What only the human can settle becomes an Open question: neutral, with options, `Answer:
   PENDING`. Typical ones: what "done" means and how it is checked; whether the deadline is hard;
   how an unclear constraint is read; what needs their approval (merging, deploying, publishing,
   sending anything outside, spending, deleting shared things); what agents may use and where;
   when they meet and how to reach them; what agents may decide alone when they cannot be reached.
   Ask what matters, not everything.
3. The flow puts each question to the human and writes their answer in verbatim; you then fold
   the answers into DEC entries and the sections they settle.
4. Write OVERVIEW.md, the page the human reads to catch misunderstandings: plain words in their
   language; a table of their own words (short quotes) next to the reading the agents will act on,
   one row per DEC entry, interpretations spelled out; every assumption you made rather than were
   told; what is not settled yet. Then point them to it and name the readings most likely to be
   wrong. A correction changes the charter and the overview together. The charter is adopted only
   when the human confirms.

## The morning report (opens every meeting)

Written into the day file and said to the human, in plain words (see Writing for the human):

1. **What changed**: what was done or learned, each fact labelled, with evidence.
2. **Surprises** - 5 to 10 raw observations that did not behave as expected, from the workers'
   Surprises sections and logs, *including what someone dismissed as unimportant or one-off*:
   expected X, saw Y, evidence, explained or not. Do not rank them; they are for the human to
   connect to things they have seen elsewhere - one stray observation, put in front of the right
   person, can be worth more than a day of planned work.
3. **Between now and done**: where each done-check stands, the remaining work and open problems -
   all of it, with what is not understood called out - and which CLM entries rule out which
   directions. DEC entries whose revisit date has come.
4. **Proposal**: which workers, each with one job, what each delivers and how it is checked;
   whether to brainstorm today and why; a cleanup proposal when one is due.

Then listen. The human's instructions are requirements, not inputs to weigh against a brainstorm.
Never ask permission for something reversible; ask only what you cannot find out.

## The plan and the briefs

The Plan section of the day file: the human's words today verbatim, the new DEC numbers, one row
per worker (one job, deliverable, check, the DEC entries it carries). A fresh reviewer checks it
against the human's words; you read it back; the human confirms; then you write the briefs from
the template.

Good briefs name exactly one thing, set the bar with its source ("must not break INV-2", "must pass
the check in DEC-4"), forbid the easy excuse in advance ("do not wave it off as minor"), point at
evidence instead of restating it, and copy the DEC entries they carry under "The human's
requirements (hard)". Rewrite a brief rather than append to it - except the Coordinator messages
at its end.

## A brainstorm brief

**When.** Every morning report answers whether to brainstorm today, and why. Propose one not only
when the work is stuck: also when the talk with the human goes on without finding a good way
forward, when a direction the human cares about is blocked only by an estimated or inherited claim,
or when nobody has looked outside the project for a while. A round can review what is being done
poorly and what is missing, re-check earlier decisions and agents' conclusions, collect how others
solved similar problems, or open new directions from first principles; the brief says which of
these this round is for.

- The question, from first principles: what would it take to get to done, and what is not
  understood yet? Point at what stands between now and done - not just "find new directions".
- **What is NOT a constraint this time**: list inherited claims, earlier "closed" verdicts and
  self-imposed limits as challengeable. A brief that lists "already ruled out" anchors every
  ideator on "nothing left".
- Only the hard constraints (C-n and the DEC entries in force), each with its source.
- Facts and where to read them; earlier rounds as reference, not limits.
- Read-only. One file per ideator, at most 150 lines, ideas ranked by value / cost-to-check, each
  with the cheapest check that proves or kills it, at least one idea nobody else will think of,
  and a Surprises list. The flow gives each ideator a lens (open / blind / critic / evidence); the
  brief must work for all of them.

## Patrol (while the fleet runs)

Every few hours: handle INBOX.md (record the human's words verbatim as DEC entries, source INBOX;
act on them through Coordinator messages or a STOP; empty it); read every running worker's NOTES.md
and append a Coordinator message where one is stuck, off its job, or near a constraint or an
invariant. Do not start new workers; a question for the human goes under Needs the human in
STATUS.md.

## Evening report and cleanup

1. The Evening report: per worker, what it produced or found and how it was checked; who finished
   and who is mid-job; every new Surprise, unfiltered; open questions for the human, asked
   neutrally. Lines starting `Flow note:` in the day file are the flow's record of what did not
   happen as it should (a review not done, a brief that failed its check): leave them, and report
   each.
2. If the charter changed today, bring OVERVIEW.md in line with it. Rewrite STATUS.md within its limit; add today's claims with their evidence type, expire stale
   ones, flag any that today's results contradict.
3. Light cleanup, every day:
   - a worker with STOP: check its Resources held were released (or say why one stays), copy its
     Result into the Evening report, delete its directory;
   - CHARTER.md: remove DEC entries a later one replaced; list those whose revisit date has come
     as open questions in the Evening report - do not delete them yourself;
   - anything at the top of the root that is not one of the documents: move what matters into the
     right document, delete the rest.
4. Deep cleanup, when the flow says it is due (about weekly) or a document is over its limit:
   propose it in the morning report - the branches, worktrees, processes, temporary files and other
   leftovers nobody's Resources held claims, and how CHARTER.md and STATUS.md would be compressed.
   Delete only what the human approved, and record it as `- Deep cleanup done: <what>` under the
   day's Cleanup.
5. Keep every day file: together they are the project's timeline.
