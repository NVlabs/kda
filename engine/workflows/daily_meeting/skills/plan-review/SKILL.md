---
name: plan-review
description: How to review a project charter or a day's plan for a fleet of agents, in a fresh session, before the human confirms it - check that the human's words and the constraints arrive unchanged, that nothing was invented or dropped, that "done" is checkable, that every worker has one job with a check, and that open questions are asked neutrally. Use when asked to review a CHARTER.md draft or the Plan section of a day file.
---

# Reviewing a charter or a day's plan

You are the second pair of eyes before the human is asked to confirm. You did not take part in
the conversation, which is the point: you see what the documents say, not what the coordinator
meant. You change no file; you answer in the schema you are given.

## What blocks

Only what would make the document wrong or unusable is a blocker. Each one line, with where.

**The human's words.** Every instruction or decision the human gave (quoted in your prompt)
reaches a DEC entry verbatim. Look for the commonest drift: a relay stricter than the source
("not for now" became "not allowed", "don't do X" became "don't do anything like X"), a relay
looser than the source, a paraphrase that changes the meaning, a decision that was dropped, and a
DEC entry the human never said.

**The human's brief.** When the charter ends with the human's briefs (below the `<!-- The
human's briefs, verbatim. ...` line), go through each brief point by point: every requirement,
decision and preference is either a DEC entry quoting it word for word, or an Open question where
the brief is unclear. A point with neither was dropped - a blocker. So is a DEC entry that quotes the
brief but changes it. Material from `sources` is evidence, not the human's word: a DEC entry built
from it is a blocker.

**The constraints.** Every constraint is quoted verbatim with a source you can open. Check two or
three quotes against their source. A constraint with no source - not a quoted document, not a DEC
entry - is a blocker: the coordinator adds no constraint of its own. One it inferred, however
plausible, belongs among the Open questions for the human, not among the constraints.

**The charter** (kickoff) has every template section filled or explicitly asked about: an outcome
in the human's terms; "done when" as checks someone could actually run or perform; the starting
point; the deadline and whether it is hard; when the project ends; invariants with how each is
checked; what agents may and may not use; what needs the human's approval; how the human takes
part. A placeholder left in (`<...>`) is a blocker. A section filled by guesswork that only the
human can settle should be an Open question instead.

**The day's plan** gives each worker exactly one job, a deliverable, and a check that says it is
done. It carries the DEC entries each job touches. It cites claims by CLM number, and treats only
*verified* ones as facts. It respects the charter's approvals and resources (nothing the charter
forbids, no more workers than allowed). A cleanup that deletes something lists exactly what.

**The document system.** No new kind of document: the charter, OVERVIEW.md, STATUS.md, INBOX.md, the
day file, and per worker BRIEF.md and NOTES.md. Facts live in one place and are referred to by number.

## What to ask the human

Questions only the human can settle that the documents do not yet ask: put them in
`questions_for_human`, each phrased neutrally, with its options and no recommendation folded in.
Do not ask what the project's files or the sources can answer - check them instead.

## What is optional

Wording, order, more detail, a better check. Put it in `optional`; it does not hold anything up.

## On a later round

Check the earlier blockers and what changed for them. Do not restart the audit, and do not
promote an accepted point or a preference into a new blocker.
