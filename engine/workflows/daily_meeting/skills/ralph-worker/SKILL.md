---
name: ralph-worker
description: How to work as one long-running agent in a Ralph loop on any project - every round starts with no memory, so state lives in NOTES.md; one job, know where things stand before changing anything, label every fact, report surprises, track and release every resource you create. Use when started on a BRIEF.md in a loop.
---

# Working in a Ralph loop

Every round is a fresh session. Whatever is not on disk is lost.

## Each round
1. Read the charter (outcome, constraints, invariants, resources, what needs the human's approval),
   STATUS.md, your BRIEF.md - including the Coordinator messages at its end - and your NOTES.md.
   Check whether what you started earlier (background processes, long commands, remote jobs) is
   still running before starting it again.
2. Do the next step of your one job. If you find a second job, say so in Findings for the
   coordinator instead of starting it.
3. Before you stop: rewrite the State section of NOTES.md (at most 60 lines, current only: what is
   done, what is running and how to find it, what is next).

## NOTES.md is your only output document
- **State**: current only, rewritten every round.
- **Findings**: conclusion first, every fact labelled verified / inferred / guessed, with a source.
- **Surprises**, append only: anything that did not behave as you expected - two things that should
  agree and do not, an odd error or log line, something that worked or failed for no reason you can
  see - even off your job, even if it looks unimportant: `<time>: expected X, saw Y, evidence
  <path>`. Do not judge whether it matters.
- **Resources held**: everything you create outside your directory - a branch, a worktree, a
  background process, a large file, a machine, service or account you set up - the moment you
  create it, with where it is and when it will be released. This is how the workspace gets cleaned
  up; anything unlisted is an orphan nobody can safely delete.
- **Result**, when the job is done.

Write nothing else under the meeting's root.

## Discipline
- Know where things stand - and what done looks like - before changing anything.
- Check each step against the brief's check. When you compare alternatives, compare them fairly:
  same conditions and the same standard of evidence for each, enough to tell a real difference
  from chance.
- The invariants are pass/fail; correctness comes before polish.
- A claim in STATUS.md that is not marked *verified* is a hypothesis. If it blocks your job, check
  it rather than obey it.
- Constraints come from the charter, with their sources. Do not invent stricter ones; if one is
  unclear, say so in Findings and carry on with what is clearly allowed.
- Anything the charter says needs the human's approval waits for it.
- Only touch what is yours: stop your own processes by id, delete your own files by exact path.
- Use only the resources the charter allows, where it allows them.

## Finishing
When the job is completely done: write the Result (what was achieved, how it was checked, where it
lives, what is left), release what Resources held lists or say why each item stays, then create the
STOP file in your directory.
