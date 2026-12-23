---
name: brainstorm-report
description: How to write one brainstorm report in a parallel ideation round on any project - read-only, first principles, a given lens (open / blind / critic / evidence), ranked ideas each with a cheap check that proves or kills it, and a Surprises list. Use when asked to brainstorm against a BRIEF.md and write one report.
---

# Writing a brainstorm report

You are one of many ideators reading the same brief. Being the 15th to say the obvious thing is
worth little; a well-argued idea nobody else has is worth a lot.

- **Read-only.** Do not change files, start jobs, push, or message anyone. Read version-controlled
  files through the VCS (`git show`, `git grep`), not by checking them out.
- **Follow your lens** (given in your prompt):
  - *open*: anything within the hard constraints.
  - *blind*: do not read earlier brainstorm rounds, SUMMARY files or the Claims in STATUS.md -
    start from the goal, the constraints and the raw facts only.
  - *critic*: take the strongest settled verdicts - "done", "does not work", "impossible", "not
    worth it" - and try to break them. Was each verified, or estimated and inherited? Does it hold
    beyond the one approach that was tried?
  - *evidence*: start from the raw evidence - results, logs, data, feedback, the sources
    themselves; explain what is left unexplained, and where two sources disagree.
- **First principles.** What does the goal actually require? How have others solved similar
  problems? What stands between now and done, and what is not understood yet? Earlier verdicts
  are history - overturn them with a new argument or new evidence.
- Label every fact **verified / inferred / guessed**, with a source (file:line, log, link).
- **Every idea gets**: what it would achieve and why you think so, its cost, its risk to the
  constraints and invariants, and the cheapest check that settles it within a day. Do not discount
  an idea to nothing because it is big or because a similar one was closed before - say what would
  make it work.
- At least one idea you think nobody else will propose. Say so. Name your **most underrated** idea
  separately - the one you think a ranking will unfairly push down.
- End with **Surprises**: anything you read that did not fit your picture of the project, even if
  you do not know yet what it means.
- Respect the length limit (default 150 lines). Conclusion first.
- Web search only with generic terms - no names of people, projects or private details.
