---
name: task-review
description: Review one packaged kernel task before kernel-writing agents run on it - real workloads, fit with the engine, a sound precision gate. Use when the task_review flow asks for it.
---

# Task review

You review a kernel task someone else packaged (after the batch stage of `engine_to_kernel`). You change nothing in it: read,
and compute what you need with scripts under the scratch folder you are given. You run no GPU job; GPU evidence is in
the batch-stage logs the task's engine-side record points to. The rules are `kernel-task-contract` (its numbered sections are
cited below).

Answer three questions. Each answer is a verdict and its evidence: `file:line`, or a number you recomputed from the
snapshot and the rows, with how.

1. **Do the timed rows cover the stated objective?** Check real inputs, independent splits, relevant dispatch
   paths and the reasons for the weights. Look for unexercised branches and constant metadata (§3).
2. **Does the call the judge times run as is at the patch point?** Put the timed entry next to the engine's call (both
   `file:line`): arguments, buffer ownership, what is timed; read the wiring check's hits, fallbacks, and the
   baseline's output and speed against stock (§4, §6). A patch point that falls back, or a baseline that differs from
   stock, is a fix.
3. **Does the gate pass correct kernels and stop wrong ones?** Inspect the loaded checker, the baseline
   self-run, the cost of a submission, and the evidence for any targeted probes (§4, §5, §7).
   Trace every output and state update to its reference and normal-input measurements. Check local
   granularity, rounding choices and tie rules. Return `fix` for missing evidence, contradictory metrics or
   margins justified only by a default, multiplier or floor.

Verdicts: **pass** when the evidence is there and holds; **fix** with the smallest change that would make it pass;
**human** when the files cannot decide it or it needs a decision (an interface, a weight policy). Missing evidence is
not a pass.
