# Engine Design Agents (EDA)

EDA profiles a serving engine, packages its bottlenecks as kernel tasks
and tests optimized kernels on real requests. Start with the
[workflow setup](workflows/README.md#setup).

## Engine skills

- [Engine design](skills/engine-design/SKILL.md) covers scheduling, batching and kernel selection.
- [Engine profiling](skills/engine-profiling/SKILL.md) measures GPU time and captures real inputs.
- [Kernel task contract](skills/kernel-task-contract/SKILL.md) defines the interface, ground truth and scoring rules.
- [Engine checklist](skills/engine-checklist/SKILL.md) covers precision, dispatch and release checks.

[Tests](workflows/README.md#tests) · [Apache License 2.0](LICENSE)
