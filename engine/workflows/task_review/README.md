# Task review

Review each packaged task in a fresh session before starting kernel agents.
The [reviewer](skills/task-review/SKILL.md) answers three questions.

1. Do the timed rows cover the real workload?
2. Can the engine call the kernel exactly as the judge does?
3. Does each output's error bound admit valid variation and catch incorrect kernels?

## First review

Follow the [setup](../README.md#setup) and run from the campaign directory.
Put the deployment recipe, traffic and objectives in `PROTOCOL.md`.
Use the actual task folders, traffic snapshot and evidence paths.

Set `packager` to the model that wrote the tasks. The
[engine to kernel example](../engine_to_kernel/README.md#run) uses GPT-6
as the engineer, so Claude reviews the tasks here.

```sh
hmz exec -f "$EDA/workflows/task_review" -a reviewer=claude/claude-opus-5-5:high \
  -p budget.duration=PT1H -p tasks=tasks/a,tasks/b \
  -p packager=codex/gpt-6:high -p snapshot=snapshot.json \
  -p sources=SCAN.md,BATCH.md ""
```

Each answer in `review/round1.md` is `pass`, `fix` or `human`, with evidence.
The reviewer follows read-only instructions without a sandbox.
Using the packager's model requires `-p same_model_ok=true`.

## After fixes

Record the changes in `fixes.md`. The second round selects open tasks
from `round1.json`. Pass the same snapshot and sources again.

```sh
hmz exec -f "$EDA/workflows/task_review" -a reviewer=claude/claude-opus-5-5:high \
  -p budget.duration=PT1H -p round=2 -p previous=review/round1.json \
  -p notes=fixes.md -p packager=codex/gpt-6:high \
  -p snapshot=snapshot.json -p sources=SCAN.md,BATCH.md ""
```

Each round writes JSON and Markdown under `review/`. The second round
returns any unresolved issues to the human.
