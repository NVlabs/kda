# KDA workflows

The [launcher](../launcher/README.md) runs one Humanize workflow per cell.
Use `--flow` to choose how agents share the workspace and session history.

| Workflow | Roles | How it runs |
| --- | --- | --- |
| `ralph_loop_offline` | `agent` | The default Ralph Loop starts a fresh session each round and keeps the files. |
| `continue_loop_offline` | `agent` | Continue reuses one session and its conversation history. |
| `goal_offline` | `worker` | A single session runs until completion or budget exhaustion. |
| `flame_chase_offline` | `first_chaser`, `second_chaser` | Flame Chase alternates agents in fresh sessions on the same workspace. |
| `ralph_loop_timed_offline` | `agent` | Limit each Ralph Loop round to `turn_hours`. |
| `flame_chase_timed_offline` | `first_chaser`, `second_chaser` | Limit each Flame Chase turn to `turn_hours`. |

Timed workflows default to one hour per turn. When a turn expires,
the next session picks up the files. The run's overall budget still applies.

These workflows optimize kernels inside cells. The
[engine workflows](../engine/workflows/README.md) run on the host before
and after them.

## Usage

For Flame Chase, bind both roles in `--agents`. This example gives
Claude Code and Codex up to two hours per turn and eight hours in total.

```sh
uv run python launcher/stage_cells.py experiments/chase s1 gdn_prefill \
  --gpu b300 --gpus 0 --hours 8 \
  --flow flame_chase_timed_offline --flow-params turn_hours=2 \
  --agents '-a first_chaser=claude/claude-opus-5-5:max -a second_chaser=codex/gpt-6'
```

For `goal_offline`, bind the `worker` role with
`--agents '-a worker=claude/claude-opus-5-5:max'`. See
[Claude accounts](../docs/claude-accounts.md) to select a named provider.

Each role uses `Permission(network=False)`. Humanize routes model requests
through its proxy and blocks direct web access. The agent can still run
jobs and submit kernels through the local broker and judge.

## Testing

Validate a flow in the [KDA image](../launcher/README.md#humanize)
without starting a model session.

```sh
docker run --rm --network none --runtime runc -v "$PWD/workflows:/flows:ro" kda \
  hmz flow check /flows/goal_offline -a worker=claude/claude-opus-5-5:max \
  -p budget.duration=PT1H --backup none
```
