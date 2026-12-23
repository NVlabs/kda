# Kernel to engine

Check a frozen KDA delivery on real inputs. Test speed only when the
brief requests it. Each stage starts from approved files in a fresh
engineer session. Repairs keep that session. Reviews are independent
and read-only. The flow stops before deployment.

## Run

Set `EDA` in the [setup](../README.md#setup). In a fresh campaign
directory, place the frozen KDA ledger in `ledger.csv` and each submitted
tree in `candidates/<task>/solution/`. Include the task definitions,
judge results and engine call-site records. Write `BRIEF.md`.

```text
Deployment: <stock engine revision, checkpoint, hardware, serving flags>
Workload: <requests or model inputs to replay>
Resources and stop conditions: <...>
Speed objective: <none, or the metric, its better direction and limits agreed in advance>
Constraints: <the human's words, verbatim>
Launcher: <stock command and reversible integration flags>
```

For a standard delivery, match each solution to a passing ledger entry. The
[checker](check.py) prints the matches and unresolved tasks without
loading candidate code. Review ambiguous matches before proceeding.

```sh
check="$EDA/workflows/kernel_to_engine/check.py"
uv run --no-project --with 'pydantic>=2' python "$check" index \
  --ledger ledger.csv --solutions candidates
```

Start the flow. The engineer writes `INTAKE.json` during the first stage.
Add `-p through=intake` for offline review or `-p through=pilot` to stop
after the bounded installation test.

```sh
hmz exec -f "$EDA/workflows/kernel_to_engine" \
  -a engineer=codex/gpt-6:high -a reviewer=claude/claude-opus-5-5:high \
  -p budget.duration=PT3H --backup none "Follow BRIEF.md"
```

Use different models for the engineer and reviewer. Keep credentials
and private tensors out of the review files.

## Intake

Review the submitted files and actual call sites offline. Check launch
safety, synchronization, precision, layout and state. Exclude unsafe or
untraceable candidates with reasons. Plan matched traffic, correctness
checks, fallback, rollback and stop conditions.

Default to correctness. For speed, agree on a metric, direction, paired
aggregation, uncertainty method and any regression limits before seeing
results. Noise determines what the experiment can resolve. The deployment
determines what regression it can tolerate.

## Pilot

Install the judged sources and ABI unchanged behind default-off flags.
Run a small sample with real weights through each affected path, including
decode or verify where applicable. For graphs, warm up before capture
and count replays separately. Count hits and authorized fallbacks per
site and rank. Test the fallback boundary. Stop on unsafe failures.

Check [precision and state](../../skills/kernel-task-contract/SKILL.md#5-no-new-error-vs-stock)
where the change matters, such as a later layer, a reused graph with
new inputs or an index near a cutoff. Preserve the computation, formats,
rounding points and discrete rules. Compare errors against a valid
reference. Keep diagnostic probes out of timing.

Only verified candidates enter `ready`. If none qualify, restore stock
and stop. Repeat intake for changed candidates and pilot for changes to
the adapter or routing.

## Compare

Compare stock and the exact ready bundle on matched inputs. Use the
same checkpoint, hardware, settings, schedule and cache policy, with
independent launches or verified graph recapture. For correctness alone,
reuse pilot pairs when the approved protocol allows it and they already
satisfy these conditions. Collect only missing evidence. Keep failed
attempts, diagnostics and separate studies out of the pairs.

Check actual dispatch, startup, steady state, combined outputs and
downstream state. Investigate drift against stock variation. A change
in greedy tokens alone cannot establish accuracy loss. Use
[cross teacher forcing](../../skills/engine-checklist/reference/lossless-validation.md#1-whole-engine-threshold-the-baseline-is-not-run-to-run-reproducible)
when needed. Record unresolved quality as `unknown`.

For a speed claim, use dedicated timed pairs under the agreed protocol.
Check the gain against uncertainty and each agreed limit.

| Decision | Meaning |
| --- | --- |
| `verified` | Correctness only. The tested behavior passed. No speed or rollout claim. |
| `accept` | The objective improved beyond measured variation, with verified behavior and every agreed limit met. |
| `reject` | A demonstrated defect or an unmet requirement keeps stock. |
| `inconclusive` | The evidence supports neither. Keep stock. |

`REPORT.md` gives every candidate's outcome, the exact bundle, the
correctness evidence, any speed result with its uncertainty, the
protected limits, costs and rollback. A bundle's gain is not split among
its kernels. Keep a reproducer for a suspected defect. Ideas for later go
into `followups`. After approval the flow writes them to `NEXT_STEPS.md`
and runs none of them.

## Handoff files

The flow supplies each JSON schema and checks the handoff before review.
Each file includes a short `summary` and paths to local `evidence`.
After the engineer writes `INTAKE.json`, you can repeat the check manually.

```sh
uv run --no-project --with 'pydantic>=2' python \
  "$EDA/workflows/kernel_to_engine/check.py" intake
```

- `INTAKE.json` names the trusted `ledger`, the `candidates` and the
  `excluded` ones with reasons. A candidate gives its `submission`,
  `solution` directory and `files`. Use distinct keys for dispatch sites
  or ranks that route differently. Set `kernel` to the ledger's kernel
  name if the key differs. A site can declare `allow_fallback` reasons
  and a `target` model or endpoint.
- `PILOT.json` puts every intake candidate in `ready` or `excluded`. It
  records the integration `patch` and the deployment `context` hash. A
  ready site has `correct: true` and at least one hit. Its hits plus
  fallbacks equal its calls, and each fallback has an allowed reason.
- `COMPARE.json` gives `decision`, `quality`, `pairs` and, with declared
  limits, `guards`. A pair's stock and patched runs share `context` and
  `workload` hashes and request counts and have no errors. Stock records
  no candidate hits. Empty `pairs` can record a negative or inconclusive
  result.

A pair with a `target` reports that target's sites and the shared ones.
Other pairs report every ready site. `verified` and `accept` need every
ready site to run in some pair.

For a speed decision, the intake names one objective and its better
direction. `protect` holds only agreed limits.

```json
{
  "objective": "ttft_ms",
  "direction": "lower",
  "aggregation": "median",
  "protect": {"memory_mib": {"direction": "lower", "max_regression": 64}}
}
```

Here the median of the paired TTFT differences decides speed. A limit
applies to every pair by default, so no valid pair may add more than
64 MiB. Give a limit its own `mean` or `median` aggregation only for an
agreed aggregate budget. `protect` can instead list metric names whose
criteria the intake evidence documents for the reviewer. `accept` needs
the objective to improve over all valid pairs and over the pairs that
ran the candidates.

## Resume and cleanup

Check the latest requested review for `pass` even on a clean exit.
Resume in the same directory with the latest passed intake or pilot
review, such as `-p after_review=k2e-review/pilot-0.json`. The flow
rechecks the whole chain. A changed source, a changed receipt or a newer
attempt invalidates the approvals that depend on it. `repairs`, 1 by
default, sets the corrections allowed after each review.

After a failure past intake, the flow asks the engineer to stop the
campaign's jobs, restore stock routing and write `RELEASE.md`. A hard
stop or an exhausted budget can skip that turn, so check for leftover
jobs before resuming.
