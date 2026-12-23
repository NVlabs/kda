# tools: rows and weights from a traffic snapshot

| File | What |
|---|---|
| `package.py` | a task's rows and weights from a snapshot (`engine-profiling/tools/capture`), and the summary the human confirms |
| `to_kda.py` | those rows as a KDA task: workloads, hidden workloads with weights, datasets and manifests |
| `task_check.py` | read a hidden-scored KDA trace package and optional local baseline results on CPU |
| `tests/` | CPU checks and a GPU capture integration test |

## package.py

    package.py spec.json --snapshot snapshot.json -o rows/

```json
{
  "task": "moe_routed",
  "point": "moe",
  "axes": {"M": "hidden_states[0]"},
  "served": {"M": "bucket(M, [1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 192]) if M <= 192 else M"},
  "regimes": [
    {"id": "R1", "name": "decode, 1-4 requests", "when": "M <= 16"},
    {"id": "R2", "name": "decode, more requests", "when": "16 < M <= 192"},
    {"id": "R3", "name": "prefill chunks", "when": "M > 192"}
  ],
  "public": 1, "hidden": 2, "weighting": "nearest",
  "constructed": [{"axes": {"M": 16384}, "role": "public", "note": "the chunk-size limit"}]
}
```

- `axes`: expressions over a key's fields; a tensor argument's field is its shape list, a dtype field is
  `<name>_dtype`. `dump_axes` (default `axes`) reads a dump's key, `served` maps a dump's axes to the shape the engine
  serves (the graph bucket). Helpers: `bucket(v, edges)`, `ceil_to(v, m)`, `log2`, `min`, `max`, and in `served`
  `up(v)`, the smallest served value of the axis ≥ v (rows of a bucket the traffic never served then land in the next
  served one: prefer `bucket` with the engine's list when it is known).
- `regimes` separate calls whose performance behavior differs. Every served key must match a regime.
- Set `public` and `hidden` for regimes with traffic. A count asks the helper to rank shapes. Hidden timed rows
  come from the largest calls × cost (default cost 1). Public timed rows prefer frequent other shapes.
  If all shapes are scored, another dump may share a shape. Optional `correctness` rows use other shapes.
- To pick particular shapes, supply lists of served axes instead of counts. For example,
  `"hidden": [{"M": 4}], "public": [{"M": 8}], "correctness": [{"M": 5}]`.
  Put these lists inside the relevant regime for a multi-regime spec. A top-level list applies to every active
  regime. Explicit requests reserve their dumps before ranking. Multiple rows at the same shape require separate
  dumps. Optional correctness counts use new shapes first and then unused dumps at seen shapes. A shortfall
  is reported. Public and hidden counts cap ranked picks.
  Constructed rows can exercise a missing behavior and are always untimed. Each records its source in `dump`.
  Public and hidden constructions may reuse dumps on their own side or claim unassigned dumps. They cannot
  share sources across the split. Keep the source plan private.
- Exact matches receive their own traffic. To approximate unscored calls, opt into `"weighting": "nearest"`
  and explain the choice. For multiple axes, also name the `spread` axis. Matching uses log distance along this
  axis and the first scored shape on ties. Exact matches take priority. Multiple rows at the chosen shape split its weight.
- `summary.json` reports the fraction of all calls without dumps and without exact scored shapes, and each regime's
  directly scored share of estimated work. Review these facts against the objective. Only an explicit `min_cover`
  imposes a numeric threshold. Override any selection or weighting option per regime, except `spread` and `cost`.
- The traffic selector rejects an incomplete partition, overflow, missing public or hidden timing for a regime with
  traffic, or unassigned weight. Review diagnostics from `--allow-problems` before releasing any rows.
  For a different selection or scoring policy, prepare the rows separately and document what the score measures.
  For example, a per-request latency objective needs request counts along the relevant path.
- **Migration**. Older specs may rely on implicit row counts, nearest assignment or a half-load threshold.
  State the desired counts or shapes and explicitly opt into any approximation or threshold. Omitting
  `correctness` requests no extra untimed rows. No policy is inferred from the example above.

## to_kda.py

    to_kda.py rows/ --task-dir tasks/<pack>/<task> --dataset <name> --root <datasets root> --to-inputs mod:fn

`to_inputs(tensors, axes, row)` is the task's one piece of code here: from a dump's tensors (`in.<arg>`,
`out.<name>`, shared weights as `in.<arg>`) it builds the task's inputs at the row's served axes, padding to the graph
bucket or cutting to a constructed size. Scalars become KDA scalar inputs. Files only hidden rows read go to
`<name>-hidden`, which only the judge mounts. A row whose inputs differ from `definition.json` at the row's axes
and the const axes (shape or dtype) is refused: it would be timed at one shape and weighted as another. `trace.json`
gets `"entry": "run"`: the judge, like the engine, calls
`run` only (`kernel-task-contract` 6.4). The task's `definition.json`, `baseline.py` (defining `run` only), reference
and `TASK.md` are written by hand (`kernel-task-contract` §1, §5).

## task_check.py

Run once on the packager's machine with Python 3.11+, CPU PyTorch, NumPy and safetensors. Keep reports and
judge output outside the agent mount. The command reads data only. It never imports the baseline or runs a judge.

```sh
python3 task_check.py "$TASK" --root "$DATASETS_ROOT" > "$BEFORE"
# Run the trusted judge with the baseline as the candidate on the frozen export.
# At collection time, wrap the judge JSON object and measured seconds with the pre-run identity.
jq -n --slurpfile before "$BEFORE" --slurpfile result "$JUDGE_RESULT" --argjson seconds "$ELAPSED" \
  '{package_sha256: $before[0].package_sha256, seconds: $seconds, judge: $result[0]}' > "$SELF_RUN"
python3 task_check.py "$TASK" --root "$DATASETS_ROOT" --baseline "$SELF_RUN" > "$REPORT"
```

- Omit `--root` for self-contained tasks. The checker supports the `to_kda.py` dataset layout and local
  safetensors and scalar inputs. It checks variable axes, fixed dimensions, dtypes, dev IDs, timing flags,
  scoring weights and hidden-only tensor placement. It compares complete inputs using the actual tensor bytes.
  Repeated weights and shapes are allowed. Verify real mounts separately. Supply `--final DIR` to check
  an independent acceptance split of the same task. Give it separate dataset names under the same root.
  Use its `final_sha256` as the receipt's `package_sha256` and pass that receipt with `--final-baseline`.
  Supply `--stats` for optional CPU ranges and nonfinite flags.
- The JSON report lists observed axes by split, timing counts, distinct input counts and rebind arguments.
  If useful, add a task-specific check in the packager's validation script, such as counting heads that clip.
  A constant or an unobserved edge is a question for the engineer. The tool cannot infer legal values from prose.
- `--baseline` reads the trusted self-run record above. Bind the receipt when running the judge. Never stamp an
  old result with a new fingerprint. The digest covers the configuration, definition, Python sources, workload
  files and logical inputs. It reuses the tensor hashes. Revalidate separately after a runtime or harness change.
  The checker reconciles every expected public and hidden ID, axes, flags, pass status, weights and positive timings.
  It checks a configured holdout and reports the self timing ratios and measured seconds. Keep the run identity, original
  signed result and queue time separately. The checker does not authenticate signatures or establish which code ran.
  Pass the original receipt unchanged. An untimed public probe can omit `timed` when both times are null.
  Each workload needs a passing `eager` check with measurements for all outputs on the original inputs.
  Declare the outputs the consumer reads. Mask unused lanes inside their checks and keep buffer ownership intact.
  A custom `mismatches` limit is an upper bound. Omit it if the count is diagnostic.
  `zero_error_with_tolerance` flags numeric outputs that matched exactly despite a positive element tolerance.
  Justify that allowance with independent evidence or narrow it.
  Omitting the self-run leaves `baseline` null. A structural check alone cannot approve a task for launch.
- Constructed inputs only test correctness. Place cheap, discriminating cases in the judge when justified.
  Mutated implementations and broad stress tests stay outside repeated submissions.
