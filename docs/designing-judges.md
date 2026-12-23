# Designing a KDA judge

A task's judge defines which answers are valid and which workloads count
toward the score. The [Top-K demo](../examples/custom_task_example/README.md)
shows how a correct set of values can still fail the index check.
Use the [task schema](creating-tasks.md#tasktoml-schema-reference) to attach
your evaluator to a task.

## 1. Five stages of evaluation

<p align="center">
  <img src="figures/judge-defense.svg" width="640" alt="Static, smoke and public checks return diagnostics. The private holdout returns pass or fail. Isolated timing produces a score.">
</p>

The [host evaluator](../src/kda/judge/evaluator.py) checks the archive.
The [GPU pipeline](../src/kda/harness/pipeline.py) runs the remaining
stages in order. A failure ends evaluation before the next stage.

**0 · Static check.** The host checks the archive members, file types
and size limits, then parses each Python file in an isolated process.
This happens before the judge requests a GPU. A malformed function
definition on the first line of `kernel.py` produces this feedback.

```text
SUBMISSION REJECTED — invalid artifact: Python syntax error in solution/kernel.py:1: invalid syntax
```

**1 · Smoke test.** Pick a small public workload that exercises the kernel's
main path. The default is the first public row. A script task can specify
`smoke_ids` using full workload IDs. A trace
task can use its `dev` subset. The first failure stops this stage.

**2 · Public and stress tests.** Run the remaining public workloads eagerly.
Collect all public failures so the agent can compare diagnostics across
shapes. Set `timed=False` on synthetic probes that test edge cases without
contributing to the performance score.

**3 · Private holdout.** Add `holdout.py` or `*.hidden.jsonl` for cases the
agent should never see. The judge checks these after the public suite and
reports pass or fail. Tasks without private cases proceed to timing.

**4 · Isolated timing.** Close the correctness worker, measure the live
baseline, start a fresh candidate worker and measure the candidate with
CUPTI. The judge probes the baseline again after the candidate. Both
[timing modes](creating-tasks.md#timing-mode) check fresh and perturbed
inputs. In graph mode the same captured graph must produce the correct
answer after its input buffers change. In eager mode the judge calls `run`
again. A failed replay or input check invalidates the score.

## 2. Check each output

Use the [kernel examples](kernel-acceptance.md#why-the-checks-differ) to
choose a metric and [verifier](../src/kda/harness/verify.py) for each output.
Pooling errors across tensors can hide a wrong index in a small output
when a much larger tensor is correct.

| Output | Verifier | What to specify |
| --- | --- | --- |
| Activations | `allclose` | `atol`, `rtol`, comparison rule and optional `max_rel_l2` |
| Ranked indices | `topk` | Recall, order, uniqueness and how to handle tied scores |
| Exact integer or bit patterns | `exact` | Optional valid length for padded rows |
| Floating-point statistics | `fp32_rel` | Relative error and an absolute floor |
| Reference with an error bound | `bounded` | Per-output bounds in the reference's auxiliary data |
| Task-specific constraints | `custom` or `all_of` | A function or combination of checks |

The [Top-K example](../examples/custom_task_example/score_topk_selector/eval.py)
checks values and indices independently. Two tied scores can select
different columns, but the same column cannot appear twice. The numeric
limits below belong to this example. [Calibrate each new output](kernel-acceptance.md#calibrate-a-task)
before setting its tolerances.

```python
from kda.harness.verify import allclose, per_output, topk

VERIFIER = per_output(
    {
        "values": allclose(
            atol=1e-2, rtol=1e-2, scale_atol_by_rms=False,
            comparison="additive", max_rel_l2=0.05,
        ),
        "indices": topk(
            min_recall=1.0,
            ordered=True,
            require_unique=True,
            tie_scores_input="scores",
            tie_rtol=1e-5,
        ),
    }
)
```

For floating-point outputs, `allclose` uses `absolute_or_relative` by
default. Set `comparison="additive"` to sum the absolute and relative
terms. If the reference supplies a bound for each element, use `bounded`
with `aux["bound"][output_name]`. See [the formulas and task settings](kernel-acceptance.md#how-to-read-the-bounds).

For [trace tasks](trace-tasks.md#tracejson-config-fields), set `outputs`
in `trace.json`. An explicit output policy takes precedence over row
and member tolerances. In Python, set `inherit_entry_overrides=True` on
`per_output` to apply flat workload overrides to its output verifiers.

## 3. Choose workloads

Time representative shapes and data from the target application.
Use untimed probes to test cases that occur rarely in production.

| Failure to catch | Probe |
| --- | --- |
| Missing tail elements | Test one element below and above a tile boundary. |
| Overflow or cancellation | Mix large outliers with near-zero values and alternating signs. |
| Incorrect state updates | Start from a nonzero state or split a sequence mid-chunk. |
| Invalid routing indices | Tie scores at the cutoff and include short padded rows. |
| Errors shared by two implementations | Compare small inputs with an independent FP64 reference. |
| Results cached during warmup | Change file-backed inputs with [`rebind`](trace-tasks.md#timing-and-replay). |

Mark synthetic rows `timed=False`. For private tests, vary the inputs
with the judge's secret seed in `holdout.py`. See the
[Kimi Delta Attention probes](../tasks/mlsys27/kda_forward/stress_probes.py)
and [Top-K holdout](../examples/custom_task_example/score_topk_selector/holdout.py).

## 4. Check the judge

[Run the baseline](creating-tasks.md#check-the-baseline) after changing
a task. Use the [recorded errors](running-experiments.md#accuracy-records)
to [calibrate each output](kernel-acceptance.md).

## 5. Scoring on hidden shapes

For a trace task, set `mode = "hidden"` under `[scoring]` to rank kernels
on shapes the agent cannot inspect. Sample different points from the same
ranges as the public inputs. Describe those ranges in `TASK.md` and keep
the hidden set fixed across submissions.

List the public workload files in `trace.json`. The judge reads each
matching `<stem>.hidden.jsonl` automatically. Include at least one timed
hidden row. Choose enough rows to cover the range while keeping the
baseline within the [time budget](creating-tasks.md#scoring-modes).
