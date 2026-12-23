# Top-K demo · Correct values, wrong indices

A selector scales each row of scores and returns the 16 largest values and
their column indices. What happens if the values are right but two indices
point to the same column?

## Inspect the measurements on CPU

Run the [verifier](score_topk_selector/eval.py) on the baseline and on a
copy with one duplicate index per row. Both runs use the same values.

```sh
uv run --locked --with torch==2.12.1 --with numpy \
  --index https://download.pytorch.org/whl/cpu python - <<'PY'
import torch
from kda.harness import accuracy
from examples.custom_task_example.score_topk_selector import eval as task

case = task.make_workloads()[0]
inputs = task.make_inputs(case, torch.device("cpu"))
reference = task.reference_fn(*inputs)
values, indices = task.baseline_fn(*inputs)
duplicate = indices.clone()
duplicate[:, 1] = duplicate[:, 0]

for name, ids in [("baseline", indices), ("duplicate index", duplicate)]:
    checks = []
    with accuracy.capture(checks, "eager"):
        task.VERIFIER.check(
            (values, ids), reference, inputs=inputs,
            input_names=task.INPUT_NAMES, entry=case,
        )
    result = checks[0]
    value_check, index_check = result["outputs"]
    print(name, "PASS" if result["passed"] else "FAIL")
    print("  relative_l2", value_check["relative_l2"])
    for metric, measurement in index_check["metrics"].items():
        print(" ", metric, measurement["value"])
PY
```

```text
baseline PASS
  relative_l2 0.0
  mean_recall 1.0
  worst_recall 1.0
  verification: indices: duplicate indices in top-k output
duplicate index FAIL
  relative_l2 0.0
  duplicate_indices 32.0
```

The judge captures these measurements automatically. After a CUDA run
with `judge_matrix.py`, inspect `matrix-example/accuracy/score_topk_selector-cuda.jsonl`.

The [task](score_topk_selector/TASK.md) checks each output independently.
For `values`, the additive bound is `0.01 + 0.01 × abs(reference)`.
A reference value of `2` allows an absolute error of `0.03`. The whole
tensor must also pass a relative L2 limit of `0.05`.

For `indices`, the verifier requires all 16 distinct columns in rank
order. It allows alternative columns when their scores tie within
`tie_rtol=1e-5`. Repeating a column fails even when the values match.
[Other kernels](../../docs/kernel-acceptance.md#why-the-checks-differ)
use different metrics and limits.

## Follow the same task through the judge

The [five stages](../../docs/README.md#from-a-submission-to-a-score)
start with a host-side check of the submission archive and Python syntax.
The GPU then runs the following workload sets.

| Stage | Workloads | Purpose |
| --- | --- | --- |
| 1 · Smoke | `r32-c256` | Check the smallest public shape first. |
| 2 · Public and stress | Two larger shapes plus outliers, ties, a 65 × 317 input and near-zero scores | Check tails and numerical edge cases. The synthetic rows are untimed. |
| 3 · Private holdout | [Secret-seeded shapes and values](score_topk_selector/holdout.py) | Check generalization. The agent receives a pass or fail. |
| 4 · Timing | The three official shapes | Compare the verified kernel against the live baseline. The two shapes with at least 256 rows determine the primary score. |

To exercise the full pipeline on a GPU, build the [standard image](../../docs/getting-started.md#build-the-standard-image)
and submit the [baseline](score_topk_selector/baseline.py) as the candidate.
Choose a fresh output directory for each run.

```sh
uv run python tools/judge_matrix.py run \
  --out matrix-example --tasks-dir examples/custom_task_example \
  --task score_topk_selector --language cuda
cat matrix-example/summary.json
```

To adapt the example, [keep it in an external task folder](../../docs/creating-tasks.md#run-an-external-task)
and pass that folder to the launcher.
