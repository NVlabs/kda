# Optimize Fused Score Scaling + Top-K Selector ({language.title})

Implement a fused {language.objective} kernel that scales each row of input
scores by a per-row temperature and selects the top-`k` largest values and
their column indices.

    gpu-run --timeout 600 -- bash scripts/bench_kernel.sh solution/kernel.py
{language.intro}
## Interface

Expose `run(scores, row_scale, k)` in `solution/kernel.py`:

- `scores`: `bfloat16` tensor of shape `[num_rows, num_cols]` (contiguous).
- `row_scale`: `float32` tensor of shape `[num_rows]` (positive per-row scale).
- `k`: positive Python `int` (`k <= num_cols`).

Return `(values, indices)`:

- `values`: `bfloat16` tensor `[num_rows, k]` containing the scaled top-`k`
  scores in descending order (`(scores.float() * row_scale[:, None]).to(bfloat16)`).
- `indices`: `int64` tensor `[num_rows, k]` containing unique column indices in
  `[0, num_cols)` corresponding to `values`.

## Verification

- `values`: checked with `allclose(atol=1e-2, rtol=1e-2, scale_atol_by_rms=False, comparison="additive")`.
- `indices`: checked with `topk(min_recall=1.0, ordered=True, require_unique=True)`
  with tie-aware score matching against `scores`.
- Public untimed synthetic stress probes test heavy-tail outliers, exact score
  ties, non-power-of-two column counts, and near-zero values.
- A private judge-only holdout checks additional secret-seeded inputs and
  answers pass or fail only.

## Rules (binding)

- The kernel must be as self-contained as possible. {language.authoring_scope}
{language.language_rule}
- Compute the operator faithfully across arbitrary row/column shapes and value
  distributions; do not hardcode workload inputs or skip tail columns.
