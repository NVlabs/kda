# Choosing kernel error bounds

**Calibrate error bounds for each kernel and output.** A fixed absolute
tolerance can accept a missing gradient. A Top-K kernel can return every
value correctly and still select the same column twice.

## Calibrate a task

1. **Define ground truth.** Use a high-precision calculation where it fits.
   For large kernels, use a validated implementation at deployment or mixed
   precision and cross-check smaller cases independently. Preserve required
   storage formats and rounding points. If fusion may omit an internal
   cast, specify both allowed variants up front. Reuse captured outputs
   only for the inputs that produced them.
2. **Measure valid variation.** Compare stock and allowed rounding
   variants against the reference on representative real inputs.
   Repeat nondeterministic runs. If stock is defective, calibrate
   against a verified implementation.
3. **Set limits for each output.** Preserve stock accuracy within the
   measured variation. Check both whole-tensor drift and local errors
   per element, token, head or tile. Check discrete results exactly
   under the task's tie rule.

For floating outputs, `allclose()` starts with `atol=1e-4`, `rtol=1e-3`
and `scale_atol_by_rms=True`. The judge scales the absolute term by
each reference output's RMS on that workload. An RMS of `0.02` gives
an absolute limit of `2e-6`. An all-zero reference gives zero absolute
allowance. Set `scale_atol_by_rms=False` for a fixed absolute limit.

If stock fails, check the reference and rounding points before relaxing
a limit. To see what `rtol` enforces, compare the same outputs with
and without the absolute term.

Record each measured error alongside its limit. Justify extra margin
with measured variation or a numerical bound, including near zero.
If stock matches exactly, check the recipe's rounding rules and any
permitted alternatives before allowing deviations. A baseline compared
with itself provides no evidence for a tolerance.

## How to read the bounds

For a reference tensor `R`, let `S = RMS(R)`. The
[numeric verifier](../src/kda/harness/verify.py) checks finite elements
and requires matching NaN and signed infinity positions.

- **Either limit** (`absolute_or_relative`). An element passes if its
  absolute error is at most `A` or its relative error is at most `r`.
  Relative error uses `abs(Rᵢ) + 1e-8` as the denominator.
- **Additive** (`additive`). The allowed absolute error is
  `A + r × abs(Rᵢ)`.
- **Tensor check.** For nonzero references, relative L2 is
  `‖candidate − R‖₂ / ‖R‖₂`. This catches systematic errors even when
  every element passes.

`A` is `atol × S` by default and `atol` when scaling is disabled.
`r` is `rtol`. The table gives the ordinary public correctness checks.
The match rate is the minimum fraction of elements that must pass.
The [regression tests](../tests/kda/tasks/test_task_semantics.py) pin the
settings for the eight built-in tasks. Calibrate new tasks on their own inputs.

| Task | Element rule | A | r | Match rate | Relative L2 limit |
| --- | --- | ---: | ---: | ---: | ---: |
| [GDN prefill](../tasks/mlsys26/gdn_prefill/eval.py) | Either | 0.01 | 0.01 | 100% | 0.25 |
| [DSA attention](../tasks/mlsys26/dsa_attention/eval.py) | Either | 0.01 | 0.01 | 99.9% | 0.25 |
| [FP8 MoE](../tasks/mlsys26/moe/eval.py) | Either | 0.05 | 0.15 | 99% | 0.25 |
| [KDA forward](../tasks/mlsys27/kda_forward/eval.py) | Either | 0.5 S | 0.05 | 100% | 0.03 |
| [KDA backward](../tasks/mlsys27/kda_backward/eval.py) | Either | 0.1 S | 0.02 | 99.9% | 0.03 |
| [GDN2 backward](../tasks/mlsys27/gdn2_backward/eval.py) | Either | 0.1 S | 0.02 | 99.9% | 0.03 |
| [Sparse MLA prefill](../tasks/mlsys27/sparse_mla_prefill_h64_d512/trace.json) | Additive | 0.005 for K=128, 0.006 for K=640 | 0.016 | 100% | 0.25 |
| [Mixed MLA decode](../tasks/mlsys27/mixed_mla_decode_h64_d512_k8128_k4512/trace.json) | Additive | 0.005 | 0.016 | 100% | 0.25 |
| [Top-K values](../examples/custom_task_example/score_topk_selector/eval.py) | Additive | 0.01 | 0.01 | 100% | 0.05 |

## Why the checks differ

### GDN prefill and DSA attention

Both use FlashInfer for correctness and timing. GDN checks every element
of the output and final state. DSA allows sparse deviations. For example,
one miss among 1,000 finite elements meets DSA's match rate and fails
GDN's. Both still check each tensor's relative L2.

### FP8 MoE

The judge checks BF16 outputs against PyTorch on 19 official workloads
and against FlashInfer on the synthetic 32,768-token workload.
FlashInfer supplies the timing baseline for all 20.

The [FP8 calibration note](../tasks/mlsys26/moe/eval.py#L34-L37) reports
maximum absolute errors below about `0.01`. At a reference value of `0.01`,
a zero output passes the `0.05` absolute tolerance. Returning zeros for the
entire nonzero tensor gives a relative L2 of `1.0` and fails.

### Kimi Delta Attention forward

KDA checks the output and recurrent state independently. Most workloads
use FLA Triton as the reference. Selected probes use an FP64 recurrence.

In the [B300 calibration](../tasks/mlsys27/kda_forward/eval.py#L40-L60), a kernel
with FP32 state reached at most 1.04% relative L2. Clamping the decay
produced 7.5% error in the output and 81% in the state. The 3% limit
separates these cases.

For a state of 1,024 ones, a single error of `0.51` exceeds the element
limit of `0.5` despite a relative L2 of just 1.59%. An error of `0.04`
everywhere passes the element check but fails relative L2 at 4%.

<details>
<summary>Try the forward verifier on a CPU</summary>

Run from the KDA root. The first case passes. The second fails the
element check and the third fails the relative L2 check.

```sh
uv run --locked --with torch==2.12.1 --with numpy \
  --index https://download.pytorch.org/whl/cpu python - <<'PY'
import torch
from tasks.mlsys27.kda_forward.eval import VERIFIER

output = torch.ones(1024, dtype=torch.bfloat16)
state = torch.ones(1024)
for count, error in [(1, 0.49), (1, 0.51), (1024, 0.04)]:
    changed = state.clone()
    changed[:count] += error
    ok, *_, note = VERIFIER.check((output, changed), (output, state))
    print(count, error, "PASS" if ok else note)
PY
```

</details>

FlashKDA remains the timing baseline even though its BF16 state gives
3.4–3.7% error on an 8,183-token probe. The task uses a
[correct reference](../tasks/mlsys27/kda_forward/correct_reference.py)
for its self-check.

The [correlated probes](../tasks/mlsys27/kda_forward/stress_probes.py)
amplify cancellation. A valid FP32 solve reached 4% relative L2 against
the FP64 recurrence. These untimed probes use `A = S`, `r = 0.2` and a
relative L2 limit of `0.15` to catch unstable inversions.

### KDA and GDN2 backward

Both tasks use the FLA backward pipeline as the reference. A gradient
with RMS `1e-4` gets an absolute tolerance of `1e-5`. A fixed tolerance
of `0.01` would exceed its RMS by a factor of 100. Both tasks pool the
match rate across gradients but check relative L2 on each gradient.

The [B300 calibration](../tasks/mlsys27/kda_backward/eval.py#L27-L46)
measured at most 0.8% relative L2 against the FP32 path. Tested variants
that omitted required inputs had at least 6% error in one gradient.
The 3% limit separates them.

<details>
<summary>Private checks and replay</summary>

Both backward tasks use a 99.5% match rate on private probes.
[GDN2 backward](../tasks/mlsys27/gdn2_backward/eval.py) keeps its public
error scales. [KDA backward](../tasks/mlsys27/kda_backward/holdout.py)
uses a fixed `A = 0.01`, `r = 0.02` and the default relative L2 limit
of `0.25`. KDA forward uses its correlated limits on repeated-key
[holdout probes](../tasks/mlsys27/kda_forward/holdout.py).

On [perturbed replay](../src/kda/harness/verify.py#L1768-L1772), the
default numeric check caps the required match rate at 99% to test
whether the kernel reads the updated inputs. The original workload
still has to pass its own bound.

</details>

### Sparse MLA prefill and mixed MLA decode

The trace definition supplies the reference and SGLang supplies the timing
baseline. The absolute term covers values near zero. The relative term
grows with the output magnitude. At `Rᵢ = 2`, mixed decode allows
`0.005 + 0.016 × 2 = 0.037`. Sparse prefill preserves the tolerance of
each source trace. At a zero reference element, an error of `0.0055`
fails for K=128 and passes the element check for K=640.

### Top-K selection

The [Top-K demo](../examples/custom_task_example/README.md) checks values
and indices separately. The index verifier requires full recall, correct
order and unique indices. It accepts tied alternatives within the declared
score tolerance. Repeating a column fails even if every value is correct.

## Self-check when the judge is built or changed

[Run the baseline](creating-tasks.md#check-the-baseline), a valid alternative
and a known failure. If the baseline has a defect, keep it for timing and
calibrate against a correct implementation. For quantized outputs, check
the codes and specify which values are valid at rounding midpoints.

Before integration, test applicable runtime conditions such as partial
GPU occupancy, overlapping streams and unwritten scratch buffers.
