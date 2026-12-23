# Precision contract: rounding points, reference, probes, self-check

Use this guide when writing or reviewing a kernel task's accuracy checks
under [the task contract](../SKILL.md#5-no-new-error-vs-stock).

## 1. Rounding points by kind

Read the deployment recipe and stock code before setting the checks.

| Point | Requirement |
| --- | --- |
| Storage | Preserve the format, scales, quantizer, rounding mode and overflow behavior for weights, the KV cache and recurrent state. |
| Accumulator | The reduction order may change. Preserve at least the specified accumulator precision. |
| Internal cast | A fusion may omit an allowed cast if no other operation reads the rounded value. |
| Math function | Check functions such as exp and division over the input range. Use small high-precision probes where practical. |
| Output | Check dtype, the declared numerical bounds, NaN positions and the signs of infinities. |
| Decision | Check order, ties and index validity for Top-K, routing, argmax and sampling. |

## 2. Reference

Select ground truth before evaluating candidates. Record the reference, its
precision and the acceptance rule for each output in the task contract.

| Workload | Reference |
| --- | --- |
| Small or inexpensive | Evaluate the definition at higher precision. Use exact arithmetic where appropriate. |
| Large attention or GEMM | If full FP32 or FP64 is too costly, use a validated kernel at the deployment's precision or a mixed-precision reference. Check selected rows or smaller shapes independently. |
| Fixed captured inputs | Reuse verified outputs for those inputs. Recompute the expected result when inputs change. |

Read stored activations and dequantize weights according to the recipe.
At each required storage point, round through the actual format, including
its overflow behavior. For example, keep the KV cache's FP8 rounding even
when computing the attention scores in higher precision.

If fusion may omit an internal cast, define both variants up front.
Measure stock against the variant it implements. A candidate can match
either variant under the declared tolerances. For routing, retain the
scores near the cutoff to check ties.

### Calibrating error bounds

Measure stock and allowed variants against the reference on the same
real inputs. For each output and state update, report the observed
global and local error, the enforced limits and what accounts for the
difference. Cite original-input Judge records. Separate changed-input
probes from the original distribution.

Use measured variation or an arithmetic bound to justify extra margin.
A common multiplier, an epsilon floor or a library default supplies
no such evidence. If stock matches exactly, check whether the recipe
requires exactness. Otherwise measure a valid alternative or bound
its rounding error, including near zero.

| Kernel | What can go wrong | How to set the check |
| --- | --- | --- |
| BF16 row scaling | Stock agrees exactly with a rounded reference. A fixed absolute allowance can erase small values. | Check the specified rounding. If two orders are allowed, compare with each rounded result directly. |
| Packed quantization | A small mismatch fraction can hide a corrupt scale for an entire block. | Check each valid code and scale. Allow an adjacent code only where a permitted upstream error crosses its rounding boundary. Apply the recipe at exact ties. Check floating maxima separately. |
| [GEMM](../cases.md#8-gates-that-were-too-strict) | A same-precision library reference rejected correctly rounded outputs on 41–72% of draws. | Compare valid reduction orders against an independent calculation on small shapes. Keep the pre-cast value when available to measure output rounding. |
| [Small gradients](../cases.md#9-gates-that-were-too-loose) | An absolute tolerance of `0.01` exceeded every gradient's RMS. | Scale the absolute term by each reference tensor's RMS. Check relative L2 separately so a missing gradient fails. |
| [FP8 MoE](../cases.md#9-gates-that-were-too-loose) | Noise in the first GEMM masked an extra cast of the routing weights. | Construct inputs that isolate the routing step. Check the score or routing decision directly. |
| [Top-K](../cases.md#14-a-baseline-that-is-itself-inexact-gb300-pilot) | Stock dropped candidates from an overflowing threshold bin and failed 15 of 33 workloads. | Compare selected scores and indices to a correct selector. Include a row that overflows stock's bin and a row with valid ties. |

If valid and faulty runs overlap, change the check or inputs before
choosing a cutoff. For a fixed capture, verify the bound on changed
inputs as well as on the original replay.

## 3. Probes per op class

Real captures can miss important values. Choose probes from the operator's risks. The examples below are optional. Keep constructed rows untimed and investigate an ill-conditioned example separately before using it to reject submissions.

| Op class | Probes |
|---|---|
| GEMM, GEMV, MLP | longest K; zero-mean rows with alternating signs (cancellation); a few channels scaled ×64; operands at the narrow format's maximum and in its subnormal range; all-zero rows |
| Quantizer, dequantizer | values on rounding boundaries; at and beyond saturation; ±0, NaN, ±Inf; scales at both ends of their range |
| Attention | a sink key ~10 logits above the rest; the longest context; one long request among short ones; window size ± 1; fully masked rows |
| Norm | a branch that cancels the residual to 1/10 and 1/100; tiny and huge RMS; constant rows |
| Softmax, sampling | near-tied logits; exact ties at the top-k boundary; logits rescaled (×0.25–4) so top-k and top-p both bind; −Inf entries; temperature extremes |
| Top-k, routing, argmax | exact ties across the boundary; duplicates; NaN and ±Inf entries; fewer valid entries than k |
| Recurrent, stateful | non-zero initial state; a real sequence split mid-chunk; the longest sequence (drift) |
| Any | sizes off the tile grid (1, 17, 63, 65, 127, 129, a prime); ragged batches |

To isolate a rounding point, choose inputs that the preceding low-precision
operation can represent exactly. Then introduce values at the point under
test that a narrower cast would lose.

## 4. Self-check before release

Check the baseline or the correct reference under §5.6 with the actual judge. If rounding matters, an alternative reduction order can help catch false rejections. A narrower intermediate can test a suspected false acceptance. Use other checks when they better distinguish the error. Document what was tested and what remains uncertain.
