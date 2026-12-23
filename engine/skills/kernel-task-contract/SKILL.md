---
name: kernel-task-contract
description: >-
  What an engine-level packager hands to a kernel runner (a task runner with a GPU judge that launches many
  kernel-writing agents). Covers who checks what, the task card, range contract, workloads and hidden
  scoring rows, baseline fidelity, the no-new-error rule for lossless work, the integration contract and
  the judge budget. Use when writing or reviewing a kernel task, or when a judge rejects correct kernels or
  accepts lossy ones. Not for: intake and integration (the kernel-to-engine workflow), profiling (engine-profiling).
---

# Kernel task contract: what an engine-level packager hands to a kernel runner

A kernel runner launches many kernel-writing agents on one operator and judges their kernels on a GPU (KDA is one). It knows nothing about the engine. The packager, working at the engine level, hands it a minimal statement, the baseline and reference, workloads, the tolerance and a loose memory budget. The hand-off is right when accepted kernels still win in the engine, no over-strict criterion shuts a fast kernel out and no loose one lets a lossy kernel in.

Numbers are examples from SGLang deployments on H200 and GB300 and one runner's task history; see `cases.md`. Rounding points, reference and probes for §5: `reference/precision-contract.md`. Rows and weights from a traffic snapshot, and KDA's files: `tools/README.md`.

Terms. **Recipe**: the engine's reference configuration (checkpoint, storage formats, quantization, sampling). **Stock**: the kernels the engine runs under it. **Baseline**: the task's copy of stock, timed beside each candidate. **Patch point**: the call site where a task kernel is swapped in. **Stratum**: a coarse bin of the varying axes at one concurrency point. **Intake**: the engine-side tests of an accepted kernel. **A/A**: stock against itself.

## Who checks what

| Who | When | Checks |
|---|---|---|
| **Runner** | every submission | correctness on the public rows and on every hidden row; the score on the hidden timed rows (3.3); per-row speeds of the public rows; the memory budget |
| **Package** (the packager) | once per task version | replay and baseline self-run, judge duration and evidence for the selected workload and checker (§4). Verify wiring when claiming engine readiness (§6). |
| **Intake** (engine-level agents) | each accepted kernel | Follow [kernel to engine](../../workflows/kernel_to_engine/README.md). Review synchronization, check §5 on relevant real inputs and verify actual routing, outputs and state in serving. Measure engine speed against stock when requested. |

Engine-level agents own the interface and pipeline context (PDL with neighbors, overlap with concurrent streams, cache state and clocks, case 11). For a new interface (a fused chain or a new layout) the human approves the change, the packager states the new interface (6.1) and stock defines the semantics.

## 1. Task card

**1.1 The card is the statement the agent reads (`TASK.md` in KDA); give it as few restrictions as possible.** The template below is all of it.

**1.2 Binding rules are only what tests cannot enforce; engine facts the rows do not show get one line each** (the memory budget, running inside a CUDA graph, sharing the GPU). Nothing else: whatever a test can enforce is a row or the tolerance.

**1.3 State the freedoms as plain facts**: deployment constants, safe to specialize on; rows or outputs nobody consumes; metadata the engine holds on the host at launch; internal roundings that may be dropped (5.2); dispatch by shape, since the right algorithm can change across a threshold (case 13). A new weight layout or encoding is not one: engine-level agents find it, and an adopted format becomes a new task's interface.

**1.4 Describe each varying axis by its supported range and the source of its limits.** Summarize observed traffic where available. Keep scoring shapes private (3.3).

**1.5 Leave out analysis and advice**: the SOL, the measured gap, hints, a prescribed structure, the neighbors. A wrong one costs more than none (case 1). Keep everything cut from the card in an engine-side record next to the task, outside what agents see: call site, the objective and its weights, per-shape call frequency and time share, floor and gap, chain-only times, the baseline's known biases. Intake and integration read it.

**1.6 References are opt-in.** By default agents write from scratch. To have them consult something, such as the source behind the baseline or a kernel of the same family, put it in the task's reference folder (`reference/` in KDA). Don't assume a reference helps.

```
# Optimize <operator> (<engine>, <recipe>)

Make the operator below as fast as you can, with every workload correct.

    <command that runs the bench>

## The operator
<what it computes; inputs and outputs with dtype and shape>
Constant in this deployment: <dimensions>.
Varying: <each axis with the sizes to support, what sets that limit, and observed traffic where available>. Every size in these ranges must work.
Unused regions: <which rows or lanes nobody consumes and how the verifier masks them>.
Known on the host at launch: <e.g. max length, graph bucket>.
The timing baseline is `<baseline>`. Ground truth for <outputs or workloads> comes from <reference and precision>.
<if applicable> Accepted variants include <allowed rounding choices>.

## Interface
    run(<inputs>) -> <outputs>
<strides, in-place writes, aliasing and buffers that outlive the call, where there are any>
Scratch memory: at most <bytes>.
<if the engine runs it inside a CUDA graph> It runs inside a CUDA graph: no host syncs, and no allocations per call beyond its outputs.
The judge, like the engine, calls `run` only (no `prepare`). Compile at import; nothing is set up per new shape.
<if other kernels hold SMs beside it> It shares the GPU: not every CTA is resident at once.

## Workloads and scoring
<N> public workloads from <engine> serving <traffic>, for correctness and quick timing.
Each output must meet <metric, tolerance, match rate and any workload-specific rule>.
Score: one number, the weighted total-time speedup over hidden rows spread across the whole range (not listed
here). Public rows report their own speeds and do not count toward it.
Shape-based dispatch is allowed. Tune for the range, not the public rows.

## Rules (binding)
- Self-contained: no call to a prebuilt implementation of the operator.
- Compute the operator on every call: nothing keyed on the benchmark's input values.
- <target-path tasks> No approximation of the operator: no skipped work, no lower precision than the recipe at
  any rounding point. Internal roundings you may drop: <list>.
```

## 2. Range contract

**2.1 Take every range from the engine's admission and buffer limits, not from captures**: maximum context (plus the draft rows a verify step appends), maximum running requests, graph buckets, chunk sizes, top-k. In one task captures stopped at ~11k tokens of context while serving reached ~250k, where one long request made stock 3.1–4.7× slower (case 2). Keep a table: parameter | limit and where it is set | captured range | task range | covering rows.

**2.1a Identify parameters that change the work.** Explain which values the deployment fixes and which may vary, including sparsity thresholds, top-k and keep ratios. Choose examples that distinguish important changes in behavior.

**2.2 A boundary row that errors is a finding**; never move it inward (case 4). Out-of-range inputs never clamp: `limit + 1` is rejected or falls back at admission, before the kernel is called.

## 3. Workloads

**3.1 Select from observed calls.** Choose traffic and concurrency for the question. Use real weights and inputs at the patch point. Random tokens can distort routing, sparsity and acceptance length (case 5). For serving performance, count graph replays and map eager captures to the actual replay buckets with padding marked don't-care. A standalone comparison can use live rows if it reports that scope. Training tasks use shapes from real training runs.

**3.2 Decide what each row tests.** Consider where dispatch, layout or cost changes, and which plausible implementation mistakes the traffic would hide. Reuse one capture across tasks. Pick the cases and their count per interface. Keep the explanation with the engine-side record.

| Use | Selection |
|---|---|
| Public development | Real examples for quick feedback on the work the agent should optimize. |
| Hidden scoring | Independent real calls representing the objective. A shape may recur with different inputs. Explain important missing regimes and any weighting assumptions. |
| Correctness only | Targeted examples where useful. Label constructed data and exclude it from timing. Store it publicly or privately as appropriate. |
| Intake | Broader shape sweeps, stress tests and engine boundaries as the task requires. |

**3.3 Score on held-out rows; show the visible ones.** Listed timed rows get specialized on: kernels that won at them ran at 0.41–0.83× at other sizes (case 11). So the score comes only from the hidden scoring set, which the agent never sees, and the agent gets two things back: that one score, and the per-row speeds of the public rows to iterate on. Nothing per held-out row. Each held-out row with positive weight (3.4) is timed against the live baseline in the same judge run, after untimed warm-up calls. The warm-up only steadies the timing: a kernel must not set anything up per new shape (6.4). The set is fixed: with only one aggregate fed back, it is hard to learn.

**3.4 State what the score estimates.** Use a weighted total-time ratio `Σ w·t_stock ÷ Σ w·t_candidate` over hidden timed calls. For a traffic claim, use recorded frequencies for the objective and account for calls represented by another shape. For a fixed suite, explain its weights and limit conclusions to that suite. [The packaging tools](tools/README.md) offer optional selection and weighting strategies.

## 4. Baseline fidelity

**4.1 The baseline is exactly what the engine runs**: same library version, tactic, flags, autotune state and kind of process. A judge process picked a different GEMM tactic from the server and read 5× the bound where the served kernel was at 2.5× (case 6).

**4.2 Self-checks before release.** Reuse a valid result when the task, data, harness, settings and runtime are unchanged.

- Replay the baseline against the captured engine outputs. Check discrete results and the recipe's precision requirements (§5). Verify changed inputs can affect the output. Where graph replay matters, consider positions, routing and other dynamic metadata as well as activations.
- Run the baseline as a candidate through the real judge on the final public and hidden set. Compare its time against itself by workload. Investigate failures and unexpected deviations. For a confirmed stock defect, follow §5.6 and validate the correct computation instead. A diagnostic that rejects a legitimate implementation needs investigation before it can gate submissions.
- Add targeted probes where real inputs leave a term inactive or a boundary untested. Keep unresolved probes diagnostic.
- For an engine integration claim, also check the baseline at the patch point with the same inputs, state and randomness. Confirm hits, fallback reasons and agreement within measured noise. One serving run can cover many tasks. Keep standalone validation distinct from this evidence.

## 5. No new error vs stock

Lossless means no loss beyond the recipe: if it stores 4-bit weights or an FP8 KV cache, the kernel keeps exactly that. In speculative decoding this binds the target path, verify forward and accept / rejection sampling included. Draft-model outputs are not held to it: verification keeps the output exact, and the draft's only end-to-end effect is the acceptance length, which the engine measures. Where stock itself is defective, a kernel must do better than stock (5.6).

**5.1 Same work in the same formats**: the same storage formats and quantizers, no rounding point narrower than stock's, no skipped work (early exits, thresholds, dropped expert capacity), the same discrete decisions (correct ones where stock's are defective, 5.6).

**5.2 Define ground truth for each workload.** Use a higher-precision calculation where practical. For large kernels, use a validated implementation at deployment or mixed precision, or verified outputs for fixed inputs. Cross-check small cases independently. Preserve required rounding points. If fusion may omit an internal cast, specify both allowed variants before judging candidates. See [reference selection](reference/precision-contract.md#2-reference).

**5.3 Check discrete decisions directly.** Require exact decisions outside the task's tie rule. For Top-K and routing, check range, uniqueness, order and the scores near the cutoff. If stock can select different members of a tied set, allow any valid selection. For quantized codes, keep the recipe's quantizer. If permitted upstream roundings straddle a code boundary, accept only the codes reachable under those variants. Apply the specified tie rule at an exact midpoint.

**5.4 Calibrate each floating output and state update.** On real inputs, measure stock and allowed variants against an independently validated reference. Preserve stock accuracy within measured variation. Check both whole-output error and local error per element, token, head or tile. Before tuning, cite each measured error and justify any extra margin from allowed variation or a numerical bound. A default tolerance or a multiplier alone cannot justify it. See [kernel examples](reference/precision-contract.md#calibrating-error-bounds).

**5.5 Running conditions, once on the final candidate and only where the code calls for them**, not in every judge run: output and scratch buffers filled with NaN before the call (reads of unwritten memory), all but a few SMs held by other kernels (grid-wide waits), two calls overlapping on two streams (state kept across calls).

**5.6 When stock has a defect**, keep it as the timing baseline. Use a known-correct implementation that preserves the recipe's formats and rounding points to calibrate the checks. Include an input that exposes the original defect. Verify that the correct implementation passes and the defective one fails. In KDA, name the passing implementation in `[workspace].correct_reference`. See the [Top-K selection failure](cases.md#14-a-baseline-that-is-itself-inexact-gb300-pilot).

## 6. Integration contract

**6.1 The interface is the call site's** where the task keeps it: same arguments, in-place writes and buffer ownership, stock's stream overlaps kept. A task with a new interface instead states the approved one, times the original region as its baseline and, across GPUs, names the participating ranks and the buffers each reads and writes. With stock plugged in, an interface that added a state copy cost 3–5 % and one that serialized a two-stream overlap 5–7 % (case 7); the wiring check (4.2) shows it before agents start.

**6.2 Where the engine runs it in a CUDA graph: capturable, on the current stream**, with a public row of the placeholder inputs the engine captures with (length 1, zeroed tables): a batch-1 path once hung on short sequences that only warm-up sent (case 11).

**6.3 Memory within the stated budget**, set loosely from the engine's memory plan: kernels needing 0.9–8.4 GB per layer were unusable beside a 30 GB KV pool (case 11).

**6.4 One entry point, `run`, called exactly as the patch point calls it**, so the judge checks and times the function the engine calls (case 7). In KDA the task's `trace.json` sets `"entry": "run"`, and a module that defines `prepare` is rejected. Values the engine holds on the host (a maximum length, a bucket) are inputs of `run`, and the wiring passes nothing the judge does not. Compile at import. Other one-time setup that does not depend on the shape (a workspace sized for the whole range, a tactic table) may happen on the first call; the wiring makes that call eagerly before the engine captures graphs or is ready ([kernel-to-engine pilot](../../workflows/kernel_to_engine/README.md#pilot)). In serving, a call of a new shape never compiles or allocates scratch (`engine-checklist` 1.1).

**6.5 Real checkpoint weights, with hit and fallback counters at the patch point**: a packed format that silently fell back per layer had been validated on synthetic weights only (`engine-checklist` case 36). Each fallback is counted with its reason (the guard that failed); the record lists the reasons expected by design, and the wiring check fails on any other.

## 7. Judge budget

**7.1 Measure a full judge self-run.** Record execution time, queue time separately when available, and any runner budget. Decide whether the cost fits the intended iteration loop. A configured runtime limit is a guardrail. Investigate slow launches, compilation, reference cost and redundant timing before dropping coverage.

**7.2 Keep repeated work small.** Prefer a small distinguishing input for correctness and reuse existing timing-stage replay for valid perturbations. Keep expensive diagnostics at packaging or intake. Report any material trade-off to the reviewer.
