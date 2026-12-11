# Operator Diagnosis and Optimization

Use this guide with the [KDA agent flow](agent-flow.md) in the implementation workspace. For a new backend, establish a working reference path with the [operator porting SOP](operator-porting.md) before ranking performance changes.

## 1. Fix the contract and comparison baseline

| Category | Record before measuring |
| --- | --- |
| Semantics | Public inputs and outputs, required math, masks, state updates, reference implementation, and error tolerances. |
| Workload | Shapes and input families, dtype and accumulation precision, layout and strides, initial state, and forward or training mode. For attention, include head grouping, paging, and windowing when applicable. |
| Version | Baseline commit, hashes of any local changes under test, actual imported source and dispatch, and compiler, SDK, and runtime versions. |
| Device | Physical device and its process or container mapping. Confirm the device assigned to the task is idle before measurement. |
| Measurement | Official entry point and timed boundary, setup and allocation policy, timer, synchronization, warmup, sample count, statistic, and per-input or aggregate target. |
| Constraints | Editable scope, permitted regressions, required correctness and input coverage, benchmark cadence, experiment budget, and stop conditions. |

Compare each round with the latest accepted implementation under the same contract. Keep the original baseline identifiable for historical comparisons. Reuse earlier correctness and timing evidence when its inputs, versions, and measurement conditions still match. Establish a fresh baseline when a change makes the earlier evidence incomparable.

## 2. Trace the dispatch and locate the bottleneck

Follow the public API through the selected backend and actual specialization or fallback. For preparation, core compute, and postprocessing, record the inputs and outputs, framework operations or kernel launches, and whether each stage falls inside the official timer. Include allocations, layout conversions, reductions, and state writes where applicable. For example, distinguish attention-only timing, Q/K quantization timing, and timing for the full quantization-plus-attention call.

Keep three views in the task record.

| View | What it establishes |
| --- | --- |
| Complete call | Run the repository benchmark with profiling disabled and save the raw samples, statistic, and exact entry point. Record first compilation, first load, and warm execution separately. |
| Stage diagnostic | Identify expensive or repeated work by timing relevant stages. Record instrumentation and any changes in allocation, execution order, or synchronization. |
| Device timeline | When it can resolve a hypothesis, correlate host submissions, allocation, copies, synchronization, actual launches, and device gaps from the same invocation. |

Independent stage measurements, nested events, and profilers can change the execution. Keep stage medians separate from the complete-call distribution. If profiling suppresses an intermittent slow mode, record the change and leave attribution open until a trace captures that mode. Graph replay on a supported backend can probe submission overhead if the same device work and state are preserved. Record capture and replay separately, and use the official benchmark for acceptance.

### Screen all six optimization layers

Use the call trace, full-call results, source, and existing artifacts for the first pass. Mark each layer **investigate**, **needs evidence** with a specific missing observation, or **defer**. Deepen the investigation only where the result can change the next decision.

| Layer | Signals and candidate changes | Evidence to collect |
| --- | --- | --- |
| Algorithm and numerics | When the algorithm computes unused results, repeats work, or converts precision unnecessarily, consider skipping work using proven structure or sparsity, using a cheaper equivalent formulation, or selecting a precision allowed by the contract. | Derive the required work and quantify what can be removed. Check masks, accumulation, boundary cases, and the existing tolerance. Record affected input families and any applicability guards. |
| Data flow between operators | Repeated casts, transposes, preprocessing, and temporary round trips suggest reuse, fusion, or avoiding materialization. | Trace producers, consumers, lifetimes, and public outputs. Check actual allocation and device traffic where observable. Distinguish logical bytes from measured memory traffic, and check full-call gain and peak memory. |
| Kernel implementation | Repeated loads, scattered access, small programs, redundant masks, and long dependency chains suggest coalescing, on-chip reuse, regrouping work, simplifying masks, or pipelining. | Confirm the actual grid and per-program work, count programs, launches, and host submissions separately, and check reductions, tails, writes, state, and resources. Verify that added staging or fusion improves the full call. |
| Execution configuration and autotuning | Excess padding, resource cliffs, spills, or unstable configuration selection suggest adjusting tile sizes, warps, stages, or the search space where supported. | Save the selected configuration and resource use. Use a fixed-configuration comparison when it isolates a source change. Separate tuning costs from warm latency, verify tuning keys and state reset, and check other shapes and processes. |
| Compiler code generation | Unexpected transposes, temporaries, casts, address calculations, or device calls suggest changing the expression or inspecting lowering, layouts, instruction selection, or register allocation. | Compare the artifacts for the specializations that really ran. If possible, find the first relevant transformation and check the final emitted or linked code. A cache-key change alone gives no evidence of a code change. When internal passes are unavailable, save the nearest visible stage and a minimal reproducer. |
| Runtime and system | Allocations, copies, synchronization, launch gaps, or multiple timing modes with identical code suggest examining submission, memory reuse, or overlap. | Hold device code and configuration fixed and correlate host and device timing from the same call. Test a specific intervention and verify stream, lifetime, and output ownership. Attribute a timing mode only to demonstrated behavior. |

Rank the short list by possible full-call gain, evidence strength, experiment cost, and semantic risk. Use the objective's weighting. For an equally weighted mean of latency/target ratios, each input's contribution is its ratio divided by the number of inputs, and the contribution of an improvement is its ratio reduction divided by that same count. Look for an achievable reduction in the largest contributors and check the workload families that share the path.

For a hot kernel, verify whether the generated code already takes the hardware path suited to its math and data movement. Use the installed SDK and observed artifacts to confirm matrix, vector, reduction, or asynchronous transfer support. When a specialized path already runs, investigate its data supply, waits, duplicated work, and resource pressure. Instruction selection, layout, fusion, pipelining, and autotuning can each be the next step when the evidence supports them.

## 3. Turn evidence into one experiment

Record the screen and ranking in the task's `docs/draft.md`. Put the next experiment in `docs/plan.md`.

| Field | What to write |
| --- | --- |
| Question | The missing observation that affects a decision. |
| Hypothesis | The observed symptom, suspected mechanism, and relevant workload, dispatch, and source version. |
| Controls | What remains fixed and what intervention changes. One hypothesis can require coordinated changes. |
| Expected observation | A measurable change in timing, work, generated code, or the timeline that can support or rule out the hypothesis. |
| Decision | What to implement, reject, or investigate if the result agrees, disagrees, or is ambiguous. |
| Stop condition | The budget, capability, or evidence limit and what to archive at that point. |

For example, if a small shape appears launch-bound, hold its device work fixed and compare ordinary execution and supported graph replay with identical inputs and state. If replay reduces latency and a matched timeline shows launch gaps, examine a change to the public path that reduces submission overhead. If the timing modes or emitted work differ, record that confounder before attributing any difference.

Proceed to implementation when there is a concrete change with a correctness argument and acceptance test. Collect another observation when it can change the decision within budget. Archive inconclusive or exhausted hypotheses with the evidence available.

## 4. Validate, compare, and promote

1. Identify what the candidate removes or changes, the affected workloads, its legality and fallback conditions, and its rejection criteria. Keep valid changes from the accepted parent.
2. Compile and test against the established reference and tolerance. Include representative inputs, boundary cases, and affected dispatch branches and callers. A targeted diagnostic can confirm the mechanism before a full benchmark.
3. Run the official complete-call A/B benchmark at the contracted cadence. Hold device, inputs, initial state, precision, timing scope, and warmup constant. Alternate baseline and candidate runs and vary the starting order to expose drift. Preserve the raw distributions and use the target metric and regression limits to judge the result.
4. Record the candidate, parent, exact commands, selected configurations, relevant compiler or profiler artifacts, and workload coverage. Keep raw runs in `runs/` and traces in `profile/`. Use the workspace's benchmark and candidate records for measured results and the promotion decision.
5. Promote after correctness and comparable performance evidence meet the contract. Document ambiguous or rejected attempts and use the accepted parent for the next comparison.
