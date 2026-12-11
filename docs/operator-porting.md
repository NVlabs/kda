# Operator Porting SOP

Use this procedure to bring an existing operator to a new device, compiler stack, or backend. The first milestone is a correct public call on the target platform with a reproducible way to time it.

## 1. Define the supported contract

Record the public API, reference, error tolerances, and supported input families. Include applicable dtypes and accumulation precision, shapes, layout and strides, masks, state updates, output ownership, and forward or training mode. Identify the exact source version and official correctness and benchmark commands. Record the timing boundary, device and allowed source scope, then specify how unsupported inputs should dispatch, fall back, or fail.

## 2. Verify the target stack and dispatch

Record the physical device, the runtime's visible index, framework and compiler imports, SDK and driver versions, and enabled backend options. Inspect the actual objects imported by the test process when multiple checkouts or builds exist. Start on the existing environment and reuse valid results for that exact configuration.

Check required backend features with small probes on the installed toolchain. Resolve an import or library-loading failure before testing compilation. Compile and launch a minimal kernel for each needed feature, then check its results. Use the installed implementation and generated code to verify layout, precision, indexing, and synchronization capabilities. If an optional extension is unavailable, keep the supported fallback where the contract permits it. Record a reproducible blocker when the contract requires that extension.

## 3. Bring up the public path and validate coverage

| Gate | Evidence to retain |
| --- | --- |
| Import and registration | Actual implementation path, registered operator and backend, and expected dispatch for representative inputs. |
| Compile and launch | Minimal command and input, supported device and configuration, compiler diagnostics, and evidence of a real target launch. |
| Numerical correctness | Reference comparison through the public API, using the agreed tolerance and initial state. Include masks, tails, empty inputs where supported, variable lengths, relevant strides and dtypes, state updates, and affected forward or backward paths. |
| Fallback and ownership | A tested default path and explicit specialization guards. Where applicable, exercise fresh allocations, changed input contents, different batch sizes, device and stream contexts, large offsets, and outputs held across calls. |
| Measurement | Official full-call timing from the actual backend, raw samples, and a valid report for the required cases. Verify shape keys, units, and elapsed-time collection separately from target matching. |

Start with a supported generic path. When a specialized path is needed, guard on the properties it really requires, such as dtype, layout, stride, alignment, or shape range. Carry mask, scale, state, and other API arguments through the fallback. If reusing metadata or buffers, check that keys distinguish all relevant inputs and devices. Use the current input pointers and stream, invalidate stale entries, and preserve independent outputs and their lifetimes.

## 4. Diagnose compatibility and missing performance results

Reproduce the first failing gate with the smallest supported input. Hold the user-facing contract fixed, change one suspected cause, and rerun the failing gate followed by the public API. Preserve the original failure, the exact environment and command, and the confirming output or remaining blocker.

| Symptom | Check next |
| --- | --- |
| Import or dispatch fails | Check runtime package and extension locations, linked libraries, registration, and the actual selected backend. |
| Compilation or launch fails | Isolate the precision, layout, primitive, launch configuration, resource limit, or address calculation in a target-specific probe. Record the emitted artifacts and failure stage. |
| The call runs but correctness fails | Compare reference intermediates and final outputs where available. Check accumulation, boundary masks, indexing, per-batch offsets, state mutation, and stale metadata or storage. |
| Correctness passes but the benchmark has no usable rows | Follow evaluation through input generation, warmup and timing, report export, and reference or target lookup. Check skips, exceptions, timeouts, and exact case-key matching. Preserve any actual samples and identify whether timing failed, reporting failed, or a target was missing. Only report a formal comparison for cases with a measured latency and a matching reference under the contract. |

Keep the dispatch evidence, test results, benchmark command and raw output, backend-specific guards, and remaining limitations with the task. Once correctness and the complete-call baseline are established, use [operator diagnosis and optimization](operator-optimization.md) to choose the first performance candidate.
