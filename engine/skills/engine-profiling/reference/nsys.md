# nsys on an online multi-GPU engine: measured option table

When to read this file: before turning on any nsys option on a multi-process engine; when an export is missing tables or Python frames, stop hangs, or the engine hangs; when aligning metrics / NVML clocks or estimating capture overhead, size and stop time.

Setup (example deployment; the option behavior applies to any multi-process engine): nsys 2026.4.1, CUDA 13.0, 8×H200, SGLang v0.5.23 with TP 8 (8 rank processes + tokenizer / detokenizer processes); `nsys launch` wraps the engine, `nsys start / stop` toggle per load window. Numbers come from the workload in `cases.md`.

## 1. Options
| Option | Goes on | Result |
|---|---|---|
| `--trace=cuda,nvtx,osrt` | launch | Baseline, works |
| `--cuda-graph-trace=node` | launch | Works: each kernel in a graph gets its own row (`graphNodeId`); correlationId = id of its `cudaGraphLaunch` |
| `--osrt-threshold=10000` (10 µs) | launch | Must set: at the default 1 µs the scheduler loop's busy-polling floods the trace |
| osrt default backtraces + symbol resolution | launch / stop | stop downloads symbols for ~1,150 libraries over the network; stop > 20 minutes. Use `--resolve-symbols=false` + `start --backtrace=none`; for symbols, clear `DEBUGINFOD_URLS` first (stop 3–6 minutes) |
| `--backtrace` | start only | `--resolve-symbols` is accepted by launch only |
| `--trace=...,cublas,cudnn` | launch | Accepted, but the cuBLAS / cuDNN tables are empty (torch uses cu13 cuBLAS, which nsys did not hook); GEMM kernels still appear in the kernel table |
| `--cuda-memory-usage=true` | launch | Works: `CUDA_GPU_MEMORY_USAGE_EVENTS`, `CUDA_GPU_MEMORY_POOL_EVENTS` |
| `--cudabacktrace=all:10000` | launch | Works: CUDA API calls ≥ 10 µs carry backtraces (`CUDA_CALLCHAINS`) |
| `--python-backtrace=cuda` | launch | Accepted, but backtraces contain only interpreter frames such as `_PyEval_EvalFrameDefault`, no `.py` frames |
| `--python-sampling=true` | launch | At the default 1 kHz the engine hung once; at 200 Hz it completes with overhead ×1.04 at 1 concurrent request, but the export has no Python frames (presumably because they are only merged into process-tree CPU samples, and that mode records nothing on the engine; not verified) |
| osrt backtraces `--backtrace=fp` (threshold 80 µs) | start | Works: `OSRT_CALLCHAINS` |
| `--sample=process-tree` / `--cpuctxsw=process-tree` | start | Never records data on the engine ("Scheduling information is absent", symbols `[Unknown]`), whichever process issues start |
| `--sample=system-wide --cpuctxsw=system-wide --sampling-period=7600000` | start | Works (~250 Hz per CPU; needs the node's `perf_event_paranoid` to allow it). One run at 16 concurrent requests: 224,000 CPU samples, 18.8 million context switches. Samples the whole machine; filter non-engine processes by pid |
| system-wide at the default rate (~1 kHz) | start | In a launch where process-tree had been tried first, the real window was still empty: at every launch, record a 30 s check window and confirm the tables exist in its export before the real window |
| `--gpu-metrics-devices=all` in the application's session | start | After one recording the 8 NCCL processes never exit (hang) |
| separate metrics session `nsys profile --trace=nvtx --gpu-metrics-devices=all --gpu-metrics-frequency=20000` | another process | Works, can record alongside the application session. 8 GPUs × 30 metrics: 10 / 20 kHz without gaps; at 50 kHz 3 GPUs reach only 45.9–47.4k; at 100 kHz ~50–55k actual. sqlite per 15 s: 10 kHz 1.25 GB, 20 kHz 2.56 GB |
| py-spy | — | Check local profiling permissions before attaching. Launching with `py-spy record --subprocesses` yielded stacks at startup and exit but no samples while serving. |

## 2. Clock alignment
- Application session: every step NVTX label carries `perf_counter_ns` (CLOCK_MONOTONIC) taken before the push; `off = median(m − NVTX start)`, `mono = nsys_ns + off`. Put the residual in the summary.
- Metrics session: run a small program that emits `GM|m=<perf_counter_ns>` NVTX once a second (`tools/steady/gm_marker.py`). Anchor residual p1 / p99 is ~−30 / +13 µs (jitter of NVTX emitted from Python), so fit the offset from metrics samples to the trace instead: maximize the correlation between "this GPU has activity" and GR Active. This gives +25…+37.5 µs (sample timestamps sit near the start of the 50 µs sampling window), correlation 0.84–0.90. The 8×8 correlation matrix also checks that GPU ids map one-to-one to ranks (the first reduce treated all 8 GPUs as GPU 0: take the GPU id from the low byte of typeId).
- NVML: a separate process logs every 50 ms (`tools/steady/nvml_log.py`, `time.monotonic()`). Power is NVML's own moving average. The energy counter updates only about every 100 ms according to an analysis report (not verified independently). J / W of a single 10–25 ms decode step is interpolated; it is trustworthy only aggregated by step kind.

## 3. Overhead, size, time
| Capture | Wall clock (captured run ÷ uncaptured run in the same launch) | Size | stop / export |
|---|---|---|---|
| trace only (cuda,nvtx,osrt, graph node), optimized build (defined in `cases.md`) | ×0.98–1.04 | — | — |
| trace only, SGLang v0.5.23 baseline with HiCache (window at 4 concurrent: ~34 million runtime calls outside steps; 97 % of a sample are single-page memcpy) | ×1.10 / 1.13 / 1.12 at 4 / 16 / 32 concurrent | runs at 16 / 32 concurrent 7.8 GB, sqlite 26 GB | baseline at 16 concurrent: "Connection to Agent lost" at stop, then the engine exited |
| full (adds CPU sampling, backtraces, memory events) | ×1.134 / 1.027 / 1.010 / 1.000 at 1 / 4 / 16 / 32 concurrent | per run 0.76–1.31 GB, sqlite 2.8–5.6 GB | stop 217 s at 1 concurrent (a 16-concurrent trial without sampling 339 s), export 94–169 s |
| full, SGLang v0.5.23 baseline with HiCache | run at 16 concurrent ~4× slower | 0 B (stop hit the 30-minute limit) | cannot be recorded |
| trace + concurrent metrics session | ×1.004–1.019 (another run ×1.008–1.030) | metrics sqlite 9–22 GB | stopping even a 2–3 s application window takes 82–88 s; a whole run 244–301 s (another session 257–342 s) |
- Under full nsys, startup takes ~15 minutes, prefill graph capture 285–307 s of it (case 16's 147 s without nsys came from a different build, so the ratio is not the nsys overhead).
- The first `nsys start` after launch is very slow: record a throwaway 2 s window during warmup.
- Export sqlite only on the node's local disk; pull the reduced tables back and delete it. When needed, re-run `nsys export --type sqlite` from the `.nsys-rep` (1–5 minutes per level). When the disk is full, result JSON is silently written as 0 bytes: check file sizes after writing.

## 4. Fixed procedure per concurrency level
1. Warm-up run (not captured, excluded from statistics).
2. With the same prompts, run once **uncaptured** as the overhead reference, then capture one full run. Flush before both runs; identical load. With greedy decoding the two passes' accept counts should match: use that as a check.
3. Capture window = `nsys start` returns → client → last request completes → `nsys stop`. Analyse only [first request sent, last request completed]; mark the client's tokenization idle time and entry-probe requests at the window's head and tail as outside the window.
