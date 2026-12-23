# Example code map: SGLang v0.5.23 (commit 297e54fd; paths relative to `python/sglang/`; line numbers drift, search by name)

**When to read this file**: you work on SGLang, or want a concrete example of where these mechanisms live in an engine: where a mechanism lives in SGLang v0.5.23 and where you can hook into it; or you want its known inefficiencies. Only SGLang v0.5.23 facts are listed here. Techniques added on top of it (a token tree for block drafts, verify inside mixed steps, per-batch expert borrowing) are in `spec-decode.md` / `moe-ep.md`; SGLang already has tree verify for EAGLE (top-k > 1) and n-gram drafts.

## 1. Files a request passes through
| Stage | File | What to know |
|---|---|---|
| chat entry | `srt/entrypoints/openai/serving_chat.py`, `parallel_prompt_encode.py` | With a Python chat template, prompts are encoded per segment (split at added tokens) with a per-tokenizer cache (`encode_prompt_segments`); with a Jinja template the whole rendered prompt is re-tokenized every turn, in parallel above `SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS` (32,768) (case 19). Render + encode run on the default executor (32 threads); a batch of long prompts arriving together fights over the GIL (case 28) |
| tokenize / validate | `srt/managers/tokenizer_manager.py` | Does not bounds-check `input_ids` (`engine-checklist` §3). This process's GC walks large `input_ids` lists (case 28). Reports `spec_accept_length` = completion tokens ÷ `spec_verify_ct` (case 32) |
| receive requests | `srt/managers/scheduler_components/request_receiver.py` | gloo broadcast inside the TP group every round; not on the critical path (case 10) |
| batch formation | `srt/managers/scheduler.py`: `get_new_batch_prefill` → `_get_new_batch_prefill_raw` | When the new batch or the running batch needs logprobs, this step does not mix (`is_mixed_chunk and not (… return_logprob)`). The delayer accounts with the post-mix `ret.batch_size()` (case 9) |
| mixed batch | `srt/managers/schedule_batch.py`: `mix_with_running` | The spec branch builds `tail_base` with a blocking `torch.tensor(..., device=)`; together with the scheduler's `_apply_war_barrier`, every mixed-batch build waits for the previous GPU step (case 24). `srt/utils/common.py` already has `async_h2d` |
| ordering / prefix match | `srt/managers/schedule_policy.py` | `shortest-prefill-first` is marked experimental and requires prefix caching |
| budget | `srt/mem_cache/prefill_budget.py` | The SWA budget can cut a continuation chunk shorter than the window; this was checked and is not a bug (teacher-forced KL stayed at the noise floor) |
| delayed admission | `srt/managers/prefill_delayer.py`, `min_free_slots_delayer.py` | `PrefillDelayerSinglePassExecutor.finalize` negotiates once even when the pass never called negotiation; it all-gathers 6 fields and then reads only `tp0_info`; a delay lasts at most `--prefill-delayer-max-delay-passes` − 1 passes (case 9). `resolve_min_free_slots`: an explicit value wins (≤ 1 disables); when unset, only for DFlash with `--max-running-requests` ≥ 8 it takes `min(4, max(2, (max_running_requests + 5) // 6))` |
| execution | `srt/managers/tp_worker.py` → `srt/speculative/dflash_worker_v2.py` → `srt/model_executor/model_runner.py` | |
| graph | `srt/model_executor/runner/{decode,prefill}_cuda_graph_runner.py`, `runner_backend/breakable_cuda_graph_backend.py` | Prefill uses breakable graphs (`SGLANG_USE_BREAKABLE_CUDA_GRAPH`); model Python does not run on replay. **MIXED replays the graph captured for EXTEND** (case 25). `capture_one` runs 2 eager warmups per shape; the graph-pool pre-reservation (`SGLANG_ENABLE_GRAPH_POOL_PRECARVE`) is sized from their reserved-memory peak before the first capture (case 13) |
| KV sizing | `srt/model_executor/model_runner_components/kv_pool_runtime.py`: `compute_post_capture_kv_resize`; admission in `srt/arg_groups/overrides.py`: `post_capture_kv_sizing_planned` | Only with `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING` (default off) plus CUDA, DCP = 1, non-MLA, no memory saver, prefill graphs covering the largest prefill buffer, and similar conditions, is the KV pool sized from remaining memory **after** graph capture. Capacity is bounded by `max_total_num_tokens`. The draft pool follows the target's post-capture backing (case 22) |
| logits | `srt/layers/logits_processor.py` | `extend_return_logprob` decides which rows need logits |
| results | `srt/managers/scheduler_components/batch_result_processor.py`, `srt/managers/overlap_utils.py` | Under overlap scheduling, when step j+1 is scheduled it is not yet known how many tokens step j accepted. `spec_verify_ct` is incremented here per verify |

## 2. Files by function
- **Scheduling knobs**: `srt/arg_groups/fields/schedule.py` (chunk, delayer with `prefill_delayer_max_delay_passes` default 30, `min_free_slots_delay`, `swa_full_tokens_ratio` fallback 0.8), `fields/spec.py`.
- **KV / SWA / draft pools**: `srt/mem_cache/swa_memory_pool.py`, `allocator/swa.py`, `kv_cache_configurator.py`, `srt/model_executor/pool_configurator.py`, `srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` (host pool and draft host pool are assembled here).
  - `SWARequestCapPoolConfigurator` sizes the SWA pool for the worst case (`compute_swa_request_cap`: per request window + eviction interval × draft tokens + page + decode allocation, plus one prefill chunk in flight, two with overlap scheduling). Its `is_applicable` requires an explicit `max_running_requests` **and radix cache disabled**; with radix on it falls back to the ratio (case 11).
  - A model-config window of 2048 is stored as `window_size_left` = 2047 (2048 including the current position); align custom kernels and checks to it.
- **HiCache host pool**: `srt/mem_cache/pool_host/` (`_WRITE_BACK_STAGING_PAGE_CHUNK = 64` in `base.py`; the MHA staged write-back in `mha.py` is used only with the `page_first` layout and kernel I/O) (case 36).
- **Graph buckets**: `generate_prefill_cuda_graph_batch_sizes` in `srt/arg_groups/cuda_graph_hook.py`. After `range(576, 1024+1, 64)` it jumps straight to `range(1280, …, 256)`: no bucket between 1024 and 1280 (case 12).
- **Breakable graph**: `srt/model_executor/runner_backend_utils/breakable_cuda_graph/` (module-level flag in `context.py`, `eager_on_graph` in `breakable_cuda_graph.py`). CUDA graph dedup: `runner_backend/cuda_graph_dedup_mixin.py` (`SGLANG_ENABLE_CUDA_GRAPH_DEDUP`, default off; whether it merges depends on the driver, case 22).
- **Memory defaults**: `srt/arg_groups/memory_hook.py` (with `--enable-symm-mem`, preallocates 4 GB unless `SGLANG_SYMM_MEM_PREALLOC_GB_SIZE` is set) (case 18).
- **Communication**: `srt/distributed/parallel_state.py`, `srt/distributed/device_communicators/custom_all_reduce_v2.py`, `srt/distributed/device_communicators/configs/custom_all_reduce_v2.py` (the SM90 table has no 2-shot push; the workspace is clipped to `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB`, 16 MB by default; thresholds in case 18), `torch_symm_mem.py`. Kernels are in `kernels/jit/csrc/distributed/`.
- **MoE / EP**: `srt/layers/moe/`, argument resolution in `srt/arg_groups/` (mega-MoE: `--moe-a2a-backend megamoe`; on SM90 block-FP8 experts only, with FlashInfer's SM90 backend not wired up, case 33). EPLB is in `srt/eplb/` (rebalances from statistics; it belongs to the "learn a global placement" family, see `moe-ep.md` §2).
- **Sequence-parallel prefill**: `srt/layers/layernorm_sp.py` (`--enable-layernorm-sp`, off by default; an architecture allowlist). `runs_sp` only recognizes EXTEND, so an eager MIXED batch takes the TP path (case 25).
- **Speculative decoding**: `srt/speculative/dflash_worker_v2.py`, `dflash_info_v2.py`, `srt/models/dflash.py`. DFlash has only linear chain verify (grammar applies a bitmask on the chain via `GrammarTree.from_linear_chain`). In a MIXED batch (`--enable-mixed-chunk`), running requests advance by only 1 ordinary token, and the chunk budget's `running_bs` term reserves 1 token per running request (case 7).
  - Verify inside mixed steps (`spec-decode.md` §7) fell back per batch: when the new or the running batch needs logprobs, SGLang's own mixing condition fails and the step does not mix; a request with a penalizer / `min_new_tokens`, `logit_bias`, `return_hidden_states` or grammar, or attention DP or a FULL prefill graph enabled, sent the whole batch to SGLang's MIXED.
  - Draft model initialization order: target pool → draft pool → attention backend → graphs. Per-request allocations go at the start of `init_cuda_graphs`, where the final batch size is known.
  - The request → KV-slot table is `req_to_token` (`req_to_token_pool`); chain verify never writes it (case 31). The reported acceptance length comes from `spec_verify_ct` (§1), so a commit path added on top must increment it once per verify the path performs (case 32).
- **Radix cache**: the checkpoint path in `srt/mem_cache/radix_cache.py` uses newly matched indices to **rewrite the `req_to_token` prefix of running requests** (`req_to_token_pool.write(...)`). Per-request cached metadata therefore cannot be updated incrementally (case 35).
- **Flush**: `Scheduler.flush_cache(empty_cache=True)` clears the allocator cache by default; the next large allocation goes back to `cudaMalloc` (a few ms to over ten ms, on all ranks at once) (case 35).
- **Runtime state**: `/set_internal_state` (`scheduler_components/internal_state.py`) answers `updated=False` for a key it does not support, without an HTTP error: check the response body.
- **JIT kernels**: `kernels/jit/` (tvm-ffi + nvcc `load_jit`, `cache_once`, header-only `csrc/`); conventions in `.claude/skills/add-jit-kernel`. A separate NVRTC + driver-API loader costs: callers must use `cache_once` (`functools.cache` / `lru_cache` is incompatible with `torch.compile`); torch's primary context must be current before `cuModuleLoadData` (`with torch.cuda.device(dev): torch.zeros(1, device=dev)`); no on-disk cache. Its benefit: the same source and options can be compiled to cubins on the CPU for SASS checks (`sm90-hardware` tools).
- **Warmup**: `srt/entrypoints/warmup.py` (`--warmups`; the random-token-id pitfall is in `engine-checklist` 1.3 and case 5).

## 3. Extension mechanisms
| Mechanism | Where | Usage and constraints |
|---|---|---|
| env switch | `srt/environ.py` (`EnvBool` / `EnvInt`) | `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH` already exists and defaults to off (case 17) |
| eager logic inside a breakable graph | `eager_on_graph(fn, capture_stub=…)` | Arguments keep their capture-time identity, so tensors must be the graph runner's static buffers; read request-dependent state inside the eager function at execution time. With `capture_stub`, only the stub runs during capture; without it, the real body runs. Nested breaks assert (case 14) |
| tell capture / replay / eager apart | see §3a | The three predicates mean different things |
| no Python flags inside a graph | `runs_sp` docstring in `layernorm_sp.py` | Flags written by Python inside a captured region are not re-executed on replay; decide with something recomputed every step, such as the forward mode |
| Triton specialization | `do_not_specialize` on each Triton kernel | Add it for scalars that change every batch (`engine-checklist` §1) |

### 3a. The three breakable-graph predicates (case 23)
The prefill runner's `_capture` first runs one `warmup()`, then sets `capturing_prefill_graph`. After that, each shape gets 2 eager warmups inside `capture_session` (which wraps `replay_session`), then the real capture.

| Phase | `is_in_breakable_cuda_graph()` (`context.py`, module-level global) | `torch.cuda.is_current_stream_capturing()` | `get_flags().dp.capturing_prefill_graph` |
|---|---|---|---|
| initial `warmup()` (before the flag is set) | false | false | false |
| the 2 per-shape warmups | true | false | true |
| real capture: graph segments | true | true | true |
| real capture: eager segments | true | **false** (eager segments run after `_end_current_segment()`) | true |
| replay (including eager segments) | **true** (`replay_session()` wraps the whole execute) | false | false |

- For a branch that must run only during capture and never on replay, use the third predicate. With the first one, it runs on every production replay (example in case 23). The third also covers the per-shape warmups, but not the initial `warmup()`.
- Eager segments also execute during capture. Guard hooks with the third predicate (or third OR second); otherwise tensors held across layers during capture inflate the graph pool.

## 4. Known inefficiencies (case 17, case 35)
| Location | Problem | Size |
|---|---|---|
| attention metadata kernel (`kernels/ops/attention/metadata.py`) | Grid sized by the page-table width (max capacity), not actual length: at 4 concurrent requests 94 % of CTAs are empty; at 32, 82 % of kernel time is the empty grid | Batch 29, two launches combined: 45.8 µs → 12.6 µs when sized by actual page count; the lower 8.1 / 2.9 µs depend on model-specific conditions (case 35). Shrinking the grid needs a safe upper bound (`seq_lens_cpu` can be stale under sync-free scheduling) |
| FA4 `flash_fwd_combine` | Grid oversized by a factor of the batch | Only 216 of 5,832 CTAs do work; a fix measured mixed in a microbenchmark (case 35) |
| FA3 `prepare_varlen_num_blocks` | Already precomputed via `scheduler_metadata`, but **only in the plain decode branch** (FA3, non-MLA, no prefill CP / attention DP, non-sliding-window layers). Decode with `spec_info` and `target_verify` do not use it | Recomputed every layer under speculative decoding, 2.2–2.5 µs (case 17) |
| radix checkpoint | Concatenates the KV indices of ancestor nodes (the whole prefix) | Occasional 6–10 ms GPU gaps, a few times per run (how much is exposed is not quantified) |
| KV free | `cat`s the free list every time | Worst case about 29 MB per call (when the free list is longest, after a flush); estimated 0.1–0.3 ms GPU per call, not measured |
| `flush_cache` | Defaults to `empty_cache=True` | The first large allocation after a flush goes back to `cudaMalloc` (case 35) |
| prefill bucket table | No bucket between 1024 and 1280 | A padding token costs about 68 % of a real token, but finer buckets cost KV and change numerics (case 12) |
| `mix_with_running` (spec) | Blocking H2D behind the WAR barrier | Host gap removed by `async_h2d`; a four-change bundle containing it measured −1.8…−0.2 % on otherwise unmodified SGLang, and the +0.81 % was not re-measured alone (case 24) |
| prefill delayer | Accounting basis, per-pass caching, negotiation on empty loops | case 9 |
| HiCache write-back | One D2H copy per page from the scheduler thread; 64 pages per staging round | At page size 1, 64 tokens per round; ~0.65 s scheduler stall per ~79K-token prefix (case 36) |

In model code rather than SGLang core: a tiny-M fp32 router GEMM with TF32 allowed gets cuBLAS TF32 split-K + a reduce kernel on the critical path (case 20).
