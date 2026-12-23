# Example code map: where the checks live in SGLang v0.5.23 (`python/sglang/srt/`; line numbers drift, search by name)

When to read this file: you work on SGLang and need to map a SKILL.md check onto its source (which file, which function), or you want a concrete example of where such a check lives in an engine; look it up by item number. Only code that exists in SGLang v0.5.23 is listed; where a case involved code added by the optimized build, the row says so.

| Item | File | What to look at |
|---|---|---|
| 1.3 warmup | `entrypoints/warmup.py` | `voice_chat` and `prefill_shapes` draw random token ids with `np.random.randint(2**16)`. SGLang has only three warmups: `whisper_autodetect` / `voice_chat` / `prefill_shapes` (review any warmup you add for the context limit) |
| 2.2 graph dedup | `model_executor/runner_backend/cuda_graph_dedup_mixin.py`; `environ.py` | Runs only with `SGLANG_ENABLE_CUDA_GRAPH_DEDUP=1` (default off; `build_deduped_cuda_graph` returns None otherwise). `opaque_cluster`: a node with nonzero `clusterDim` whose `preferredClusterDim` cannot be read is kept separate; `dedup_update` wraps `cudaGraphExecUpdate`, and both register and replay `assert ok`. With the same flags, driver 580 merged almost nothing and driver 595.91 merged 6,792 prefill graphs into ~445 executables (case 8) |
| 2.4 host mirrors | `layers/attention/flashattention_backend.py`; `model_executor/runner/metadata_glue_graph.py` | The FA3 backend zeroes `cuda_graph_swa_out_cache_loc[n:]` every call; the metadata graph (env `SGLANG_ENABLE_METADATA_GLUE_GRAPH`, default off) writes the same buffer on replay without running Python. Replacing the memset with a host-side mark is what case 12 broke |
| 3.1 battery: context limit | your attention backend's verify / decode graph metadata | Clamps on page-table width and history length; verify seqlen = prefix + draft count. Case 13 was in a custom backend; SGLang's FA3 backend reads only history columns < L (found by code reading) |
| 3.1 battery: memory pressure | `mem_cache/prefill_budget.py` | `available_chunk_tokens` has no lower bound (a retest showed no wrong results, case 14) |
| 3.1 / 5.2 pools | `mem_cache/pool_host/`, `mem_cache/hybrid_cache/hybrid_pool_assembler.py` | Host pool is page-locked at startup; budget of the auxiliary (draft) pool |
| 3.1 battery: out-of-range ids | `managers/tokenizer_manager.py` | Only `token_ids_logprob` is validated (`_validate_token_ids_logprob`), not `input_ids` |
| 5.1 per-iteration CPU collectives | `managers/scheduler.py` (request broadcast), HiCache readiness counts, `managers/prefill_delayer.py` (negotiation) | How many gloo collectives each scheduling iteration runs; the delayer uses the NCCL device group instead of gloo when overlap scheduling is off or an env switch is set |
| 5.2 host pool release | `managers/scheduler.py` exit path, `mem_cache/pool_host/base.py` | Pinned memory is unregistered only on a normal exit |
| 5.3 entry point | `run_in_executor(None, self._convert_to_internal_request, …)` in `entrypoints/openai/serving_base.py` | Chat-template rendering and whole-prompt encoding run in the default executor |
| 5.3 GC | `managers/tokenizer_manager.py` (`gc_warning_threshold_secs` → `configure_gc_warning`); for the scheduler process, env `SGLANG_LOG_GC=1` | `gc.freeze` runs only once, after engine warmup (`_freeze_gc_after_server_warmup` in `entrypoints/http_server.py` posts `/freeze_gc`); objects created later are traversed by every collection |
| 5.3 implicit sync | `mix_with_running` in `managers/schedule_batch.py` (the speculative branch builds `tail_base` with `torch.tensor(list, device=...)`); `_apply_war_barrier` in `managers/scheduler.py` | Pageable copy plus stream sync; the write-after-read barrier makes the schedule stream wait for the running forward |
| 6.1 flush | `flush_cache(self, empty_cache: bool = True)` in `managers/scheduler.py` | Default `empty_cache=True`, so the first large allocation after a flush calls `cudaMalloc` again |
| 6.2 FP8 KV cast | `set_kv_buffer` in `mem_cache/memory_pool.py` | `cache_v.to(self.dtype)`: the PyTorch cast to `float8_e4m3fn`, non-saturating (overflow → NaN) |
| 7.3 KL alignment | `meta_info.input_top_logprobs` and `input_token_logprobs` returned by `/generate` | Raw entries are `(logprob, token_id, text or None)`. The first entry of a normal request is None; scoring from a specified position has no such None. Self-check with offsets −1 / 0 / +1 against recorded tokens |

Other notes:
- Prefill runs as a breakable CUDA graph, so Python inside the model does not execute on replay. To insert eager logic there (e.g. counters, probes), use `@eager_on_graph` (`model_executor/runner_backend_utils/breakable_cuda_graph/`).
- The SGLang repo ships `.claude/rules/` and `.claude/skills/` (e.g. write-sglang-test). Read them before writing tests.
- A teacher-forced request with `return_logprob` runs entirely through prefill / extend: every row after `logprob_start_len` is an input-logprob row, including the reference-output segment appended to the prompt.
