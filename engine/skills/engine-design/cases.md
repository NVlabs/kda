# Cases

**When to read this file:** an item in SKILL.md or a reference cites "case N" and you want the numbers, what happened, or why something failed. Look up by number; no need to read it through.

Setup: one 8×H200 node (NVLink), SGLang v0.5.23. Model: ~800B-parameter MoE (256 experts, top-8, no shared expert, each route RMSNorm'd before the weighted sum; expert weights NVFP4, run as W4A16 on Hopper; the first and last layers have BF16 experts), TP8 / EP8, sliding-window attention (window 2048) + global attention, block speculative decoding (8-token draft block; every draft-model layer is sliding-window), HiCache, prefill through breakable CUDA graphs, sequence-parallel prefill. Workload: multi-turn agentic conversations, first turn ~74–80K tokens, each later turn adds ~750 tokens and outputs ~220 tokens, `--max-running-requests` 32, measured at 4, 16 and 32 concurrent requests (sometimes 1).

How to read the numbers: "throughput" is output tokens/s per GPU at the stated number of concurrent requests, from a same-machine paired A/B over the full multi-turn benchmark (baseline vs the change). A "run" is one full replay of the benchmark. Results without a run count are multi-seed or multi-pair; single runs, cross-machine comparisons and estimates are marked in words. "Component" means timing of a single kernel or a single chain segment. "Power-limited" means the GPUs run at their 700 W board power cap.

| Cases | Topic |
|---|---|
| 1–6 | MoE expert parallelism: waiting for the busiest rank, placement, expert borrowing, replicas, balancing layers, communication |
| 7 | where speculative decoding meets the scheduler |
| 8–10 | scheduling knobs and offline policy replay, prefill delayer, TTFT and cross-rank decisions |
| 11–16 | memory pools, graph buckets, graph pool, last-layer pruning, draft KV, TP projections |
| 17–20 | host metadata, communication flags, chat tokenization, small-M router |
| 21 | wall-clock split and how "removing waiting" realizes |
| 22–28 | KV sizing, breakable-graph predicates, sync placement, mixed steps, side streams, GPU bubbles, entry host overhead |
| 29–30 | kernel choice, all-reduce + norm fusion |
| 31–32 | speculative decoding: tree-accept race, side state and counters |
| 33–34 | changing the parallel layout, cross-rank plan divergence |
| 35–36 | SGLang inefficiencies, HiCache |
| 37–38 | speculative decoding: verify cost, draft sources and offline evaluation |
| 39–42 | choosing what to optimize: ranking units, boundary changes, upper-bound experiments, expected vs realized |
| 43–44 | small kernels: fused chains on a single GPU, weight and activation layouts |

---

## 1. How large "waiting for the busiest rank" is, and its root cause
- Decode: the all-reduce after each MoE layer waits for the busiest rank, 0.61–0.76 ms per step, 3–6 % of a decode step. Per-layer "slowest − mean" after removing benchmark-harness drift: 12.6 / 8.4 / 7.8 µs for batches of 3 / 16 / 28 requests. A load unit of "64 per tile + 1 per row" explains it down to the noise floor (0.6–1.0 µs).
- Prefill: sync wait in first-turn chunks is 25–28 ms per step (~4 %). "Busiest − mean" as a share of wall clock at 4 / 16 / 32 concurrent requests: agentic corpus 6.5 / 5.0 / 4.1 %, mixed corpus 9.6 / 8.9 / 7.1 %, mostly in large forwards ≥ 2049 tokens.
- Misdiagnosis: first-turn waiting was long treated as "rank speed differences" (scaling weights by rank speed, splitting rows by rank speed); none of it helped. Three measurements settled it: autocorrelation of the wait between adjacent layers 0.00–0.02, correlation with rank speed 0.02–0.05, per-rank mean difference ≤ 0.4 %. It is work-split error caused by per-layer routing; the thing to change is the split granularity.
- Rank speed itself: the slow ranks are fixed (min / mean 0.956–0.986). Variance of the prefill MoE-segment wait splits into per-batch σ 226–295 µs, static 118–162, rank speed 58–70.

## 2. Learned expert placement shrinks when the workload changes
- Approach: online re-placement from historical route counts + replica selection. Placement + replicas vs none: throughput +2.3…4.5 % on a six-domain mixed corpus (more on a single-domain corpus); re-measured on another workload and another machine, only ~0…+1.7 %. Stacked on per-batch expert borrowing, the agentic corpus still gave +2.8 / +2.1 / +1.0 % at 4 / 16 / 32 concurrent requests. Later removed entirely.
- Correlation of routing histograms across requests: code 0.90, agentic 0.70, mixed 0.37. On the mixed corpus even "the best static placement for this concurrency level" only brought busiest / mean down to 1.37.
- Hotness is predictable within a session, not across sessions (offline upper bound, ignoring the cost of moving weights): the 1st chunk of a prompt predicting the rest captures 64 % of the optimal gain; the first turn predicting follow-up turns 61 %; the previous session predicting the next only 13 % (40 % on another corpus).
- Replica choice: from history 1.08–1.18, from this batch (2 slots) 1.016–1.019 (offline, large prefill forwards). Replicas chosen for prefill make verify worse (1.070 → 1.106 at 32 concurrent requests). Router weights (norm / bias) cannot predict hotness.
- Corpus diversity: the gain of placement + replicas shrank at each step from Python source slices to a code subset, single-agent trajectories and the six-domain mix (on the last, +2.6…4.5 % per level at 4–32 concurrent requests, two runs).
- Lesson: evaluate routing-balance changes on diverse corpora (a homogeneous corpus overestimated by 4–6 percentage points). Per-batch, deterministic methods do not vary with the corpus (per-batch expert borrowing gave the same gain on two corpora and two machines).

## 3. Per-batch expert borrowing (large prefill MoE)
- Method: `reference/moe-ep.md` §3. For each large batch, whole hot experts are copied over CUDA IPC to under-loaded ranks, which compute those experts' rows. Per-layer busiest / mean (by route count) 1.064 → 1.008, 0 experts split; a same-machine pair against the first version (moving shards) gave throughput +0.38 / +0.54 / +0.29 % at 4 / 16 / 32 concurrent requests (one pair).
- The first version moved shards (each batch hands part of the hottest expert's routes to the idlest rank): tiles fragment, and each large MoE kernel launch costs +25–30 µs. Replaced.
- Gain, same machine, learned placement off as the control: throughput +3.8…4.8 % at 16 and +4.8…5.2 % at 32 concurrent requests (reproduced on two machines and two corpora). Removing it in the ablation (every other change kept, tuned flags): throughput −4.21 / −6.21 / −7.22 % at 4 / 16 / 32 (2 seeds). On a baseline with online learned placement the same change gave only +0.1 / +1.1 / +1.4 % at 4 / 16 / 32.
- Run together with 32K chunks: throughput +4.7 / +5.5 / +5.4 % at 4 / 16 / 32 concurrent requests, vs +2.2 / +3.9 / +5.1 % for borrowing alone and +0.4 / +0.6 / −0.3 % for 32K chunks alone (one run per configuration against the mean of two baseline runs): 32K chunks added +2.4 / +1.6 / +0.3 % on top of borrowing but only +0.4 / +0.6 / −0.3 % without it. Once borrowing removes the skew wait, fixed cost per step becomes a larger share, which is exactly what 32K chunks amortize.
- Threshold history: ≥ 2049 rows → proposed 513 (single-GPU simulation at full clock ×1.066, slower; simulation at the power cap ×0.981, faster, but mean per-rank energy +10 %; judged negative) → kept at 769; 769–2048 rows use a small wide-tile kernel.
- Method by row count: ≤ 256 rows (decode) in-kernel plan + pre-copied replicas; 65–768 rows a static replica table (borrowing there adds +47 µs per layer to the average rank and +10 % energy); 769–2048 rows borrowing, time ×0.854 vs replicas ×0.895 and energy ×1.072 vs ×0.999. With replicas only, the busiest of 8 real GPUs was still 5.6 % slower.
- Incident with inconsistent plan inputs: case 34.

## 4. Memory accounting of static replica slots
- 6 replica slots per rank hold other ranks' experts; the kernel computes the plan with a deterministic greedy over this batch's route counts.
- Measured 1.905 GiB per slot, 36 % above the old estimate of 1.4. 6 → 8 slots measured KV −746K tokens (~−373K per slot); at 8 slots KV 3.41M → 2.66M (−22 %), pool usage at 32 concurrent requests peaked at 0.97, 0 retracts. Peak memory does not grow; the whole cost is KV.
- Gain: with tuned flags, turning off only the 6 slots (expert borrowing kept) cost throughput −3.92 / −1.10 / −1.15 % at 4 / 16 / 32 concurrent requests (single run): static replicas and per-batch borrowing cover different row ranges. A 7th slot ≈ 0. 8 slots at component level per layer: −2.5…−3.3 µs for a batch of 3, −1.1…−2.7 µs for a batch of 16; not kept.
- With SGLang's default launch flags on a less-tuned configuration, where KV was the limit, the 6 slots took ~11 GB per GPU (KV −32 %) for throughput +0.5…1.5 % at 1–16 and −3 % at 32 concurrent requests. Replicas help weight-read-bound decode while KV is not the limit; when KV-bound they can lose. Re-measure with your own flags.
- Placement formula: an old formula produced duplicate experts from the 3rd slot on (only 20 / 32 distinct at 4 slots); a formula "staggered by layer and rank" has no duplicates within 7 slots.
- A replica-table entry pointing back to the expert's own home rank makes the plan loop spin and hang → `engine-checklist` §4.

## 5. Ever-finer balancing layers
- Two-step move (when a direct move is impossible, move y from the busiest rank to g while moving x off g): component −0.6…−1.0 µs per layer for a batch of 3, but removing it changed throughput by −0.21…+0.45 % at 4–32 concurrent requests (within noise). Reason: the plan is computed inside the kernel and every CTA waits for it; the two-step version made the plan 0.4–0.6 µs longer, eating about half the balancing gain.
- 9–11 layers were stacked on the same "waiting for the busiest rank" problem: static replicas, the two-step move, borrowing extended to smaller forwards, freeing memory for more slots, etc. The ablation kept per-batch expert borrowing (removing it: −4.21 / −6.21 / −7.22 % throughput at 4 / 16 / 32), static replicas (case 4) and per-rank speed weighting (−0.42 / −0.44 / −0.44 %); the two-step move, borrowing below 769 rows, and extending the replica table to small forwards were all within noise.
- Per-rank speed weighting: the work split is scaled by each rank's measured route-segment time (exchanged across ranks). MoE barrier wait per step 15–17 → 6.5–7.5 ms; two A/B pairs on two baselines: throughput +0.59 / +0.40 / +1.10 % (machine with one slow GPU) and +0.33 / +0.43 / +0.68 % (GPUs close in speed) at 4 / 16 / 32; ablation above (2 seeds). Clock-jitter numbers → `sm90-hardware` §3.
- Cross-rank work stealing and ring task pools: `reference/moe-ep.md` §6.
- Half experts (splitting one expert by N across two ranks): the ideal is only 0.6–0.8 µs per layer below the best whole-expert plan (estimated, too small to matter); not done.

## 6. Conclusions of the MoE communication redesign
- Per-layer communication in a decode step totals 25.7 / 41.9 / 64.4 µs at 4 / 16 / 32 concurrent requests, 12–15 % of step time. Each kernel costs about "3 µs fixed + 0.8 µs per kernel boundary" (a boundary is the handoff from one kernel to the next, priced with an empty kernel); at 4 concurrent requests bytes are only ~18 % (partly estimated). The MoE output all-reduce median is 6–10 µs above the fastest rank: case 1's skew.
- Why a two-phase all-reduce: the switch-reduce read (`ld_reduce`) is the only instruction that accumulates bf16 in fp32 inside the switch; all 8 ranks' data must be written before the read (barrier A); reading back and then fanning out is for bandwidth (barrier B).
- MoE epilogue writing to all ranks in one step: each rank's inbound traffic goes from P to 7–8P, 7–25 µs slower per call at 16 and 18–50 µs at 32 concurrent requests (estimated from a traffic model). All three epilogue fusions tried were bitwise correct; the best only matched "standalone all-reduce + PDL trigger from the MoE tail", and the multicast variant measured 10–12 µs slower. The original all-reduce uses one-shot at batch ≤ 2.
- Route-sparse combine: ~34 % of rows per rank are zero, but switch reduce cannot skip zero rows; in decode steps every rank needs the full row of every token (the residual stream is replicated), so the combine is in essence an all-reduce.
- Removing small kernels between the large ones pays more than changing the communication algorithm: replacing the pre-expert RMSNorm with one dedicated kernel saves 67–85 µs per verify step; removing it cost throughput −1.03 / −0.48 / −0.17 % at 4 / 16 / 32 (2 seeds).
- Persistent MoE kernel (1 CTA per SM) with NCCL pieces on a side stream: NCCL can only run between two launches; each launch 0.47 → 0.62 ms per 2K tokens, net +0.4 ms per layer. The copy-engine version can overlap.
- MoE epilogue fusion in detail: the MoE's last rows finish only in the final 4–5 µs, and ≥ 2 hops are still needed after that. Consumer-side reduce-on-read (`ld_reduce`): the downstream GEMV is split by output column, so each element would be reduced once by each of 16 column CTAs (× 8 GPUs).
- Producer push (the GEMV epilogue `multimem.st`s straight into the downstream all-gather plane): −0.4…−2.3 µs per call; removing it cost only −0.01 / −0.14 / −0.18 % throughput at 4 / 16 / 32 concurrent requests (4 seeds, within noise).
- Routing handoff on the sequence-parallel path (ids + weights pushed into every rank's symmetric buffer, one barrier, replacing cat → NCCL all-gather → two copies): per layer 19–22.5 → 4.2–7.0 µs; per extend forward 1.68 → 0.47 ms; prefill graph pool 6.73 → 5.85 GB, KV +3.9 %; bitwise.
- Dispatch / combine (sequence-parallel prefill): pull dedup (1.52 routes per (token, GPU) pair on average) cut pulled bytes 30 % but MoE kernel time only 0.21 %; combine-side direct push (one TMA copy per token row, no write-then-read-back) cut MoE kernel time 1.3 %; removing the dedup in the ablation (every other change kept, tuned flags) cost −0.34 / −0.45 / −1.18 % throughput at 4 / 16 / 32 (single run). Cutting the combine's copy count to 1/8 at the same bytes saves only 4 µs; pre-merging on the expert GPU saves only 5.6 % of bytes, and the full version adds +39 %.
- Push order: 8 senders writing to the same GPU first collide at its ingress; rotating destinations by rank made a sequence-parallel push all-gather −8 % per call, and staggering pull order as (me + k) % tp took a 537 MB gather 2,348 → 1,255 µs.
- Design rules (three kinds of "fusion", dedup, push order) → `reference/moe-ep.md` §7.

## 7. Where speculative decoding meets the scheduler
- SGLang v0.5.23 baseline: DFlash verify is a chain only. With `return_logprob`, `_can_skip_verify_logits` returns False and verify goes through `compute_spec_logprobs`; the scheduler does not mix the step when the new or the running batch wants logprob.
- `--enable-mixed-chunk`: running speculative requests in a MIXED batch advance only 1 plain token (instead of ~3.8 per step); equal to a control with only `--min-free-slots-delay 8`, 0 gain; with `--min-free-slots-delay 1` the acceptance length drops to 2.86.
- Verify inside mixed steps (each running request's draft block appended to the prefill rows): alone, throughput +3.4 / +2.4 / +0.6 % at 4 / 16 / 32 concurrent requests (cross-machine comparison); with `shortest-prefill-first`, same machine and same build, throughput −0.28 / +0.15 / +3.70 / +0.26 % at 1 / 4 / 16 / 32 (one run each, computed from raw throughput; almost all of the gain at 16); turning it off at 16 concurrent requests −3.4 %.
- `--schedule-policy shortest-prefill-first` alone gives no throughput gain; it raises the turns completed during the first-turn phase at 32 concurrent requests (~64 s) from 18 to 31 (cross-machine, cross-build).
- Details (budget, fallbacks) → `reference/spec-decode.md` §7.

## 8. Scheduling knob price list and offline policy replay (this setup)
| Knob | Result | Notes |
|---|---|---|
| `--chunked-prefill-size` 16K → 32K | throughput +0.6 / +1.3 / +1.8 % at 4 / 16 / 32 (mean of 3 seeds; every seed positive) | Prerequisite: first lift the hard-coded 16,384 cap downstream (case 25); prefill graph +3.6 GB, KV −18 %; top up KV for long first turns |
| 32K → 40K | throughput +0.29 / +0.59 / +0.28 % (single screening run) | |
| 32K → 48K | throughput +0.07 / +0.24 / +0.07 % (3 seeds) ≈ 0; one single-seed screening read +0.34 / +1.05 / +1.24 % | graph +2.07 GB, KV −503K tokens |
| 64K | does not fit | graph another ~+3.6 GB (estimated from the slope on an older baseline); KV falls below the saturation point |
| 8K | throughput −4.6 % at 32 concurrent requests (single run) | |
| `--max-prefill-tokens` 16K (chunk 32K) | throughput −0.39 / −0.24 / −0.65 % (3 seeds) | keep it equal to the chunk size |
| `--min-free-slots-delay` 8 vs 12 | throughput +0.33 % at 32 (5 seeds, standard error 0.17) | no-op at 4 / 16; at 32: 6 / 4 vs 12 +0.25 / +0.06 % (2 seeds), 16 vs 8 −1.35 % (3 seeds) |
| prefill delayer (`--prefill-delayer-queue-min-ratio 0.2`, max delay 100 ms, 6 passes, `--prefill-max-requests 32`) + `--min-free-slots-delay` back to its default 4 | throughput +0.86 % at 16 (6 pairs, all positive), +0.15 % at 32 | follow-up-turn TTFT p90 at 16: 0.167 → 0.241 s (unmodified SGLang 0.333 s) |
| delayer + `--min-free-slots-delay 8` | throughput −0.28…−0.42 % at 32 (one pair on each of two machines) | the free-slot rule stacked on this flag = raising it |
| `--scheduler-recv-interval 2` | within noise (single run) | follow-up-turn first token ×1.08–1.11 |
| `--disable-cuda-graph-padding` | mixed: one later run measured −0.45 / −0.29 / −0.80 / +1.02 % throughput at 1 / 4 / 16 / 32 (odd batch sizes −0.63 ms per step) | verify graphs 20 → 32 (0.21 → 0.27 GB); changes graph coverage (case 25) |
- Flags of the measured setup, as an example: `--enable-mixed-chunk --schedule-policy shortest-prefill-first --swa-full-tokens-ratio 0.09 --disable-cuda-graph-padding --chunked-prefill-size 32768 --max-prefill-tokens 32768 --enable-prefill-delayer --prefill-delayer-queue-min-ratio 0.2 --prefill-delayer-max-delay-ms 100 --prefill-delayer-max-delay-passes 6 --prefill-max-requests 32` (`--min-free-slots-delay` at default; plus `--hicache-size`, `--warmups`). Size the SWA ratio for your own setup (case 11).
- For scheduling-shape knobs, single-seed readings varied across conversation groups by more than the effect (workload construction and how to measure → `engine-profiling` §7). In replay, one chunk change's gain at 32 concurrent requests had sd 0.45 percentage points across conversation groups; 1σ of ~±0.25 % needs at least 4 groups.
- Offline closed-loop replay of scheduling policies (no GPU; per-step-kind costs fitted from the recorder's step times; design in `engine-profiling` tools/README.md): checked on 21 runs, mean wall-clock error −0.7 %, one run's follow-up extend step count off by at most −6.9 %. With a 32K chunk and token-id entry, even the best searched policy picked separately for each level (an optimistic bound, since a real policy has one setting) promised only a small gain, so the work stopped by conditions written in advance. The most sensitive cost is batching 2–3 extends together: a global linear fit that underestimated it by 4–7 ms gave a conditional policy about twice the gain computed with measured medians.

## 9. Three problems in the prefill delayer
- SGLang v0.5.23 mechanism: every scheduling round all-gathers 6 fields (prefillable, watermark force-allow, running count, `max_prefill_bs`, waiting-queue length, queue timeout) over the TP group (CPU gloo by default), then reads only rank 0's row (`tp0_info`). Free-slot rule: `max_running − running < max_prefill_bs`; the queue rule is on only with an explicit ratio. `max_prefill_bs` is the max over the last 16 non-empty prefill attempts. A delay lasts at most `--prefill-delayer-max-delay-passes` − 1 passes (`prefill_delayer.py`; default 30 passes in `arg_groups/fields/schedule.py`).
- Problem a: `get_new_batch_prefill` passes `ret.batch_size()` to `finalize`, which after mixing includes running requests. With `--max-running-requests` 32, mixed chunked prefill and ≥ 16 running, the free-slot rule is always true and every new first turn is delayed the maximum: 5 passes with `--prefill-delayer-max-delay-passes 6` (as run here), up to 29 at the default 30. Counting the pre-mix prefill requests instead: free-slot rule true 442–517 → 124–170 times per run, `max_prefill_bs` 27 → 4.2, follow-up-turn TTFT p90 at 32 concurrent requests 0.68–0.83 → 0.50–0.53 s.
- Problem b: continuation chunks run regardless of the delayer verdict, but the verdict is cached for the pass, so short requests in the same pass are blocked. Fix: do not block once this pass already has a prefill. a + b, same launch, 2 seeds: throughput +0.33 % at 16 and +0.61 % at 32.
- Problem c: `PrefillDelayerSinglePassExecutor.finalize` calls `negotiate_should_allow_prefill(local_prefillable=False)` once even when the pass never negotiated, so a pure decode step with an empty queue still does an 8-rank gloo all-gather. Fix: skip negotiation without DP and with no queue / continuation chunk / grammar; all-gathers per segment ~6,000 → 32. With +3 ms injected per call, the single-request slowdown went −10.5 % → −1.4 %. On a machine with slow single-thread host performance, per-step time at 1 concurrent request 9.17 (before the delayer) → 13.34 (delayer on) → 9.00 ms (several fixes including c; confounded). Check item → `engine-checklist` §5.
- Local decision: without DP every rank reads only rank 0's row; of the 6 fields only the wait timeout reads the local clock, and it is used only "while waiting". So when not waiting and without DP, use this rank's own row with no gather (8-rank audit: 2,994 calls, 0 differences). It does not replace c: with an empty queue the delayer still costs host work every step (80–110 µs at 4, 138–153 µs at 16 concurrent requests), and only c removes it.

## 10. TTFT, host-side scheduling and cross-rank decisions
- Faster decode can make the follow-up-turn TTFT tail worse. On a workload with 13 turns, 64–200 new tokens per turn and 50 output tokens, follow-up-turn TTFT p50 was 0.56 / 0.60 / 0.66 / 0.22× unmodified SGLang at 1 / 4 / 16 / 32 concurrent requests, but p90 was 1.41 vs 0.36 s at 16 and 2.24 vs 1.34 s at 32: more follow-up turns queued behind other conversations' 32K first-turn chunks. Grouped by "queued behind a large chunk or not", every group was faster than unmodified SGLang.
- A custom scheduler aimed at TTFT (reserving chunk budget for short prefills, chunk-round sync) took TTFT p90 at 16 concurrent requests 4.1–4.8 → 1.91–1.97 s at −5…−7 % per-user output speed (on a less-tuned configuration); rejected. `shortest-prefill-first` itself is kept.
- Request-receive broadcast: 250–300 µs over gloo under load, 13–15 µs with a shared-memory queue; throughput unchanged (within noise): the local broadcast is not on the critical path.
- Wait migration: with 3 ms injected into the HiCache readiness-count all-reduce, skipping it recovers only part; the wait moves to the next sync point (delayer gather 1.0 → 1.5 ms, the remaining all-reduce 3.7 → 4.1 ms). Without injection, skipping it over 3 seeds ≈ 0 (within noise).
- Decisions from per-rank timing: a "first-token latency budget" guard computed the chunk cut point from each rank's own `time.perf_counter()`, and each rank built its batch independently; the cut points differed by 1 token (2,367 vs 2,368), so ranks had different token counts in the same forward. Fix: all-reduce (MAX) every cost sample over the attention-TP CPU group before use. Consequences → `engine-checklist` §4.

## 11. Memory price list and pool sizes
| Action | KV pool | Peak | Gain |
|---|---|---|---|
| `--mem-fraction-static` +0.01 | +0.29M tokens | +1,438 MiB | 0 (KV already past saturation) |
| KV beyond ~2.9M tokens (saturation point of the measured workload) | ≈ 200K tokens per GiB (measured with 8 replica slots: −746K / 3.81 GiB ≈ 196K) | — | 0 |
| draft KV in the target's sliding-window (SWA) pool | per token 7,637 → 5,250 B, ~8.1 GiB saved | −264 MiB | neutral by itself; frees room for other things |
| prefill graph output buffer sized by sequence-parallel shard rows | +353K…490K (two baselines) | ~+100 MiB | neutral |
| NVLS / cuMem settings (whole package vs removed) | +112.6K | −156 MiB | neutral; setting only `NCCL_CUMEM_ENABLE` adds another +12K, −68 MiB |
| replicas 6 → 8 slots | −746K (~−373K per slot) | 0 | see case 4 |
| fine prefill graph buckets (154 buckets at 32K chunk) | −158K | 0 | see case 12 |
- The tokens-per-GiB conversions depend on the measured model's ~5.3 KB of KV per token (including the draft model); recompute them for yours.
- Value per GiB: surplus KV past saturation and chunk 32 → 48K are worth 0; replicas of the first / last BF16 layers (1.12 GiB) ~+0.13 % throughput per GiB.
- SWA pool: SGLang v0.5.23's `--swa-full-tokens-ratio` fallback is 0.8. `SWARequestCapPoolConfigurator`, which sizes the SWA pool for the worst case (max running requests × (window + eviction interval × draft tokens + page + decode allocation) plus one prefill chunk, two with overlap scheduling), requires an explicit `--max-running-requests` and radix cache off; with radix on it falls back to the ratio. With window 2048 and `--max-running-requests` 32, SWA usage at 32 concurrent requests was ≤ 0.07 at ratio 0.8. At ratio 0.09: with 32K chunks the pool held 344K tokens and usage peaked at 0.52; with 48K chunks (299K-token pool) it peaked at 0.88. Size it from max running requests × window + chunks in flight, not by copying 0.09.
- Conditions for putting draft KV in the SWA pool: every draft layer is sliding-window and within the target window; no explicit draft window, no PD disaggregation, no unified memory; allocation follows the target's SWA slots. The cost is the full → SWA index mapping: a gather by mapping tensor on the GPU, originally once per layer (5 index kernels); doing it once per step cut the draft segment's GPU span 74.5 → 61.9 µs; host-side launch ~0.3 ms per decode step (case 17). In this configuration the HiCache draft host pool went 61 → 5.4 GB per rank, but the SWA host sub-pool is also allocated at 0.09. Removing it: KV ~−1.0M (3.28M → 2.26M, estimated).
- FP8 draft KV was not done: SGLang's draft KV is BF16 (FA4 requires K / Q of the same dtype).

## 12. Fine prefill graph buckets
- SGLang v0.5.23's prefill capture table (`generate_prefill_cuda_graph_batch_sizes`) steps by 64 over 576–1024, then jumps straight to 1280, and steps by 256 over 1280–4096. With a capture limit of 2048 that is 42 buckets; with 32768 (32K chunk), 106.
- A prefill-graph padding token costs ~68 % of a real token (22.4 vs 32.9 µs; the whole network except attention still computes it). Extend steps of 300–2,048 tokens take ~10 % of wall clock at 4 and ~15 % at 16 concurrent requests, ~0 at 32 (where everything merges into large 2K–16K batches). An audit's gain estimate that ignored this share was roughly 2× too high.
- Adding step 16 over 528–1264 and step 64 over 1280–1984 (+48 buckets): extend step −1.095 ms (standard error 0.093). A 3-seed A/B of a finer table on the 48K-chunk baseline: throughput +0.07 / +0.60 / +0.03 % at 4 / 16 / 32 (mean). At 32K chunk, 106 → 154 buckets was measured for memory only: graph +0.79 GB taken from KV (KV −158K), peak unchanged. Half the gain came from the 1,025–1,280 range.
- On a later, differently built configuration the same buckets measured −1.6 / 0 / −0.3 / −1.3 % throughput at 1 / 4 / 16 / 32 concurrent requests with KV −2.8 %, and were dropped. Changing the bucket table also changes GEMM shapes and summation order: KL at 1 concurrent request 0.0104 → 0.0110, so it is not bitwise.
- Densifying 2K–8K further (step 128, +32 buckets): padding per step in that range at 32 concurrent requests 178 → 64 tokens, but throughput −0.20 % at 16 and −0.10 % at 32, graph +0.7 GB, capture +18 s.
- Cost on other models (same table, default args, single GPU): a 7B dense model 58 → 106 buckets, graph 1.62 → 1.79 GB, KV −0.25 %, capture +2.9 s; a 30B-A3B MoE 58 → 106 buckets, graph 1.38 → 1.71 GB, KV −0.41 %, capture +7.5 s. Peak did not grow and output was identical token for token in both.
- Each extra bucket in the 512–2K range costs ~−3.3K KV tokens (16.7 MB; at the measured model's KV bytes per token).
- Multi-value flag pitfall: some launchers pass the whole multi-value flag string as one argv, so a flag such as `--cuda-graph-bs-prefill` crashes at startup; a generator function in code is more robust.

## 13. What sets the graph pool and peak memory
- BF16 Triton fused_moe (first and last layers) at 16K tokens allocates [T·8, 8192] routing buffers: one BF16 tensor is 2 GiB, and several alive at once total ~4.5 GiB. With `SGLANG_ENABLE_GRAPH_POOL_PRECARVE` the graph pool is pre-reserved from the reserved-memory peak of the per-shape eager warmup before the first capture (8.2 GB here), and ~5 GB of that was these buffers; once the reservation is fragmented, capture asks for two more 1 GiB segments. Chunking at 4096 tokens took the reservation 8.20 → 4.84 GB, at a cost of 11.79 → 14.13 ms per 16K chunk for these two layers.
- Split router weights built lazily during capture warmup fragmented the prefill graph pool; moved to load time.
- Moving the pre-expert norm ahead of the router join (on another stream): gain within noise, but it changed cross-stream memory reuse in the 16K breakable graph (allocator blocks are reused only on the same stream): prefill graph +0.87 GB, KV −3.4 %; reverted.
- Fragmentation: a logprob batch capped at 16K followed immediately by a 23K / 32K batch leaves ~1.4 GB of cached blocks that cannot be reused; the same order spiked only 1 time in 28; peak noise ±0.7 GB. After a KL validation segment, of 3.33 GiB free only one block was ≥ 768 MiB.
- Peak composition: the baseline (set by `--mem-fraction-static`) + the largest of three transients (the 3 [chunk, 8192] eager tensors of the first large chunk; the input-logprob tail; batches that only want output logprob). Read nvidia-smi / `memory_reserved`, not live tensors.
- Baked pointers: in a test harness, a tensor whose `data_ptr` was baked into a driver-API launch was freed early; its memory was reused by another module's push table, and graph replay accumulated 1.0 into it. Fix: store the tensor on its owner object. Caching TMA descriptors or KV-pool pointers by `data_ptr` assumes the pool is never reallocated and weights never move; one review listed only the KV-pool pointers and missed a cached weight TMA map.

## 14. Last layer computes only the rows that produce logits
- Method: in EXTEND / MIXED, the last layer computes o_proj, MoE and final norm only for rows LogitsProcessor reads (each request's last row + 8 rows per request whose verify block rides along); attention still writes K/V for all rows (K/V byte-identical to full compute).
- Fall back to full compute when (same criteria as SGLang's `extend_return_logprob`): input logprob covers this chunk; the last-layer hidden / aux must be returned; routed-experts capture; scoring paths (multi-item, etc.); DP attention / CP; graph capture and warmup.
- Breakable prefill graph: 99 % of prefill goes through it, and model Python does not run during replay, so the last layer becomes an `@eager_on_graph(capture_stub=…)` eager segment. When `capture_stub` is given, only the stub runs during capture; nested breaks assert. Warmup must not prune: warmup sets the graph-pool pre-reservation, and with the pruned path it is too small, so after capture the graph uses 0.72 GB more, KV −3.2 %.
- Gain: at 48K chunk the first-turn chunk's last layer goes 36 → 4–5 ms (~31 ms saved per chunk); throughput +1.11…1.68 % at 4, +1.13…1.99 % at 16, +1.82…2.47 % at 32 concurrent requests over four A/B pairs on three baselines (the last pair +1.68 / +1.99 / +2.47 %).
- Precision: once the kept rows left the sequence-parallel layout, o_proj originally took the TP form (per-rank partial sums + bf16 all-reduce), while full compute does one GEMM with the whole weight. Switching to a replicated whole weight + per-head all-gather and one GEMM: KL mean 1.2e-4 → 4.8e-6, max 2.99 → 0.019, expert switches 2.0 % → 0.27 %, same time. How it was located: log router logits on both sides, which showed the difference was before routing; then compare the two o_proj forms in the same launch. Lesson: kept rows must take the same precision path as full compute.
- Extended version (last-layer q / o-gate also only for kept rows): component qkv per chunk 2.9 → 1.25 ms, throughput −0.13 % at 4 concurrent requests (standard error 0.35); reverted.

## 15. Draft computed only inside the window: the prefix-reuse trap
- Idea: the draft model is all sliding-window, so compute only the draft-context rows inside the window; throughput about +0.34 / +1.25 / −0.18 % at 4 / 16 / 32 (estimated by subtracting two A/B pairs in one run).
- Problem: when a shorter request reuses a longer request's prefix, it reads draft KV outside the window that was never computed.
- All three fixes fail: a length cap (each follow-up turn computes ~2K more tokens, prefill tokens ~6×, estimated); tombstoning (long shared prefixes must be fully recomputed); exact backfill (the host does not know which rows lack draft KV). Withdrawn.
- Lesson: any "compute only part of the KV" optimization must be walked through every prefix-cache hit path (short request hitting a long request's prefix, continuation chunks, after flush).

## 16. Sharding large-M projections under TP (prefill)
- Every rank ran the in-layer down-projection over all tokens: ~0.9 ms per layer, ~56 ms per 16K chunk. Column sharding + NCCL all-gather took prefill 17.3 → 19.4K tok/s.
- Column-sharded all-gather output is [TP, T, N/TP] and needs a permute copy (331 + 170 µs per layer, 31 ms per 16K chunk). Sharding by token rows instead (same FLOPs, no copy): elementwise 33.9 → 2.6 ms per chunk.
- The all-reduce before the up-projection moved the full [T, 4096] (690 µs per layer + skew): changed to reduce-scatter → up-projection on this rank's T/8 rows → all-gather; median 1227 → 971 µs per layer.
- Small M: at M = 256 the NCCL all-gather (25–34 µs each) ≥ the GEMM time saved (~5 µs after sharding), and row sharding makes every rank read the full weight, so 129–512 rows was rejected by this analysis (not measured). The kept threshold shards only from 1024 tokens.
- Prefill NCCL all-reduce: `RING_LL` in an NCCL 2.30 trace is only the generic kernel name; it actually runs Simple (busBW 349 GB/s). With NVLS on, attention all-reduce median 1388 → 1180 µs.

## 17. Per-step host overhead and metadata
- FA3 verify recomputes `prepare_varlen_num_blocks` every layer: 2.2–2.5 µs per layer, 0.13 ms per step at batch 1. SGLang's precomputation covers only the plain decode branch (`reference/sglang.md` §4). Changed to one scheduler metadata per step inside the verify graph (2 buffers refreshed on replay); bitwise.
- Host batch building for verify inside mixed steps: each extend forward has 6–9 ms of GPU idle. In the worker, lengths and positions are already in forward_batch, yet two more H2Ds and one position computation were done; FA extend metadata is a chain of cast / cumsum / pad, ~229 µs per step; load_batch's per-tensor `copy_` ~97 µs per step (4 concurrent requests).
- Decode-step host launch ~3.0–3.3 ms; the bulk is small graph-input copies, launching the draft SWA index mapping (~0.27–0.38 ms), FA metadata, and overlap bookkeeping.
- SGLang's `SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH` is off by default; turning it off again cost throughput −0.14 % at 4 concurrent requests.
- Whole prefill in a FULL graph: extend stalls 64 ms; rejected.
- Attention metadata grid → case 35.

## 18. Price list for communication flags
- NVLS / cuMem settings (single node, TP > 1): whole package vs removed KV +112.6K, peak −156 MiB; setting only `NCCL_CUMEM_ENABLE=1` adds another +12K, −68 MiB.
- `--enable-symm-mem`: SGLang v0.5.23 preallocates 4 GB of symmetric memory when `SGLANG_SYMM_MEM_PREALLOC_GB_SIZE` is unset; count it in the memory budget.
- TP symm-mem (multimem) all-reduce: throughput within noise, KV −1.9 %, and torch warns about possible multi-stream deadlock; NCCL already uses NVLS on single-node Hopper. Not worth retrying.
- Eager NCCL all-to-all on the TP group: first use builds P2P resources, stalls the engine ~7 s and takes extra memory. Switched to all-gather.
- Custom all-reduce v2 SM90 8-GPU table (SGLang v0.5.23 `device_communicators/configs/custom_all_reduce_v2.py`, graph mode): 1-shot push ≤ 128 KB, 1-shot pull ≤ 128 KB, multicast 512 KB–128 MB, 2-shot pull ≤ 32 MB; eager mode multicast 0–128 MB, 2-shot pull ≤ 128 MB. The workspace is clipped to `SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB` (16 MB by default), so the effective upper bound is 16 MB unless that env is raised. The SM90 table has no 2-shot push (default 0 = off; only the SM100 table enables it). `SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB` (raises the 1-shot push threshold) set to 4096 hangs on the first real request.
- The SGLang v0.5.23 custom all-reduce pull-plane barrier adds every rank's arrival into one counter: a fast rank's arrival for its next call can end a third rank's wait early, so it reads a stale shard. On a single-call injection bench with a late rank, 1,997 / 2,000 calls were wrong; under natural load 0 / 240K. How to build the positive control → `engine-checklist` §7. Fix: one sequence slot per source rank (later SGLang versions changed the barrier implementation, which also prevents this race).
- HiCache write-back staging → case 36.

## 19. Tokenization at the chat entry
- With a Jinja chat template, SGLang v0.5.23 re-tokenizes the whole rendered prompt (~80K tokens) every turn (prompts ≥ 32,768 characters are encoded in parallel, `SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS`, but still whole): client side, same template + whole-prompt tokenization timed at 152 ms. With a Python chat template it already encodes per segment with a cache (`serving_chat.py`, `parallel_prompt_encode.py: encode_prompt_segments`).
- Splitting at added tokens and caching per segment (the first 2 prompts are checked against whole-prompt encoding; on mismatch fall back to whole-prompt): follow-up-turn TTFT p50 220 → 94 ms.
- Only applies at the chat entry. It is 0 when the client sends `/generate` + `input_ids` directly. When comparing two engines, use the same entry.

## 20. Critical path of a small-M router
- The served model's router on ≤ 8 tokens used fp32 `F.linear` with TF32 allowed (model code, not SGLang core); cuBLAS picks TF32 split-K + splitKreduce, two kernel handoffs without PDL, ~7 µs per layer on the critical path. > 8 tokens used split2 (bf16 hi | lo, fp32 accumulation).
- split2 used to be two N=256 GEMMs (each split-K + reduce) and an add: concatenating hi | lo into one [K, 2E] GEMM gave M=32 17.0 → 10.1 µs, M=256 18.5 → 11.1 µs, M=2048 44 → 28 µs, error unchanged. Cost: prefill graph +0.17 GB, KV −0.93 %, recovered by freeing [M, 2E] right after routing (case 22).
- ≤ 8 rows switched to a split-K PDL kernel reading the split pair (last block sums in a fixed order): single-GPU chain per layer −3.57 / −5.44 / −4.88 µs (M = 2 / 4 / 8); rms vs FP64 1.85e-5 (TF32 was 2.2e-3; top-8 flips 0–2 → 0). Throughput unchanged; not kept: common concurrency levels have almost no steps with ≤ 8 rows.

## 21. Wall-clock split and how "removing waiting" realizes
- Wall-clock split, tuned configuration (nsys attached, one run per concurrency level), at 4 / 16 / 32 concurrent requests: first-turn chunk steps 37 / 58 / 63 %, follow-up steps 12 / 14 / 12 %, decode steps 51 / 28 / 25 %, GPU idle 2 / 1 / 1 %. Fixed cost per step: first-turn chunk step 40–49 ms, follow-up step 22–26 ms, decode step 8.6–9.8 ms. Less-tuned configuration (16K chunk, step recorder): 38.8 / 60.0 / 65.8, 12.7 / 17.6 / 11.5, 47.9 / 22.1 / 22.2 %. At 4 concurrent requests, per-user speed is mostly dragged down by the other 3 conversations' extends.
- Power-cap and waiting-power numbers → `sm90-hardware` §3.
- The three kinds of "removing waiting" (SKILL.md 1.1):
  - All ranks stall together: over 3 launches, throughput at 32 concurrent requests in the first pass over the benchmark after launch was 0.50 / 0.53 / 0.06 % below the second pass (mean 0.36 %), and the extra inter-step gaps were 0.41 / 0.32 / 0.34 % of wall clock (mean 0.36 %): about 1:1, noisy per run. In another run (nsys attached) the first pass was 2.1 s slower, all of it showing up as 13.5 W lower mean power; the clock governor did not make it up.
  - Fixed round trips every rank takes (power-limited): each +1 % clock costs ~+2.2 % power but makes steps only ~0.5 % faster, so the governor absorbs the removed idle by lowering the clock slightly, and most of the time is truly saved (≈ ×0.75, estimated).
  - Fast ranks waiting for the slowest rank: only making the slowest rank do less work helps.
- Doing less work: larger chunks cut J/token by 1.1…1.9 % at 16 / 32 concurrent requests, comparable to the throughput gain.
- Component → engine: the component microbenchmark for replicas of the first / last BF16 layers gave −75 / −105 / −85 µs per step at 4 / 16 / 32; realized ×0.7 at 4, ×0.67 at 16, ≈ 0 at 32 (2 runs). A GEMM change saved 1.5 ms of kernel time in the first turn, but that segment already overlapped with another stream, so step time did not change. Conversion method → `engine-profiling` §5.

## 22. When the KV pool is sized, and graph pool accounting
- With post-capture sizing enabled (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING`; conditions in `reference/sglang.md` §1), the KV pool is sized from remaining memory after graph capture (`compute_post_capture_kv_resize`). Therefore:
  - Extra graph memory at capture comes out of KV; the peak does not move (fine buckets example in case 12).
  - Buffers allocated after KV sizing are not in the KV account and go straight to the peak: one communication change allocated its buffer after sizing, so KV went +25K and the peak +262 MiB. Moving it before sizing makes it cost only KV.
- The numbers in these cases assume three default-off SGLang envs were on: post-capture KV sizing, `SGLANG_ENABLE_GRAPH_POOL_PRECARVE` and `SGLANG_ENABLE_CUDA_GRAPH_DEDUP`. Whether CUDA graph dedup actually merges depends on the driver: on 595.91 it merged 6,792 graph execs into ~445, prefill graph 9.06 → 6.68 GB, and post-capture sizing turned that into KV 3.19M → 3.52M tokens; on 580 it merged almost none. Record the driver next to every KV or peak number.
- For any change that adds to a graph, report the KV account separately:
  - A batch of glue kernels: peak −1.0…−1.2 GB vs the baseline, but prefill graph pool 2.22 → 2.65 GB, verify 0.13 → 0.29 GB, KV −1.4 %.
  - A routing kernel template ([M, 2E] output): prefill graph +0.17 GB, KV −0.93 %; freeing [M, 2E] right after routing made KV +0.71 % over baseline.
  - Prefill graph output buffer sized by sequence-parallel shard rows (instead of the base class's full row count): removing it on one baseline cost KV −489,807 (−13.8 %).
  - Route handoff switched from NCCL all-gather to direct push into symmetric buffers: prefill graph pool 6.73 → 5.85 GB, KV +3.9 %.
- Lesson: report three numbers for every change: KV pool tokens, graph pool (memory in use at the end of capture), peak (`memory_reserved` / nvidia-smi).

## 23. Mixing up breakable-graph predicates
- Truth table of the predicates per phase → `reference/sglang.md` §3a.
- Instance 1 (confirmed): a BF16 MoE branch meant to fall back to whole-tensor Triton + `torch.cuda.empty_cache()` "only during capture warmup" used `is_in_breakable_cuda_graph()`. Last-layer pruning runs the last layer in an eager segment; the predicate is true during replay, so the pruning-off side of the A/B computed the full last layer on the slow branch every time: its first-turn chunk steps were 2.1–2.9 % slower, which inflated the A/B reading of last-layer pruning. Re-measured with the off side on the production path: +1.75 % and +1.89 % (two A/Bs; case 14).
- A case ruled out: in the same period a cold-start probe saw memory released in bulk 9–11 times mid-run under traffic with logprob, suspected to be the `empty_cache` above; counting showed that call site fired 0 times at inference, so something else triggered it.
- Instance 2: a hook that captures target hidden states for the draft model checked only `torch.cuda.is_current_stream_capturing()`. During breakable prefill-graph capture the eager segment (last layer) also runs, and in the eager segment that predicate is false, so the hook held ~67 MB of projection output across the last layer: prefill graph pool 6.58 → 6.65 GB, KV −13,238. Changing it to `capturing_prefill_graph or is_current_stream_capturing()` restored KV; runtime unchanged.
- Elsewhere, an attempt to merge two predicates into an "equal" check: paths equivalent in all four states and numerics unchanged, but warmup allocates one fewer 256 MB buffer and no longer calls `empty_cache`, so the graph-pool pre-reservation would change; not done without an engine-level memory measurement.

## 24. Where syncs go
- Sync at the last layer: the BF16 expert grouped path calls `.tolist()` once per call (to set the GEMM M and decide whether the workspace fits). The layer-0 sync happens while the host has already built the next batch and is waiting anyway: harmless. The last-layer sync makes the host wait for the GPU to reach the last layer, after which only 7–9 ms of GPU work remains, while building the next batch on the host takes over 10 ms. Host lead for mixed → mixed steps p50 175 → 7.4 ms, GPU idle per run at 32 concurrent requests 0.30 → 0.96 s, giving back ~20 % (at 16) / 65 % (at 32) of that path's GPU gain. A static worst-case workspace needs 3.5 GB and does not fit; the direction is an overflow fallback decidable on the device.
- An EP balancer read counts with `.cpu()` once every 32 forwards: GPU idle 4.1–4.8 ms after each (the sync zeroes the host lead). Changed to collective → copy to pinned memory → record event → read at the next check: idle after each read 0.14–0.18 ms, host gap p90 at 16 concurrent requests 2.53 → 1.19 ms.
- Step-start sync in mixed steps (waiting for the publish after the previous step's accept): the draft block needs only a length upper bound, so issue it first with "scheduled length + one block", then wait for the exact length to build the target batch (target output unchanged): mixed-step GPU idle 3.39 → 1.93 ms at 4 and 3.41 → 2.10 ms at 16 concurrent requests; draft-segment gap 0.9–1.0 → 0.06 ms; over 560 mixed steps the bound was exceeded 0 times.
- SGLang v0.5.23 `mix_with_running`'s `tail_base`: `torch.tensor(list, device=cuda)` is a pageable memcpy + `cudaStreamSynchronize`, and the scheduler's WAR barrier also makes the schedule stream wait for the running forward, so every mixed-batch build stalls until the previous step's GPU work ends. Switching to `async_h2d` (same values): mixed batches with a gap 409–416 → 67, host gap p90 at 16 concurrent requests 1.18–1.45 → 0.008 ms, throughput at 16 +0.81 %. A four-change host-trim bundle containing it measured −1.8…−0.2 % throughput on an otherwise unmodified SGLang + model setup, and the +0.81 % was not re-measured alone, so the throughput gain is not robust; the mechanism stands. Check item → `engine-checklist` §5.

## 25. Mixed-step fixed cost, chunk divisibility, graph coverage
- Less-tuned configuration (16K chunk): 87 / 96 / 97 % of first-turn chunk steps are mixed steps at 4 / 16 / 32 concurrent requests. A 16K mixed step (373 ms): sequence-parallel MoE 37 %, dense GEMM 23 %, attention 23 %, rank-skew waiting 8 %, communication transfer 1.6 %; fixed cost per forward 24–32 ms (nsys intercept ~24 ms, three-point fit 32 ms). Numbers for the tuned configuration: case 21.
- 32K vs 16K chunk: first-turn chunk GPU time ~−12 ms per 16K (~fixed cost / 2), but half as many chances for verify rows to ride along; at 16 concurrent requests pure verify / extend cost 1.77 s more. Verify rows riding along commit 4.2–4.4 tokens per step at about 1/3 the GPU cost of pure verify; ~0.42 ms per step per such request.
- 24K chunk: throughput +1.19 / −0.06 / 0.00 % vs 16K chunks at 4 / 16 / 32 (single run on one node, computed from raw throughput); prefill time saved only 0.22 / 1.33 / 0.62 s while fewer verify rows rode along. Cutting a 74K prompt into 24K chunks leaves a small last chunk that is almost all fixed cost; "the chunk should divide the typical prompt evenly" is reasoned from this one point.
- Graph coverage: SGLang v0.5.23 replays the graph captured for EXTEND for MIXED batches, so mixed steps also take sequence-parallel prefill; `runs_sp` (`srt/layers/layernorm_sp.py`) only recognizes EXTEND, so eager MIXED means plain TP. In that recording all 2,139 prefill batches replayed a graph. Measured directly: with sequence-parallel prefill off, pure prefill is 44 % slower (its buffers and graphs cost KV −11 %); "eager MIXED ~40 % slower" is estimated from that, not measured.
- The first measurement of 32K chunks was negative (per-level numbers were not kept). The sequence-parallel MoE path's preallocated buffers were hard-coded at 16,384 tokens, so larger chunks silently fell back to all-gather + all experts + reduce-scatter. After preallocating `max(16384, chunked_prefill_size)` the change turned positive, so the loss is attributed to this fallback (estimated; the 32K graphs costing KV −22.5 % at the same time may also have contributed). 32K also costs prefill graph +3.6 GB and KV −18.1 %; under long-first-turn stress without topping up KV it was −4.3 % throughput at 32 concurrent requests (one run, first turns ~85–90K tokens; 0.0 % after topping up KV with `--mem-fraction-static` +0.01).

## 26. Overlap, side streams and "filling idle gaps" when power-limited
- When power-limited, dual-stream concurrency ≈ serial and waiting draws little power → `sm90-hardware` §3.
- Predictive prefetch of MoE weights into L2 (predicted from the same layer's routing in the previous step; a side stream pulls ~40 MB of expert weights into L2): single-GPU MoE 0.6–2.2 µs faster per call, bitwise; final version throughput −2.62 / −1.08 / −0.69 % at 4 / 16 / 32 with L2 carveout = 100 and −1.02 / −0.22 / −0.56 % with the default carveout (8 A/B pairs each; 8/8 and 7/8 negative). Comparing the two variants, the loss splits between the L2 carveout and the extra kernel / stream (attribution estimated, not measured); it is not DRAM interference. An early "−30 % at 4 concurrent requests" came from a single-CTA version and was withdrawn. The ceiling is L2 capacity (holds only 5.7–26 % of one layer's reads). → `sm90-hardware` §6
- Other gap filling: hoisting a fused kernel's plan into its own kernel on a side stream, copying the draft model's input hidden states via copy engine, and holding a GEMM until a sequence-parallel all-gather copy finished (−27.8 µs per layer) all measured within noise or slightly negative. At 4 concurrent requests the side stream of the hoisted plan kernel was on the critical path in 98 % of layers.
- HiCache write-through D2H runs on a side stream from pinned memory, 85 % overlapped with compute, and the forward does not wait for it. Making a sequence-parallel all-gather copy faster made concurrent GEMMs 21–29 % slower (competing for bandwidth and power, → `sm90-hardware` §12).
- Conclusion: techniques that save time but not joules (dual streams, overlap, folding work into a GEMM epilogue) are often 0 or negative at power-limited concurrency levels; techniques that do less work (last-layer pruning, larger chunks) cut J/token about as much as they raise throughput.

## 27. How many GPU bubbles remain after tuning
- True GPU idle as a share of run wall clock: 1.56 / 0.94 / 0.62 % at 4 / 16 / 32 concurrent requests (excluding nsys launch-stall artifacts); breakdown by class → `engine-profiling` §4.
- What remains is mostly the host segment at the start of follow-up-turn mixed steps: 888 / 540 / 411 µs per step at 4 / 16 / 32. Breakdown at 4: target forward eager segment 306, FA extend metadata 182 + 47, piecewise graph launch 141, load_batch 97, draft block ~100 µs. All of these sit in scheduling / metadata code.
- Most torch glue in decode and mixed steps merged / precomputed (mixed-step glue 625.6 → 219 µs): two pairs, throughput +2.5 / +1.65 / +0.87 / +0.71 % at 1 / 4 / 16 / 32 (mean); individual items not measurable at engine level.
- Moving eager ops in the verify cycle into the graph: the host-late part of idle gaps is 0; the gaps where eager ops end are ~75 µs per cycle (measured on a less-tuned configuration); not worth it.
- Moving the wait elsewhere (recording the graph's external event on a side stream): the wait just moved before the all-reduce, decode-step idle 180 → 263 µs; reverted.

## 28. Host overhead at the entry
- N long first-turn prompts (~300K characters / 72K tokens) arriving together at the start of a run: SGLang hands render + encode to the default executor (32 threads); conversion threads and the event loop fight over the GIL, and at 32 concurrent requests the first request reaches the scheduler only after 0.6–0.9 s, with the GPU fully idle. Adding one lock around encodes that miss the segment cache: GPU start 595–881 → 236 ms, throughput at 32 +0.6 %.
- Side effect of locking everything: short follow-up-turn encodes wait on the lock behind long first-turn encodes, always land after the first turns and queue behind their chunked prefill; follow-up-turn TTFT right behind first turns +~450 ms (≈ one 16K chunk). Changed to lock only misses ≥ 32,768 characters (SGLang's existing parallel-encode threshold). Check item → `engine-checklist` §5.
- GC in the tokenizer manager process: on a less-tuned configuration, one gen0 pause of 0.59 s (~880K objects; object source not identified) appeared at the start of the first run after startup (the first concurrency level run was 16 concurrent requests), a secondary cause of late entry; the longest single pause in steady state was 55–78 ms → `engine-checklist` §5. GC in the scheduler process is not a problem (SGLang calls `gc.freeze` after warmup).

## 29. Several kernel choices
- Producer → consumer handoff (in the serving chain): software L2 flag sync costs 0.8–4 µs per segment, PDL release ~0.25 µs; in-kernel rendezvous (fence + atomic ~1 µs) was never faster than a PDL successor kernel. A fence-free variant was 0.5–1.3 µs faster but formally unsafe; not adopted. PDL numbers on a constructed single-GPU chain → `sm90-hardware` §7.
- Fusing combine into the main kernel: every SM must stay occupied until the last CTA arrives, so downstream o_proj cannot get SMs; with the cooperative-launch wait, 4.1…8.1 µs slower per layer; another variant +2.4…8.6 µs for sliding window, +6…41 µs for long global. A separate combine kernel + PDL is better. → `sm90-hardware` §7
- Small-M BF16 GEMV: a custom kernel was kept; putting x in registers (LDG feeding RS-wgmma) was 1.3–1.5× slower on every shape (→ `sm90-hardware` §6).
- BF16 MoE at small token counts: a persistent Triton kernel. In a rewrite, "skip all-padding warpgroups" was 9–12 % slower: B tiles are shared in L2 only when CTAs of the same n-tile run in lockstep; DRAM bytes ×1.95.
- A hand-written persistent GEMM (multi-segment input in one launch): 6–11 % faster than cuBLAS at 704–2,368 rows per rank, 2 % faster at 512 rows, 0.8 % slower at 4,096 rows; when power-limited, 128×128 tiles are 3–14 % slower than 128×256.
- Several kernels behind one op: a fitted switching rule (by routes per expert and total MACs, capped at 2049 tokens) was on average only 0.6 % slower than the best kernel per point, vs 12.4 % slower for a fixed threshold. Add an explicit override parameter, fall back to the capturable kernel during capture, and test that "automatic choice == forced choice" bitwise and that the capture-time fallback takes effect.
- Off-the-shelf W4A16 / FP4 MoE libraries: comparison by library, weight format and shape → `sm90-hardware/reference/w4a16-moe.md`.

## 30. All-reduce + norm fusion: opposite conclusions on the target and draft models
- Target model (TP8, hidden 8192): the o_proj all-reduce after attention + post-norm + gated residual + pre-norm in one kernel, algorithm chosen by M: M ≤ 64 2-shot + cluster; 72–128 NVLS multimem (reducing threads inside the row CTA); ≥ 136 NVLS + 16 dedicated reduce CTAs, rows processed in arrival order. Real chain (o_proj GEMV → fused all-reduce + norm kernel → downstream GEMV) per layer −2.1…−3.0 µs (M 16–128), −5.4…−7.3 µs (M 136–256); bitwise (sole exception: when the NVLS result is exactly 0xFFFF the NaN bit pattern becomes 0x7FFF). FlashInfer's trtllm `allreduce_fusion` was 2–4× slower on the same bench, while doing less work (single norm, bf16 residual).
- The gain comes from fewer kernels (and kernel-to-kernel handoffs) after the all-reduce, not a faster all-reduce (the fused kernel vs the bare all-reduce lower bound: 0.80–0.89).
- Fusing norm into the all-reduce on the draft model: 8 structures (row owner, push, Lamport fence-free, completion count + local norm, etc.), all bitwise, none faster than "the existing all-reduce + one conv+norm kernel"; only one tied at M ≥ 192. The draft model's all-reduce and norm kernels are already at 89–100 % of the traffic lower bound, with no room left to fuse.
- Lesson: the same fusion gives different conclusions on two models, depending on how many kernels originally followed the all-reduce.

## 31. Tree accept rewriting the page table → a new request reads someone else's KV
- Symptom: with the token tree, first-turn agreement with unmodified SGLang at 16 concurrent requests was 0.126 (chain 0.565; tree only in decode steps 0.224); 7 of 16 first turns differed at the first token. The first token comes from prefill, so prefill read the wrong KV.
- Root cause: tree accept "permuted `req_to_token`" to move accepted nodes' slots to the commit positions. Under overlap scheduling, a request that finished at step N still runs one verify row with step N+1; the host freed its request slot while N+1 was running, a new request (a first turn) took the slot and wrote its row on the schedule stream, unordered with the forward stream; then N+1's accept wrote `req_to_token[slot, prefix..prefix+7]` into positions inside the new request's 80K prompt. Chain verify never writes `req_to_token`.
- Fix: accept leaves the page table alone; a fused kernel copies the accepted nodes' K/V rows (all layers, both full and SWA pools, through the full → SWA mapping) into the slots at the commit positions; draft KV keeps slot order, hidden rows are gathered by path. Unit tests with batch 1 / 4 / 32 all pass; after the fix, 636 requests (53 first turns, 583 follow-up turns) had 0 first-token divergences.
- Check item → `engine-checklist` §2.

## 32. Commit paths for per-request side state and counters
- Draft sources (copy / n-gram) keep a per-request token table and cursor. Review found three commit paths that did not update it: plain mixed extend, the eager chain fallback when a tree was wanted but the graph missed, and chain with the tree off. Missed positions read as 0, and 0 equals 0, inflating match length. Another slot-indexed token table was also not written on HiCache load-back or chain verify (load-back slots have no token id to begin with); changed to tokens that do not depend on KV slots.
- Fix: all commit paths go through the same GPU scatter; masked writes land in the last column; cursors reset to zero.
- Causality check: an acceptance-length drop of −3.5 % at 32 concurrent requests was seen at the same time, and the first reaction was to blame these holes. Replaying 54,254 steps (4 + 16 concurrent) and 45,624 steps (32 concurrent) hit these three paths 0 times; the regression was attributed to the draft scoring method (it turned positive at 32 after changing the scoring). The holes must be fixed, but do not use them to explain that regression. Check items → `engine-checklist` §2.
- Acceptance-length counter: SGLang v0.5.23 reports `spec_accept_length` = completion tokens ÷ `spec_verify_ct` (`tokenizer_manager.py`), and `spec_verify_ct` is incremented per verify in `batch_result_processor.py`. Tokens committed by a new path (verify rows computed inside a mixed prefill forward) count as completion tokens; if that path does not increment `spec_verify_ct`, the reported acceptance length drifts with the share of mixed steps and cannot be compared across concurrency levels or setups.
- Another finding from the same review: the parameters read for tree building are frozen at graph capture; a runtime switch only takes effect when set to 0 on the device; flipping a Python bool does nothing.

## 33. Several evaluations of changing the parallel layout
- TP-MoE (experts sharded along K): each route is RMSNorm'd before the weighted sum; after sharding along K each rank has only partial sums and must assemble full rows before the norm, so the all-reduce payload grows from M rows to 8M rows (per layer at 32 concurrent requests 1.8 → ~14.5 MiB). Calculated, never built.
- Decode two-batch overlap (TBO / SBO): small-batch decode on one node is weight-read bound, so splitting into two batches reads the expert weights twice; prefill is power-limited, and overlap saves no joules.
- Reduce-scatter + all-gather: before the prefill up-projection 1227 → 971 µs per layer; loses at small M in decode.
- Bringing an external megakernel / single-kernel design into the engine: in one comparison at a verify shape it was only 0–8 % faster (a comparison of two specific kernel versions, not representative of all shapes), and it needs GB-scale reordered weight copies, with memory taken from KV.
- SGLang v0.5.23 mega-MoE (`--moe-a2a-backend megamoe`): on SM90 it supports only block-FP8 experts, and `flashinfer_megamoe.py` has no SM90 path wired up; the FlashInfer library's own SM90 backends are FP8 / W4A8. For a W4A16 model on H200 there is no working path. Even if there were, every forward has 2–3 fixed cross-rank barriers and skew is not handled.
- Design rules → `reference/moe-ep.md` §8.

## 34. Divergent plans computed redundantly on each rank, and placement-invariant reduction
- Design: every rank runs the same deterministic greedy on the same exchanged data; the plan is not broadcast.
- Incident: the work split was weighted by each rank's "send time", but the sender called the timer once per destination rank, so the same sender's time differed slightly across ranks; the 8 ranks computed different plans, some routes were computed twice and some skipped, and the bitwise check at 1 concurrent request failed. Unit tests covered only the formula, not cross-rank agreement. Fix: take the time once; after exchange all ranks read the same row.
- Hang risk found in code review: the "take it or not" decision for a new route-handoff path included a pointer-alignment check whose result could differ across ranks; if some ranks take the new path and others do not, it hangs (no reproduction on record). The check was removed, and an audit was added to confirm the decision inputs agree across ranks.
- Placement and numerics: keeping weights and route choices unchanged does not make the output bitwise. When ranks pre-sum their local routes before the all-reduce, moving or replicating an expert regroups that partial sum; in addition, whether a route's output takes the fp32 split-K path or the bf16 output path depends on the rank's tile composition, so a moved route can be rounded differently. Together: 285 of 2,440 outputs differed. The expected fix, not measured, is to send one row per route and let the owner sum them in a fixed order.
- Lesson: for every input to a plan / path choice, ask "is it the same bytes on every rank?". Local clocks, local pointers and local allocator state are not. Check item → `engine-checklist` §4.

## 35. Measured SGLang v0.5.23 inefficiencies
- Attention metadata: the grid is picked by `max_num_pages`; on the measured path it is `(batch, cdiv(max_num_pages, 128))` (there are also 256-column and `(1, 1)` branches). At 4 concurrent requests, 94 % of the 4 × 1024 CTAs are empty; at 32 (batch 29) 82 % of kernel time is the empty grid itself. Cold L2, batch 29, two launches combined: original 45.8 µs → 12.6 with the generic fix (grid sized by actual pages) → 8.1 with the draft reusing the target's verify buffer + PDL → 2.9 µs per step with verify reading `req_to_token` directly (the last two steps need model-specific conditions such as "draft has no global-attention layers"). Shrinking the grid needs a safe upper bound: the FA backend itself notes that under sync-free scheduling `seq_lens_cpu` may be stale. Incremental per-request cached metadata does not work: radix checkpoints rewrite the `req_to_token` prefix of running requests. Throughput gain estimated at ~+0.13 % at 32 concurrent requests, not measured.
- FA4 `flash_fwd_combine`: 216 × 1 × 27 = 5,832 CTAs, only 216 do work, the rest exit early. A fix (batched combine plus strided q) measured mixed in a microbenchmark, including 4.6–8.9 % slower at batch 32 with 32K context; not kept.
- Radix checkpoint: concatenating ancestor KV indices causes occasional 6–10 ms GPU gaps (a few per run; how much is exposed was not quantified); KV free concatenates the free list every time, worst case ~29 MB after flush (estimated). Neither was fixed separately.
- `flush_cache(empty_cache=True)` default: in the first long prefill after a flush there are 3–4.5 `cudaMalloc` calls, 5–12 ms each, with all 8 ranks stuck in ioctl at once; the location is `new_empty` for the 32K-row embedding output.

## 36. HiCache: the write-back stall, and why the rest is not a bottleneck
- Staged write-back: in SGLang v0.5.23 the MHA staged write-back (`page_first` layout, kernel I/O; `pool_host/mha.py`, `_WRITE_BACK_STAGING_PAGE_CHUNK = 64` in `pool_host/base.py`) issues one D2H copy per page from the scheduler thread, and at page size 1 a staging round holds only 64 tokens. With ~79K-token prefixes this stalled the scheduler ~0.65 s per prefix. Merging pages whose host slots are contiguous into one copy and staging ≥ 4096 tokens per round (`max(64, 4096 // page_size)` pages; bytes and order unchanged) removed it: throughput +5.5…14.2 % at 1–32 concurrent requests and first-turn TTFT p90 −15 % (two runs each). On Qwen3-14B TP1 (`bench_multiturn`, page size 1, 64 clients): TTFT −10 %, req/s +8 %. On a less-tuned configuration, restoring the original write-back measured −29 % prefill throughput.
- Once the write-back is merged, the rest of HiCache is not the bottleneck. Write-through: 1.42 s of D2H per rank at 32 concurrent requests, on a side stream from pinned memory, 85 % overlapped with compute; the forward does not wait; 0 head-of-line blocking.
- `write_through_selective`: D2H −17 %, cache hit 0.919 → 0.917, throughput unchanged (single run: +0.8 / −1.1 / −1.4 % at 4 / 16 / 32). The host pool is far larger than the working set.
- Load-back: whole-segment load-backs of ≥ 32K tokens happen 24–89 times per run; median GPU time difference −4.4…+2.4 ms per load-back, total ≤ 0.1 % of wall clock, sign uncertain; no exposed load-back to recover.
- Lazy loading of the transfer module on the first swap-out, 5–33 ms → `engine-profiling` case 18.
- The HiCache readiness count does one gloo all-reduce per round: skipping it ≈ 0 (wait migration, case 10).

## 37. Verify cost and dynamic verify length
- Cost (k = verified rows per request; full decode cycle, verify graph 88–93 % of it): k=2 / k=8 = 0.83 (batch 4), 0.78 (batch 8), 0.74 (batch 16), 0.72 (batch 24), 0.71 (batch 28); k 8 → 7 saves 1.7–4.1 %; k 8 → 9 is +5.7 % at batch 16, a step of ~0.13–0.14 ms per request (batch 4–16). Fixed k = 7 is negative on "measured cost table × trajectory estimator" (estimated, not measured).
- Breakdown method: real tree nodes r vs "copy the first 8 rows" s; s also shows the step, so it comes from the second attention tile, not MoE; the measurement patch itself (~0.58 ms) must be subtracted. The variant used at first let the extra rows skip the second attention tile (no attention output), underestimating the step at 0.05–0.08 ms.
- Confidence signal: acceptance-prediction AUC 0.898, MLP 0.913 (non-deployable ceiling, +0.43 / +0.46 %); deployable +0.2…0.4 %; hindsight optimum +3.9 / +7.4 % (two budget caps). All of these are trajectory-simulation estimates, not measurements. Conclusion: verifying fewer rows saves little, and the signal is not accurate enough.
- Also simulated: recalibrating with `a·logit(q)+b` +0.19 %; score recalibration, per-step acceptance −0.4…+0.3 % on the single-source tree and +0.3…+0.5 % on the merged tree (about half of that online); splitting the verify budget within a batch by confidence +0.3…0.4 % on the single-source tree, +2.3 / +2.6 % on the merged tree (not kept). An earlier ~+1 % from per-anchor replay was withdrawn.

## 38. Draft sources and offline evaluation
- Merged tree of a block draft + prompt lookup: fixed budget split −6…−13 % at 1 / 4 concurrent requests; simple pick-one −4.4 / −2.6 %; copy only −38 %; best-first merged tree + unified logistic scoring is positive (per-anchor offline replay +8.4 %, online ~×0.5–0.6 of that). A "per-request copy reliability" feature helps; filtering or capping by draft confidence is negative.
- Evaluation: per-anchor replay overestimates by ~2× (online ≈ ×0.5–0.6). First calibrate replay to 100 % step-by-step agreement on one recorded online run (141,305 steps), then do trajectory simulation. A proxy model's replies make prompt lookup look better (advance per step 2.03 vs real 1.66, at 1 concurrent request).
- Where copying pays: on the measured agentic workload 85–91 % of it is restating the task description at the start of reasoning; masking the task description takes +9.8 % → +1.5 %. On another workload, acceptance length was the same with copying on or off.
- Falsified: a 16-node merged tree (trajectory-simulated acceptance +17…26 % × cost model +19…47 % → −20…−7 % at 32 and −5…+5 % at 4 concurrent requests, estimated; not kept); re-drafting on real tokens (acceptance −27…−41 %); a prompt n-gram prior (first version throughput −1.05 / −2.68 / −1.28 % at 4 / 16 / 32; after fixing the host blocking −0.24 / +0.17 / +0.11 %, within noise; the first version lost because mixed-step host blocking 22.6 → 52.8 ms lost overlap, not because of the table building itself).
- The served model's own output: 75 % of it is private reasoning, and 57 % of requests are still reasoning at 220 tokens. Prompt lookup accepts 1.6 tokens per step, the block draft model (SGLang DFlash) 3.6; chain length 4.17 on copy-heavy requests, 3.23 on copy-light ones. Corpus text instead of model output overrates lookup-style draft sources. The chat template's reasoning-effort default changes output composition; its effect was not measured.
- Method details → `reference/spec-decode.md` §4–§6.

## 39. Ranking hot spots: what the ranking units hid
- Units in use at various times: estimated gain ÷ verification cost, "µs × confidence", % per KB of patch, "floor ratio × realization rate", gates of "≥ 1 %" and "≤ 0.2 % per item".
- A one-time stall (first use of a kernel shape, 2–3 ms each) was priced at 0.05–0.4 % at least seven times, once with a ×0.2–0.5 "balancing" discount applied to a stall where all 8 GPUs stop together (how it hid: `engine-profiling` case 17). Fixed, lazy-load stalls fell from 14.2 s to 0.16 s per GPU, and a fresh run at 4 concurrent requests came in 6.1 % above the prediction from warm paired runs.
- Two briefs said "kernel polishing is done, < 1 % left". After a human overrode them, a MoE package gained +1.12 % and a second kernel package +1.32 %.
- GPU idle read 2 / 1 / 1 % at 4 / 16 / 32 concurrent requests while no compute kernel ran for 12.0 / 8.4 / 6.4 % of wall clock (`engine-profiling` case 4); the largest "bubble" was the wait for the slowest rank, which no faster kernel removes (case 1).

## 40. Boundary changes: what paid, how each was found

| Change | Result | Found by |
|---|---|---|
| Split activations along token rows instead of columns | removed a permute copy: −501 µs per layer (case 16) | reading one prefill layer's kernel sequence in the trace |
| All-reduce → reduce-scatter | 1,227 → 971 µs per layer (case 16) | the same reading |
| Norm + residual at the memory floor on all 8 ranks | shrinks only with sequence parallelism (1/8 per rank) | at-floor work repeated on every rank |
| All-gather + norm fused; all-reduce + residual + norm fused (case 30) | +0.17–0.22 %; +0.47 % | a standard fusion the engine lacked |
| Routing kernel split in two | 4.08 → 2.29 µs per layer; +0.20 % (8 seeds) | — |
| Attention metadata kernel grid | 45.8 → 12.6 µs (case 35) | 94 % of CTAs were empty |
| Decode glue kernels merged | 180 → 12 µs at 4 concurrent requests, 320 → 24 µs at 32 | a table of adjacent same-stream kernels under 10 µs |
| Plan kernel | 423 → 17 µs | the same table |

- Did not pay: a persistent attention + projection kernel and combine merged into the main kernel (+4…+10 µs per layer; `sm90-hardware` cases 10, 19); all-reduce fused into the decode MoE kernel, tied (case 6); folding a post-attention step into the preceding GEMM's epilogue, at best −5…−10 µs per layer, with the GEMM at the power cap so the added work is paid in energy; moving a sync, which only moved the wait (case 27).

## 41. Upper-bound experiments
- One GEMV operand resident in shared memory (an unreachable best case): main loop 4.00 → 4.00 µs against a kill line of ≤ 3.2 (`sm90-hardware` case 4). The real implementation was built anyway, won at no shape consistently, and a by-product faster in every single-GPU row measured −1.2 % in the engine at 4 concurrent requests.
- All weights already in cache: the decode MoE kernel is 12–15 % faster, so the ceiling of predictive prefetch was −1.4…−1.6 µs per call (estimated). The built version reached it on one GPU and lost 0.5–2.6 % in the engine (case 26).
- A fusion brief began with a two-hour test: replace the all-reduce with a local copy, measure what removing it entirely is worth, and build only if that is ≥ 2 µs per layer.
- Seven sessions told to build a named structure with an estimated gain shipped nothing (`kernel-task-contract` case 1); what limited the loss was the clause "first a one-hour microbenchmark that can kill it". The briefs that shipped named a measured gap and its mechanism and left the fix open: "every CTA recomputes the same plan serially on one warp, 1.5–2.7 µs measured"; "~298 instructions per warp per tile where ~170 are needed".

## 42. Expected vs realized

| Change | Expected | Realized |
|---|---|---|
| Norm + residual fusion | +0.1–0.2 % | +0.26–0.65 % |
| Cold-start compile and lazy-load fix | +0.05–0.4 % | a fresh launch at 4 concurrent requests 6.1 % above the warm-paired prediction (case 39) |
| Routing kernel split | −1.5 ms of kernel time per prefill step | overlapped, step unchanged |
| Predictive cache prefetch | −0.6…−2.2 µs per call on one GPU | −0.52…−2.62 % |
| Separate warp feeding one GEMV operand | faster on one GPU | −1.2 % at 4 concurrent requests |
| A gated host copy | −28.5 µs per 32K-token layer | −0.13 % (se 0.17) |
| A GEMV kernel for 129–256 rows | −2.6…−7.0 µs per layer | −0.24 % (se 0.06) |
| A router GEMM for ≤ 8 rows | −3.6…−5.4 µs per layer in a single-GPU chain | −0.01 % |
| Longer speculative acceptance | the acceptance gain | ×0.2–0.4 of it |
| Expert load balancing | +3.6 % locally | +0.6 % on the production metric |

- Harness → engine (every row but the last): unpredictable in size and sign, so measure it in the engine. Why: time saved off the critical path or absorbed by the wait for the slowest rank does not shorten the step; at a power cap removing waits pays far less than removing work (case 26); neighbors compete for cache, SMs and bandwidth (`engine-checklist` case 34).
- Local engine → production metric: kernel changes ×0.95, load balancing ×0.2–0.5, follow-up-turn TTFT ≈ 0; a whole package went from +10 % to +4.2 %, partly because the local metric was not the production one.
- Of 27 shipped variants ablated, three carried the gain; nine to eleven had been stacked on one problem, the wait for the busiest rank (case 5).

## 43. Fused small-kernel chains on a single GPU
Setup, different from the rest of this file: one GB300, SGLang v1.0.0, a 26B-parameter BF16 MoE model with speculative decoding, 4 concurrent requests. Times are per verify forward in the running engine, from one 20 s nsys window per configuration (CUDA graphs as served). Each row is the exclusive time of a group of kernels: the chain plus any kernels it shares a name with, so the ratios are approximate.

| Chain, fused into one kernel | Before | After |
|---|---|---|
| Draft head: GEMV + cast + softmax + argmax | 813 µs | 388 µs |
| Four norms after attention, with the residual add | 254 µs | 100 µs |
| Query / key / value norm + rotary embedding + KV store | 154 µs | 51 µs |
| Softmax + top-p + top-k renormalization + speculative accept, not yet lossless | 344 µs | 28 µs |

- The sampling chain picked a different token in 15 of 19,456 verify steps, because its top-p set differs from stock's at the boundary. Its time is an indication, not an accepted result.
- The savings reached the step: with the draft head, the query / key / value chain and the sampling chain in, together with two attention kernels that changed little, the whole scheduler step went from 9.09 to 8.25 ms. That is a result for the set, sampling chain included, not for one chain. One GPU has no slowest rank to wait for (compare case 42).
- The draft head's GEMV was already at ~90 % of memory bandwidth; the waste was a softmax running one block per row (measured at batch 1), plus the cast and the argmax.
- Two chains looked better standalone than in the engine (5.7× against 3.0×, 3.6× against 2.5×): the standalone baseline made extra copies that serving does not.
- For scale, a 35B-parameter model on the same GPU launched 1,446 kernels per decode cycle at batch 1; 554 ran under 3 µs and took 13 % of kernel time (profiler times, which inflate short kernels). That share is not the size of the opportunity: the same chains also hold longer kernels.

## 44. Weight and activation layouts (H200)
- Packed 4-bit weights, one bulk copy per pipeline stage with the scales in the same 35,840 B block: the read stream matches the GPU's plain TMA rate (estimated), and 6-bit scales cut 2.8 % of the bytes (`sm90-hardware/reference/w4a16-moe.md` §4–§5).
- Tile-contiguous BF16 expert weights: a plain GEMM over 10 experts (671 MB) already read its row-major weights at 4.24–4.28 TB/s, against 4.53 for a kernel that only reads; the contiguous layout added 1–1.5 %. Not kept: it also conflicted with the kernel serving large token counts.
- Activations split along token rows instead of columns: a permute copy disappeared (case 16).
