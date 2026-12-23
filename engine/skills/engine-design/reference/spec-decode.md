# Speculative decoding inside the engine (block drafts + chain / tree verify, verify inside mixed steps)

**When to read this file**: you are changing verify in a serving engine (chain → tree, computing running requests' verify blocks inside the prefill / extend forward), plugging in a new draft source or draft model, tuning verify length, or evaluating a drafting scheme. This file covers engine-level mechanisms, pitfalls and fixes; numbers and history are in cases 7, 31, 32, 37, 38. How to validate that the speculative path did not change outputs → `engine-checklist` reference/lossless-validation.md.

Baseline: SGLang v0.5.23 DFlash verify is **linear chain only** (causal mask; grammar applies a bitmask on the chain via `GrammarTree.from_linear_chain`, which is not tree verify). Its `--enable-mixed-chunk` only lets running requests advance by 1 ordinary token inside the extend. The token tree, verify inside mixed steps and multi-source tree merging below are techniques built on top of it, not SGLang features.

Where the numbers come from: the setup in `cases.md`, 8-token draft blocks, multi-turn agentic corpus (mostly coding).

## 1. KV commit for tree verify
- **Do not compact KV by rewriting `req_to_token`** (swapping accepted nodes' slots into the commit positions). Why: under overlap scheduling, a request that finished at step N is still verified once more with step N+1. The host frees its request slot while N+1 runs; a new request takes that slot and writes its own row on the schedule stream; then N+1's tree accept writes the old request's commit into the new request's row. Chain verify never writes `req_to_token`, so it is unaffected. → case 31
- Fix: accept leaves the page table alone. One fused kernel copies the accepted nodes' K/V rows (all layers, both the full and SWA pools, via the full → SWA mapping) into the commit-position slots. Draft KV stays in slot order; hidden rows are gathered along the accepted path.
- Generalization: any change that writes a shared table indexed by request slot at accept time must handle the "extra step for an already finished request" under overlap and slot reuse.

## 2. Per-request side state and counters
- Side state (token tables, match cursors, etc. used by draft sources): update it on every commit path — chain accept, tree accept, plain mixed extend, "wanted a tree but missed the graph and fell back to eager chain", and HiCache reload (reloaded slots have no token ids). Missing one leaves holes of 0; 0 equals 0, so match lengths are inflated. → case 32
- Fix: one GPU scatter covers all commit paths; masked writes land in the last column; reset the cursor to zero.
- Causality: an acceptance-length drop of −3.5 % at 32 concurrent requests was first blamed on these holes. Replay showed none of the three missing paths was ever taken in that configuration; the drop came from the draft scoring method. The holes are real bugs, but do not use them to explain that regression. → case 32
- **Acceptance-length counter**: where acceptance length is completion tokens ÷ verify count, a new commit path (e.g. verify rows inside a mixed prefill forward) must count its verifies too, or the reported acceptance length drifts with that path's share. → case 32

## 3. Cost structure of verify
- **Verifying fewer rows saves almost nothing**: per decode cycle at batch 4–28, k=2 costs 0.71–0.83 of k=8; fixed k=7 is negative in simulation (estimated, not measured). The verify graph is 88–93 % of the decode cycle. → case 37
- **Past the attention kernel's query-tile height there is an extra step** (here 8 rows, the draft block length; a 9th row added ~0.13–0.14 ms per request): after the step, each added row costs about the same as row 8. → case 37
- How to measure: r = the request's real tree nodes; s = "copy the first 8 rows" padded to the same row count. s also shows the step, so it comes from the second attention tile, not MoE. Subtract the time of the measurement patch itself. Padding rows must go fully through attention; a variant that skips the second tile underestimates the step by more than half.
- Draft positions 9–16 are outside the draft model's training distribution.

## 4. Dynamic verify length and budget allocation (all trajectory simulation, not measured)
- The bottleneck is the confidence signal: shorter verify by confidence, score recalibration and budget splits by confidence all simulated at a few tenths of a percent, far from the hindsight optimum. → case 37

## 5. Multiple draft sources
- Merge them into one best-first tree with uniformly calibrated logistic scores; every fixed-budget split was negative. → case 38
- The useful extra feature is **per-request copy reliability** f = ln((c+1)/(n−c+1)) (c correct copies / n attempts). Gating or capping by draft confidence is negative overall (−2.7…−3.5 % at 4 concurrent requests).
- Copy-style draft gains depend heavily on the workload (here most of it comes from restating the task description at the start of reasoning); re-measure on a new workload. → case 38
- Ruled out, do not retry (numbers → case 38):
  - 16-node merged tree (negative in simulation).
  - Re-drafting with the block-diffusion draft model on already-accepted real tokens: acceptance length −27…−41 % in tree mode, −4…−19 % in chain mode; a block filled with real tokens is out of distribution for the draft model.
  - Prompt n-gram prior: the slowdown came from the host being stuck on a blocking op in mixed steps, losing overlap, not from table building (rebuilding 80K positions takes about 9 µs); after the fix, within noise.

## 6. Evaluating drafting schemes offline
- Per-anchor replay (independently computing how many tokens each position of the baseline trajectory would accept) overestimates by about 2×: a successful copy commits many tokens and skips later anchors, so easy-to-copy passages are counted repeatedly.
- First calibrate the replay against one recorded online run until it matches step by step, then run trajectory simulation. Use the rate estimator (the "anchored" version still overestimates by 1.8–1.9 points at 16 concurrent requests). → case 38
- Use the served model's own outputs: replies from another model as a proxy overestimate prompt lookup. Report by content category (math −4.0 %, chat −2.6 %, one other category +12 %); averages hide this.

## 7. Verify inside mixed steps (running requests' verify blocks computed in the extend forward)
- Letting running speculative requests advance by one plain token inside a prefill step gains nothing. → case 7
- The technique: each running request drafts one block; its tokens are appended after the prefill rows and computed in one forward. Logits are taken only for each prefill request's last row plus these verify rows. Results are committed with variable length; under overlap the verify length is bound late.
  - The chunk budget first reserves one draft block per running request.
  - Fall back **per batch**: a batch with a request the fused path cannot serve (logprobs, penalties, logit bias, hidden-state output, grammar, and the like) takes the engine's plain path; the tree has its own admission (§8), and verify uses chain when it is not met. SGLang's conditions: `sglang.md` §2.
- Cost and the role of shortest-prefill-first → case 7.
- The draft block of a mixed step only needs a length upper bound; do not make it wait for the previous step's D2H (case 24).

## 8. Token tree implementation
- 8 nodes = the 8 rows of a chain, so graph shapes and bucket tables are unchanged. One warp per request builds the tree best-first; u8 ancestor bits form the mask (one verify pass).
- Admission must check every property the verify kernel assumes:
  - page_size = 1.
  - KV dtype: the tree-verify attention kernel used supported only FP8 KV. An older version wrongly admitted BF16 KV and produced wrong logits: acceptance length 1.04 at 1 concurrent request, 3.63 after the fix.
  - Tree arrays are built only on buckets ≤ 8 × the cap.
- Risk found by code reading: if the padded bucket exceeds the tree batch cap, tree tokens go into a graph without a tree mask (the default buckets include 32, so it never triggered). Fix: tree batch cap = largest captured size not above the cap. Checks → `engine-checklist` §2.
- Gains (one build, single run): acceptance length at 1 concurrent request 3.83 → 4.12, +6.9…+7.9 % at 1–32. Same build, tree on vs off, throughput +9.6 / +4.4 / +2.2 / +1.4 % at 1 / 4 / 16 / 32 concurrent requests. Another build: acceptance length +7.2 % on 96 real agentic prefixes. That build's mixed steps still used chain.
- A tree-mask leakage test cannot use "bitwise unchanged" as the criterion (with in-batch numerical coupling, even an identical rerun is not bitwise equal). Paired comparison by node class → `engine-checklist` §7, reference/lossless-validation.md.

## 9. Plugging in a draft model
- Allocate per-request draft buffers where the final batch size is known, after the pools and the attention backend exist (SGLang's order: `sglang.md` §2).
- Split the draft model's fc (projects several target layers' hidden states to the draft width) across TP: prefill +2.7 % (single run, engine throughput not measured). Projecting the captured target hidden states on the local sequence-parallel shard before all-gather is a **memory** fix (saves 1.342 GB × 3 segments); the first version never ran because a condition was wrong.
- Draft KV and the prefix cache: putting draft KV into the target's SWA pool → case 11.
- Kernel optimizations on the draft model itself did not show in engine throughput: draft all-reduce + norm fusion and a draft GEMM change were both within noise.

## 10. Wind-down under overlap + speculative decoding
- After a request finishes, one more verify with zero output still runs (one build, one profile: 76 / 316 / 319 requests and 104 / 416 / 416 such verifies at 4 / 16 / 32 concurrent requests). Cause: the early-finish check only covers "1 token left". Ideal gain about 0.14–0.25 % of wall clock (estimated).
- Predictive eviction (evict when ≤ K tokens remain) replays as zero or negative, and `filter_batch` eviction is permanent, so a wrong guess hangs. Not done; the right fix is to blank finished rows on the GPU side.
- A request that finishes inside a mixed step does not advance `kv_committed_len`, so up to one block (8 rows) of already computed KV never enters the prefix cache (SGLang's 1-token MIXED has the same issue, off by only 1 row). Reproduced on CPU only; gain not measured.
