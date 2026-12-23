# Cases

When to read this file: an item in SKILL.md cites (case N) and you need its numbers and conditions.

Three settings; each case says which.
- **Deployment**: SGLang on one 8×H200 node serving a ~800B MoE with speculative decoding; kernels were written by engine-level agent sessions working from task briefs. Measured.
- **GB300 pilot**. We extracted seven and eight kernel tasks from two MoE models (26B and 35B) served by SGLang on one GB300. The task runner's measurements are preliminary.
- **Runner history**: what building and repairing tasks on one task runner showed (inference and scientific kernels, several GPU types).

Contents: 1 task statements · 2–4 ranges · 5 workloads · 6–7 baseline and wiring · 8–10 tolerances, mutants, A/A · 11 integration and pipeline context · 12 judge time · 13 a shape cliff · 14 a baseline that is itself inexact

---

## 1. Task statements that carried structures, targets or extra restrictions (deployment)
- Structures: seven sessions were each told to build a named structure with an estimated gain. None shipped a byte. A requirement that a MoE be written as one mega kernel was withdrawn a day later.
- Targets from analysis done under other conditions: one brief asked for ≥ 95 % of a read-only floor, a figure from a different harness (synthetic routing, one GPU, no collectives). The kernel reached 80–87 % in the engine, and its final report went into attributing the gap. Another asked for ~95 % of a unit's peak where the real ceiling on that GPU was ~80 %; it took a separate micro-benchmark session to find that out.
- Restrictions beyond the real rules: gates the brief's author had added blocked three changes until they were lifted (case 8). A packaging byte limit that leaked into kernel briefs got a small-batch kernel deleted, at a cost of 1.7–2.3 µs per layer.

## 2. Captured ranges are not serving ranges (GB300 pilot)
- A global-attention task's captures stopped at ~11k tokens of context. Measured serving reached 238k–254k tokens.
- One 100k or 200k request in a batch made stock 3.1× or 4.7× slower. Rows with skew at 32k / 131k / 262k were added only after a later analysis exposed the mismatch.
- Runner history: another task covered batch 1–8 only, allowed dispatch by shape and had no out-of-range probe.

## 3. Unseen shapes (runner history, deployment)
- A GEMM candidate compiled per size: 5.8 s for each new one. The fix was a check on 16 sizes the task never listed.
- A candidate that raised an error on grid sizes outside the task's list was accepted, because only listed sizes ran.
- Deployment: kernels specialized on pointer alignment and powers of two recompiled 13–18 times per cold start, each stalling every GPU (`engine-checklist` §1).

## 4. The boundary nobody ran (deployment)
- The page table was 131,072 wide and admission allowed prefixes up to 131,069. Verify reads prefix plus draft rows, so a clamp silently dropped history once the prefix passed 131,064, and the last 1–5 tokens came out wrong. Every released build had the bug and passed the production correctness check.
- The longest local conversation was ~87K. One 120K test failed in the client, was logged "untested" and was re-planned at 100K.
- The kernel's own suite was certified for any page-table width; the clamp sat in the wrapper. One review in 20 flagged it and an audit called it unreachable (`engine-checklist` cases 13, 32).

## 5. Workload weights and coverage
- Runner history: one 12-hour agent phase tuned rows the primary score ignored. One task made batch 1 its primary class after the trace showed a single request in flight 90 % of the time.
- The GB300 pilot used top-k 64 and top-p 0.95 for sampling. A variant keeping only 63 tokens passed every real row because the nucleus exceeds 64 tokens on only 15 of 1,050 captured rows. The hidden set caught the error by rescaling logits (×0.25–4) and flipping signs so that top-k determined the cutoff on most rows.
- Runner history: an accepted 3.35× kernel for a recurrent op returned a final state 3 % off.
- Runner history: a k-means candidate ran 6.6× on synthetic data and 0.60× on two real datasets; a k-NN call took 2.9 s in real row order and 4 ms shuffled.

## 6. Baseline fidelity
- Runner history: a baseline that was not the application's own call inflated speedups by up to 6.93×. A kernel scored 6.2× against a plain library GEMM and 0.36–0.74× against a stronger existing implementation of the same product.
- In the GB300 pilot, a dense MLP with six rows had a 5.0 µs lower bound. The server's autotuned implementation took 12.4 µs (2.5× the bound). The judge selected a different implementation that took 25.3 µs in isolation (5× the bound).
- In the GB300 pilot, a baseline submitted as a candidate scored 1.009 overall and 1.10 on the smallest class (≤ 3 rows). The copy ran without the task's autotune store, on default tactics that happen to be faster there.
- Repeated timings of the same baselines on one GB300 pilot model agreed within ±0.6 %.
- Runner history, timing conditions that moved results with no kernel change: host dispatch moved timed spans 7–38 % (fixed by timing a graph replay); an idle GPU ran its first launches 2–6× slower; a keep-busy loop pushed a GEMM into the power cap (147 → 170–215 µs); the buffer address alone moved one time from 17.0 to 18.6 µs; a baseline timed inside the judge process ran 2–4 % slower than in its own worker.

## 7. Baselines that passed the judge and broke in the server (GB300 pilot)
- All eight baselines of one model were accepted by their judges at 0.994–1.009×. Plugged into the server at their patch points:
  1. one attached its stored autotune tactics on the first call, nested inside the server's own autotune warm-up: a crash at startup;
  2. one derived two flags with two GPU→host reads per step, which defeated the overlap scheduler: 425 → 248 tok/s at one request;
  3. one zero-filled its packed scratch on every call where stock zeroes once: about −5 %.
- First complete run, with the crash fixed: 242.8 vs 425.5 tok/s at one request (0.57×) and 2,222 vs 2,977 at 16. With the other two fixed: 0.914× and 0.941×.
- The rest was interface cost, measured with stock kernels plugged in one patch point at a time:
  - the shared-expert task takes the routed output as an input, so its patch point runs after the routed join and loses stock's two-stream overlap: −5…−7 %;
  - a state-update task returns fresh states, which the patch point copies into the pool buffer (4 MiB per request per layer): −3…−5 %;
  - the other six stayed within the stock band.
- The patch points call only the run function inside the server's graphs. A kernel that preprocesses weights in the untimed prepare step cannot be plugged in without an integration change.

## 8. Gates that were too strict
- Runner history: a double-precision GEMM task bounded the error with a term derived from a library GEMM of the same precision. A correctly rounded kernel failed 41–72 % of draws, and candidates passed by copying the library's FMA order. An exact double-double reference fixed it.
- Runner history: with a bf16-state implementation as the reference, a kernel whose error against FP64 was under half the tolerance failed.
- Runner history: after tolerances were tightened, the anti-cache check rejected the task's own shipped baselines.
- Deployment: gates set beyond the actual rules (bitwise only; "draft logits bitwise or stop") blocked three changes. Lifted, they gave +1.25 % (se 0.26), +0.33 % (se 0.16) and 44 % more KV capacity.

## 9. Gates that were too loose
- Runner history: atol = 0.2 on outputs of ~1e-4 accepted requantization to FP8 and FP4. A fixed atol = 1e-2 on a gradient task was larger than the RMS of every gradient.
- In one GB300 pilot MoE task, FP8 rounding in the baseline's first GEMM dominated the error. Rounding routing weights to FP8 would still have passed the “≤ 2× stock” check. Only the task description forbade it.
- Deployment: a released build carried two precision regressions, a norm computing its variance in one pass and a reversed FP8 attention scan (median error 1.83× with an attention sink). It passed the production KL gate at 0.054 and 0.012 against limits of 0.11 and 0.035. KL measured at 1 and 4 concurrent requests also never ran decode at batch 5–8, where another kernel was later pulled.
- Deployment: the rule itself moved three times in two days while kernels were being written against it: bit-identical, then a KL threshold (a router change raised decode KL by 9 %, and an audit found the threshold blind at medium batch sizes), then a per-shape FP64 comparison against stock.

## 10. Mutants, A/A and ties (GB300 pilot)
- Mutants, each the baseline plus one bug:

| Mutant | Result |
|---|---|
| routing weights rounded to bf16 (stock keeps fp32) | max error 0.0123 against a limit of 0.0224 passes; RMS 2.0× stock against 1.10× (that task's limit then) fails |
| sliding window of 1024 instead of 1023 | RMS 1.17–1.18× stock, fails 3 of 4 rows; the passing row's context is shorter than the window |
| softmax over bf16-rounded logits (stock uses fp32) | error 6.1e-4 against a limit of 6.1e-7 fails |

- Stock does not reproduce across server restarts: teacher-forced top-20 KL between two stock servers is 0.0038 nats mean (p99.9 0.74) with top-1 agreement 99.64 %, while two passes on one server agree exactly.
- The mean KL of greedy generation over matched positions varied 17× between two stock pairs (1.3e-5 vs 2.0e-4), so "≤ 2× A/A" failed stock against stock. It is now reported, not gated. On the other model two A/A runs each failed one rule calibrated on a single replicate; two-replicate rules replaced them.
- Ties: 15 of 207 real sampling requests sat on near-ties (stock's softmax gives equal logits values a few ulp apart). The task accepts stock's integers bitwise, or the FP64 decision where stock straddles a near-tie. Another stock top-k is nondeterministic on exact ties, so its hidden scoring set requires determinism only where stock has it.

## 11. Integration and pipeline context: what standalone tests missed (deployment unless marked)
- Pipeline context a task does not model:
  - stand-alone wins the engine did not keep (a prefetch, a pooled GEMM, small kernels whose stand-in neighbor did not compete for SMs): `engine-checklist` case 34;
  - In the GB300 pilot, a shared-expert MLP runs on the main stream while the routed experts run on a side stream, so ~96 % of its 10.8 µs per layer is hidden behind them and a faster kernel barely shows end to end;
  - In the GB300 pilot, kernels under 15 µs took 1.2–2.6× longer in isolation with L2 flushed before each kernel than in the serving trace (29.3 vs 11.4 µs in one case). Timings agreed for kernels of 70 µs or longer.
- A router kernel passed every standalone test. In the server its self-test failed on every layer: NaN, then an illegal memory access after ~17 layers (a device-context mismatch, then a cross-CTA race).
- An attention kernel's batch-1 path hung on short sequences, which the warm-up prompts hit.
- One kernel was 1.2–1.6× faster only at the row counts the judge scored; another ran at 0.41–0.83× at row counts outside them.
- Candidates needed 0.9–8.4 GB per layer beside a 30 GB KV pool.
- A tensor allocated lazily during graph capture was zeroed on replay.
- The requirements written down afterwards: one weight layout, ≤ 32 MiB per layer, every row count at least as fast as the baseline, graph-capturable, no whole-grid co-residency; later also the current stream, no host sync or allocation under capture, safe on the capture's placeholder inputs (length 1, zeroed page table), weights not necessarily on device 0. SKILL.md "Who checks what" says which of these the runner, the package and intake each cover.
- A kernel that needed its whole grid co-resident hung beside an early-launched kernel and was replaced; the forward-progress test of its replacement is `engine-checklist` case 33. A packed weight format that fell back per layer without a log: `engine-checklist` case 36.

## 12. Judge time (GB300 pilot)
- The target was a few minutes per judge run. The first tasks took 10–20 min and more.
- Making every graph-bucket and chunk-size row checked only brought them to 5.0–10.9 min (one task: 67 rows, 21 timed and 46 checked). The padded bucket shapes the server replays are then never scored.
- Further cuts on the list: fewer checked rows where the kernel choice does not change between buckets, 3 → 2 timing trials, smaller prefill rows.

## 13. A ~1.9× cliff at one sequence length (deployment)
- A library attention kernel extending an 80K-token cached prefix took 443 µs at 792 new tokens and 838 µs at 793 (1.89×), then ~837 µs up to 896. One more work unit pushed the split count past one wave of co-resident CTAs, and with 80K keys per unit the second wave nearly doubled the time.
- Real follow-up turns were 790–830 tokens, on the cliff. A coarse sweep (512, 1024) steps over it.
- A kernel that balances units across SMs took 793 tokens from 838 to 415 µs. The right algorithm can change across such a threshold, which is why dispatch by shape is expected and why public rows sit on both sides of each known one.

## 14. A baseline that is itself inexact (GB300 pilot)
- A prefill top-k indexer selects 512 key blocks per query over up to 262K compressed keys. Stock's radix select keeps 4,096 candidates of the threshold bin and silently drops the rest; its FP8 scoring is accurate to 1e-6.
- Against the exact FP64 top-512, stock's selected scores fell up to 0.31 below the true ones rank by rank (3.3 % relative, ~3,300× a 1e-5 relative tie margin). It failed 15 of 33 rows, among them every compute-bound scoring row; the gap grows with the number of keys.
- A first draft accepted "within 2× stock's own deviation": the largest slack sat on the long rows that carry the score, where an approximate selection would also save the most work.
