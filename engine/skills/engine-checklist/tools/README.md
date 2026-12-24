# tools: test tools for lossless validation

When to read this file: you are about to run or adapt one of these tools; it says what each does, how to run it and what you must change. Methods and verdict rules are in `../reference/lossless-validation.md` (§x below refers to its sections).

- No tool hard-codes a path: model, tokenizer, corpus and engine address all come from arguments.
- Engine API: the online parts of `kl_check.py` (`record`, `score`) and `diffbench.py` (`run`) speak SGLang's `/generate` JSON (`input_ids`, `return_logprob`, `logprob_start_len`, `top_logprobs_num`; `meta_info.input_top_logprobs` / `input_token_logprobs` and the output logprob fields). For another engine, adapt those request / response mappings (`kl_check.py` `record` / `score`, `diffbench.py` `gen` / `unpack`); the offline subcommands (`compare`, `paired`, `align`, `agree`, `xtf`, `diffbench.py cmp`) and every other tool work on the stored files and do not depend on the engine.
- Python tools find `kllib.py` in their own directory even under `python3 -I`. `kernel_canary.py` does not depend on it, so its examples omit `-I`.
- Exit codes:
  - `kl_check.py` compare / paired / align / agree / xtf print reports and apply no threshold; they exit 2 when input is empty or the two sides' sequences do not match.
  - `diffbench.py cmp` exits 1 when something is flagged or an item is missing (2 on empty / unreadable input).
  - `tree_audit.py` and `guardlib.run_checks` exit 1 when any check fails (`tree_audit.py` also when there are no rows). `guardlib.run_checks` exits 2 when the tree itself could not be read (a wrong directory or revision, or a `git show` whose output is not decodable in the current locale), because every check would then read `N/A` and the run would look clean.
  - `masktest_cls.py` prints a report and applies no threshold; it exits 2 when the input has no records with `cls`.
  - To use any of them as a pass / fail check, assert the key set, sample count, position count and thresholds yourself on top, and verify the exit code with broken inputs (SKILL.md 2.1).

| File | Purpose | Dependencies | Section |
|---|---|---|---|
| `kllib.py` | Top-K KL and TV bounds using a shared partition and a tail bucket | Pure Python | §3.3 |
| `kl_check.py` | Teacher forcing: record / score / compare (mean, p50, p99, max, TV lower / upper bounds, worst positions and their top-2 gap) / paired (position-wise pairing) / align (−1/0/+1 offset self-check) / agree (greedy prefix agreement) / xtf (cross teacher forcing: top-1 hit rate and NLL) | aiohttp; text prompts need transformers | §1, §3 |
| `diffbench.py` | Fixed-input differential bench: teacher forcing at boundary lengths, noise floor from a different batching, free-run with / without logprobs, max_tokens, logprob options, mixed sampling parameters, greedy fast-path invariants | aiohttp, transformers | §3.4, §7.3 |
| `masktest_cls.py` | Analysis side of the descendant perturbation test: compares per node class, paired within the same forward | Pure Python | §7.1 |
| `tree_audit.py` | Offline audit of tree-verify invariants and commits | Pure Python | §7.2 |
| `precbench_metrics.py` | Metrics for the three-way bench (relL2 / max_rowrms / off_nearest / gt1ulp), bitwise hash, PASS / FLAG / FAIL per kernel family | torch (`verdict` is pure Python) | §6 |
| `guardlib.py` | CPU tests for fast-path guards: AST function extraction, stand-in modules, positive control, check registry | Pure Python (also mocks `torch.cuda` when torch is present) | §10.3 |
| `kernel_canary.py` | Sentinel / canary / graph-replay / numeric unit tests for kernels that write M rows, with a shape sweep | torch + GPU | §8 |
| `collective_inj_test.py` | Element-wise check of a custom all-reduce under single-rank delay injection (harness only; injection requires editing the kernel) | torch.distributed + multiple GPUs | §9.1 |
| `pdl_race_control.cu` | Positive control for PDL early consumption: with wait it must be clean, without wait it should read NaN (reports the hit rate; zero hits means the harness is invalid) | nvcc, sm_90a | §9.3 |

## kl_check.py

```bash
# Record generations on the reference (baseline) engine; each line of prompts.jsonl is {"id":..,"input_ids":[..]} or {"text":..} / {"messages":[..]} (the last two need --tokenizer)
python3 -I kl_check.py record prompts.jsonl --out seqs.json --conc 4 --max-new 220
# Teacher-force the same seqs.json on each engine
python3 -I kl_check.py score seqs.json --out base_conc1.json --conc 1    # baseline (default port 30000), batching A
python3 -I kl_check.py score seqs.json --out base_conc8.json --conc 8    # baseline, batching B: noise floor
python3 -I kl_check.py score seqs.json --out new_conc8.json --conc 8 --port 30001   # optimized build
python3 -I kl_check.py score seqs.json --out reo_conc8.json --conc 8 --port 30002   # reorder-only control build
python3 -I kl_check.py align base_conc1.json seqs.json                  # alignment self-check first: offset +0 should be far above ±1
python3 -I kl_check.py compare base_conc1.json base_conc8.json          # noise floor
python3 -I kl_check.py compare base_conc1.json new_conc8.json
python3 -I kl_check.py paired base_conc1.json reo_conc8.json new_conc8.json   # candidate vs the reorder control, position by position
# Cross teacher forcing: X generates, the baseline engine teacher-forces X's output
python3 -I kl_check.py record prompts.jsonl --out seqs_new.json --port 30001                 # optimized engine
python3 -I kl_check.py record prompts.jsonl --out seqs_new_s.json --port 30001 \
    --sampling '<the recipe sampling_params as JSON>'                 # also sampled; record stock replicates the same way
python3 -I kl_check.py score seqs_new.json --out tf_new_on_base.json --port 30000     # baseline engine
python3 -I kl_check.py xtf tf_new_on_base.json seqs_new.json            # top-1 hit rate and NLL
python3 -I kl_check.py score seqs_new_s.json --out tf_new_s_on_base.json --port 30000
python3 -I kl_check.py xtf tf_new_s_on_base.json seqs_new_s.json        # the same for the sampled generations
python3 -I kl_check.py agree seqs.json seqs_new.json                    # greedy prefix agreement; run baseline against itself first as the reference
```
- `score` measures prefill / extend numerics (the output segment is also input-logprob rows); `record` is real generation.
- Cross teacher forcing: `score` also stores the actual token's own logprob (`input_token_logprobs`, not subject to top-K truncation). `xtf` computes NLL from it and the hit rate from the top-1 of decode rows. Verdict: run the reference side (baseline generates, baseline engine teacher-forces) at least twice with different batching (e.g. `record --conc 1` and `--conc 8`), and accept when the optimized build's hit rate and NLL lie within the spread of those replicates; if they do not, investigate. Run it greedily and with the recipe's sampling, each mode with its own stock replicates and path-hit counts. "No lower hit rate and no higher NLL than one baseline run" is not a valid rule: it compares two point estimates, so an equivalent build fails it about half the time, and it is one-sided.
- `paired`: balanced signs with the total concentrated in a few positions suggest trajectory noise; check the affected shapes and layers against the task reference before calling it noise (§6).
- Multi-turn conversations: expand them outside the tool into "one request per turn" (previous turn's output appended to the next turn's prompt) before feeding `record`.
- Design notes: prompts come from JSONL (no built-in corpus or tokenizer path); KL defaults to the tail-mass bucket; `agree` reads `record` output instead of calling the chat API.

## kllib.py
- Tail-bucket estimator: tokens in both top-K lists plus one OTHER cell for each side's remaining mass. Returned logprobs are rounded, so OTHER masses ≤ `MASS_EPS` (1e-6) are treated as rounding: when A's OTHER mass is ≤ 1e-6 its term is dropped (the exact term is ≤ 0 when B's OTHER mass is larger, so dropping it can raise the value by up to ~1.4e-5 per position, at A's mass 1e-6 against B's mass near 1); B's OTHER mass is clamped to ≥ 1e-6, which only lowers the value. So "lower bound of the full KL" holds up to ~1.4e-5 per position; do not read differences below that as signal.

## diffbench.py

```bash
python3 -I diffbench.py run --out base.json --tokenizer <tok> --corpus <a text directory> --context-len 131072 \
    --chunks 16384,32768 --window 2048 --draft 8          # against the baseline engine
python3 -I diffbench.py run --out new.json  ...same arguments...  # against the optimized build
python3 -I diffbench.py cmp base.json new.json --noise base.json   # base.json's TF8 groups (8 at a time) vs its TF groups = noise floor
```
- The corpus directory must be byte-identical on every machine (e.g. a source tree at a fixed commit), so inputs are exactly the same.
- Before calling something an outlier, look at the reference's top-2 gap. To rule out a systematic bias by TP vocabulary shard, group the `in_top` token ids by `id // (vocab / tp)` and compute the median and mean Δlogprob per group (not implemented as a subcommand).
- Design notes: `bounds()` builds the boundary-length table from the arguments (powers of two ±1, chunk and window ±1, the region near the limit where verify overruns); KL is `kllib.kl_tail`; when a token is missing from the other side's top-K, |Δlp1| is only counted, never recorded as −99 (that once produced a fake |Δlp| = 96 outlier).

## masktest_cls.py / tree_audit.py (speculative decoding)
Both are analysis-only; **you write the measurement patch yourself**:
- masktest: in verify, every few steps run the forward three times (unchanged control, perturbed, real forward). Perturb only some request rows (e.g. the even ones): pick a random node v and replace v's strict descendants with random tokens; leave the other request rows untouched as the same-forward control; forwards with no unperturbed row are not paired. Write one JSON line per test (format in the script header). Enable this only in a measurement build, and serve the real forward's output. To prove a leak can be detected, also run a variant that deliberately opens one wrong attention edge.
- tree_audit: at verify entry, record per row as JSONL the token, parent, depth, ancestor bitmask, per-node argmax and commit that attention / accept **actually received**. `--tie` must match the accept kernel's choice when several children carry the same token.
- tree_audit has two generic checks only (tree self-consistency, commit == greedy walk); input is JSONL, so torch is not needed.

## precbench_metrics.py
- Metrics and verdict follow the three-way bench spec (PASS / FAIL thresholds in the file header; they were screening values for one set of kernel families, re-derive them for yours). `make_case` / `verdict` / `bitwise_equal` (compares bytes: `torch.equal` treats +0 and −0 as equal). `make_case(family, shape, change, baseline, ...)` takes the changed path's summary first and the baseline path's second; result keys `change` / `baseline` / `bitwise_equal_to_baseline`.
- Use this FP64 diagnostic on tractable cases. For large workloads, follow the [task's reference policy](../../kernel-task-contract/reference/precision-contract.md#2-reference). Supply the reference and the actual baseline call for the diagnostic.
  - compute the reference in float64 with the baseline module semantics, keeping rounding points such as fp8 KV and exact NVFP4 dequantization, and the module output in float64 before its final cast;
  - the baseline path must call the library kernel the baseline **actually** dispatches to at that shape;
  - besides random inputs, add a synthetic sink (position 0 ~10 logits higher), dumped deep-layer real activations, "branch cancels the residual" rows for fused norms, tie / NaN / ±inf / ±0 rows, and FP8 overflow (|x| > 448);
  - repeat paths that are run-to-run nondeterministic ≥ 20 times.

## guardlib.py
- The file header has a complete check example (positive control + counterexample) that you can copy and run. `configure()` sets the stand-in prefixes and the integer constants that the code under test imports.
- The subdirectory read through `git show` is configurable; torch is optional; `check` registers a check and `run_checks` exits 1 on any PRESENT / ERROR.
- Protocol-level issues (two kinds of barrier sharing one counter word, etc.) do not fit "extract the function and run it". Instead, parse the protocol parameters from source (which word, whether the increment is multiplied by world size, whether the signal goes through a flag or a per-source slot) and simulate N ranks on CPU under random interleavings (§9.2). Only the idea is described here; there is no generic code.

## kernel_canary.py
```bash
python3 kernel_canary.py --target builtin:mm --ms 1,7,8,9,255,256,257      # self-test
python3 kernel_canary.py --target my_gemv_target.py:make --bounds 128,256,512
```
- Target interface in the file header (`n_out`, `make_inputs`, `run`, `reference`; optional `exact_ones`, and `baseline` for the baseline op). The error of the worst row (`row`, `max_err` / `rms_err`, the baseline's at that row as `*_baseline`) is a diagnostic and fails nothing: numerical acceptance is the task comparator's (`kernel-task-contract` §5).
- The target supplies the kernel, reference and dispatch boundaries; float outputs are pre-filled with NaN; canary row count is configurable (default 64); buffers are re-filled before graph replay and inputs change between two replays; `shape_sweep()` covers M 1–600, 2^k±2, boundaries ±1, ≡ 1 mod 8.

## collective_inj_test.py
```bash
torchrun --nproc-per-node 8 collective_inj_test.py --impl nccl                       # harness self-check: must be 0 errors
torchrun --nproc-per-node 8 collective_inj_test.py --impl my_ar.py:factory --burst 4 # shipped version
INJ=... torchrun ... --impl my_ar.py:factory                                        # injection build
INJ=... torchrun ... --impl my_ar_oldbarrier.py:factory                             # positive control: must fail every time
```
- **Injection itself requires editing the kernel source**; the script header lists what to change (parameters, the delayed write on the source rank, the victim's in-kernel sentinel scan after the barrier).
- Engine level: start the injection build as an engine, inject at a low rate (e.g. once per 16 calls), run real load, and count in-kernel sentinel hits; then use the old barrier as a positive control to confirm the engine run catches it too (measured: about 15 million sentinel lanes caught while clients saw nothing wrong).
- Any implementation is injected through `--impl`, with built-in `nccl` as a self-check. Input encoding, attribution to the shard owner, back-to-back bursts, the graph path and side-stream contention are built in.

## pdl_race_control.cu
```bash
nvcc -arch=sm_90a -O2 -std=c++17 pdl_race_control.cu -o pdl_race_control && ./pdl_race_control 4096 5000000 100
```
- pdl: a self-contained producer / consumer pair. To test a real kernel, replace the consumer with your kernel and build it twice (with / without wait).

## Procedure only: three passes in one launch
Not scripted (it depends on the cluster scheduler and the benchmark client). Procedure:
1. Give the baseline and the optimized build one fresh launch each, with the same flags.
2. Run pass 1; pass 2 without flushing (reusing the radix / host cache); pass 3 after `POST /flush_cache`.
3. Compare pass 1 vs pass 2 and pass 1 vs pass 3 (per-request greedy output, `kl_check.py agree`), then the baseline's pass 1 vs the optimized build's pass 1.
4. Cross teacher forcing: teacher-force both builds' pass-1 outputs on the baseline engine; also teacher-force the optimized build's pass 1 on the optimized build. For the `xtf` spread, generate a second baseline replicate with different batching (e.g. another `--conc`).
5. Record each build's traceback / watchdog count.

Verdict: the optimized build vs the baseline agrees about as well as the baseline vs itself (§1).
