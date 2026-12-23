# kcap with SGLang

Checked against SGLang's main branch of December 2026 (Python 3.12, PyTorch 2.9+). Names move between versions:
confirm each target with `grep` in the installed `sglang/srt` before a run.

| File | What |
|---|---|
| `recorder.py` | per-step rows of the scheduler (mode, requests, contexts, sampling settings, GPU span, accepted drafts) |
| `rec_counts.py` | the recorder's steps as kcap counts, for axes that change per replay (context length) |
| `points.py` | a key for calls that take a `ForwardBatch`; experts touched for a routed-MoE call |
| `spec.example.json` | the recorder plus three points: RMSNorm, the routed MoE layer, attention |
| `run_point.sh` | one load level: launch, warm up, open the window, run the client, close it, stop |

## Short profile

Use a free local port and a new output directory. This example uses
SGLang's authenticated profiler and leaves tensor capture off. The server
and client share a filesystem. Supply two SGLang `/generate` request
bodies from your workload. Keep the warmup separate from the measured
request.

```bash
example="$EDA/skills/engine-profiling/tools/capture/examples/sglang"
export WARMUP_CMD='curl -fsS -H "Content-Type: application/json" --data-binary @warmup.json "http://127.0.0.1:$PORT/generate" -o /dev/null'
"$example/run_point.sh" 0 31000 pilot profile \
  'curl -fsS -H "Content-Type: application/json" --data-binary @sample.json "http://127.0.0.1:$PORT/generate" -o /dev/null' \
  --model-path "$MODEL"
```

Append your deployment flags. The script checks readiness, warms up,
profiles the client, saves the trace under `pilot/trace/` and stops the
server. Replace the client with your traffic driver for multiple requests.
For a [kernel installation check](../../../../../../workflows/kernel_to_engine/README.md),
use the same requests and flags on stock and patched servers. Keep
profiling out of timed comparisons.

## Capture one load level

Adapt [spec.example.json](spec.example.json) to your call sites. Use the
same warmup, traffic and server flags in each pass. The script starts
and stops its own server. The client receives `PORT`.

```bash
export KCAP_SPEC="$PWD/my_spec.json"
export WARMUP_CMD='python client.py warmup'
for pass in served eager; do
  "$example/run_point.sh" 0 31000 "snap/$pass" "$pass" 'python client.py replay' \
    --model-path "$MODEL"
done
```

The served pass counts calls. The eager pass captures tensors with
graphs disabled. Set `EAGER_FLAGS` if the installed version uses
different flags. Each output directory includes the server and client
logs and `point.json` with the client window and exit status.

## Choosing targets

- Pick the Python function that launches the kernel with the arguments the task's interface needs: a layer's
  `forward` or `forward_cuda`, a `*Method.apply` of a quantized linear layer, an attention backend's
  `forward_decode` / `forward_extend`, the sampler. `py-spy dump` on a live scheduler, or nsys with Python
  backtraces, shows the stack above a kernel.
- A function called inside a captured graph gives graph-bucket shapes in the as-served pass; a function the
  breakable backend runs eagerly between graph segments is counted on every replay directly.
- Draft-model graphs (MTP / EAGLE) are graphs like the others: their calls are counted with their own keys. Put
  something that tells them apart in the key when the shapes alone do not (a `layer_id`, the module's class).
- Context lengths: `rec_counts.py $KCAP_DIR` after the run adds a `step` point (mode, requests, longest context in
  powers of 2); keys of eager calls can carry the context too (`points.batch_key`).

## Pitfalls seen

- The AgentX harness replays the first C traces unless told to sample (`--dataset-sampling-strategy shuffle`,
  start ratio 0 to 1); its warm-up primers are not traffic: open the window after them.
- Chat benchmarks can produce runaway generations; cap outputs where real clients do.
- Graphs off also change the overlap scheduler's timing: the eager pass gives data, not weights.
