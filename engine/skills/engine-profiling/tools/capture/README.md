# Capture selected patch points

`kcap` counts the calls at an engine's patch points per shape, CUDA graphs included, and dumps real inputs and
outputs a few per shape. It needs only Python and PyTorch in the engine; the engine's code is not edited.
Use it when the [inventory](../README.md) needs call counts or selected tasks need real examples. Keep dumping off in a scan. A bounded sample precedes any scaled dump. The optional `kernel-task-contract/tools/package.py` turns a snapshot into rows.

| File | What |
|---|---|
| `kcap.py` | hooks, graph accounting, window, quotas, dumps |
| `sitecustomize.py` | arms kcap in every Python process of the engine (PYTHONPATH) |
| `kcap_read.py` | `report` one run; `snapshot` several load levels into one file for the packager |
| `examples/sglang/` | SGLang: a step recorder, key and input functions, a spec, a run script |
| `tests/` | a toy engine with CUDA graphs (`pytest tests`, a GPU for the graph case) |

## How it counts under CUDA graphs

A hooked function runs in Python while a graph is captured, not when it is replayed. kcap records, per captured
graph, the calls (point, key) its capture made, and counts each graph's replays: calls per key = eager calls + Σ
replays × calls in that graph. So the engine as served, graphs on, gives exact calls per shape, with graph-bucket
padding as the kernel sees it. Values that change per replay (context lengths, routing) are not visible there:
take them from a step recorder (`examples/sglang/rec_counts.py`) or from the eager pass.

## Counts and optional dumps

| Pass | Engine | Env | Gives |
|---|---|---|---|
| as served | the recipe unchanged, graphs on | `KCAP_DUMP=0` | calls per shape (the weights), the step recorder |
| eager | graphs off | `KCAP_DUMP=1` | dumps and data properties, a few per key |

Run the eager pass only for selected points where actual inputs are needed and their served shapes can be reconstructed. Check the sample with the intended baseline. Equal client seeds alone cannot ensure equal scheduler decisions.

Both passes use `PYTHONPATH=<this dir>:<your hook functions>`, `KCAP_SPEC=<spec>`, `KCAP_DIR=<one dir per pass and level>`,
`KCAP_WINDOW=<file>`. Counting runs only while the window file exists: create it after warm-up, remove it at the end
of the measured window, wait two seconds (a flush), then stop the engine. Then:

    python kcap_read.py report DIR
    python kcap_read.py snapshot --counts c1=DIR c8=DIR ... --dumps c1=DIR ... [--share c1=0.2 ...] -o snapshot.json

The snapshot tool mixes levels by time share (equal unless `--share`), using each level's calls per second. Keep separate snapshots if no mixture is justified.

## Spec

```json
{
  "window": "/tmp/kcap.window",
  "on_import": {"engine.scheduler": "my_recorder:install"},
  "points": {
    "<name>": {
      "target": "package.module:Class.method",
      "key": "module:fn",        "props": "module:fn",
      "inputs": "module:fn",     "outputs": "module:fn",
      "quota": 4, "inplace": ["out"], "self_attrs": ["w13_weight"], "meta_attrs": ["layer_id"],
      "max_bytes": 268435456
    }
  }
}
```

- `target`: `module:function` or `module:Class.method` (static and class methods too); patched when the module loads.
- `key(bound) -> dict`: what changes the kernel's work; `bound` maps argument names to values. Default: each
  tensor argument's shape and dtype, small scalars; other objects left out. Keep keys coarse enough to repeat.
- `props(bound, out) -> dict`: data properties counted per key (eager pass only: they may sync).
- `inputs(bound) -> (tensors, shared)`: the tensors to dump, taken before the call; `shared` ones are written once and
  referenced. Default: tensor arguments and the tensor fields of named-tuple, tuple and dataclass arguments
  (`topk_output.router_logits`), plus the `self_attrs` the spec names. Shared: `self_attrs` and every `nn.Parameter`
  (weights, read only: once per storage), and every other tensor of at least `shared_min_bytes` (1 MB: weights kept
  as plain tensors, rope caches, a residual buffer), copied before the call and written once per content, so a buffer
  the call updates in place is stored as it was when the call began; a tensor over
  `max_bytes` is skipped (write an `inputs` function for a KV pool: the pages the call
  reads, not the pool). `meta_attrs` (a `layer_id`) go into the dump's metadata.
- `outputs(bound, out) -> dict`: default, the returned tensors (`out`, `out.<i>`) and the `inplace` arguments after
  the call.
- `quota`: dumps per key (0: count only), counted on the key with every integer rounded up to a power of 2, since
  an eager prefill has its true length and nearly every call would be a new key (`"quota_by": "key"` for exact
  keys); `max_total_bytes` caps a point's dumps, shared files included (default 16 GB): a dump past it is not
  written and does not use the quota.

Output per process: `counts.<pid>.json` (calls per point and key, graph / eager split, data properties, windows,
errors), `dumps/<point>/*.safetensors` with `dumps/index.<pid>.jsonl`, `shared/`. An error inside a hook is counted
in `errors` and never reaches the engine.

## Limits

- A target inside a `torch.compile` region is traced, not called: hook outside it or use eager mode.
- Tensor-parallel ranks repeat the same calls: `kcap_read` (and `rec_counts.py`) read one rank, the lowest unless
  told otherwise, for counts, windows and dumps alike; a rank that is not there is an error.
- A point with more distinct keys than `MAX_KEYS` (20,000) counts the rest under `__overflow__`; `kcap_read
  snapshot` refuses such a capture: narrow the key or raise the limit.
- Eager mode runs batches at their true size, while graphs pad them to a bucket: `package.py`'s `served` maps a
  dump's shape to the served one, and the task's `to_inputs` pads.
- The eager pass is slower, so its batch mix differs a little; it supplies data, never weights.
