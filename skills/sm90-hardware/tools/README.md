# tools: CPU-only SASS and PDL checks for Hopper kernels

**When to read this file**: you changed kernel source (a refactor, a cold-path edit, a new branch, a moved trigger) and want to know, without a GPU, whether the generated SASS changed and whether the PDL contract still holds; or you need a tool's flags, verdicts and limits. Why these checks matter → `SKILL.md` §5 (whole-function scheduling cliffs, silent wgmma serialization) and §7 (PDL ordering); the manual checklist → `reference/microbench.md` §6.

All tools are single-file Python 3.10+ CLIs using only the standard library, plus the CUDA toolkit's `libnvrtc` (for compiling) and `cuobjdump`. **No GPU is needed.** Run as `python3 -I tool.py ...`; every CLI supports `--help`. Exit code: 0 = pass / no difference, 1 = difference or problem found.

Caveats:
- Tested only on synthetic inputs.
- Comparison results are leads that narrow human review, not proof that behavior is unchanged: confirm numerics on a GPU with a bitwise output comparison.

| Question | Tool | One line |
|---|---|---|
| Compile everything exactly as my loader does | `kcheck.py` | Builds every NVRTC program to an sm_90a cubin on the CPU, through your loader code, and dumps SASS + resource usage per program |
| Did any kernel's SASS change? | `fcmp.py` | Per-function SASS + resource comparison of two `kcheck.py` output dirs |
| How far did a changed kernel move? | `opseq.py` | Classifies each changed kernel: RENAME / OPSEQ / OPMULTI / OPS |
| Did registers, spills or the FP-instruction mix change? | `rcmp.py` | REG / STACK, LDL / STL and floating-point opcode multiset per changed function |
| Same question for any two cubin directories | `sasscmp.py` | Per-kernel comparison of normalized SASS (no resource usage) |
| Is my PDL contract intact? | `pdlcheck.py` | Loads / bulk copies / atomics before the first `griddepcontrol.wait`, trigger presence, compared against a reviewed baseline |
| Adapting kcheck / pdlcheck to my loader | `loader_plugin_example.py` | Template for the `--loader-module` plugin (not a CLI) |

---

## 1. kcheck.py + fcmp.py / opseq.py / rcmp.py: did a kernel source edit change the SASS?

Typical use: you refactored kernel source (renamed variables, deduplicated helpers, edited a cold path, reorganized includes) and expect the hot loop to be untouched. `SKILL.md` §5 explains why that expectation is often wrong: ptxas schedules the whole function, so an edit anywhere can change the hot loop.

What `kcheck.py` does: on the CPU, it compiles every NVRTC program to an sm_90a cubin **exactly as your Python loader does** (same source text, same name expressions and NVRTC options), and writes `cuobjdump -sass` / `-res-usage` to disk. Run it once on the base tree and once on the edited tree, then compare.
- Implementation: `torch` and `cuda.bindings` (cuda-python) are replaced by stubs. torch reports a GPU with capability `--capability` (default 9.0) and SM count `--sm-count` (default 132). The driver API is a MagicMock (`cuModuleLoadData` etc. return success). The nvrtc API forwards each call to the local `libnvrtc`, and at `nvrtcGetCUBIN` records the cubin keyed by `label|program|name-expressions|options` (minus `--include-path=`). Old-style `from cuda import cuda, nvrtc` points to the same stubs.
- The package and all its subdirectories are imported as empty stub packages (no `__init__` runs); loaders import each other under their real package names without pulling in the whole engine.
- Output: `<out>/<sha1(key)[:16]>.{cubin,sass}` and `<out>/SUMMARY`.

Comparison (progressively looser):
1. `fcmp.py BASE NEW`: pairs programs by key and compares SASS and resource lines per kernel. `FUNCS-IDENTICAL` = SASS unchanged under the same NVRTC.
2. `opseq.py BASE NEW`: classifies changed kernels.
   - `RENAME`: differs only in register / predicate / barrier numbers and the targets of branch-type instructions. Immediates and constant offsets are not erased, so a changed data constant never lands here.
   - `OPSEQ`: same opcode sequence, different operands (including immediates).
   - `OPMULTI`: same opcode multiset, different order (the schedule moved; for a hot loop, re-time it on the GPU).
   - `OPS`: opcode multiset changed (prints the delta).
3. `rcmp.py BASE NEW`: whether REG / STACK, LDL / STL (spills) and the **multiset of floating-point opcodes** (FFMA/FADD/FMUL/HMMA/HGMMA/MUFU/F2F…) are unchanged.

The classes and the FP multiset are only review leads: an unchanged multiset does not imply bitwise-identical results, and a changed one does not imply different output. Check operands, data dependences and covered inputs at each site, and confirm numerics with a bitwise output comparison on a GPU.

```bash
mkdir -p base_tree && git archive <base-ref> python | tar -x -C base_tree
python3 -I kcheck.py --package-dir base_tree/python/pkg      --out k/base --loader-module my_plugin.py --expect-nvrtc 13.0
python3 -I kcheck.py --package-dir ./python/pkg              --out k/new  --loader-module my_plugin.py --expect-nvrtc 13.0
python3 -I fcmp.py k/base k/new || { python3 -I opseq.py k/base k/new; python3 -I rcmp.py k/base k/new; }
```
Other options:
- `--package NAME`: import name of the package (default: directory name of `--package-dir`).
- `--jobs N`: threads for `ctx.map` and cuobjdump (default 16).
- `--only label,...`: build only some modules.
- `--programs name,...`: other programs compile as empty stubs (env `KPROG`); give fcmp the same value.
- `--lineinfo`, `--dump-src DIR`.
- `--mock-module triton` (repeatable): replace another heavy dependency that a loader imports at top level with a MagicMock.
- `--nvrtc`: default `$NVRTC_LIB`, then `$CUDA_HOME/lib64/libnvrtc.so*`. `--cuobjdump`: default `$CUOBJDUMP`, then `$CUDA_HOME/bin/cuobjdump`, then PATH.
- `--extra KEY=VALUE` (repeatable): passed through to the plugin.

**Preconditions / limits**
- **The local NVRTC version must equal the NVRTC version your engine runs with** (SASS differs across versions, so a comparison is meaningless otherwise); enforce with `--expect-nvrtc MAJOR.MINOR`. Any cuobjdump version that knows the architecture is fine.
- Covers only compile paths that go through the cuda-python nvrtc API and request a **CUBIN** (a real arch such as `sm_90a`). Kernels via PTX-then-JIT, `torch.utils.cpp_extension` / nvcc or Triton are not recorded.
- Compilation is CPU- and memory-heavy (dozens of large programs take tens of seconds and hundreds of MB). On a shared login host, run one at a time (e.g. serialize with `flock`).

**Adapting to your loader (plugin interface)**: `--loader-module FILE.py`; template in `loader_plugin_example.py`.
- `build(ctx)` (required): import loaders with `ctx.load("a/b.py")` (= `<pkg>.a.b`) and call the entry points that trigger compilation (a module class's `__init__`, `_compile(key)`, etc.). Wrap each logical module in `if ctx.want("label", "a/b.py"):`; it sets the first key field and skips the module per `--only` or when the file is missing. `ctx.map(fn, items)` compiles variants in parallel. `ctx.device` / `ctx.capability` / `ctx.sm_count` / `ctx.torch` / `ctx.driver` are available (modify `ctx.torch` before `ctx.load` to add stubs).
- `program_key(name, src)` (optional): when several programs share one NVRTC name (e.g. per-shape variants), return `name + "#" + hash` so base and new runs pair correctly.
- If a loader calls an API the stubs lack (e.g. it checks the return value of `driver.cuLaunchKernel`, or calls `nvrtcGetPTX` or `nvrtcGetErrorString`), add it in `kcheck.py`'s `main()` at the three places `nvrtc = types.SimpleNamespace(...)` / `driver = mock.MagicMock()` / `torch = mock.MagicMock()`. This is the only place where the tool itself needs editing.

## 2. pdlcheck.py: is the PDL contract intact?

Under PDL (programmatic dependent launch), a successor kernel reading the predecessor's output before `griddepcontrol.wait` is a data race. ptxas may legally schedule `ld.global.nc` before the wait (`.nc` requires the data to be read-only for the kernel's whole lifetime), so data written by the predecessor must not be read via `.nc` / `__ldg`, and the source alone cannot prove the order (`SKILL.md` §7). Run it whenever you touch a PDL kernel's prologue, its loads, or where it triggers.

What it records per kernel, in SASS program order:
- Number of `ACQBULK` (= wait) and the position of the first one.
- Relative positions of `PREEXIT` (= launch_dependents).
- Reads / bulk copies / atomics of the listed kinds before the first wait (`LDG`/`LD`/`LDGSTS`/`UTMALDG`/`UBLKCP`/`UTMAPF`/`ATOM`/`ATOMG`/`RED`/`REDG`/`LDGDEPBAR`, as "read kinds" with registers and addresses erased; stores are not listed).
- An **exit-aware** version: when the instruction after an `ACQBULK` is an unconditional `EXIT` (`ACQBULK → EXIT`), that wait only guards an early-exit path, and reads after it can still precede the main path's wait.

Compared against a baseline (an earlier reviewed `pdl_sig.json`), these FAIL unless registered in the `--reviewed` JSON (each with a reason):
- The signature changed (wait present?, read kinds before the wait, read count before the wait, early trigger?).
- The exit-aware count differs from the program-order count.
- A new kernel has no wait, or has a listed access kind before its first wait.

The first-wait position and the relative trigger position are recorded but not compared. A label `name[VAR]` is compared with the baseline's `name` (the case of one program compiled per `#define` value).

```bash
# plugin mode: take sources from the source tree the way the engine builds them, compile with NVRTC
python3 -I pdlcheck.py --tree ./python --out pdl/new --loader-module my_plugin.py --expect-nvrtc 13.0 \
    --baseline pdl/base/pdl_sig.json --reviewed pdl_reviewed.json
# no-plugin mode: analyze a kcheck.py output directory directly
python3 -I pdlcheck.py --cubins k/new --out pdl/new --baseline pdl/base/pdl_sig.json
```
Plugin interface:
- `pdl_sources(ctx)` yields `(label, program_name, source, nvrtc_options)`.
- Optional `pdl_required(ctx)` returns the `label:kernel` names the host looks up (missing from the cubin → FAIL).
- Helpers: `ctx.const(path, NAME)` (literal_eval of a module constant, no import); `ctx.expand_includes(src, *dirs)`; `ctx.exec_defs(path, names, ns)` (executes the loader's top-level constants and the named def/class with the stubs you provide, so the loader's own source-assembly logic runs; this guarantees you compile exactly the source the engine compiles and also collects the kernel names the host looks up).
- `--reviewed` format: see `pdlcheck.py --help`.

Limits:
- Opcode names follow sm_90 SASS. It analyzes instruction order within a single kernel only and **does not know whether the launcher actually sets the PDL attribute**: "reads before wait" is harmless for a kernel launched normally, so such findings need human review and registration in the reviewed file.
- The scan follows program order and can miss early reads inside branches; inspect suspicious spots by hand.
- It cannot see cross-kernel facts: whether an intended prefetch really ended up before the wait is visible (read kinds before the first ACQBULK), but whether reading older data before the wait is safe depends on every predecessor variant waiting before it triggers (`SKILL.md` §7.4).
- Plugin mode has the same precondition as kcheck (matching NVRTC version).

## 3. sasscmp.py: per-kernel SASS comparison of two cubin directories
Runs `cuobjdump -sass` on every same-named `*.cubin` on both sides, drops instruction addresses and encoding comments, and compares per function. Prints identical / changed / missing / new counts and changed function names per cubin, and a final line `SASSCMP identical=… changed=… missing=… new=…`. Suits cubins from pdlcheck plugin mode (stable file names); kcheck directories, whose cubin names are hashes of the key, also pair up. Does not compare resource usage (use fcmp / rcmp for that).
```bash
python3 -I sasscmp.py pdl/base pdl/new
```

## 4. loader_plugin_example.py: plugin template
Not a CLI. A commented example of `build` / `program_key` (for kcheck) and `pdl_sources` / `pdl_required` (for pdlcheck) for a hypothetical package `mypkg` whose kernels are CUDA source strings compiled at runtime with NVRTC through cuda-python. Copy it, replace the module paths and entry points with your project's, and pass it as `--loader-module`. One plugin file can serve both tools.
