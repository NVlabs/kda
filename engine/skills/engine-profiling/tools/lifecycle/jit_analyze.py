# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Lifecycle audit of one cold launch: merge the CUPTI log (jitprobe.c), the Python hook log (sitecustomize.py) and an
# optional host process poll (ps.log) and list every compile / load / capture / allocation event. Everything at or after
# "up" (engine fired up, its own warm-up done) is an inference-phase event and is listed one by one with its window,
# kernel, ranks, duration and (for Triton) the specialization key and call site.
# Grouping is per window: a kernel that compiles again in a later window is a separate row, so the cold-vs-warm
# distinction the report is built to show cannot be folded away by the 5 s merge.
# usage: jit_analyze.py --probe <JITPROBE_DIR> --phases phases.txt --out <dir> [--label L]
# phases.txt (whitespace separated, epoch seconds from the driver script, time.time() clock):
#   boot <t>            launch started
#   up <t>              "fired up" seen in the engine log
#   start <name> <t>    a load window began (e.g. p1c4 = pass 1, concurrency 4); end <name> <t> when it ended
# Window names starting with p1 / p2 are read as cold pass / warm pass of the same window (same seed) and compared.
# ps.log (optional, in the probe dir): lines "<epoch> <pid> <ppid> <etimes> <args>" from a 0.1 s poll of
#   ps -eo pid=,ppid=,etimes=,args= | grep -E 'ptxas|nvcc|cicc|...'
# Writes <out>/summary.md, summary.json, events_after_up.tsv.
import argparse, collections, glob, json, os, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--probe", required=True)
ap.add_argument("--phases", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--label", default="")
a = ap.parse_args()

T_UP, T_BOOT, WIN = None, None, []
starts = {}
for ln in open(a.phases):
    f = ln.split()
    if f[0] == "up": T_UP = float(f[1])
    elif f[0] == "boot": T_BOOT = float(f[1])
    elif f[0] == "start": starts[f[1]] = float(f[2])
    elif f[0] == "end" and f[1] in starts: WIN.append((f[1], starts[f[1]], float(f[2])))
WIN.sort(key=lambda w: w[1])

def phase(t):
    if T_UP is None or t < T_UP: return "boot"
    for n, t0, t1 in WIN:
        if t0 <= t <= t1: return n
    return "gap"

def rel(t):
    p = phase(t)
    for n, t0, t1 in WIN:
        if n == p: return t - t0
    return t - (T_UP or t)

ev = []  # dict(t, pid, src, kind, name, dur_ms, extra)
for fn in glob.glob(os.path.join(a.probe, "py.*.log")):
    for ln in open(fn, errors="replace"):
        try: r = json.loads(ln)
        except Exception: continue
        k = r.get("k")
        if k in ("start", "patched"): continue
        t = (r.get("t0") or r["t"]) / 1e9
        name = r.get("name") or r.get("what") or r.get("fn") or r.get("path") or r.get("mod") or ""
        if k == "spawn": name = " ".join(r.get("argv", [])[:3])[:200]
        ex = {x: r[x] for x in ("key", "cexpr", "attrs", "stack", "argv", "rc", "child", "hash", "warm", "err", "shapes", "first", "cap") if x in r}
        ev.append(dict(t=t, pid=r["pid"], src="py", kind=k, name=str(name), dur_ms=(r.get("dur") or 0) / 1e6, extra=ex))
NAMES = set()
for fn in glob.glob(os.path.join(a.probe, "cupti.*.log")):
    for ln in open(fn, errors="replace"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 7: continue
        t, pid, tid, kind, name, dur, extra = f[:7]
        if kind in ("FIRST", "SLOW"):
            api, _, sym = name.partition(":")
            NAMES.add(sym)
            ex = {"api": api, "f": extra}
            name = sym
        else:
            ex = {"x": extra}
        ev.append(dict(t=int(t) / 1e9, pid=int(pid), src="cupti", kind=kind, name=name, dur_ms=int(dur) / 1e6, extra=ex))
seen_pid = {}
for fn in glob.glob(os.path.join(a.probe, "ps.log")):
    for ln in open(fn, errors="replace"):
        f = ln.split(None, 4)
        if len(f) < 5: continue
        try: t, pid = float(f[0]), int(f[1])
        except ValueError: continue
        if pid in seen_pid: seen_pid[pid][1] = t; continue
        seen_pid[pid] = [t, t, f[4].strip()[:200], int(f[2])]
for pid, (t0, t1, args, ppid) in seen_pid.items():
    ev.append(dict(t=t0, pid=pid, src="ps", kind="proc", name=args, dur_ms=(t1 - t0) * 1e3, extra={"ppid": ppid}))
ev.sort(key=lambda e: e["t"])

# demangle
dem = {}
try:
    ns = sorted(n for n in NAMES if n.startswith("_Z"))
    if ns:
        o = subprocess.run(["c++filt"], input="\n".join(ns), capture_output=True, text=True, timeout=60).stdout.split("\n")
        dem = {m: d for m, d in zip(ns, o) if d}
except Exception:
    pass
def short(n, w=150):
    n = dem.get(n, n)
    return n if len(n) <= w else n[:w - 3] + "..."

for e in ev: e["phase"] = phase(e["t"])
boot = [e for e in ev if e["phase"] == "boot"]
post = [e for e in ev if e["phase"] != "boot"]

INTEREST = {"triton_compile", "triton_load", "triton_autotune", "nvrtc", "spawn", "spawn_end", "graph_capture_begin", "graph_capture_end",
            "tvm_ffi_load", "tvm_ffi_build", "cute_compile", "flashinfer_jit", "tilelang_compile", "dynamo_compile", "patch_err",
            "MODLOAD", "API", "FIRST", "SLOW", "proc", "ERR", "INIT", "CTX", "ATTR", "gemm", "SYNC"}

def cat(e):
    k, n = e["kind"], e["name"]
    if k == "API":
        if n.startswith(("cuMemAlloc", "cudaMalloc", "cuMemCreate", "cuMemMap", "cuMemAddressReserve", "cudaHostAlloc", "cuMemHostAlloc", "cudaHostRegister", "cuMemHostRegister", "cuMemPoolCreate", "cudaMemPoolCreate")): return "alloc"
        if n.startswith(("cuIpc", "cudaIpc", "cuMemImport")): return "ipc"
        if "Capture" in n or "Instantiate" in n or "ExecUpdate" in n: return "graph"
        if n.startswith(("cuModuleGetFunction", "cuLibraryGetKernel", "cuKernelGetFunction")): return "getfunc"
        return "modload_api"
    return {"ATTR": "attr", "gemm": "gemm", "SYNC": "sync", "MODLOAD": "modload", "FIRST": "first_launch", "SLOW": "slow_launch", "proc": "proc", "spawn": "spawn", "spawn_end": "spawn",
            "triton_compile": "triton", "triton_load": "triton", "triton_autotune": "triton", "nvrtc": "nvrtc",
            "graph_capture_begin": "graph", "graph_capture_end": "graph"}.get(k, k)

L = []
w = L.append
w(f"# lifecycle audit {a.label}: inference-phase compile / load / capture / alloc events\n")
w(f"- boot -> up {T_UP - T_BOOT:.0f} s; windows: " + ", ".join(f"{n} {t1 - t0:.0f} s" for n, t0, t1 in WIN))
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.probe, "*.log")))
w(f"- probe files: {len(files)} ({sum(1 for f in files if f.startswith('cupti'))} cupti, {sum(1 for f in files if f.startswith('py.'))} py)")
inits = [e for e in ev if e["kind"] in ("INIT", "ERR")]
w(f"- CUPTI init lines: {len([e for e in inits if e['kind'] == 'INIT'])}, errors: {len([e for e in inits if e['kind'] == 'ERR'])} " + (inits[0]["extra"].get("x", "") if inits else "NO CUPTI"))
perr = [e for e in ev if e["kind"] == "patch_err"]
w(f"- py patch errors: {len(perr)} " + "; ".join(sorted({e['name'] + ':' + str(e['extra'].get('err'))[:80] for e in perr}))[:400])

# boot digest
bc = collections.Counter(cat(e) for e in boot)
tc = [e for e in boot if e["kind"] == "triton_compile"]
w("\n## Boot + warmup (reference)\n")
w("| what | count | total ms | max ms |\n|---|---:|---:|---:|")
for c in sorted(bc):
    es = [e for e in boot if cat(e) == c]
    w(f"| {c} | {len(es)} | {sum(e['dur_ms'] for e in es):.0f} | {max((e['dur_ms'] for e in es), default=0):.1f} |")
w(f"\nTriton kernels compiled in boot (distinct name+key): {len({(e['name'], e['extra'].get('key')) for e in tc})}; names: {len({e['name'] for e in tc})}")

# post-up grouped
w("\n## After up (inference phase): every event, grouped across ranks in the same window (same kind+name within 5 s)\n")
groups = []
for e in post:
    if e["kind"] not in INTEREST: continue
    if e["kind"] == "spawn_end": continue
    key = (e["phase"], e["kind"], e["name"], e["extra"].get("key"), e["extra"].get("api"))
    for g in groups[::-1][:200]:
        if g["key"] == key and e["t"] - g["t1"] < 5:
            g["n"] += 1; g["pids"].add(e["pid"]); g["t1"] = e["t"]; g["dmax"] = max(g["dmax"], e["dur_ms"]); g["dsum"] += e["dur_ms"]
            break
    else:
        groups.append(dict(key=key, kind=e["kind"], cat=cat(e), name=e["name"], phase=e["phase"], rel=rel(e["t"]), t0=e["t"], t1=e["t"], n=1,
                           pids={e["pid"]}, dmax=e["dur_ms"], dsum=e["dur_ms"], ex=e["extra"]))
bycat = collections.Counter(g["cat"] for g in groups)
w("Counts by category (groups): " + (", ".join(f"{c} {n}" for c, n in sorted(bycat.items())) or "NONE"))
w("")
def table(gs, title):
    if not gs: return
    w(f"\n### {title} ({len(gs)})\n")
    w("| phase | +s | cat | kind | ranks | max ms | name | detail |\n|---|---:|---|---|---:|---:|---|---|")
    for g in gs:
        ex = g["ex"]
        det = ""
        if g["kind"] == "triton_compile": det = f"key={str(ex.get('key'))[:260]} stack={' < '.join(ex.get('stack', [])[:3])}"
        elif g["kind"] in ("nvrtc", "cute_compile", "tvm_ffi_load", "tvm_ffi_build", "graph_capture_begin", "flashinfer_jit", "dynamo_compile", "tilelang_compile", "triton_autotune"): det = " < ".join(ex.get("stack", [])[:3])
        elif g["kind"] in ("API", "MODLOAD"): det = str(ex.get("x"))[:300]
        elif g["kind"] in ("FIRST", "SLOW"): det = ex.get("api", "")
        elif g["kind"] == "spawn": det = " ".join(ex.get("argv", []))[:200] + " < " + " < ".join(ex.get("stack", [])[:2])
        elif g["kind"] == "proc": det = f"ppid {ex.get('ppid')}"
        det = det.replace("|", "/")
        w(f"| {g['phase']} | {g['rel']:.1f} | {g['cat']} | {g['kind']} | {len(g['pids'])} | {g['dmax']:.1f} | {short(g['name']).replace('|', '/')} | {det} |")
order = ["triton", "nvrtc", "spawn", "proc", "cute_compile", "tvm_ffi_build", "tvm_ffi_load", "flashinfer_jit", "tilelang_compile", "dynamo_compile",
         "modload", "modload_api", "getfunc", "attr", "graph", "gemm", "sync", "first_launch", "alloc", "ipc"]
for c in order:
    gs = [g for g in groups if g["cat"] == c]
    if c == "first_launch": gs.sort(key=lambda g: -g["dmax"])
    table(gs[:150], c)
other = [g for g in groups if g["cat"] not in order and g["cat"] != "slow_launch"]
table(other[:60], "other")
slow = [g for g in groups if g["cat"] == "slow_launch"]
if slow:
    sc = collections.Counter(); sm = collections.defaultdict(float)
    for g in slow: sc[g["name"]] += g["n"]; sm[g["name"]] = max(sm[g["name"]], g["dmax"])
    w(f"\n### slow launches (> 2 ms launch API, usually queue back-pressure): {sum(sc.values())} events, {len(sc)} kernels\n")
    w("| kernel | count | max ms |\n|---|---:|---:|")
    for n, c in sc.most_common(25): w(f"| {short(n, 120).replace('|', '/')} | {c} | {sm[n]:.1f} |")

# cold (pass 1) vs warm (pass 2, same seed): window durations
cw = {}
for n, t0, t1 in WIN:
    if n[:2] in ("p1", "p2"):
        cw.setdefault(n[2:], {})[n[:2]] = round(t1 - t0, 2)
if cw:
    w("\n## Cold (pass 1) vs warm (pass 2, same seed): window wall s\n")
    w("| window | p1 | p2 | p1 - p2 |\n|---|---:|---:|---:|")
    for k, v in sorted(cw.items()):
        d = round(v["p1"] - v["p2"], 2) if "p1" in v and "p2" in v else ""
        w(f"| {k} | {v.get('p1', '')} | {v.get('p2', '')} | {d} |")
    w("Window wall can hide a cold cost: a slower first-turn TTFT and a faster decode can cancel. Compare per-request TTFT / step times too.")

with open(os.path.join(a.out, "events_after_up.tsv"), "w") as f:
    for e in post:
        if e["kind"] not in INTEREST: continue
        f.write("\t".join([f"{e['t']:.6f}", e["phase"], f"{rel(e['t']):.3f}", str(e["pid"]), e["src"], e["kind"], cat(e), f"{e['dur_ms']:.3f}", short(e["name"], 400), json.dumps(e["extra"], default=str)[:1500]]) + "\n")
open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")
json.dump({"cold_warm": cw, "t_up": T_UP, "boot_s": (T_UP - T_BOOT) if T_UP and T_BOOT else None, "windows": WIN,
           "post_groups_by_cat": dict(bycat), "boot_counts": dict(bc),
           "post_triton": [(g["phase"], round(g["rel"], 2), g["name"], len(g["pids"]), round(g["dmax"], 1)) for g in groups if g["cat"] == "triton"],
           "post_modload": [(g["phase"], round(g["rel"], 2), str(g["ex"].get("x"))[:200], len(g["pids"])) for g in groups if g["cat"] == "modload"],
           "post_first_launch": [(g["phase"], round(g["rel"], 2), short(g["name"], 200), len(g["pids"]), round(g["dmax"], 2)) for g in groups if g["cat"] == "first_launch"][:300],
           "post_graph": [(g["phase"], round(g["rel"], 2), g["kind"], g["name"], len(g["pids"])) for g in groups if g["cat"] == "graph"],
           "post_alloc": [(g["phase"], round(g["rel"], 2), g["name"], str(g["ex"].get("x")), len(g["pids"]), round(g["dmax"], 2)) for g in groups if g["cat"] == "alloc"][:300]},
          open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
print("ok", len(ev), "events,", len(post), "after up,", len(groups), "groups")
