# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Outer check of one cold-start audit run, so that a broken sample cannot read as "0 events" (measurement only).
# usage: jit_validate.py --out <run dir> --label <label> --results <client results dir> [--probe <probe dir>]
#                        [--engine-log srv.log] [--ready-pattern "fired up"] [--tp 8] [--kl-ref <hash>]
#                        [--expect-segs 'p1 p2'] [--no-results]
#   --results is required unless --no-results is given on purpose (then the run is not checked for client output).
#   --probe defaults to <out>/probe_logs.tgz (read in place) or <out>/probe. Writes <out>/validate.json, prints VALID /
#   INVALID with every failed check, exit 1 when INVALID.
# "up" below = the time the engine reported ready (the `up` line of phases.txt). --ready-pattern is the text of the
# engine's ready log line (default "fired up": SGLang logs "The server is fired up and ready to roll!").
# Checks (each one must pass):
#   files      summary.json / phases.txt / events_after_up.tsv exist; probe build OK (build.txt has BUILD_OK, if present);
#              analyze finished (analyze.log has "ok <n> events")
#   engine     every srv_*.log[.gz] of the run is read (a TP run writes one log per rank): the ready pattern in at
#              least one of them, 0 Traceback in any of them. No discoverable log fails the check instead of reading
#              as clean; --engine-log narrows the group to that one file on purpose. Logs are decoded as UTF-8
#              (not the machine locale: on a GBK machine a non-ASCII byte before "Traceback" eats the T).
#   windows    boot / up stamps; every client_start has its client_end; every client segment produced >= 1 load window;
#              with --expect-segs, the segments run = the segments meant (catches a wrong profile)
#   results    --results given (or --no-results); every segment's <label>_<seg>.json exists and parses; if it has request records
#              ("records" or "reps": [{"records"}]) there is >= 1 and none has n_out == 0
#   probe      --tp CUDA contexts (TP ranks); no CUPTI log has an ERR row (jitprobe.c writes ERR when its CUPTI subscription
#              fails at init); each context pid: a py log with the Triton + torch + CUDA-graph hooks patched, and >= 1
#              CUPTI event after up (its probe was alive in the inference phase); 0 py patch errors
#   kl         if <out>/kl.log exists: a "kl_md5 <hash>" line (equal to --kl-ref when given)
# Run jit_negctl.sh on a VALID run once per change of this script: every broken copy must come out INVALID.
# Narrower than the original environment-bound version: it does not check that every concurrency level has all its runs, a
# fixed output length, a "Warmup ended" line, or which concurrency ran in which window; pass --expect-segs and read the
# client JSON yourself if those matter.
import argparse, glob, gzip, io, json, os, re, sys, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--label", required=True); ap.add_argument("--results", default="")
ap.add_argument("--engine-log", "--server-log", dest="engine_log", default="")
ap.add_argument("--ready-pattern", default="fired up", help="text of the engine's ready log line")
ap.add_argument("--probe", default=""); ap.add_argument("--kl-ref", default=""); ap.add_argument("--tp", type=int, default=8)
ap.add_argument("--no-results", action="store_true", help="skip the client-output checks on purpose")
ap.add_argument("--expect-segs", default="", help="space-separated client segments the run meant to run (e.g. 'p1 p2'); must equal the ones it ran")
a = ap.parse_args()
if not a.ready_pattern.strip():
    ap.error("--ready-pattern must not be empty")
C = []
def chk(group, name, ok, detail=""):
    C.append({"group": group, "check": name, "ok": bool(ok), "detail": str(detail)[:300]})
def rd(p):
    try: return open(p, errors="replace").read()
    except OSError: return None

# files
S = None
try: S = json.load(open(os.path.join(a.out, "summary.json")))
except Exception as e: chk("files", "summary.json", False, e)
else: chk("files", "summary.json", True)
ph = rd(os.path.join(a.out, "phases.txt")); chk("files", "phases.txt", ph is not None)
chk("files", "events_after_up.tsv", os.path.exists(os.path.join(a.out, "events_after_up.tsv")))
b = rd(os.path.join(a.out, "build.txt"))
if b is not None: chk("files", "probe build", "BUILD_OK" in b)
an = rd(os.path.join(a.out, "analyze.log")) or ""; chk("files", "analyze finished", re.search(r"^ok \d+ events", an, re.M), an.strip()[-120:])

# engine log
# a TP run writes one srv_*.log per rank: one file cannot stand for the run, so read them all
sl = [a.engine_log] if a.engine_log else sorted(set(
    glob.glob(os.path.join(a.out, "srv_*.log.gz")) + glob.glob(os.path.join(a.out, "srv_*.log"))))
txt, tbg, unread = "", [], []
for f in sl:
    try:
        with (gzip.open(f, "rt", encoding="utf-8", errors="replace") if f.endswith(".gz")
              else open(f, encoding="utf-8", errors="replace")) as fh:
            t = fh.read()
    except OSError:
        t = ""
        unread.append(os.path.basename(f))
    txt += t
    if "Traceback" in t:
        tbg.append(os.path.basename(f))
chk("engine", "engine log", sl and not unread,
    f"{len(sl)} logs {[os.path.basename(f) for f in sl][:6]}" + (f", unreadable {unread}" if unread else ""))
chk("engine", "ready line", a.ready_pattern in txt, a.ready_pattern)
ntb = txt.count("Traceback")
chk("engine", "0 Traceback", not tbg, f"{ntb} Traceback in {tbg}" if tbg else f"0 Traceback in {len(sl)} logs")

# windows
T = {"boot": None, "up": None}; cs, ce, win = {}, {}, {}
for ln in (ph or "").splitlines():
    f = ln.split()
    if not f: continue
    if f[0] in T: T[f[0]] = float(f[1])
    elif f[0] == "client_start": cs[f[1]] = float(f[2])
    elif f[0] == "client_end": ce[f[1]] = float(f[2])
    elif f[0] == "start": win[f[1]] = [float(f[2]), None]
    elif f[0] == "end" and f[1] in win: win[f[1]][1] = float(f[2])
chk("windows", "boot and up", T["boot"] and T["up"] and T["up"] > T["boot"], T)
chk("windows", "client segments", cs and set(cs) == set(ce), f"start {sorted(cs)} end {sorted(ce)}")
if a.expect_segs: chk("windows", "segments = intended", set(cs) == set(a.expect_segs.split()), f"ran {sorted(cs)} meant {a.expect_segs}")
for seg in sorted(cs):
    ws = [w for w in win if w.startswith(seg) and win[w][1] is not None and win[w][1] >= win[w][0]]
    chk("windows", f"{seg} load windows", ws, ws)
if S: chk("windows", "summary windows = phases windows", sorted(w[0] for w in S.get("windows", [])) == sorted(w for w in win if win[w][1] is not None))

# results
chk("results", "--results given", a.results or a.no_results, "pass --results <dir> (or --no-results on purpose)")
for seg in (sorted(cs) if a.results else []):
    p = os.path.join(a.results, f"{a.label}_{seg}.json")
    try: d = json.load(open(p))
    except Exception as e:
        chk("results", f"{seg} client JSON", False, f"{p}: {e}"); continue
    chk("results", f"{seg} client JSON", True)
    if isinstance(d, dict) and ("records" in d or "reps" in d):
        recs = list(d.get("records", [])) + [x for r in d.get("reps", []) for x in r.get("records", [])]
        bad = [x for x in recs if "n_out" in x and not x.get("n_out")]
        chk("results", f"{seg} requests with output", recs and not bad, f"n={len(recs)} no_output={len(bad)}")

# probe coverage
files = {}
pd = a.probe or (os.path.join(a.out, "probe") if os.path.isdir(os.path.join(a.out, "probe")) else os.path.join(a.out, "probe_logs.tgz"))
if os.path.isdir(pd):
    for f in glob.glob(os.path.join(pd, "*.log")): files[os.path.basename(f)] = lambda f=f: open(f, errors="replace")
elif os.path.exists(pd):
    tf = tarfile.open(pd)
    for m in tf.getmembers():
        if m.isfile() and m.name.endswith(".log"):
            files[os.path.basename(m.name)] = lambda m=m: io.TextIOWrapper(tf.extractfile(m), errors="replace")
chk("probe", "probe logs readable", files, pd)
ctx, init_err, alive = [], [], {}
up_ns = (T["up"] or 0) * 1e9
for n, op in files.items():
    if not n.startswith("cupti."): continue
    pid = int(n.split(".")[1]); last = 0; has_ctx = False
    for ln in op():
        f = ln.split("\t")
        if len(f) < 7: continue
        if f[3] == "CTX": has_ctx = True
        if f[3] == "ERR": init_err.append(pid)  # jitprobe.c: cuptiSubscribe failed in InitializeInjection
        try: last = max(last, int(f[0]))
        except ValueError: pass
    if has_ctx: ctx.append(pid); alive[pid] = last >= up_ns
chk("probe", f"{a.tp} CUDA contexts", len(ctx) == a.tp, sorted(ctx))
chk("probe", "no CUPTI probe init error (ERR rows)", not init_err, sorted(set(init_err)))
chk("probe", "every context pid has CUPTI events after up", ctx and all(alive.values()), {p: v for p, v in alive.items() if not v})
need = {"triton.runtime.jit", "triton.compiler.compiler", "torch.cuda.graphs", "torch"}
perr = 0
for pid in ctx:
    op = files.get(f"py.{pid}.log"); mods = set()
    if op:
        for ln in op():
            if '"patched"' in ln:
                try: mods.add(json.loads(ln).get("mod"))
                except Exception: pass
            elif '"patch_err"' in ln: perr += 1
    chk("probe", f"pid {pid} py hooks", need <= mods, sorted(need - mods))
chk("probe", "0 py patch errors", perr == 0 and "py patch errors: 0" in (rd(os.path.join(a.out, "summary.md")) or ""), perr)

# kl
kl = rd(os.path.join(a.out, "kl.log"))
if kl is not None:
    m = re.search(r"kl_md5 (\w+)", kl)
    chk("kl", "kl_md5", m, kl.strip()[-120:])
    if m and a.kl_ref: chk("kl", f"kl_md5 = {a.kl_ref}", m.group(1) == a.kl_ref, m.group(1))

ok = all(c["ok"] for c in C)
json.dump({"label": a.label, "valid": ok, "checks": C}, open(os.path.join(a.out, "validate.json"), "w"), indent=1)
for c in C:
    if not c["ok"]: print(f"FAIL [{c['group']}] {c['check']}: {c['detail']}")
print(f"{'VALID' if ok else 'INVALID'} {a.label}: {sum(c['ok'] for c in C)}/{len(C)} checks pass")
sys.exit(0 if ok else 1)
