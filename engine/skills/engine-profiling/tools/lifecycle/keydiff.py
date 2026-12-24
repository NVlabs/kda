# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# keydiff.py <probe dir> <t_up epoch> [<phases.txt>]: for every Triton compile after up, show which parameters differ
# from the closest variant of the same kernel compiled before up (boot / warmup). Measurement only.
# <probe dir> = JITPROBE_DIR with sitecustomize.py's py.*.log; <phases.txt> as in jit_analyze.py (window names for the output).
# One block per (kernel, key) variant: ranks = the distinct ranks that compiled it, compiles = how many times it
# was compiled after up, and windows = which load windows those compiles fell in (needs <phases.txt>), so a variant
# that recompiles in a later pass cannot read as wider rank coverage.
import ast, glob, json, sys
d, up = sys.argv[1], float(sys.argv[2]) * 1e9
win = []
if len(sys.argv) > 3:
    st = {}
    for ln in open(sys.argv[3]):
        f = ln.split()
        if f[0] == "start": st[f[1]] = float(f[2]) * 1e9
        if f[0] == "end": win.append((f[1], st[f[1]], float(f[2]) * 1e9))
def ph(t):
    for n, a, b in win:
        if a <= t <= b: return f"{n}+{(t - a) / 1e9:.1f}s"
    return f"up+{(t - up) / 1e9:.1f}s"
def parse(k):
    s = k[: k.rfind("]") + 1]
    try: return ast.literal_eval(s)
    except Exception: return None
boot, post = {}, []
for f in glob.glob(d + "/py.*.log"):
    for ln in open(f):
        try: r = json.loads(ln)
        except Exception: continue
        if r["k"] != "triton_compile": continue
        t = r.get("t0") or r["t"]
        if t < up: boot.setdefault(r["name"], set()).add(r["key"])
        else: post.append((t, r))
post.sort(key=lambda x: x[0])
done = set()
for t, r in post:
    if (r["name"], r["key"]) in done: continue
    done.add((r["name"], r["key"]))
    k = parse(r["key"])
    cands = [parse(b) for b in boot.get(r["name"], ())]
    cands = [c for c in cands if c is not None and len(c) == len(k)] if k else []
    same = [x for _, x in post if x["name"] == r["name"] and x["key"] == r["key"]]
    wins = ",".join(sorted({ph(x["t"]).split("+")[0] for x in same}))
    print(f"\n## {ph(t)}  {r['name']}  {r['dur'] / 1e6:.0f} ms  ranks={len({x['pid'] for x in same})} "
          f"compiles={len(same)} windows={wins}  boot variants={len(boot.get(r['name'], ()))}")
    print("   at:", " < ".join(r["stack"][:4]))
    if not cands:
        print("   no boot variant with the same arity -> first ever use in this process" if r["name"] not in boot else "   boot variants differ in arity / structure:")
        if r["name"] in boot:
            for b in sorted(boot[r["name"]])[:3]: print("     boot:", b[:300])
        print("     new :", r["key"][:400])
        continue
    best = min(cands, key=lambda c: sum(a != b for a, b in zip(c, k)))
    diffs = [(i, b, a) for i, (b, a) in enumerate(zip(best, k)) if a != b]
    print(f"   differs from closest boot variant in {len(diffs)} arg(s):")
    for i, b, a in diffs: print(f"     arg#{i}: boot {b} -> now {a}")
