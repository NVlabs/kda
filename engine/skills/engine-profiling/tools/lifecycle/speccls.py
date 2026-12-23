# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# speccls.py <probe dir> [<t_up epoch>]: per Triton kernel compiled before up, the specialization classes each runtime
# (non-constexpr) parameter was seen with across its compiled variants. A parameter seen in one class only ('D' = int
# divisible by 16 / pointer 16-B aligned, '' = neither, '1' = value 1 folded to a constexpr) is where a new length could
# make a new variant. Measurement only. Input: the sitecustomize.py py.*.log files of a launch; <t_up> = epoch of
# "fired up" (only compiles before it count as the startup set).
import ast, glob, json, sys
d = sys.argv[1]; up = float(sys.argv[2]) * 1e9 if len(sys.argv) > 2 else 9e30
K = {}
for f in glob.glob(d + "/py.*.log"):
    for ln in open(f, errors="replace"):
        if '"triton_compile"' not in ln: continue
        try: r = json.loads(ln)
        except Exception: continue
        if (r.get("t0") or r["t"]) >= up: continue
        k = (r.get("mod", ""), r["name"])
        e = K.setdefault(k, {"keys": set(), "sig": r.get("sig"), "stack": r.get("stack", [])[:2], "cex": set()})
        e["keys"].add(r["key"])
def parse(key):
    try: return ast.literal_eval(key[: key.rfind("]") + 1])
    except Exception: return None
rows = []
for (mod, name), e in sorted(K.items()):
    try: names = list(ast.literal_eval(e["sig"]).keys())
    except Exception: names = []
    sigt = ast.literal_eval(e["sig"]) if e["sig"] else {}
    cls = {}
    for key in e["keys"]:
        p = parse(key)
        if not p: continue
        for i, item in enumerate(p):
            n = names[i] if i < len(names) else str(i)
            ty, tag = item[0], item[1]
            decl = sigt.get(n, "")
            if decl == "constexpr": continue          # a real constexpr parameter
            if ty == "constexpr": c = "1" if tag == 1 else f"={tag}"   # runtime int folded (value 1) or None
            else: c = tag or "-"
            cls.setdefault(n, (decl, set()))[1].add(c)
    single = {n: (decl, sorted(c)) for n, (decl, c) in cls.items() if len(c) == 1}
    rows.append((mod, name, len(e["keys"]), single, e["stack"]))
for mod, name, nv, single, st in rows:
    ints = {n: v for n, v in single.items() if not v[0].startswith("*")}
    ptrs = {n: v for n, v in single.items() if v[0].startswith("*")}
    print(f"## {mod}.{name}  variants={nv}  site={' < '.join(st)}")
    if ints: print("   int one-class: " + ", ".join(f"{n}:{v[0]}[{'/'.join(v[1])}]" for n, v in ints.items()))
    np = [n for n, v in ptrs.items() if v[1] == ["D"]]
    nu = [n for n, v in ptrs.items() if v[1] != ["D"]]
    if nu: print("   ptr one-class not aligned: " + ", ".join(f"{n}{ptrs[n][1]}" for n in nu))
    print(f"   ptr always aligned: {len(np)}")
print("\n# combos of the varying runtime parameters (kernels with > 1 variant)")
for (mod, name), e in sorted(K.items()):
    if len(e["keys"]) < 2: continue
    try: sigt = ast.literal_eval(e["sig"]); names = list(sigt.keys())
    except Exception: continue
    tups = []
    for key in e["keys"]:
        p = parse(key)
        if not p: continue
        t = {}
        for i, item in enumerate(p):
            n = names[i] if i < len(names) else str(i)
            if sigt.get(n) == "constexpr": t[n] = f"C{item[1]}"; continue
            t[n] = ("1" if item[1] == 1 else f"={item[1]}") if item[0] == "constexpr" else (item[1] or "-")
        tups.append(t)
    var = [n for n in names if len({t.get(n) for t in tups}) > 1]
    print(f"## {name}: varying {var}")
    for t in sorted(tups, key=lambda t: [str(t.get(n)) for n in var]): print("   " + " ".join(f"{n}={t.get(n)}" for n in var))
