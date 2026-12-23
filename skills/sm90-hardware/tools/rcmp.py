#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""rcmp.py BASE_DIR NEW_DIR [--only label,...] : resource / instruction-mix comparison of two kcheck.py output dirs, for
kernels whose SASS changed.

Per changed function: REG, STACK, instruction count, LDL / STL (spill traffic), and whether the multiset of
floating-point arithmetic opcodes (FFMA / FADD / FMUL / HMMA / HGMMA / MUFU / F2F* / FMNMX / ...) is unchanged. This
is a review hint only: an unchanged FP multiset does not prove bitwise-equal numerics (operands, order and data flow
can still differ), and a changed one does not prove different output; confirm on a GPU with a bitwise comparison.
Prints CHANGED (with the flags) or same-res per changed function and a summary. Exit 1 if any REG/STACK, spill or
FP-mix change.
"""
import argparse
import collections
import os
import re
import sys

FP = re.compile(r"^(FFMA|FADD|FMUL|FMNMX|FSET|FSEL|HMMA|HGMMA|HFMA2|HADD2|HMUL2|MUFU|F2F|F2FP|I2F|F2I|FCHK|FRND|DADD|"
                r"DFMA|DMUL|FSWZADD)")


def load(d, only):
    out = {}
    for f in os.listdir(d):
        if not f.endswith(".sass"):
            continue
        t = open(os.path.join(d, f)).read()
        key, rest = t.split("\n", 1)
        if only and key.split("|")[0] not in only:
            continue
        res = dict(re.findall(r" Function (\S+):\n  ([^\n]*)\n", rest))
        parts = re.split(r"\n\t\tFunction : (\S+)\n", rest)
        for i in range(1, len(parts), 2):
            out[(key.split("|")[1], parts[i])] = (res.get(parts[i], ""), parts[i + 1])
    return out


def stats(r, body):
    ops = collections.Counter()
    for m in re.finditer(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)((?:\.[A-Z0-9_]+)*)", body):
        ops[m.group(1) + m.group(2)] += 1
    kv = dict(x.split(":", 1) for x in r.split() if ":" in x)
    fp = collections.Counter({k: v for k, v in ops.items() if FP.match(k)})
    ldl = sum(v for k, v in ops.items() if k.startswith("LDL"))
    stl = sum(v for k, v in ops.items() if k.startswith("STL"))
    return dict(reg=kv.get("REG"), stack=kv.get("STACK"), n=sum(ops.values()), ldl=ldl, stl=stl, fp=fp, ops=ops)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--only", help="comma-separated labels (first key field) to compare")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    A, B = load(a.base, only), load(a.new, only)
    bad = nsame = 0
    for k in sorted(set(A) | set(B)):
        if k not in A or k not in B:
            print("ONLY-IN", "base" if k in A else "new", k)
            continue
        if A[k] == B[k]:
            nsame += 1
            continue
        x, y = stats(*A[k]), stats(*B[k])
        flags = []
        if (x["reg"], x["stack"]) != (y["reg"], y["stack"]):
            flags.append(f"REG {x['reg']}->{y['reg']} STACK {x['stack']}->{y['stack']}")
        if (x["ldl"], x["stl"]) != (y["ldl"], y["stl"]):
            flags.append(f"LDL {x['ldl']}->{y['ldl']} STL {x['stl']}->{y['stl']}")
        if x["fp"] != y["fp"]:
            d = {o: y["fp"][o] - x["fp"][o] for o in set(x["fp"]) | set(y["fp"]) if y["fp"][o] != x["fp"][o]}
            flags.append("FP-MIX " + " ".join(f"{o}:{v:+d}" for o, v in sorted(d.items())))
        if flags:
            bad += 1
        print(f"{'CHANGED' if flags else 'same-res'} {k[0]} {k[1]} instr {x['n']}->{y['n']} ({y['n'] - x['n']:+d})"
              + ("  " + "; ".join(flags) if flags else ""))
    print(f"{nsame} identical; {bad} with stack / spill / FP-mix changes")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
