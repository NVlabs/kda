#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""opseq.py BASE_DIR NEW_DIR [--programs name,...] : classify each changed kernel of two kcheck.py output dirs by how far
its SASS moved.

  RENAME  : same instruction sequence once register / predicate / barrier numbers and the hex targets of branch-type
            instructions (BRA, BSSY, CALL, ...) are erased -- register allocation and code-size shifts only.
            Immediates and constant-bank offsets are NOT erased, so a changed data constant is never RENAME.
  OPSEQ   : same opcode sequence, operands differ beyond that (immediates, constant offsets, addressing)
  OPMULTI : same opcode multiset, different order (the schedule moved)
  OPS     : opcode multiset changed (prints the delta, top 12)
Each line also shows instruction count, REG / STACK and LDL / STL counts of both sides; ONLY-IN lines list functions
present on one side. Identical functions print nothing.
These classes are review hints, not a proof of unchanged behavior: even RENAME needs a look at the changed lines, and
OPSEQ / OPMULTI / OPS need the operands, data dependences and covered inputs checked (rcmp.py's FP-mix is a hint too);
confirm numerics on a GPU with a bitwise output comparison.
"""
import argparse
import collections
import os
import re

INS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+([^;]*);")


def load(d, progs):
    out = {}
    for f in os.listdir(d):
        if not f.endswith(".sass"):
            continue
        t = open(os.path.join(d, f)).read()
        key, rest = t.split("\n", 1)
        prog = key.split("|")[1]
        if progs and prog not in progs:
            continue
        res = dict(re.findall(r" Function (\S+):\n  ([^\n]*)\n", rest))
        parts = re.split(r"\n\t\tFunction : (\S+)\n", rest)
        for i in range(1, len(parts), 2):
            ins = [m.group(1).strip() for m in INS.finditer(parts[i + 1])]
            out[(prog, parts[i])] = (res.get(parts[i], ""), ins)
    return out


# instructions whose hex operand is a code address (shifts with code size); everything else keeps its constants
BRANCH = {"BRA", "BRX", "JMP", "JMX", "CALL", "RET", "BSSY", "SSY", "PBK", "PCNT", "BPT", "WARPSYNC"}


def ren(s):
    branch = op(s).split(".")[0] in BRANCH
    s = re.sub(r"\bU?R\d+\b", "R", s)
    s = re.sub(r"\bU?P\d\b", "P", s)
    s = re.sub(r"\bB\d+\b", "B", s)
    s = re.sub(r"\bSB\d\b", "SB", s)
    if branch:
        s = re.sub(r"0x[0-9a-f]+", "X", s)  # branch targets shift with code size
    return s


def op(s):
    s = re.sub(r"^@!?U?P\w+\s+", "", s)
    return s.split()[0] if s else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--programs", help="comma-separated program names (second key field) to compare")
    a = ap.parse_args()
    progs = set(a.programs.split(",")) if a.programs else None
    A, B = load(a.base, progs), load(a.new, progs)
    for k in sorted(set(A) | set(B)):
        if k not in A or k not in B:
            print("ONLY-IN", "base" if k in A else "new", k)
            continue
        (ra, ia), (rb, ib) = A[k], B[k]
        if ia == ib and ra == rb:
            continue
        kv = lambda r: " ".join(x for x in r.split() if x.split(":")[0] in ("REG", "STACK"))
        ldst = lambda ins: (sum(op(x).startswith("LDL") for x in ins), sum(op(x).startswith("STL") for x in ins))
        if [ren(x) for x in ia] == [ren(x) for x in ib]:
            cls = "RENAME"
        elif [op(x) for x in ia] == [op(x) for x in ib]:
            cls = "OPSEQ"
        elif collections.Counter(op(x) for x in ia) == collections.Counter(op(x) for x in ib):
            cls = "OPMULTI"
        else:
            ca, cb = collections.Counter(op(x) for x in ia), collections.Counter(op(x) for x in ib)
            d = sorted(((cb[o] - ca[o], o) for o in set(ca) | set(cb) if cb[o] != ca[o]), key=lambda t: -abs(t[0]))[:12]
            cls = "OPS " + " ".join(f"{o}:{v:+d}" for v, o in d)
        print(f"{k[0]} {k[1]}: {cls} | n {len(ia)}->{len(ib)} | {kv(ra)} -> {kv(rb)} | LDL/STL {ldst(ia)} -> {ldst(ib)}")


if __name__ == "__main__":
    main()
