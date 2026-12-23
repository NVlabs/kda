#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fcmp.py BASE_DIR NEW_DIR [--only label,...] [--programs name,...] : per-function SASS + resource comparison of two
kcheck.py output dirs.

Programs are matched by key (label|program|name-expressions|options); within a program every kernel is compared by
name (SASS body and its own resource-usage line). Prints MISSING-PROGRAM / NEW-PROGRAM / MISSING / NEW / DIFF lines
(capped at 40; "(res)" marks a resource-only difference) and a summary: "FUNCS-IDENTICAL (n functions)" or
"n functions identical, m differences". Exit 1 on any difference.
--programs (or env KPROG) must match the value kcheck.py was run with, so skipped programs are not reported missing.
"""
import argparse
import os
import re
import sys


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
        funcs = {}
        parts = re.split(r"\n\t\tFunction : (\S+)\n", rest)
        for i in range(1, len(parts), 2):
            funcs[parts[i]] = (res.get(parts[i]), parts[i + 1].strip())
        out.setdefault(key, {}).update(funcs)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--only", help="comma-separated labels (first key field) to compare")
    ap.add_argument("--programs", default=os.environ.get("KPROG"), help="program names kcheck was restricted to")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    kprog = set(a.programs.split(",")) if a.programs else None
    A, B = load(a.base, only), load(a.new, only)
    bad = same = 0
    lines = []
    for k in sorted(set(A) | set(B)):
        if k not in B:
            if not kprog or k.split("|")[1].split("#")[0] in kprog:
                lines.append(f"MISSING-PROGRAM {k[:120]}")
                bad += 1
            continue
        if k not in A:
            lines.append(f"NEW-PROGRAM {k[:120]}")
            bad += 1
            continue
        fa, fb = A[k], B[k]
        for fn in sorted(set(fa) | set(fb)):
            if fn not in fb:
                lines.append(f"MISSING {k.split('|')[1]} {fn}")
                bad += 1
            elif fn not in fa:
                lines.append(f"NEW {k.split('|')[1]} {fn}")
                bad += 1
            elif fa[fn] != fb[fn]:
                lines.append(f"DIFF {k.split('|')[1]} {fn} {'(res)' if fa[fn][1] == fb[fn][1] else ''}".rstrip())
                bad += 1
            else:
                same += 1
    for l in lines[:40]:
        print(l)
    print(f"{same} functions identical, {bad} differences" if bad else f"FUNCS-IDENTICAL ({same} functions)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
