#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""sasscmp.py BASE_DIR NEW_DIR [--cuobjdump PATH] : per-kernel SASS comparison of two directories of cubins (e.g. the
--out dirs of pdlcheck.py, or of kcheck.py whose cubin names are hashes of the program key).

Every *.cubin present in either dir is disassembled with cuobjdump -sass; each function body is normalized
(instruction addresses and encoding comments dropped, whitespace collapsed) and compared by name.
Prints one line per cubin, then 'changed' / 'missing' / 'new' function names, then a summary line:
  SASSCMP identical=<n> changed=<n> missing=<n> new=<n>
Exit 0 when changed == missing == new == 0 (comment-only or truly dead-code edits); 1 otherwise (look at the names).
Resource usage is not compared here (use kcheck.py + fcmp.py / rcmp.py for that).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys


def find_cuobjdump(arg):
    if arg:
        return arg
    if os.environ.get("CUOBJDUMP"):
        return os.environ["CUOBJDUMP"]
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    p = os.path.join(home, "bin", "cuobjdump")
    return p if os.path.exists(p) else (shutil.which("cuobjdump") or "cuobjdump")


def funcs(cuobjdump, cubin):
    out = subprocess.run([cuobjdump, "-sass", cubin], capture_output=True, text=True, check=True).stdout
    res, name, body = {}, None, []
    for line in out.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            if name:
                res[name] = "\n".join(body)
            name, body = m.group(1), []
            continue
        if name is None:
            continue
        line = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line)  # instruction address
        line = re.sub(r"/\* 0x[0-9a-f]+ \*/", "", line)  # encoding words
        line = re.sub(r"\s+", " ", line).strip()
        if line:
            body.append(line)
    if name:
        res[name] = "\n".join(body)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--cuobjdump", help="cuobjdump path (default: $CUOBJDUMP, $CUDA_HOME/bin/cuobjdump, PATH)")
    x = ap.parse_args()
    cuobj = find_cuobjdump(x.cuobjdump)
    a, b = x.base, x.new
    mods = sorted({f for d in (a, b) for f in os.listdir(d) if f.endswith(".cubin")})
    tot = {"identical": 0, "changed": 0, "missing": 0, "new": 0}
    lists = {"changed": [], "missing": [], "new": []}
    for m in mods:
        fa = funcs(cuobj, os.path.join(a, m)) if os.path.exists(os.path.join(a, m)) else {}
        fb = funcs(cuobj, os.path.join(b, m)) if os.path.exists(os.path.join(b, m)) else {}
        c = {"identical": 0, "changed": 0, "missing": 0, "new": 0}
        for n in sorted(set(fa) | set(fb)):
            k = "new" if n not in fa else "missing" if n not in fb else "identical" if fa[n] == fb[n] else "changed"
            c[k] += 1
            if k != "identical":
                lists[k].append(f"{m}:{n}")
        for k in tot:
            tot[k] += c[k]
        print(f"{m}: " + " ".join(f"{k}={v}" for k, v in c.items()))
    for k, v in lists.items():
        for n in v:
            print(f"{k} {n}")
    print("SASSCMP " + " ".join(f"{k}={v}" for k, v in tot.items()))
    return 0 if tot["changed"] == tot["missing"] == tot["new"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
