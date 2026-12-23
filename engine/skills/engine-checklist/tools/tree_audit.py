#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tree_audit.py <records.jsonl|dir of *.jsonl> [--tie lowest|highest] [--show 10]: offline audit of speculative tree-verify steps.

Record what the verify forward ACTUALLY received (the buffers handed to attention / accept, not the tree builder's return
value), one JSON line per (step, request row):
  {"step": int, "rid": any, "tok": [N], "parent": [N], "depth": [N], "anc": [N],  # anc = ancestor bitmask incl. self
   "pred": [N],             # target argmax per node, from the verify logits
   "commit_len": int,       # tokens committed this step (accepted drafts + 1 bonus)
   "out": [...]}            # committed tokens (at least commit_len)
Node 0 is the root (the last committed token); N is the tree size, taken from each record.

Checks per row:
  A  tree self-consistency: parent[0] = -1, depth[0] = 0, anc[0] = 1; for j >= 1: 0 <= parent[j] < j,
     depth[j] = depth[parent[j]] + 1, anc[j] = anc[parent[j]] | 1 << j  (no node can see a non-ancestor)
  B  the commit equals the greedy walk over pred on this tree: from the root, follow the child whose token equals pred of
     the current node; commit = walked tokens + the bonus pred of the last node.
--tie: which child to take when several children carry the same token (must match the engine's accept kernel).
Exit code 1 if any row fails.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.jsonl"))) if os.path.isdir(path) else [path]
    for f in files:
        for line in open(f):
            if line.strip():
                yield json.loads(line)


def check_a(r):
    tp, td, ta = r["parent"], r["depth"], r["anc"]
    if not (tp[0] == -1 and td[0] == 0 and ta[0] == 1):
        return False
    return all(0 <= tp[j] < j and td[j] == td[tp[j]] + 1 and ta[j] == (ta[tp[j]] | (1 << j)) for j in range(1, len(tp)))


def walk(tok, parent, pred, tie="lowest"):
    n = len(tok)
    used, node, path, want = 1, 0, [], pred[0]
    for _ in range(1, n):
        kids = [j for j in range(1, n) if parent[j] == node and tok[j] == want and not (used >> j) & 1]
        if not kids:
            break
        node = kids[0] if tie == "lowest" else kids[-1]
        used |= 1 << node
        path.append(node)
        want = pred[node]
    return [tok[j] for j in path] + [want]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--tie", choices=["lowest", "highest"], default="lowest")
    ap.add_argument("--show", type=int, default=10)
    a = ap.parse_args()
    cnt, bad = Counter(), {"A": [], "B": []}
    for r in load(a.path):
        cnt["rows"] += 1
        okA = check_a(r)
        cnt["A_ok"] += okA
        if not okA and len(bad["A"]) < a.show:
            bad["A"].append((r.get("step"), r.get("rid"), r["tok"], r["parent"], r["depth"], r["anc"]))
        com = walk(r["tok"], r["parent"], r["pred"], a.tie)
        okB = r["commit_len"] == len(com) and list(r["out"][: len(com)]) == com
        cnt["B_ok"] += okB
        if not okB and len(bad["B"]) < a.show:
            bad["B"].append((r.get("step"), r.get("rid"), r["commit_len"], r["out"], len(com), com, r["tok"], r["parent"], r["pred"]))
    print("counts:", dict(cnt))
    for k in "AB":
        print(f"== {k} mismatches (first {a.show}): {len(bad[k])}")
        for x in bad[k]:
            print("  ", x)
    sys.exit(0 if cnt["rows"] and cnt["A_ok"] == cnt["rows"] and cnt["B_ok"] == cnt["rows"] else 1)


if __name__ == "__main__":
    main()
