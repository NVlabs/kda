#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose a task's rows and weights from a traffic snapshot (kcap_read.py snapshot).

    package.py SPEC.json --snapshot SNAPSHOT.json -o OUTDIR

Writes OUTDIR/rows.jsonl (runner-neutral rows), OUTDIR/summary.json and OUTDIR/summary.md (the table the human
confirms). `to_kda.py` turns rows.jsonl into a KDA task's files; another runner needs its own writer.

Spec (JSON):
  task          the task's name
  point         the patch point in the snapshot (or a list of points, pooled)
  axes          {"M": "x[0]", ...}: each task axis as an expression over the served key's fields (a tensor
                argument's field is its shape list). Set `spread` for multi-axis nearest assignment.
  dump_axes     the same over a dump's key (the eager pass); default `axes`
  served        {"M": "bucket(M, [1, 2, 4, 8, 16])", ...}: the served value of each axis from a dump's axes (the
                graph bucket the engine would replay); default: unchanged
  regimes       [{"id": "R1", "name": "...", "when": "M <= 16"}, ...]: first match wins; every served key must match
  public, hidden    choose timed rows per regime, as counts or lists of served axis dictionaries
  correctness       optional untimed hidden rows, count or list
  cost              per-call cost expression over the axes. Without it the ranking uses calls.
  weighting         "nearest" opts into assigning unmatched calls to a scored shape on the spread axis.
                    Otherwise all served shapes must have a direct match.
  min_cover         optional minimum directly scored share of estimated time
  constructed       [{"axes": {...}, "role": "public"|"hidden", "note": "..."}], always untimed

Each regime can override the selection and weighting options. For counts the tool ranks hidden rows by
calls times cost, public rows by frequency, then adds requested correctness rows. See tools/README.md.
Use trusted specs. Axis and cost expressions are Python expressions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import uuid
from collections import defaultdict


def bucket(v, edges):
    for e in sorted(edges):
        if e >= v:
            return e
    return max(edges)


def ceil_to(v, m):
    return -(-v // m) * m


ENV = {"bucket": bucket, "ceil_to": ceil_to, "log2": math.log2, "min": min, "max": max, "len": len, "abs": abs}


def ev(expr, names):
    return eval(expr, {"__builtins__": {}}, {**ENV, **names})


def fields(key_json):
    d = json.loads(key_json)
    return {k.replace(":", "_").replace(".", "_"): v for k, v in d.items()}


def axes_of(key_json, exprs):
    f = fields(key_json)
    return {a: ev(e, f) for a, e in exprs.items()}


def dist(a, b):
    a, b = float(a), float(b)
    return abs(math.log(max(a, 1e-9)) - math.log(max(b, 1e-9))) if a > 0 and b > 0 else abs(a - b)


def choose(spec, snap):
    points = spec["point"] if isinstance(spec["point"], list) else [spec["point"]]
    axes_e = spec["axes"]
    dump_e = spec.get("dump_axes", axes_e)
    served_e = spec.get("served", {})
    spread = spec.get("spread", next(iter(axes_e)))
    names = list(axes_e)
    cost_e = spec.get("cost", "1")

    def cost(t):
        return float(ev(cost_e, dict(zip(names, t))))

    def tup(ax):
        return tuple(ax[a] for a in names)

    served = defaultdict(float)  # axes tuple -> rate share
    for p in points:
        if "__overflow__" in snap["points"].get(p, {}) or "__overflow__" in snap.get("dump_keys", {}).get(p, {}):
            raise SystemExit(f"{p}: the snapshot hit kcap's key limit (__overflow__): narrow the key and capture again")
        for k, e in snap["points"].get(p, {}).items():
            if not math.isfinite(e["rate"]) or e["rate"] < 0:
                raise SystemExit(f"{p}: invalid call rate")
            if e["rate"]:
                served[tup(axes_of(k, axes_e))] += e["rate"]
    total = sum(served.values())
    if not math.isfinite(total) or total <= 0 or any(r < 0 for r in served.values()):
        raise SystemExit("expected finite nonnegative traffic and a positive total")
    seen = {a: sorted({t[i] for t in served}) for i, a in enumerate(names)}

    def up_for(a):  # the smallest served value >= v: the graph bucket the engine pads to, read off the snapshot
        return lambda v: next((x for x in seen[a] if x >= v), v)

    dumps = defaultdict(list)  # served axes tuple -> dumps
    for p in points:
        for k, e in snap.get("dump_keys", {}).get(p, {}).items():
            ax = axes_of(k, dump_e)
            sv = {a: (ev(served_e[a], {**fields(k), **ax, "up": up_for(a)}) if a in served_e else ax[a])
                  for a in names}
            for d in e["dumps"]:
                dumps[tup(sv)].append({**d, "dump_axes": ax})
    regimes = spec["regimes"]
    if len({g["id"] for g in regimes}) != len(regimes):
        raise SystemExit("duplicate regime id")
    by_regime = defaultdict(list)
    unmatched = []
    for t, r in served.items():
        ax = dict(zip(names, t))
        rid = next((g["id"] for g in regimes if ev(g["when"], ax)), None)
        (by_regime[rid].append((t, r / total)) if rid else unmatched.append(t))
    if unmatched:
        raise SystemExit(f"served keys outside every regime: {unmatched[:10]}")

    rows, summary, si = [], [], names.index(spread)
    for g in regimes:
        keys = sorted(by_regime.get(g["id"], []), key=lambda x: -x[1])
        share = sum(s for _, s in keys)
        used = defaultdict(int)  # served tuple -> dumps used

        def take(t, key, selection):
            i = used[t]
            if i >= len(dumps[t]):
                return None
            used[t] += 1
            row = {"regime": g["id"], "role": "public" if key == "public" else "hidden",
                   "timed": key != "correctness", "axes": dict(zip(names, t)),
                   "share": served.get(t, 0.0) / total, "dump": dumps[t][i], "constructed": False, "note": f"{g['id']}: {selection} {key}",
                   "weight": 0.0}
            return row

        load = {t: s * cost(t) for t, s in keys}
        if any(not math.isfinite(x) or x < 0 for x in load.values()) or (share and not sum(load.values())):
            raise SystemExit(f"{g['id']}: invalid estimated load")

        # Reserve explicit requests before a ranking can consume their only dump.
        policy = {k: g.get(k, spec.get(k, 0 if k == "correctness" else None))
                  for k in ("hidden", "public", "correctness")}
        selected = {}
        for key, choice in policy.items():
            if not share:
                selected[key] = []
            elif isinstance(choice, list):
                selected[key] = []
                for requested in choice:
                    if not isinstance(requested, dict) or set(requested) != set(names) or tup(requested) not in load:
                        raise SystemExit(f"{g['id']}: unserved {key} axes {requested}")
                    row = take(tup(requested), key, "selected")
                    if not row:
                        raise SystemExit(f"{g['id']}: no unused dump for {key} {requested}")
                    selected[key].append(row)
            elif key == "correctness" and choice is None:
                selected[key] = []
            elif type(choice) is not int or choice < 0:
                raise SystemExit(f"{g['id']}: specify {key} as a count or a list of served axes")

        def select(key, candidates):
            if key in selected:
                return selected[key]
            chosen = []
            for t in candidates:
                if len(chosen) >= policy[key]:
                    break
                row = take(t, key, "ranked")
                if row:
                    chosen.append(row)
            return chosen

        heavy = sorted(load, key=lambda t: (-load[t], t[si]))
        hid = select("hidden", heavy)
        scored = defaultdict(list)
        for row in hid:
            scored[tup(row["axes"])].append(row)
        # Prefer distinct public shapes. Only fall back to other dumps of scored shapes if needed.
        public_keys = [t for t, _ in keys if t not in scored and used[t] < len(dumps[t])] or [t for t, _ in keys]
        pub = select("public", public_keys)
        # Prefer new shapes, then unused draws at already represented shapes.
        remaining = sorted((t for t, _ in keys), key=lambda t: bool(used[t]))
        cor = select("correctness", (t for t in remaining for _ in range(len(dumps[t]) - used[t])))

        weighting = g.get("weighting", spec.get("weighting", "exact"))
        if weighting not in ("exact", "nearest"):
            raise SystemExit(f"{g['id']}: unknown weighting {weighting!r}")
        unmatched_share = 0.0
        for t, s in keys:
            matches = scored.get(t)
            if not matches:
                unmatched_share += s
                if not scored or weighting == "exact":
                    continue
                if len(names) > 1 and "spread" not in spec:
                    raise SystemExit("choose a spread axis for nearest weighting")
                nearest = min(scored, key=lambda h: dist(h[si], t[si]))
                matches = scored[nearest]
            for row in matches:
                row["weight"] += s / len(matches)
        rows += pub + hid + cor
        missing = sum(s for t, s in keys if not dumps[t])
        cover = sum(load[t] for t in scored) / (sum(load.values()) or 1)
        minimum = g.get("min_cover", spec.get("min_cover"))
        if minimum is not None and not 0 <= minimum <= 1:
            raise SystemExit(f"{g['id']}: min_cover must be a fraction")
        problem = ""
        if share and not (pub or hid):
            problem = "traffic but no dump: no rows"
        elif share and not hid:
            problem = "no hidden timed row"
        elif share and not pub:
            problem = "no public timed row"
        elif share and isinstance(policy["correctness"], int) and len(cor) < policy["correctness"]:
            problem = f"only {len(cor)} unused dumps for {policy['correctness']} requested correctness rows"
        elif weighting == "exact" and unmatched_share:
            problem = "unrepresented calls: select more shapes or explicitly choose nearest weighting"
        elif share and minimum is not None and cover < minimum:
            problem = f"directly scored load {cover:.1%} below requested min_cover {minimum:.1%}"
        summary.append({"id": g["id"], "name": g.get("name", ""), "when": g["when"], "call_share": share,
                        "served_keys": len(keys), "keys_with_dumps": sum(1 for t, _ in keys if dumps[t]),
                        "public_timed": len(pub), "hidden_timed": len(hid), "correctness": len(cor),
                        "public_axes": [r["axes"] for r in pub], "hidden_axes": [r["axes"] for r in hid],
                        "missing_call_share": missing, "unmatched_call_share": unmatched_share,
                        "weighting": weighting, "problem": problem, "hidden_cover": cover})
    # Repacking, padding or tiling changes the bytes but can still reveal the source.
    owners = {}
    for row in rows:
        source = os.path.realpath(row["dump"]["file"])
        if owners.setdefault(source, row["role"]) != row["role"]:
            raise SystemExit("a source dump crosses the public/hidden split")
    for c in spec.get("constructed", []):
        target = c["axes"]
        role = c.get("role", "public")
        if role not in ("public", "hidden"):
            raise SystemExit(f"invalid constructed role: {role}")
        cands = [(t,d) for t,ds in dumps.items() for d in ds
                 if owners.get(os.path.realpath(d["file"]),role)==role]
        if not cands:
            raise SystemExit(f"no isolated source dump for {role} constructed row")
        t, d = min(cands, key=lambda td: dist(td[0][si], target[spread]))
        owners[os.path.realpath(d["file"])] = role
        rows.append({"regime": "-", "role": role, "timed": False, "axes": target, "share": 0.0,
                     "dump": d, "constructed": True, "weight": 0.0,
                     "note": "constructed: " + c.get("note", "a size the traffic did not produce")})
    for i, r in enumerate(rows):
        r["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{spec['task']}/{i}/{json.dumps(r['axes'], sort_keys=True)}"))
    return rows, summary, total


def write_md(path, spec, summary, rows):
    names = list(spec["axes"])
    lines = [f"# {spec['task']}: rows from the snapshot", "",
             "| regime | rule | call share | served keys (with dumps) | public timed | hidden timed (weight) "
             "| correctness | problem |", "|---|---|---|---|---|---|---|---|"]
    for s in summary:
        pub = "; ".join(",".join(str(a[n]) for n in names) for a in s["public_axes"]) or "-"
        hid = "; ".join(f"{','.join(str(r['axes'][n]) for n in names)} ({r['weight']:.3f})"
                        for r in rows if r["regime"] == s["id"] and r["role"] == "hidden" and r["timed"]) or "-"
        lines.append(f"| {s['id']} {s['name']} | `{s['when']}` | {s['call_share']:.2%} | {s['served_keys']} "
                     f"({s['keys_with_dumps']}) | {pub} | {hid} | {s['correctness']} | {s['problem']} |")
    lines.append("")
    for s in summary:
        lines.append(f"- {s['id']} ({s['weighting']}): directly scored {s['hidden_cover']:.1%} of regime load. "
                     f"Of all calls, {s['missing_call_share']:.1%} lack dumps and "
                     f"{s['unmatched_call_share']:.1%} lack an exact scored shape.")
    cons = [r for r in rows if r["constructed"]]
    if cons:
        lines += ["", "Constructed (untimed): " + "; ".join(f"{r['axes']} {r['note']}" for r in cons)]
    lines += ["", f"Axes: {', '.join(names)}. Weights derive from call shares. Check summary.json for the total."]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("-o", required=True)
    ap.add_argument("--allow-problems", action="store_true", help="write the rows even when a check fails")
    a = ap.parse_args()
    spec, snap = json.load(open(a.spec)), json.load(open(a.snapshot))
    rows, summary, _ = choose(spec, snap)
    w = sum(r["weight"] for r in rows)
    bad = [f"{s['id']}: {s['problem']}" for s in summary if s["problem"]]
    if abs(w - 1.0) > 1e-6:
        bad.append(f"hidden weights add up to {w:.6f}, not 1")
    if bad and not a.allow_problems:
        raise SystemExit("refused, nothing written: " + "; ".join(bad))
    os.makedirs(a.o, exist_ok=True)
    with open(os.path.join(a.o, "rows.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"task": spec["task"], "regimes": summary, "weight_sum": w, "rows": len(rows)},
              open(os.path.join(a.o, "summary.json"), "w"), indent=1)
    write_md(os.path.join(a.o, "summary.md"), spec, summary, rows)
    print(open(os.path.join(a.o, "summary.md")).read())
    if bad:
        print("problems (written with --allow-problems):", "; ".join(bad))


if __name__ == "__main__":
    main()
