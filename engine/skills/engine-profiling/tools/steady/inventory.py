# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Turn short Kineto traces into an auditable inventory, retaining exact symbols.

No task selection, symbol merging or implicit traffic mix. Each --trace has
its own label. Optional windows use the trace's GPU timebase in microseconds.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

GPU = {"kernel", "gpu_memcpy", "gpu_memset"}
KEY = ["label", "device", "phase"]
ACTIVITY = KEY + ["category", "name", "calls", "sum_us", "activity_pct"]
KERNELS = KEY + [
    "name",
    "calls",
    "sum_us",
    "kernel_pct",
    "grids",
    "blocks",
    "hint",
    "source_candidates",
]
TRACES = [
    "label",
    "device",
    "path",
    "sha256",
    "calls",
    "kernel_us",
    "activity_us",
    "busy_union_us",
]
EDGES = KEY + ["before", "after", "pairs"]


def windows(path):
    grouped = defaultdict(list)
    if path:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                a, b = float(row["start_us"]), float(row["end_us"])
                if not (
                    math.isfinite(a)
                    and math.isfinite(b)
                    and a < b
                    and row["phase"].strip()
                ):
                    raise ValueError(f"Invalid window {row}")
                grouped[row["label"], row["device"]].append((a, b, row["phase"]))
    for key, items in grouped.items():
        items.sort()
        if any(r[1] > s[0] for r, s in itertools.pairwise(items)):
            raise ValueError(f"Overlapping windows for {key}")
    return dict(grouped)


def assign(items, ts, end):
    i = bisect_right(items, (ts, math.inf)) - 1
    if i >= 0 and ts < items[i][1] and end <= items[i][1]:
        return i, items[i][2]
    return -1, "unassigned"


def locations(root):
    # Hints only. A generated name need not identify a call site.
    defs = defaultdict(list)
    if root:
        for path in sorted(root.rglob("*.py")):
            if any(
                part in {".git", ".venv", "__pycache__"}
                for part in path.relative_to(root).parts
            ):
                continue
            source = path.read_text(errors="replace")
            if "triton" not in source and "tilelang" not in source:
                continue
            last = ""
            for n, line in enumerate(source.splitlines(), 1):
                name = re.match(r"\s*def\s+(\w+)\s*\(", line)
                if name:
                    if last:
                        defs[name[1]].append((last, f"{path.relative_to(root)}:{n}"))
                    last = ""
                elif re.match(r"\s*@(triton|tilelang)\.jit\b", line):
                    last = line.split("@")[1].split(".")[0]
    return defs


def hint(name, defs):
    if name in defs:
        return ",".join(sorted({d[0] for d in defs[name]})), "|".join(
            d[1] for d in defs[name]
        )
    if name.startswith(("triton_poi_", "triton_red_", "triton_per_", "triton_tem_")):
        return "inductor?", ""
    return "unresolved", ""


def launch_scopes(events, pattern):
    """Assign GPU correlations to unambiguous host scopes on the launching thread."""
    scopes = defaultdict(list)
    launches = []
    for index, event in enumerate(events):
        if event.get("ph") != "X" or event.get("cat") in GPU:
            continue
        thread = (event.get("pid"), event.get("tid"))
        if None in thread:
            continue
        start = event["ts"]
        end = start + event["dur"]
        match = pattern.fullmatch(event.get("name", ""))
        if match:
            scopes[thread].append((start, end, index, match["phase"]))
        if event.get("cat") in {"cuda_runtime", "cuda_driver"}:
            corr = event.get("args", {}).get("correlation")
            if corr not in {None, 0, -1, "0", "-1"}:
                launches.append((thread, start, end, corr))
    if not scopes:
        raise ValueError("No host scopes match --scope")
    by_id = defaultdict(set)
    for thread, start, end, corr in launches:
        hits = [
            (i, name)
            for a, b, i, name in scopes.get(thread, ())
            if a <= start and end <= b
        ]
        by_id[corr].add(hits[0] if len(hits) == 1 else None)
    return {k: next(iter(v)) for k, v in by_id.items() if len(v) == 1 and None not in v}


def events(path, pattern=None):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as stream:
        data = json.load(stream)
    by_device = defaultdict(list)
    scopes = launch_scopes(data["traceEvents"], pattern) if pattern else None
    for event in data["traceEvents"]:
        if event.get("ph") != "X" or event.get("cat") not in GPU:
            continue
        args = event.get("args", {})
        ts, duration = float(event["ts"]), float(event["dur"])
        if not math.isfinite(ts + duration) or duration < 0:
            raise ValueError(f"Invalid activity in {path}")
        device = str(args.get("device", event.get("pid", "?")))
        stream_id = str(args.get("stream", event.get("tid", "?")))
        by_device[device].append(
            (
                ts,
                duration,
                stream_id,
                event["cat"],
                event["name"],
                str(args.get("grid", "")),
                str(args.get("block", "")),
                None
                if scopes is None
                else scopes.get(args.get("correlation"), (-1, "unassigned")),
            )
        )
    if not any(e[3] == "kernel" for rows in by_device.values() for e in rows):
        raise ValueError(f"No GPU kernel activity in {path}")
    return by_device


def reduce_trace(rows, win, key, writers, defs):
    buckets = defaultdict(list)
    grids, blocks = defaultdict(set), defaultdict(set)
    edges, previous = Counter(), {}
    total, kernels = defaultdict(list), defaultdict(list)
    until = -math.inf
    busy = 0.0
    for start, dur, stream, cat, name, grid, block, scope in sorted(
        rows, key=lambda r: r[0]
    ):
        end = start + dur
        busy += max(0, end - max(until, start))
        until = max(until, end)
        index, phase = scope or assign(win, start, end)
        ident = (phase, cat, name)
        buckets[ident].append(dur)
        total[phase].append(dur)
        if cat != "kernel":
            previous.pop(stream, None)
            continue
        kernels[phase].append(dur)
        if grid:
            grids[ident].add(grid)
        if block:
            blocks[ident].add(block)
        if stream in previous and previous[stream][:2] == (phase, index):
            edges[phase, previous[stream][2], name] += 1
        previous[stream] = (phase, index, name)
    kernel_us = {p: math.fsum(d) for p, d in kernels.items()}
    activity_us = {p: math.fsum(d) for p, d in total.items()}
    for ident, times in sorted(buckets.items()):
        phase, cat, name = ident
        dur = math.fsum(times)
        share = 100 * dur / activity_us[phase] if activity_us[phase] else ""
        writers["activity"].writerow([*key, phase, cat, name, len(times), dur, share])
        if cat == "kernel":
            share = 100 * dur / kernel_us[phase] if kernel_us[phase] else ""
            writers["kernels"].writerow(
                [
                    *key,
                    phase,
                    name,
                    len(times),
                    dur,
                    share,
                    "|".join(sorted(grids[ident])),
                    "|".join(sorted(blocks[ident])),
                    *hint(name, defs),
                ]
            )
    for pair, n in sorted(edges.items()):
        writers["edges"].writerow([*key, *pair, n])
    return math.fsum(kernel_us.values()), math.fsum(activity_us.values()), busy


def main():
    from contextlib import ExitStack

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--trace", required=True, action="append", metavar="LABEL=PATH")
    phase = cli.add_mutually_exclusive_group()
    phase.add_argument(
        "--scope",
        type=re.compile,
        help="Host annotation regex with a named 'phase' group, mapped via CUDA correlation IDs",
    )
    phase.add_argument(
        "--windows", type=Path, help="CSV with label,device,start_us,end_us,phase"
    )
    args = cli.parse_args()
    if args.scope and "phase" not in args.scope.groupindex:
        cli.error("--scope requires a named group (?P<phase>...)")
    if args.source and not args.source.is_dir():
        cli.error("source must be an existing directory")
    defs = locations(args.source)
    win = windows(args.windows)
    args.out.mkdir(exist_ok=True, parents=True)
    seen, hashes = set(), set()
    with ExitStack() as stack:
        writers = {}
        for name, header in [
            ("activity", ACTIVITY),
            ("kernels", KERNELS),
            ("edges", EDGES),
            ("traces", TRACES),
        ]:
            writer = csv.writer(
                stack.enter_context((args.out / f"{name}.csv").open("w", newline=""))
            )
            writer.writerow(header)
            writers[name] = writer
        labels = set()
        for item in args.trace:
            label, sep, p = item.partition("=")
            if not label or not sep or label in labels:
                cli.error(f"expected a unique LABEL=PATH, got {item}")
            labels.add(label)
            path = Path(p)
            with path.open("rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            if sha in hashes:
                cli.error(f"duplicate trace {path}")
            hashes.add(sha)
            for device, rows in sorted(events(path, args.scope).items()):
                key = (label, device)
                seen.add(key)
                stats = reduce_trace(rows, win.get(key, []), key, writers, defs)
                writers["traces"].writerow([*key, path, sha, len(rows), *stats])
        if set(win) - seen:
            cli.error(f"windows do not match traces {set(win) - seen}")


if __name__ == "__main__":
    main()
