# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sync authoritative judge results to Weights & Biases progress curves.

The ledger is the single source of truth; W&B is a derived view. Deriving it
out-of-band — instead of logging from inside the judge — keeps the evaluation
path free of network dependencies, attaches to a live experiment without
restarting its resident judge, and replays any finished experiment with
``--once``.

Each agent cell becomes one W&B run (the experiment is the run group) with three
speedup curves per submission: against wall-clock hours, against the cell's
cumulative agent output tokens and against its cumulative API cost in US dollars
(every response's input, cache and output tokens at ``PRICES``). Tokens and cost
are read from the cell's own traces — Claude Code session files
(``.claude/projects/``, or under the humanize run that drove them,
``.local/share/hmz/epics/...``, subagents included) and Codex rollouts
(``.runs/codex/sessions/``, Codex's own ``.codex/sessions/`` and
``.codex/archived_sessions/``, or ``<the same>/epics/*/*/sessions/codex/``) —
resolved from the ledger's ``cell`` token, which the launcher builds from the
cell path (``task__flow__agents__seed``).

A cell rolled back to an earlier point and resumed lists the wall-clock spans it
skipped in ``.runs/paused_utc`` (one ``START END`` pair of ISO times per line);
its elapsed hours leave them out, and it is logged as a new run (W&B does not
reuse a deleted run's id), so the run it had before can be deleted. So is every
cell when ``RUN_VERSION`` is bumped for a change to what a run logs.

A state file next to the ledger records how many ledger rows per cell were
already synced, so restarts continue instead of duplicating points.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as _dt
import hashlib
import json
import os
import time
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

from .progress import PRIMARY_METRIC, _metric, _passed, read_ledger

#: Part of every run's id: bumped when what a run logs changes, so a resync logs
#: fresh runs beside the old ones, which can then be deleted.
RUN_VERSION = 2

#: US dollars per million tokens, by kind: OpenLLMPrices' list of 2026-10-20,
#: the one humanize priced these runs by. A cell that spent tokens on a model
#: missing here gets no cost axis.
PRICES = {
    "claude-opus-5-5": {
        "input": 4.0,
        "cache_write": 5.0,
        "cache_read": 0.2,
        "output": 20.0,
    },
    "gpt-6.1-sol": {
        "input": 2.0,
        "cache_write": 2.5,
        "cache_read": 0.1,
        "output": 10.0,
    },
    "gpt-6-astra": {
        "input": 10.0,
        "cache_write": 12.5,
        "cache_read": 1.0,
        "output": 50.0,
    },
}

#: One response's usage: when, its output tokens, and its cost (None: unpriced).
Usage = tuple["_dt.datetime", int, "float | None"]


def _parse_ts(value: str) -> _dt.datetime | None:
    try:
        parsed = _dt.datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.UTC)
    return parsed


def _dollars(model: str | None, tokens: dict[str, int]) -> float | None:
    """What some tokens cost on ``model``; None when it is not in ``PRICES``."""
    rates = PRICES.get(model or "")
    if rates is None:
        return None
    return sum(count * rates[kind] for kind, count in tokens.items()) / 1e6


def _read_claude_usage(cell_dir: Path) -> list[Usage]:
    """Per-response usage from Claude Code session files.

    A session file repeats an assistant message once per content block, and a
    resumed session replays prior messages into its new file, so responses are
    deduplicated by API message id across all files.
    """
    events = []
    seen: set[str] = set()
    sessions = [
        path
        for root in (
            cell_dir / ".claude" / "projects",
            *cell_dir.glob(".local/share/hmz/epics/*/*/sessions/claude/projects"),
        )
        for path in root.rglob("*.jsonl")
    ]
    for path in sorted(sessions):
        for line in path.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            message = entry.get("message") or {}
            if not isinstance(message, dict):
                continue
            usage = message.get("usage") or {}
            message_id = message.get("id")
            tokens = {
                "input": usage.get("input_tokens") or 0,
                "cache_write": usage.get("cache_creation_input_tokens") or 0,
                "cache_read": usage.get("cache_read_input_tokens") or 0,
                "output": usage.get("output_tokens") or 0,
            }
            ts = _parse_ts(entry.get("timestamp", ""))
            if not message_id or message_id in seen or not any(tokens.values()):
                continue
            if ts is None:
                continue
            seen.add(message_id)
            events.append(
                (ts, tokens["output"], _dollars(message.get("model"), tokens))
            )
    return events


def _read_codex_usage(cell_dir: Path) -> list[Usage]:
    """Per-event usage deltas from Codex rollout files.

    ``token_count`` events carry a per-process cumulative total, cached input
    counted inside the input; a resumed rollout appends to the same file with a
    fresh counter, so a drop below the previous total starts a new baseline.
    The model is the one the latest ``turn_context`` names.
    """
    kinds = {
        "input": "input_tokens",
        "cache_read": "cached_input_tokens",
        "cache_write": "cache_write_input_tokens",
        "output": "output_tokens",
    }
    events = []
    rollouts = [
        path
        for root in (
            cell_dir / ".runs" / "codex" / "sessions",
            # Codex's own, where humanize keeps a session's rollout out of its run
            cell_dir / ".codex" / "sessions",
            cell_dir / ".codex" / "archived_sessions",
            # under the humanize run that drove them, as above
            *cell_dir.glob(".local/share/hmz/epics/*/*/sessions/codex"),
        )
        for path in root.rglob("*.jsonl")
    ]
    for path in sorted(rollouts):
        last = dict.fromkeys(kinds, 0)
        model = None
        for line in path.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = entry.get("payload") or {}
            if entry.get("type") == "turn_context":
                model = payload.get("model") or model
                continue
            if payload.get("type") != "token_count":
                continue
            info = payload.get("info") or {}
            total = info.get("total_token_usage") or {}
            ts = _parse_ts(entry.get("timestamp", ""))
            if total.get("output_tokens") is None or ts is None:
                continue
            now = {kind: total.get(key) or 0 for kind, key in kinds.items()}
            if any(now[kind] < last[kind] for kind in kinds):
                last = dict.fromkeys(kinds, 0)
            delta = {kind: now[kind] - last[kind] for kind in kinds}
            last = now
            if not any(delta.values()):
                continue
            # cached reads and cache writes are counted inside the input
            delta["input"] -= delta["cache_read"] + delta["cache_write"]
            events.append((ts, delta["output"], _dollars(model, delta)))
    return events


def read_usage_events(cell_dir: Path) -> list[Usage]:
    """All agent usage of a cell, per response, merged and time-ordered."""
    try:
        events = _read_claude_usage(cell_dir) + _read_codex_usage(cell_dir)
    except FileNotFoundError:
        # Codex can archive a session between directory listing and reading.
        events = _read_claude_usage(cell_dir) + _read_codex_usage(cell_dir)
    events.sort(key=lambda event: event[0])
    return events


def read_paused(cell_dir: Path) -> list[tuple[_dt.datetime, _dt.datetime]]:
    """The wall-clock spans a rolled-back cell skipped (``.runs/paused_utc``)."""
    path = cell_dir / ".runs" / "paused_utc"
    if not path.is_file():
        return []
    spans = []
    for line in path.read_text().splitlines():
        if line.strip():
            begin, end = (_parse_ts(part) for part in line.split())
            spans.append((begin, end))
    return spans


@dataclass(frozen=True)
class CellPoint:
    """One scored submission, positioned on both progress axes."""

    row_index: int  # position among the cell's ledger rows, in append order
    submission_id: str
    kernel: str
    elapsed_hours: float
    output_tokens: int
    cost_usd: float | None  # None: some usage is on a model PRICES lacks
    speedup: float
    best_speedup: float
    timing_mode: str | None = None


def cell_points(
    rows: list[dict],
    events: list[Usage],
    paused: list[tuple[_dt.datetime, _dt.datetime]] = (),
) -> list[CellPoint]:
    """Progress points for one cell's ledger rows, in append order.

    Only correctness-passing rows with a scored primary metric become points
    (the same rule as ``progress.best_so_far``); every row still advances the
    row index so incremental syncs stay aligned. Elapsed time counts from the
    cell's first agent activity, falling back to its first ledger row, and
    leaves out the ``paused`` spans.
    """
    times = [event[0] for event in events]
    totals = []
    costs = []
    running, spent = 0, 0.0
    for _, tokens, dollars in events:
        running += tokens
        spent = None if spent is None or dollars is None else spent + dollars
        totals.append(running)
        costs.append(spent)

    start = times[0] if times else None
    points = []
    best = None
    for index, row in enumerate(rows):
        ts = _parse_ts(row.get("ts_utc", ""))
        if ts is None:
            continue
        if start is None:
            start = ts
        if not _passed(row):
            continue
        speedup = _metric(row, PRIMARY_METRIC)
        if speedup is None:
            continue
        best = speedup if best is None or speedup > best else best
        position = bisect.bisect_right(times, ts)
        seconds = (ts - start).total_seconds()
        for begin, end in paused:
            seconds -= max(0.0, (min(end, ts) - max(begin, start)).total_seconds())
        points.append(
            CellPoint(
                row_index=index,
                submission_id=row.get("submission_id", ""),
                kernel=row.get("kernel", ""),
                elapsed_hours=seconds / 3600.0,
                output_tokens=totals[position - 1] if position else 0,
                cost_usd=costs[position - 1] if position else 0.0,
                speedup=speedup,
                best_speedup=best,
                timing_mode=row.get("timing_mode") or None,
            )
        )
    return points


def collect_new_points(
    rows: list[dict], cells_root: Path, state: dict[str, int]
) -> dict[str, list[CellPoint]]:
    """New progress points per cell, advancing ``state`` past every seen row."""
    rows_by_cell: dict[str, list[dict]] = {}
    for row in rows:
        if cell := row.get("cell"):
            rows_by_cell.setdefault(cell, []).append(row)

    updates = {}
    for cell, cell_rows in rows_by_cell.items():
        seen = state.get(cell, 0)
        if len(cell_rows) <= seen:
            continue
        try:
            label = cell_label(cells_root, cell)
        except (OSError, ValueError) as exc:
            # One cell whose --store label is gone must not cost the experiment its
            # other curves: leave its index alone so the next pass retries it.
            print(f"[wandb-sync] {cell}: skipped, no cell label: {exc!r}", flush=True)
            continue
        cell_dir = cells_root / Path(*label.split("__"))
        events = read_usage_events(cell_dir) if cell_dir.is_dir() else []
        paused = read_paused(cell_dir)
        fresh = [
            p for p in cell_points(cell_rows, events, paused) if p.row_index >= seen
        ]
        state[cell] = len(cell_rows)
        if fresh:
            updates[cell] = fresh
    return updates


def cell_label(cells_root: Path, cell: str) -> str:
    """The cell's ``task__flow__agents__seed`` label; a cell staged with ``--store`` has an
    opaque token in the ledger, and its cell.env (beside its judge state) records the label."""
    if "__" in cell:
        return cell
    judge = (cells_root / ".judge" / "cells" / cell).resolve()
    env = judge.with_name(judge.name.removesuffix(".judge")) / "cell.env"
    for line in env.read_text().splitlines():
        if line.startswith("LABEL="):
            return line.removeprefix("LABEL=")
    raise ValueError(f"no LABEL in {env}")


def cell_run_name(cell: str, template: str | None) -> str:
    """The run's display name: the cell token's path form unless a template maps it.

    task/flow/agents/seed reads better in the UI than the __-joined directory
    token; the run id keeps the raw token.
    """
    task, flow, agents, seed = cell.split("__")
    if not template:
        return f"{task}/{flow}/{agents}/{seed}"
    return template.format(task=task, flow=flow, agents=agents, seed=seed)


def prompt_digests(cell_dir: Path) -> dict[str, str | None]:
    """The SHA-256 of the documents the cell's agents were given, so runs of
    different task-document versions are told apart."""
    digests = {}
    for key, path in (
        ("task_md_sha256", cell_dir / "TASK.md"),
        ("agents_md_sha256", cell_dir / "repo" / "AGENTS.md"),
    ):
        digests[key] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        )
    return digests


def _log_cell(
    cell: str,
    label: str,
    points: list[CellPoint],
    *,
    project: str,
    entity: str | None,
    group: str,
    name_template: str | None = None,
    prompts: dict[str, str | None] | None = None,
    paused: list[tuple[_dt.datetime, _dt.datetime]] = (),
) -> None:
    import wandb

    said = f"{group}/{cell}/v{RUN_VERSION}" + "".join(
        f" {b.isoformat()}/{e.isoformat()}" for b, e in paused
    )

    run = wandb.init(
        project=project,
        entity=entity,
        group=group,
        name=cell_run_name(label, name_template),
        id=hashlib.sha1(said.encode()).hexdigest()[:16],
        resume="allow",
        config={
            "cell": cell,
            "kernel": points[0].kernel,
            "metric": PRIMARY_METRIC,
            **({"timing_mode": points[0].timing_mode} if points[0].timing_mode else {}),
            **(prompts or {}),
        },
    )
    try:
        run.define_metric("time/hours")
        run.define_metric("tokens/output_total")
        run.define_metric("by_time/*", step_metric="time/hours")
        run.define_metric("by_tokens/*", step_metric="tokens/output_total")
        run.define_metric("cost/usd")
        run.define_metric("by_cost/*", step_metric="cost/usd")
        for point in points:
            logged = {
                "time/hours": point.elapsed_hours,
                "tokens/output_total": point.output_tokens,
                "by_time/speedup": point.speedup,
                "by_time/best_speedup": point.best_speedup,
                "by_tokens/speedup": point.speedup,
                "by_tokens/best_speedup": point.best_speedup,
            }
            if point.cost_usd is not None:
                logged |= {
                    "cost/usd": point.cost_usd,
                    "by_cost/speedup": point.speedup,
                    "by_cost/best_speedup": point.best_speedup,
                }
            run.log(logged)
    finally:
        run.finish()


def _load_env_file(path: Path, environ: MutableMapping[str, str]) -> None:
    """Adopt W&B settings from a Docker-syntax env file, if it exists.

    The checked-out repository keeps its credential at ``.envs/.wandb_env``.
    Variables already present in the environment win, so an operator's
    explicit configuration is never overridden.
    """
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            environ.setdefault(key.strip(), value.strip())


def _load_state(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in entries.items()}
    except (OSError, ValueError) as exc:
        # A lost state file costs a re-sync; refusing to start would stop the curves forever.
        print(f"[wandb-sync] {path}: unreadable sync state ({exc!r}), starting over", flush=True)
        return {}


def _write_state(path: Path, state: dict[str, int]) -> None:
    """Replace the state file in one step, as the judge writes its own JSON state."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="sync the authoritative ledger to W&B progress curves"
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument(
        "--cells-root",
        type=Path,
        required=True,
        help="experiment directory the ledger's cell tokens resolve under",
    )
    parser.add_argument("--project", default=None, help="default: WANDB_PROJECT or kda")
    parser.add_argument("--entity", default=None, help="default: WANDB_ENTITY")
    parser.add_argument("--group", default=None, help="default: cells-root name")
    parser.add_argument(
        "--name-template",
        default=None,
        help="run display name built from {task}/{flow}/{agents}/{seed}; "
        "default: the raw cell token",
    )
    parser.add_argument("--state", type=Path, default=None)
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)

    _load_env_file(
        Path(__file__).resolve().parents[3] / ".envs" / ".wandb_env", os.environ
    )
    cells_root = args.cells_root.resolve()
    group = args.group or cells_root.name
    project = args.project or os.environ.get("WANDB_PROJECT") or "kda"
    state_path = args.state or args.ledger.parent / "wandb-sync-state.json"

    while True:
        state = _load_state(state_path)
        before = dict(state)
        failed = False
        updates = collect_new_points(read_ledger(args.ledger), cells_root, state)
        for cell, points in updates.items():
            try:
                label = cell_label(cells_root, cell)
                cell_dir = cells_root.joinpath(*label.split("__"))
                _log_cell(
                    cell,
                    label,
                    points,
                    project=project,
                    entity=args.entity,
                    group=group,
                    name_template=args.name_template,
                    prompts=prompt_digests(cell_dir),
                    paused=read_paused(cell_dir),
                )
            except Exception as exc:  # noqa: BLE001 - W&B outage: retry this cell next pass
                print(
                    f"[wandb-sync] {cell}: not synced, will retry: {exc!r}", flush=True
                )
                state.pop(cell, None)
                if cell in before:
                    state[cell] = before[cell]
                failed = True
                continue
            last = points[-1]
            print(
                f"[wandb-sync] {cell}: +{len(points)} point(s), "
                f"speedup {last.speedup:.4f} (best {last.best_speedup:.4f})",
                flush=True,
            )
        _write_state(state_path, state)
        if args.once:
            return 1 if failed else 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
