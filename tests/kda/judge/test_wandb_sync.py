# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import datetime as dt
import json
from pathlib import Path

import pytest

from kda.judge import wandb_sync
from kda.judge.wandb_sync import (
    _load_env_file,
    _read_claude_usage,
    _read_codex_usage,
    cell_points,
    collect_new_points,
    prompt_digests,
    read_paused,
    read_usage_events,
)

CELL = "kda_forward__flame_chase__fable5max__0"


def _claude_entry(ts, message_id, output_tokens, model="claude-opus-5-5", **usage):
    return {
        "timestamp": ts,
        "message": {
            "id": message_id,
            "model": model,
            "usage": {"output_tokens": output_tokens, **usage},
        },
    }


def _codex_entry(ts, total_output_tokens, **total):
    return {
        "timestamp": ts,
        "type": "event_msg",
        "payload": {
            "type": "token_count",
            "info": {
                "total_token_usage": {"output_tokens": total_output_tokens, **total}
            },
        },
    }


def _codex_model(ts, model="gpt-6.1-sol"):
    return {"timestamp": ts, "type": "turn_context", "payload": {"model": model}}


def _write_jsonl(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def _row(ts, sid, passed, large, cell=CELL):
    return {
        "ts_utc": ts,
        "submission_id": sid,
        "cell": cell,
        "kernel": "kda_forward",
        "correctness_passed": "True" if passed else "False",
        "large_geomean": str(large),
        "score": str(large),
    }


def _stage_cell(cells_root):
    cell_dir = cells_root.joinpath(*CELL.split("__"))
    _write_jsonl(
        cell_dir / ".claude/projects/-workspace/session.jsonl",
        [
            # The same response repeats once per content block: count it once.
            _claude_entry("2026-08-28T01:00:00.000Z", "msg_a", 500),
            _claude_entry("2026-08-28T01:00:01.000Z", "msg_a", 500),
            _claude_entry("2026-08-28T02:00:00.000Z", "msg_b", 300),
            {"timestamp": "2026-08-28T02:30:00.000Z", "message": {"usage": {}}},
        ],
    )
    _write_jsonl(
        cell_dir / ".runs/codex/sessions/2026/08/28/rollout.jsonl",
        [
            _codex_model("2026-08-28T01:29:00.000Z"),
            _codex_entry("2026-08-28T01:30:00.000Z", 400),
            _codex_entry("2026-08-28T03:00:00.000Z", 1000),
            # A resumed rollout appends with a fresh cumulative counter.
            _codex_entry("2026-08-28T04:00:00.000Z", 250),
        ],
    )
    return cell_dir


def test_read_usage_events_merges_dedups_and_deltas(tmp_path):
    cell_dir = _stage_cell(tmp_path)
    events = [(ts.isoformat(), delta) for ts, delta, _ in read_usage_events(cell_dir)]
    assert events == [
        ("2026-08-28T01:00:00+00:00", 500),
        ("2026-08-28T01:30:00+00:00", 400),
        ("2026-08-28T02:00:00+00:00", 300),
        ("2026-08-28T03:00:00+00:00", 600),
        ("2026-08-28T04:00:00+00:00", 250),
    ]


def test_read_usage_events_reads_sessions_humanize_keeps_in_its_run(tmp_path):
    cell_dir = tmp_path.joinpath(*CELL.split("__"))
    run = (
        cell_dir
        / ".local/share/hmz/epics/-workspace-repo/20261005T054052.736Z-edd9e3/sessions"
    )
    _write_jsonl(
        run / "claude/projects/-workspace-repo/session.jsonl",
        [_claude_entry("2026-08-28T01:00:00.000Z", "msg_a", 500)],
    )
    _write_jsonl(
        run / "claude/projects/-workspace-repo/session/subagents/agent-a.jsonl",
        [_claude_entry("2026-08-28T01:10:00.000Z", "msg_b", 50)],
    )
    _write_jsonl(
        run / "codex/sessions/2026/08/28/rollout.jsonl",
        [
            _codex_model("2026-08-28T01:59:00.000Z"),
            _codex_entry("2026-08-28T02:00:00.000Z", 70),
        ],
    )
    assert [tokens for _, tokens, _ in read_usage_events(cell_dir)] == [500, 50, 70]


@pytest.mark.parametrize("kept", ["sessions", "archived_sessions"])
def test_read_usage_events_reads_codex_rollouts_codex_keeps_itself(tmp_path, kept):
    _write_jsonl(
        tmp_path / ".codex" / kept / "2026/08/28/rollout.jsonl",
        [
            _codex_model("2026-08-28T01:59:00.000Z"),
            _codex_entry("2026-08-28T02:00:00.000Z", 29),
        ],
    )
    assert [tokens for _, tokens, _ in read_usage_events(tmp_path)] == [29]


def test_read_usage_events_reads_a_transcript_moved_while_it_is_read(
    tmp_path, monkeypatch
):
    old = tmp_path / ".codex/sessions/rollout.jsonl"
    _write_jsonl(
        old,
        [
            _codex_model("2026-08-28T01:59:00.000Z"),
            _codex_entry("2026-08-28T02:00:00.000Z", 500),
        ],
    )
    read_text = Path.read_text

    def moving(path, *args, **kwargs):
        if path == old:
            new = tmp_path / ".codex/archived_sessions"
            new.mkdir()
            old.rename(new / old.name)
            monkeypatch.setattr(Path, "read_text", read_text)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", moving)
    assert [tokens for _, tokens, _ in read_usage_events(tmp_path)] == [500]


def test_usage_is_priced_by_kind(tmp_path):
    _write_jsonl(
        tmp_path / ".claude/projects/-workspace/s.jsonl",
        [
            _claude_entry(
                "2026-08-28T01:00:00.000Z",
                "msg_a",
                1_000_000,
                input_tokens=1_000_000,
                cache_creation_input_tokens=1_000_000,
                cache_read_input_tokens=1_000_000,
            ),
            _claude_entry("2026-08-28T01:01:00.000Z", "msg_b", 10, model="unlisted"),
        ],
    )
    # 3M input, 1M of it cached; then the same totals again, which spend nothing
    total = {"input_tokens": 3_000_000, "cached_input_tokens": 1_000_000}
    _write_jsonl(
        tmp_path / ".runs/codex/sessions/r.jsonl",
        [
            _codex_model("2026-08-28T00:59:00.000Z"),
            _codex_entry("2026-08-28T01:00:00.000Z", 1_000_000, **total),
            _codex_entry("2026-08-28T01:01:00.000Z", 1_000_000, **total),
        ],
    )
    claude = [dollars for _, _, dollars in _read_claude_usage(tmp_path)]
    codex = [dollars for _, _, dollars in _read_codex_usage(tmp_path)]
    assert claude == [pytest.approx(4.0 + 5.0 + 0.2 + 20.0), None]
    assert codex == [pytest.approx(2 * 2.0 + 0.1 + 10.0)]


def test_cell_points_lose_the_cost_axis_to_unpriced_usage():
    at = dt.datetime(2026, 8, 28, 1, tzinfo=dt.UTC)
    rows = [_row("2026-08-28T02:00:00Z", "s1", True, 1.1)]
    assert cell_points(rows, [(at, 10, 1.5)])[0].cost_usd == 1.5
    assert cell_points(rows, [(at, 10, 1.5), (at, 5, None)])[0].cost_usd is None


def test_cell_points_join_tokens_and_elapsed(tmp_path):
    events = read_usage_events(_stage_cell(tmp_path))
    rows = [
        _row("2026-08-28T02:30:00Z", "s1", True, 0.5),
        _row("2026-08-28T03:30:00Z", "s2", False, ""),  # not a point, keeps its index
        _row("2026-08-28T05:00:00Z", "s3", True, 0.4),  # worse: best holds
    ]
    points = cell_points(rows, events)
    assert [p.row_index for p in points] == [0, 2]
    first, second = points
    assert first.output_tokens == 1200  # 500 + 400 + 300, before the 03:00 event
    assert first.elapsed_hours == 1.5  # from the first agent event at 01:00
    assert (first.speedup, first.best_speedup) == (0.5, 0.5)
    assert second.output_tokens == 2050
    assert (second.speedup, second.best_speedup) == (0.4, 0.5)


def test_cell_points_without_traces_start_at_first_row():
    points = cell_points([_row("2026-08-28T02:00:00Z", "s1", True, 1.1)], [])
    assert points[0].elapsed_hours == 0.0
    assert points[0].output_tokens == 0


def test_cell_points_leave_out_paused_spans(tmp_path):
    runs = tmp_path / ".runs"
    runs.mkdir()
    (runs / "paused_utc").write_text("2026-08-28T03:00:00Z 2026-08-28T04:30:00Z\n")
    rows = [
        _row("2026-08-28T02:00:00Z", "s1", True, 1.1),
        _row("2026-08-28T05:00:00Z", "s2", True, 1.2),
    ]
    points = cell_points(rows, [], read_paused(tmp_path))
    assert [p.elapsed_hours for p in points] == [0.0, 1.5]


def test_collect_new_points_is_incremental(tmp_path):
    _stage_cell(tmp_path)
    rows = [
        _row("2026-08-28T02:30:00Z", "s1", True, 0.5),
        _row("2026-08-28T03:30:00Z", "s2", True, 0.7),
    ]
    state = {}
    first = collect_new_points(rows, tmp_path, state)
    assert [p.submission_id for p in first[CELL]] == ["s1", "s2"]
    assert state == {CELL: 2}

    # Nothing new: no updates, even though the rows are still in the ledger.
    assert collect_new_points(rows, tmp_path, state) == {}

    rows.append(_row("2026-08-28T05:00:00Z", "s3", True, 0.9))
    third = collect_new_points(rows, tmp_path, state)
    assert [p.submission_id for p in third[CELL]] == ["s3"]
    assert third[CELL][0].best_speedup == 0.9

    # A cell whose directory is missing still syncs its time axis.
    rows.append(_row("2026-08-28T06:00:00Z", "s4", True, 2.0, cell="moe__f__a__1"))
    missing = collect_new_points(rows, tmp_path, state)
    assert missing["moe__f__a__1"][0].output_tokens == 0


def test_load_env_file_fills_without_overriding(tmp_path):
    env_file = tmp_path / ".wandb_env"
    env_file.write_text(
        "# comment\n"
        "WANDB_API_KEY=from-file\n"
        "WANDB_ENTITY=someone\n"
        "not a key value pair\n"
    )
    environ = {"WANDB_ENTITY": "explicit"}
    _load_env_file(env_file, environ)
    assert environ == {"WANDB_API_KEY": "from-file", "WANDB_ENTITY": "explicit"}

    untouched = {}
    _load_env_file(tmp_path / "missing", untouched)
    assert untouched == {}


def test_prompt_digests_name_the_documents_a_cell_was_given(tmp_path):
    import hashlib

    cell_dir = tmp_path.joinpath(*CELL.split("__"))
    (cell_dir / "repo").mkdir(parents=True)
    (cell_dir / "TASK.md").write_text("task v2\n")
    assert prompt_digests(cell_dir) == {
        "task_md_sha256": hashlib.sha256(b"task v2\n").hexdigest(),
        "agents_md_sha256": None,
    }


def test_cell_label_resolves_an_opaque_store_token(tmp_path):
    from kda.judge.wandb_sync import cell_label

    store, root = tmp_path / "store", tmp_path / "experiment"
    (store / "c123.judge").mkdir(parents=True)
    (store / "c123").mkdir()
    (store / "c123" / "cell.env").write_text(
        "GPU=0\nLABEL=kda_forward__flow__agent__s1\n"
    )
    (root / ".judge" / "cells").mkdir(parents=True)
    (root / ".judge" / "cells" / "c123").symlink_to(store / "c123.judge")
    assert cell_label(root, "c123") == "kda_forward__flow__agent__s1"
    assert cell_label(root, "a__b__c__d") == "a__b__c__d"


def test_a_failed_upload_is_retried_on_the_next_pass(tmp_path, monkeypatch, capsys):
    _stage_cell(tmp_path)
    ledger = tmp_path / "ledger.csv"
    rows = [_row("2026-08-28T02:30:00Z", "s1", True, 0.5)]
    ledger.write_text(
        ",".join(rows[0]) + "\n" + "\n".join(",".join(r.values()) for r in rows) + "\n"
    )
    calls = []

    def log_cell(cell, label, points, **_):
        calls.append([p.submission_id for p in points])
        if len(calls) == 1:
            raise RuntimeError("HTTP 503")

    monkeypatch.setattr(wandb_sync, "_log_cell", log_cell)
    argv = ["--ledger", str(ledger), "--cells-root", str(tmp_path), "--once"]
    assert wandb_sync.main(argv) == 1
    assert "not synced, will retry" in capsys.readouterr().out
    assert wandb_sync.main(argv) == 0
    assert calls == [["s1"], ["s1"]]
    assert wandb_sync.main(argv) == 0
    assert len(calls) == 2


def _write_ledger(tmp_path, rows):
    ledger = tmp_path / "ledger.csv"
    ledger.write_text(
        ",".join(rows[0]) + "\n" + "\n".join(",".join(r.values()) for r in rows) + "\n"
    )
    return ledger


def test_a_cell_without_a_label_does_not_stop_the_other_cells(
    tmp_path, monkeypatch, capsys
):
    """A --store cell whose cell.env is gone is one cell, not the whole experiment."""
    _stage_cell(tmp_path)
    rows = [
        _row("2026-08-28T02:30:00Z", "s1", True, 0.5),
        _row("2026-08-28T03:30:00Z", "s2", True, 0.7, cell="c9"),
    ]
    ledger = _write_ledger(tmp_path, rows)
    synced = []
    monkeypatch.setattr(
        wandb_sync, "_log_cell", lambda cell, label, points, **_: synced.append(cell)
    )
    argv = ["--ledger", str(ledger), "--cells-root", str(tmp_path), "--once"]
    assert wandb_sync.main(argv) == 0
    assert synced == [CELL]
    assert "skipped, no cell label" in capsys.readouterr().out
    # Its index never advanced, so it is still owed once the label resolves.
    assert json.loads((tmp_path / "wandb-sync-state.json").read_text()) == {CELL: 1}

    store = tmp_path / "store" / "c9"
    store.mkdir(parents=True)
    (store / "cell.env").write_text("LABEL=moe__f__a__1\n")
    (tmp_path / ".judge" / "cells").mkdir(parents=True)
    (tmp_path / ".judge" / "cells" / "c9").symlink_to(store)
    assert wandb_sync.main(argv) == 0
    assert synced == [CELL, "c9"]


def test_a_torn_state_file_resyncs_instead_of_failing(tmp_path, monkeypatch, capsys):
    _stage_cell(tmp_path)
    ledger = _write_ledger(tmp_path, [_row("2026-08-28T02:30:00Z", "s1", True, 0.5)])
    state_path = tmp_path / "wandb-sync-state.json"
    state_path.write_text('{"' + CELL + '": 1')  # a kill landed mid-write
    synced = []
    monkeypatch.setattr(
        wandb_sync, "_log_cell", lambda cell, label, points, **_: synced.append(cell)
    )
    argv = ["--ledger", str(ledger), "--cells-root", str(tmp_path), "--once"]
    assert wandb_sync.main(argv) == 0
    assert "unreadable sync state" in capsys.readouterr().out
    assert synced == [CELL]
    assert json.loads(state_path.read_text()) == {CELL: 1}


def test_the_state_write_replaces_the_file_in_one_step(tmp_path, monkeypatch):
    _stage_cell(tmp_path)
    ledger = _write_ledger(tmp_path, [_row("2026-08-28T02:30:00Z", "s1", True, 0.5)])
    state_path = tmp_path / "wandb-sync-state.json"
    state_path.write_text('{"keep_me": 7}\n')
    monkeypatch.setattr(wandb_sync, "_log_cell", lambda *_, **__: None)

    def interrupted(src, dst):
        Path(src).unlink()
        raise OSError("killed between the write and the rename")

    monkeypatch.setattr(wandb_sync.os, "replace", interrupted)
    with pytest.raises(OSError, match="killed between"):
        wandb_sync.main(
            ["--ledger", str(ledger), "--cells-root", str(tmp_path), "--once"]
        )
    assert json.loads(state_path.read_text()) == {"keep_me": 7}
    assert not list(tmp_path.glob(".wandb-sync-state.json*"))
