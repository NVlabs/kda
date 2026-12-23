# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from kda.judge.progress import best_metric, best_so_far


def _row(ts, sid, passed, large, small=None, *, kernel="moe"):
    row = {
        "ts_utc": ts,
        "submission_id": sid,
        "kernel": kernel,
        "correctness_passed": "True" if passed else "False",
        "large_geomean": str(large),
        "score": str(large),
    }
    if small is not None:
        row["small_geomean"] = str(small)
    return row


def test_best_so_far_is_monotonic_and_skips_failures():
    rows = [
        _row("2026-07-14T10:00:00Z", "s1", True, 0.6),
        _row("2026-07-14T10:05:00Z", "s2", False, ""),  # failed -> not a point
        _row("2026-07-14T10:10:00Z", "s3", True, 0.55),  # worse -> best holds
        _row("2026-07-14T10:15:00Z", "s4", True, 1.2),
    ]
    assert [round(p.score, 2) for p in best_so_far(rows)] == [0.6, 0.6, 1.2]


def test_best_so_far_excludes_nan():
    rows = [_row("t1", "s1", True, "nan"), _row("t2", "s2", True, 1.5)]
    assert [p.score for p in best_so_far(rows)] == [1.5]


def test_best_metric_is_max_over_passing_rows():
    rows = [
        _row("t1", "s1", True, 1.0, small=2.0),
        _row("t2", "s2", False, 9.0, small=9.0),  # failed -> ignored
        _row("t3", "s3", True, 1.0, small=1.4),
    ]
    assert best_metric(rows, "small_geomean") == 2.0
    rows.append(_row("t4", "s4", True, 1.0, small=8.0, kernel="gdn_prefill"))
    assert best_metric(rows, "small_geomean", kernel="moe") == 2.0
    assert best_metric(rows, "small_geomean", kernel="gdn_prefill") == 8.0
    assert best_metric([], "small_geomean") is None


def test_best_metric_for_a_cell_ignores_every_other_cell():
    rows = [
        {**_row("t1", "s1", True, 1.0, small=2.0), "cell": "a"},
        {**_row("t2", "s2", True, 1.0, small=9.0), "cell": "b"},
    ]
    assert best_metric(rows, "small_geomean", kernel="moe", cell="a") == 2.0


def test_best_so_far_ranks_by_the_score_column_when_rows_have_one():
    # A hidden-scored task's score is not its large geomean.
    rows = [
        {**_row("t1", "s1", True, 9.0), "score": "1.1"},
        {**_row("t2", "s2", True, 0.5), "score": "1.4"},
        {**_row("t3", "s3", True, 9.0), "score": ""},  # unscored -> not a point
    ]
    assert [p.score for p in best_so_far(rows)] == [1.1, 1.4]
