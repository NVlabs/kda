# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
import json

import pytest

from kda.judge.feedback import render_feedback
from kda.judge.ledger import (
    LEDGER_COLUMNS,
    PER_WORKLOAD_COLUMNS,
    append_report,
)
from kda.judge.progress import best_so_far, read_ledger
from kda.judge.report import Provenance, WorkloadResult, build_report, to_json


def _provenance():
    return Provenance(
        benchmarks_sha="a" * 40,
        artifact_digest="b" * 64,
        judge_image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="560.35.03",
        cuda_version="13.0",
    )


_WORKLOADS = (
    WorkloadResult("w-l-1", "large", True, "ok", 6.0),
    WorkloadResult("w-l-2", "large", True, "ok", 1.5),
    WorkloadResult("w-s-1", "small", True, "ok", 2.0),
    WorkloadResult("w-f", "large", False, "incorrect", None, "numerical mismatch"),
)


def _report(submission_id, workloads, source="authoritative"):
    return build_report(
        submission_id=submission_id,
        kernel="moe",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=_provenance(),
        workloads=workloads,
        source=source,
    )


def test_append_writes_summary_and_per_workload_csv(tmp_path):
    passing = tuple(w for w in _WORKLOADS if w.passed)
    ref = append_report(
        _report("sub-A", passing), tmp_path / "ledger.csv", tmp_path / "pw"
    )
    assert ref.row_index == 1

    rows = list(csv.DictReader((tmp_path / "ledger.csv").open()))
    assert list(rows[0]) == list(LEDGER_COLUMNS)
    assert float(rows[0]["large_geomean"]) == pytest.approx(3.0)
    assert float(rows[0]["small_geomean"]) == pytest.approx(2.0)
    assert rows[0]["gpu_model"] == "NVIDIA B300 SXM6 AC"

    with open(ref.per_workload_file) as f:
        pw_rows = list(csv.DictReader(f))
    assert list(pw_rows[0]) == list(PER_WORKLOAD_COLUMNS)
    assert len(pw_rows) == 3
    assert {r["size_class"] for r in pw_rows} == {"large", "small"}


def test_timing_mode_is_recorded_in_both_files(tmp_path):
    data = json.loads(to_json(_report("sub-A", _WORKLOADS)))
    data["provenance"]["timing_mode"] = "eager"
    ledger = tmp_path / "ledger.csv"
    ref = append_report(data, ledger, tmp_path / "pw")
    assert read_ledger(ledger)[0]["timing_mode"] == "eager"
    with open(ref.per_workload_file) as f:
        assert {row["timing_mode"] for row in csv.DictReader(f)} == {"eager"}


def test_row_index_increments(tmp_path):
    ledger, pw = tmp_path / "ledger.csv", tmp_path / "pw"
    append_report(
        _report("sub-A", tuple(w for w in _WORKLOADS if w.passed)), ledger, pw
    )
    ref2 = append_report(_report("sub-B", _WORKLOADS), ledger, pw)
    assert ref2.row_index == 2


def test_row_index_counts_only_its_own_cells_rows(tmp_path):
    ledger, pw = tmp_path / "ledger.csv", tmp_path / "pw"
    passing = tuple(w for w in _WORKLOADS if w.passed)
    append_report(_report("a-1", passing), ledger, pw, cell="a")
    append_report(_report("b-1", passing), ledger, pw, cell="b")
    append_report(_report("b-2", passing), ledger, pw, cell="b")
    assert append_report(_report("a-2", passing), ledger, pw, cell="a").row_index == 2


def test_records_cell_linkage(tmp_path):
    passing = tuple(w for w in _WORKLOADS if w.passed)
    append_report(
        _report("sub-A", passing),
        tmp_path / "ledger.csv",
        tmp_path / "pw",
        cell="cell-7",
    )
    rows = list(csv.DictReader((tmp_path / "ledger.csv").open()))
    assert rows[0]["cell"] == "cell-7"  # hard key back to the producing run


def test_concurrent_appends_do_not_corrupt_the_ledger(tmp_path):
    import threading

    ledger, pw = tmp_path / "ledger.csv", tmp_path / "pw"
    passing = tuple(w for w in _WORKLOADS if w.passed)
    n = 12
    barrier = threading.Barrier(n)

    def worker(i):
        barrier.wait()  # maximize contention on the shared ledger
        append_report(_report(f"sub-{i}", passing), ledger, pw, cell=f"c{i}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    rows = list(csv.DictReader(ledger.open()))
    assert len(rows) == n  # no lost or interleaved rows
    assert {r["submission_id"] for r in rows} == {f"sub-{i}" for i in range(n)}


def test_advisory_rejected_from_authoritative_ledger(tmp_path):
    advisory = _report(
        "sub-C", tuple(w for w in _WORKLOADS if w.passed), source="advisory"
    )
    with pytest.raises(ValueError, match="authoritative"):
        append_report(advisory, tmp_path / "ledger.csv", tmp_path / "pw")


def test_feedback_pass_is_concise_with_three_geomeans(tmp_path):
    passing = tuple(w for w in _WORKLOADS if w.passed)
    report = _report("sub-A", passing)
    ref = append_report(report, tmp_path / "ledger.csv", tmp_path / "pw")
    msg = render_feedback(report, ref)
    assert "ACCEPTED" in msg
    assert "large (primary): 3.0000x" in msg
    assert "small (guardrail): 2.0000x" in msg
    assert f"ledger row {ref.row_index}" in msg
    # no host path: it would name the experiment the agent runs in
    assert str(tmp_path) not in msg
    # concise: does not dump every workload id
    assert "w-l-1" not in msg


def test_feedback_reject_on_correctness(tmp_path):
    report = _report("sub-B", _WORKLOADS)
    ref = append_report(report, tmp_path / "ledger.csv", tmp_path / "pw")
    msg = render_feedback(report, ref)
    assert "REJECTED" in msg and "speed not ranked" in msg


def test_per_workload_file_is_recorded_relative_to_the_ledger(tmp_path):
    # A dedicated cell's judge sees both under another path than the host does.
    ledger, elsewhere = tmp_path / "judge/ledger.csv", tmp_path / "elsewhere"
    ref = append_report(_report("sub-A", _WORKLOADS), ledger, ledger.parent / "pw")
    append_report(_report("sub-B", _WORKLOADS), ledger, elsewhere)

    recorded = [row["per_workload_file"] for row in csv.DictReader(ledger.open())]
    assert recorded == ["pw/sub-A.csv", str(elsewhere / "sub-B.csv")]
    assert (ledger.parent / recorded[0]).samefile(ref.per_workload_file)


def _hidden_report(submission_id):
    return build_report(
        submission_id=submission_id,
        kernel="sparse_mla",
        created_at_utc="2026-07-14T09:00:00Z",
        provenance=_provenance(),
        workloads=(
            WorkloadResult(
                "v", "large", True, "ok", 9.0, baseline_ms=9.0, kernel_ms=1.0
            ),
            WorkloadResult(
                "h",
                "large",
                True,
                "ok",
                1.5,
                hidden=True,
                baseline_ms=3.0,
                kernel_ms=2.0,
                weight=2.0,
            ),
        ),
        scoring_mode="hidden",
        wall_time_s=321.5,
    )


def test_ledger_records_the_primary_score_and_the_row_times(tmp_path):
    ledger, pw = tmp_path / "ledger.csv", tmp_path / "pw"
    append_report(
        _report("sub-A", tuple(w for w in _WORKLOADS if w.passed)), ledger, pw
    )
    ref = append_report(_hidden_report("sub-B"), ledger, pw)

    rows = read_ledger(ledger)
    assert [(r["scoring_mode"], float(r["score"])) for r in rows] == [
        ("size_policy", pytest.approx(3.0)),  # the large geomean
        ("hidden", pytest.approx(1.5)),
    ]
    assert rows[1]["wall_time_s"] == "321.5"
    assert [p.score for p in best_so_far(rows)] == [pytest.approx(3.0)] * 2

    with open(ref.per_workload_file) as f:
        hidden = {r["workload_id"]: r for r in csv.DictReader(f)}["h"]
    assert [hidden[k] for k in ("hidden", "baseline_ms", "kernel_ms", "weight")] == [
        "True",
        "3.0",
        "2.0",
        "2.0",
    ]


def test_missing_score_is_not_inferred_from_geomeans():
    assert not best_so_far([{"correctness_passed": "True", "large_geomean": "3"}])


def test_mismatched_ledger_header_prevents_append(tmp_path):
    ledger = tmp_path / "ledger.csv"
    ledger.write_text("cell,submission_id\n")
    with pytest.raises(ValueError, match="Unexpected ledger columns"):
        append_report(_report("sub", _WORKLOADS), ledger, tmp_path / "pw")
    assert ledger.read_text() == "cell,submission_id\n"
