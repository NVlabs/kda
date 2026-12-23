# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile

import pytest

from kda.judge.evaluator import (
    RawResult,
    SubmissionRejected,
    SubmissionSpec,
    artifact_digest,
    evaluate,
    extract_archive,
)
from kda.judge.report import InvalidReport
from kda.tasks import resolve_task


def _make_tar(path, entries, *, symlink=None, big=None):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
        if big:
            info = tarfile.TarInfo(big)
            info.size = 3_000_000
            tar.addfile(info, io.BytesIO(b"x" * 3_000_000))


def test_extract_accepts_whitelisted_files(tmp_path):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(
        tar,
        [("solution/kernel.py", b"def run(): ..."), ("solution/helper.cuh", b"// h")],
    )
    out = tmp_path / "out"
    got = extract_archive(tar, out)
    assert got == ["solution/helper.cuh", "solution/kernel.py"]
    assert (out / "solution/kernel.py").read_bytes() == b"def run(): ..."


@pytest.mark.parametrize(
    "entries,kwargs,symlink,big",
    [
        ([("solution/../evil.py", b"x")], {}, None, None),  # path escape
        ([("/abs/kernel.py", b"x")], {}, None, None),  # absolute
        ([("harness/bench_common.py", b"x")], {}, None, None),  # outside prefix
        ([("solution/kernel.sh", b"x")], {}, None, None),  # bad suffix
        ([("solution/kernel.py", b"x")], {}, "solution/link.py", None),  # symlink
        ([("solution/kernel.py", b"x")], {}, None, "solution/big.py"),  # oversize
    ],
)
def test_extract_rejects_bad_submissions(tmp_path, entries, kwargs, symlink, big):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, entries, symlink=symlink, big=big)
    with pytest.raises(SubmissionRejected):
        extract_archive(tar, tmp_path / "out", **kwargs)


def test_extract_rejects_too_many_files(tmp_path):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, [(f"solution/f{i}.py", b"x") for i in range(40)])
    with pytest.raises(SubmissionRejected, match="too many"):
        extract_archive(tar, tmp_path / "out", max_files=32)


def test_artifact_digest_is_stable(tmp_path):
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/kernel.py").write_bytes(b"abc")
    d1 = artifact_digest(tmp_path, ["solution/kernel.py"])
    d2 = artifact_digest(tmp_path, ["solution/kernel.py"])
    assert d1 == d2 and len(d1) == 64


def _stub_runner(submission_dir, spec):
    return RawResult(
        rows=[
            {"id": "w1", "axes": {"seq_len": 8}, "passed": True, "speedup": 2.0},
            {"id": "w2", "axes": {"seq_len": 4096}, "passed": True, "speedup": 6.0},
            {
                "id": "w3",
                "axes": {"seq_len": 900},
                "passed": False,
                "speedup": None,
                "note": "batch invariance candidate run: size=64",
            },
        ],
        benchmarks_sha="a" * 40,
        image_digest="sha256:" + "c" * 64,
        gpu_model="NVIDIA B300 SXM6 AC",
        driver_version="580.126.09",
        cuda_version="13.2",
    )


def test_reject_mixed_timing_modes(tmp_path):
    from kda.judge.report import InvalidReport

    def inconsistent(directory, spec):
        raw = _stub_runner(directory, spec)
        raw.rows[0]["timing_mode"] = "cuda_graph"
        raw.rows[1]["timing_mode"] = "eager"
        return raw

    spec = SubmissionSpec("sub-1", resolve_task("moe"), "solution/kernel.py")
    with pytest.raises(InvalidReport, match="timing_mode"):
        evaluate(
            spec,
            tmp_path,
            [],
            inconsistent,
            check_syntax=False,
            created_at_utc="2026-07-14T10:00:00Z",
        )


def test_evaluate_builds_authoritative_report(tmp_path):
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/kernel.py").write_bytes(b"def run(): ...")
    spec = SubmissionSpec("sub-1", resolve_task("moe"), "solution/kernel.py")
    report = evaluate(
        spec,
        tmp_path,
        ["solution/kernel.py"],
        _stub_runner,
        created_at_utc="2026-07-14T10:00:00Z",
    )
    assert report.source == "authoritative"
    assert report.correctness_passed is False  # w3 failed
    assert report.geomeans.large == pytest.approx(6.0)  # only w2 scored large
    assert report.geomeans.small == pytest.approx(2.0)
    assert report.provenance.gpu_model == "NVIDIA B300 SXM6 AC"
    assert report.provenance.cuda_version == "13.2"
    # a failed workload is recorded as incorrect, excluded from geomeans
    statuses = {w.workload_id: w.status for w in report.workloads}
    assert statuses["w3"] == "incorrect"
    notes = {w.workload_id: w.note for w in report.workloads}
    assert notes["w3"] == "batch invariance candidate run: size=64"


def _tar_with_member(path, info_type, name, linkname=""):
    with tarfile.open(path, "w:gz") as tar:
        good = tarfile.TarInfo("solution/kernel.py")
        good.size = 1
        tar.addfile(good, io.BytesIO(b"x"))
        m = tarfile.TarInfo(name)
        m.type = info_type
        m.linkname = linkname
        tar.addfile(m)


@pytest.mark.parametrize(
    "info_type,name,link",
    [
        (tarfile.LNKTYPE, "solution/hard.py", "solution/kernel.py"),  # hardlink
        (tarfile.FIFOTYPE, "solution/fifo", ""),  # fifo
        (tarfile.CHRTYPE, "solution/dev", ""),  # char device
    ],
)
def test_extract_rejects_special_member_types(tmp_path, info_type, name, link):
    tar = tmp_path / "sub.tar.gz"
    _tar_with_member(tar, info_type, name, link)
    with pytest.raises(SubmissionRejected):
        extract_archive(tar, tmp_path / "out")


def test_extract_rejects_interior_traversal(tmp_path):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, [("solution/a/../../../etc/evil.py", b"x")])
    with pytest.raises(SubmissionRejected):
        extract_archive(tar, tmp_path / "out")


def test_extract_accepts_nested_directory(tmp_path):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, [("solution/sub/kernel.py", b"k")])
    got = extract_archive(tar, tmp_path / "out")
    assert got == ["solution/sub/kernel.py"]
    assert (tmp_path / "out/solution/sub/kernel.py").read_bytes() == b"k"


def test_extract_is_atomic_nothing_written_on_reject(tmp_path):
    # a good file followed by a symlink must leave ZERO files on disk
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, [("solution/kernel.py", b"good")], symlink="solution/evil.py")
    out = tmp_path / "out"
    with pytest.raises(SubmissionRejected):
        extract_archive(tar, out)
    assert not list(out.rglob("*.py"))


def test_extract_rejects_too_many_members(tmp_path):
    tar = tmp_path / "sub.tar.gz"
    _make_tar(tar, [(f"solution/f{i}.py", b"x") for i in range(20)])
    with pytest.raises(SubmissionRejected, match="archive entries"):
        extract_archive(tar, tmp_path / "out", max_members=5)


def _one_row_runner(row):
    def runner(submission_dir, spec):
        return RawResult(
            rows=[row],
            benchmarks_sha="a" * 40,
            image_digest="sha256:" + "c" * 64,
            gpu_model="B300",
            driver_version="580",
            cuda_version="13.2",
        )

    return runner


def _eval_one(tmp_path, row):
    (tmp_path / "solution").mkdir(exist_ok=True)
    (tmp_path / "solution/kernel.py").write_bytes(b"x")
    spec = SubmissionSpec("s", resolve_task("moe"), "solution/kernel.py")
    return evaluate(
        spec,
        tmp_path,
        ["solution/kernel.py"],
        _one_row_runner(row),
        created_at_utc="t",
    )


def test_evaluate_candidate_only_and_error_status(tmp_path):
    # passed with no speedup -> candidate_only
    r = _eval_one(
        tmp_path, {"id": "w", "axes": {"seq_len": 8}, "passed": True, "speedup": None}
    )
    assert r.workloads[0].status == "candidate_only"
    # runner-marked runtime error on a failed row -> error (not incorrect)
    r = _eval_one(
        tmp_path,
        {
            "id": "w",
            "axes": {"seq_len": 8},
            "passed": False,
            "speedup": None,
            "status": "error",
        },
    )
    assert r.workloads[0].status == "error"


def test_evaluate_keeps_public_diagnostics_and_drops_holdout_ones(tmp_path):
    diagnostics = {"tensors": [{"name": "output", "matched": 0.5, "bins": {}}]}
    failed = {
        "id": "w",
        "axes": {"seq_len": 8},
        "passed": False,
        "speedup": None,
        "note": "numerical mismatch",
        "diagnostics": diagnostics,
    }
    assert _eval_one(tmp_path, failed).workloads[0].diagnostics == diagnostics
    # a passing row's diagnostics are irrelevant and dropped
    passed = {**failed, "passed": True}
    assert _eval_one(tmp_path, passed).workloads[0].diagnostics is None
    # the holdout is opaque whatever the runner hands over
    holdout = {**failed, "id": "holdout"}
    assert _eval_one(tmp_path, holdout).workloads[0].diagnostics is None
    # and so is a hidden (judge-only) workload, which the report marks
    hidden = _eval_one(tmp_path, {**failed, "hidden": True}).workloads[0]
    assert hidden.hidden and hidden.diagnostics is None
    assert not _eval_one(tmp_path, failed).workloads[0].hidden


def test_evaluate_rejects_nonfinite_speedup(tmp_path):
    from kda.judge.report import InvalidReport

    with pytest.raises(InvalidReport):
        _eval_one(
            tmp_path,
            {
                "id": "w",
                "axes": {"seq_len": 8},
                "passed": True,
                "speedup": float("inf"),
            },
        )


def test_inference_member_and_full_uuid_survive_into_authoritative_report(tmp_path):
    (tmp_path / "solution").mkdir()
    (tmp_path / "solution/kernel.py").write_text("def run(): ...")

    def runner(submission_dir, spec):
        raw = _stub_runner(submission_dir, spec)
        raw.rows[0].update(source_definition="member-a", uuid="full-workload-uuid")
        return raw

    report = evaluate(
        SubmissionSpec("sub-1", resolve_task("moe"), "solution/kernel.py"),
        tmp_path,
        ["solution/kernel.py"],
        runner,
        created_at_utc="2026-10-19T00:00:00Z",
    )
    assert report.workloads[0].workload_id == "member-a:full-workload-uuid"
    assert report.workloads[1].workload_id == "w2"


def test_evaluate_classifies_holdout_as_large_regardless_of_axes(tmp_path):
    r = _eval_one(
        tmp_path,
        {
            "id": "holdout",
            "axes": {"total_tokens": 4096},
            "passed": True,
            "speedup": None,
        },
    )
    assert r.workloads[0].size_class == "large"


def _rows_runner(rows, wall_time_s=None):
    def runner(submission_dir, spec):
        return RawResult(
            rows=rows,
            benchmarks_sha="a" * 40,
            image_digest="sha256:" + "c" * 64,
            gpu_model="NVIDIA B300 SXM6 AC",
            driver_version="580.126.09",
            cuda_version="13.2",
            wall_time_s=wall_time_s,
        )

    return runner


def _evaluate(tmp_path, task, runner):
    (tmp_path / "solution").mkdir(exist_ok=True)
    (tmp_path / "solution/kernel.py").write_bytes(b"def run(): ...")
    return evaluate(
        SubmissionSpec("sub-h", task, "solution/kernel.py"),
        tmp_path,
        ["solution/kernel.py"],
        runner,
        created_at_utc="2026-07-14T10:00:00Z",
    )


_TIMED = {"passed": True, "axes": {}, "status": "ok"}


def test_evaluate_scores_a_hidden_task_from_its_row_times(tmp_path, hidden_task):
    task = hidden_task()
    rows = [
        # A public row's weight means nothing.
        {**_TIMED, "id": "v", "weight": 0, "speedup": 4.0},
        {**_TIMED, "id": "v", "speedup": 4.0, "baseline_ms": 4.0, "kernel_ms": 1.0},
        {
            **_TIMED,
            "id": "h",
            "hidden": True,
            "timed": True,
            "weight": 2,
            "speedup": 1.5,
            "baseline_ms": 3.0,
            "kernel_ms": 2.0,
        },
        {
            **_TIMED,
            "id": "p",
            "hidden": True,
            "timed": False,
            "weight": 1,
            "status": "candidate_only",
        },
    ]
    report = _evaluate(tmp_path, task, _rows_runner(rows, wall_time_s=88.0))
    assert (report.scoring_mode, report.score) == ("hidden", pytest.approx(1.5))
    assert report.wall_time_s == 88.0
    public, _, hidden, probe = report.workloads
    assert public.weight == 1.0
    assert (hidden.baseline_ms, hidden.kernel_ms, hidden.weight) == (3.0, 2.0, 2)
    assert (hidden.timed, probe.timed) == (True, False)


def test_size_policy_ignores_workload_weights(tmp_path):
    row = {**_TIMED, "id": "w", "hidden": True, "weight": 0, "speedup": 2.0}
    rows = [{**row, "axes": {"total_tokens": 8192}}]
    report = _evaluate(tmp_path, resolve_task("kda_forward"), _rows_runner(rows))
    assert report.score == pytest.approx(2.0)
    assert report.workloads[0].weight == 1.0


def test_a_hidden_run_missing_a_timed_hidden_row_is_not_scored(tmp_path, hidden_task):
    row = {**_TIMED, "hidden": True, "speedup": 2.0, "baseline_ms": 2.0}
    rows = [
        {**row, "id": "h1", "kernel_ms": 1.0},
        {**row, "id": "h2", "kernel_ms": 1.0},
    ]
    task = hidden_task(timed=2)
    assert _evaluate(tmp_path, task, _rows_runner(rows)).score == pytest.approx(2.0)
    with pytest.raises(InvalidReport, match="did not time every timed judge-only row"):
        _evaluate(tmp_path, task, _rows_runner(rows[:1]))
