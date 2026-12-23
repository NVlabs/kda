# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from kda.judge.evaluator import (
    AuthoritativeEvaluator,
    RawResult,
    SubmissionSpec,
    extract_archive,
)
from kda.judge.packaging import pack_submission, submit
from kda.tasks import resolve_task


def _runner(submission_dir, spec):
    return RawResult(
        rows=[{"id": "w", "axes": {"seq_len": 4096}, "passed": True, "speedup": 6.0}],
        benchmarks_sha="a" * 40,
        image_digest="sha256:" + "c" * 64,
        gpu_model="B300",
        driver_version="580",
        cuda_version="13.2",
    )


def test_pack_submission_whitelists_and_round_trips(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(): ...")
    (sol / "helper.cuh").write_text("// h")
    (sol / "notes.txt").write_text("excluded")  # non-whitelisted suffix
    tar = tmp_path / "s.tar.gz"
    names = pack_submission(sol, tar)
    assert names == ["solution/helper.cuh", "solution/kernel.py"]
    # the packed archive round-trips through the judge's whitelist extraction
    assert extract_archive(tar, tmp_path / "ex") == names


def test_submit_end_to_end_records_and_feeds_back(tmp_path):
    sol = tmp_path / "solution"
    sol.mkdir()
    (sol / "kernel.py").write_text("def run(): ...")
    spec = SubmissionSpec("sub-p", resolve_task("moe"), "solution/kernel.py")
    result = submit(
        sol,
        spec,
        AuthoritativeEvaluator(_runner),
        ledger_path=tmp_path / "l.csv",
        per_workload_dir=tmp_path / "pw",
        created_at_utc="t",
        work_dir=tmp_path / "wk",
    )
    assert result.correctness_passed is True
    assert result.ref.row_index == 1
    assert "ACCEPTED" in result.feedback


def test_submit_reuse_clears_stale_extract(tmp_path):
    wk = tmp_path / "wk"
    sol_two = tmp_path / "sol2"
    sol_two.mkdir()
    (sol_two / "kernel.py").write_text("x")
    (sol_two / "helper.cuh").write_text("// h")
    spec2 = SubmissionSpec("s2", resolve_task("moe"), "solution/kernel.py")
    common = {
        "ledger_path": tmp_path / "l.csv",
        "per_workload_dir": tmp_path / "pw",
        "created_at_utc": "t",
        "work_dir": wk,
    }
    evaluator = AuthoritativeEvaluator(_runner)
    submit(sol_two, spec2, evaluator, **common)
    # a later submission with only kernel.py must not leave the prior helper behind
    sol_one = tmp_path / "sol1"
    sol_one.mkdir()
    (sol_one / "kernel.py").write_text("x")
    submit(
        sol_one,
        SubmissionSpec("s3", resolve_task("moe"), "solution/kernel.py"),
        evaluator,
        **common,
    )
    assert not (wk / "extracted/solution/helper.cuh").exists()
