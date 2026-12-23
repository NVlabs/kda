# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private accuracy records travel with authenticated rows, outside timing and feedback."""

import json
import math

import pytest

from kda.harness.size_policy import SizePolicy
from kda.judge.evaluator import RawResult, SubmissionSpec, evaluate
from kda.judge.feedback import render_feedback
from kda.judge.ledger import append_report
from kda.judge.runner import EvaluationError, parse_verified
from kda.tasks import resolve_task

torch = pytest.importorskip("torch")


def test_raw_errors_and_custom_metrics():
    from kda.harness import accuracy, verify

    def custom(got, ref, ctx):
        ctx.record_metric("variant", "rounded")
        ctx.record_metric("worst_tile", 0.2, limit=0.3)
        return True, 999, 456, 0.98, "ok"

    verifier = verify.per_output(
        {
            "y": verify.custom(custom, name="tile", valid_last="valid"),
            "indices": verify.exact(),
        }
    )
    x = torch.tensor([[3.0, 4.0, 1000.0]])
    y = torch.tensor([[4.0, 2.0, -1000.0]])
    ids = torch.tensor([1, 2])
    events = []
    with accuracy.capture(events, "eager"):
        result = verifier.check((y, ids), (x, ids, {"valid": 2}))
    assert result == (True, 999, 456, 0.98, "ok")
    stats, exact = events[0]["outputs"]
    assert stats["output"] == "y" and stats["check"] == "tile"
    assert "max_abs_error" not in stats
    assert stats["matched_ratio"] == 0.98
    assert stats["metrics"]["variant"]["value"] == "rounded"
    assert stats["metrics"]["worst_tile"] == {"value": 0.2, "limit": 0.3}
    assert exact["mismatches"] == 0 and exact["passed"]
    assert accuracy.begin() is None


def test_default_atol_scales_per_output_and_can_be_disabled():
    from kda.harness import accuracy, verify
    from kda.harness.bench_common import diagnose_outputs

    ref = (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 100.0]))
    got = (torch.tensor([9e-5, 1.0]), torch.tensor([9e-5, 100.0]))
    events = []
    with accuracy.capture(events, "eager"):
        assert not verify.make_verify_fn()(got, ref, entry={})[0]
    limits = [out["limits"] for out in events[0]["outputs"]]
    assert [x["effective_atol"] for x in limits] == pytest.approx(
        [1e-4 / math.sqrt(2), 1e-2 / math.sqrt(2)]
    )
    assert all(x["scale_atol_by_rms"] for x in limits)
    assert verify.make_verify_fn()(got, ref, entry={"scale_atol_by_rms": False})[0]
    report = diagnose_outputs(got, ref, 1e-4, 1e-3)
    assert [x["matched"] for x in report["tensors"]] == [0.5, 1.0]


def test_zero_reference_has_no_rms_allowance():
    from kda.harness import accuracy, verify

    check = verify.make_verify_fn()
    zero, noise = torch.zeros(2), torch.full((2,), 1e-6)
    events = []
    with accuracy.capture(events, "eager"):
        assert check(zero, zero, entry={})[0]
        assert not check(noise, zero, entry={})[0]
    assert events[-1]["outputs"][0]["limits"]["effective_atol"] == 0
    assert check(noise, zero, entry={"scale_atol_by_rms": False})[0]


def test_diagnostics_follow_workload_and_output_limits():
    from kda.harness import bench_common, verify

    ref = torch.tensor([0.0, 1.0])
    got = torch.tensor([0.009, 1.015])
    entry = {"scale_atol_by_rms": False, "comparison": "additive"}
    report, error = bench_common._diagnose_failure(
        entry, ((), got, ref), None, 0.01, 0.01, True, "absolute_or_relative", None
    )
    assert not error and report["tensors"][0]["matched"] == 1.0

    verifier = verify.per_output(
        {
            "fixed": verify.allclose(
                0.01, 0.01, scale_atol_by_rms=False, comparison="additive"
            ),
            "scaled": verify.allclose(),
        }
    )
    report, error = bench_common._diagnose_failure(
        {},
        ((), [got, got], [ref, ref]),
        None,
        1e-4,
        1e-3,
        True,
        "absolute_or_relative",
        verifier,
    )
    assert not error and [x["matched"] for x in report["tensors"]] == [1.0, 0.0]

    ref = torch.tensor([1e30, 0.0])
    got = torch.tensor([1e30, 1e27])
    assert not verify.make_verify_fn()(got, ref, entry={})[0]
    assert (
        bench_common.diagnose_outputs(got, ref, 1e-4, 1e-3)["tensors"][0]["matched"]
        == 0.5
    )


def test_diagnostics_use_only_live_elements_of_composite_check():
    from kda.harness import bench_common, verify

    got = torch.tensor([[0.002, 1.0, -1e6]])
    ref = torch.tensor([[0.0, 1.0, 1e6]])
    check = verify.all_of(verify.allclose(valid_last="n"), verify.exact())
    report = bench_common.diagnose_outputs(
        got,
        (ref, {"n": 2}),
        1.0,
        1.0,
        checks=check,
        structure_fn=lambda _: (
            "x",
            {"axis": (torch.tensor([[0, 0, 1]]), ["live", "pad"])},
        ),
    )
    (stats,) = report["tensors"]
    assert stats["matched"] == 0.5
    assert stats["max_abs"] == pytest.approx(0.002)
    assert stats["bins"]["axis"]["live"] == 0.5


def test_builtin_errors_ignore_padding():
    from kda.harness import accuracy, verify

    verifier = verify.per_output(
        {"y": verify.allclose(atol=2.0, max_rel_l2=1.0, valid_last="valid")}
    )
    events = []
    with accuracy.capture(events, "eager"):
        verifier.check(
            torch.tensor([[4.0, 2.0, -1000.0]]),
            (torch.tensor([[3.0, 4.0, 1000.0]]), {"valid": 2}),
        )
    stats = events[0]["outputs"][0]
    assert stats["ref_rms"] == pytest.approx(math.sqrt(12.5))
    assert stats["ref_max_abs"] == 4 and stats["max_abs_error"] == 2
    assert stats["rmse"] == pytest.approx(math.sqrt(2.5))
    assert stats["mean_error"] == -0.5
    assert stats["relative_l2"] == pytest.approx(math.sqrt(5) / 5)


def test_failure_stats_are_finite_and_do_not_hide_bad_outputs():
    from kda.harness import accuracy, verify

    events = []
    with accuracy.capture(events, "holdout"):
        for x, y in [
            ([1.0, math.nan, -math.inf], [0.0, math.nan, math.inf]),
            ([2.0, 3.0], [1.0, 1.0]),
            ([1.0], [2.0, 3.0]),
        ]:
            assert not verify.compare_outputs(
                torch.tensor(x), torch.tensor(y), 0, 0, None
            )[0]
    bad, drift, shape = [e["outputs"][0] for e in events]
    assert bad["non_finite_mismatch"] == 1 and "rmse" not in bad
    assert drift["relative_l2"] == pytest.approx(math.sqrt(2.5))
    assert shape["unavailable"] == "wrong shape"
    json.dumps(events, allow_nan=False)


class _Candidate:
    isolated_candidate = True

    def __call__(self, x):
        return x + 0.125

    def time_batch(self, factory, *, warmup, iters, capture_index):
        args, ref = factory(0, capture_index)
        return 1.0, "test", 1.0, self(*args), ref, [1.0], 1

    def time_graph(self, args, *, rebind_args, **kwargs):
        return 1.0, self(*rebind_args)


def _run(monkeypatch, tmp_path, *, reject=False, mode="cuda_graph"):
    from kda.harness import bench_common as common
    from kda.harness import pipeline

    target = tmp_path / "bench.jsonl"
    monkeypatch.setattr(common, "_BENCH_OUTPUT_JSONL", target)
    monkeypatch.setattr(common, "_BENCH_INPUT_SECRET", "test")
    monkeypatch.setattr(common, "benchmark_tree_digest", lambda: "snapshot")
    monkeypatch.setattr(common, "capture_environment", lambda _: {})
    monkeypatch.setattr(common.torch.cuda, "synchronize", lambda *_: None)
    public = {
        "id": "public",
        "axes": {"seq_len": 1},
        "suite": "official",
        "atol": 0 if reject else 0.25,
    }
    secret = dict(public, id="private-id", hidden=True, perturbed_rebind=True)

    def probes(candidate, device):
        for x in (1.0, 2.0):
            t = torch.tensor([x])
            assert common.compare_outputs(candidate(t), t, 0.2, 0, 1.0)[0]
        return {
            "id": "holdout",
            "axes": {},
            "passed": True,
            "status": "candidate_only",
            "speedup": None,
        }

    pipeline.run_layered_benchmark(
        name="moe",
        workloads=[public, secret],
        reference_fn=lambda x: x,
        make_inputs=lambda entry, device: (
            torch.tensor([4.0 if entry.get("_rebind") else 2.0]),
        ),
        baseline_fn=None,
        candidate_fn=_Candidate(),
        device="cpu",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.01,
        rtol=0,
        required_matched_ratio=1.0,
        scale_atol_by_rms=True,
        timing_mode=mode,
        group_axis="seq_len",
        output_names=["out"],
        size_policy=SizePolicy(all_large=True),
        holdout_fn=probes,
    )
    return target.read_text()


@pytest.mark.parametrize("mode", ["cuda_graph", "eager"])
def test_signed_to_private_ledger(monkeypatch, tmp_path, mode):
    text = _run(monkeypatch, tmp_path, mode=mode)
    records = []
    rows = parse_verified(
        text, auth_key="test", benchmarks_sha="snapshot", accuracy=records
    )
    with pytest.raises(EvaluationError, match="authentication"):
        parse_verified(
            text.replace('"rmse": 0.125', '"rmse": 0.0'),
            auth_key="test",
            benchmarks_sha="snapshot",
        )
    spec = SubmissionSpec("sub", resolve_task("moe"), "solution/kernel.py")
    report = evaluate(
        spec,
        tmp_path,
        [],
        lambda *_: RawResult(
            rows, "snapshot", "image", "gpu", "driver", "cuda", accuracy=tuple(records)
        ),
        check_syntax=False,
        created_at_utc="2026-12-21T00:00:00Z",
    )
    directory = tmp_path / ".judge"
    ref = append_report(report, directory / "ledger.csv", directory / "per_workload")
    public, private, holdout = [
        json.loads(s)
        for s in (directory / "accuracy/sub.jsonl").read_text().splitlines()
    ]
    assert public["submission_id"] == "sub" and public["benchmarks_sha"] == "snapshot"
    assert private["workload_id"] == "private-id" and private["hidden"]
    assert [e["phase"] for e in private["checks"]] == [
        "eager",
        "timed_sample",
        "rebind",
    ]
    eager, sample, replay = [e["outputs"][0] for e in private["checks"]]
    assert eager["output"] == "out" and eager["limits"]["atol"] == 0.25
    assert sample["rmse"] == 0.125 and sample["relative_l2"] == 0.0625
    assert replay["relative_l2"] == 0.03125
    assert replay["limits"]["effective_atol"] == 1
    assert replay["limits"]["required_matched_ratio"] == 0.99
    assert len(holdout["checks"]) == 2 and holdout["hidden"]
    feedback = render_feedback(report, ref)
    assert "private-id" not in feedback and "0.03125" not in feedback


def test_early_exit_keeps_failed_comparison_and_skips(monkeypatch, tmp_path):
    data = json.loads(_run(monkeypatch, tmp_path, reject=True))
    assert len(data["rows"]) == 1
    first, second = data["accuracy"]
    assert first["checks"][0]["outputs"][0]["rmse"] == 0.125
    assert not first["checks"][0]["passed"]
    assert second["status"] == "not_run" and not second["checks"]


def test_failed_replay_keeps_earlier_checks(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _Candidate, "time_graph", lambda self, args, **kw: (1.0, torch.zeros(1))
    )
    data = json.loads(_run(monkeypatch, tmp_path))
    first, pending, _ = data["accuracy"]
    assert first["status"] == "incorrect"
    assert [c["passed"] for c in first["checks"]] == [True, True, False]
    assert first["checks"][-1]["outputs"][0]["relative_l2"] == 1
    assert pending["status"] == "incomplete" and pending["checks"][0]["passed"]
    assert not any(row["id"] == "private-id" for row in data["rows"])
