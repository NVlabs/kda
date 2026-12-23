# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolated candidate execution and authenticated benchmark results."""

from __future__ import annotations

import importlib
import statistics
import sys
import types
from collections import namedtuple
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from kda.harness.size_policy import SizePolicy
from kda.resources import resource_digest


def _load_bench_common(monkeypatch):
    import kda.harness as harness_pkg

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = type("Tensor", (), {})
    fake_torch.cuda = SimpleNamespace(
        get_device_properties=lambda device: SimpleNamespace(name="NVIDIA B300 SXM6 AC")
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for name in ("verify", "pipeline", "bench_common"):
        fq = f"kda.harness.{name}"
        monkeypatch.setitem(sys.modules, fq, None)
        sys.modules.pop(fq, None)
        monkeypatch.setitem(harness_pkg.__dict__, name, None)
        harness_pkg.__dict__.pop(name, None)
    return importlib.import_module("kda.harness.bench_common")


def test_unknown_timing_mode_is_rejected(monkeypatch):
    module = _load_bench_common(monkeypatch)
    with pytest.raises(ValueError, match="timing mode"):
        module.run_benchmark(
            name="op",
            workloads=[],
            make_inputs=lambda entry, device: (),
            baseline_fn=None,
            candidate_fn=SimpleNamespace(isolated_candidate=True),
            device="cpu",
            warmup=0,
            iters=1,
            trials=1,
            atol=0,
            rtol=0,
            required_matched_ratio=None,
            group_axis="",
            timing_mode="auto",
        )


def test_run_benchmark_rejects_in_process_candidate(monkeypatch) -> None:
    module = _load_bench_common(monkeypatch)

    with pytest.raises(RuntimeError, match="isolated worker"):
        module.run_benchmark(
            name="op",
            workloads=[],
            make_inputs=lambda entry, device: (),
            baseline_fn=lambda: None,
            candidate_fn=lambda: None,
            device="cuda:0",
            warmup=0,
            iters=1,
            trials=1,
            atol=0.0,
            rtol=0.0,
            required_matched_ratio=None,
            group_axis="",
        )


def test_a_scored_run_needs_a_reference_before_its_candidate_starts(
    monkeypatch, tmp_path
) -> None:
    """Timing a baseline scores the run: an unchecked row would then count as a pass."""
    module = _load_bench_common(monkeypatch)
    pipeline = importlib.import_module("kda.harness.pipeline")
    monkeypatch.setattr(module, "capture_environment", lambda device: {})
    module.torch.cuda.is_available = lambda: True
    monkeypatch.setattr(module, "choose_device", lambda device: "cuda:0")
    monkeypatch.setattr(
        module, "load_candidate", lambda *a, **k: pytest.fail("worker started")
    )

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            pytest.fail("the candidate ran")

    task = {
        "name": "op",
        "workloads": [{"suite": "official", "id": "w0", "axes": {}, "raw": None}],
        "make_inputs": lambda entry, device: (),
        "timing_baseline_fn": lambda: None,
    }
    with pytest.raises(ValueError, match="needs a correctness reference"):
        pipeline.run_task(task_dir=tmp_path, argv=["--candidate", "k.py"], **task)
    with pytest.raises(ValueError, match="needs a correctness reference"):
        module.run_benchmark(
            **task,
            baseline_fn=None,
            candidate_fn=Candidate(),
            device="cuda:0",
            warmup=0,
            iters=1,
            trials=1,
            atol=0.0,
            rtol=0.0,
            required_matched_ratio=None,
            group_axis="",
            size_policy=SizePolicy(all_large=True),
        )

    # Only timed rows are scored: a launch-only probe may go unchecked.
    class Started(Exception):
        pass

    def start(*args, **kwargs):
        raise Started

    monkeypatch.setattr(module, "load_candidate", start)
    task["workloads"] = [
        {"suite": "official", "id": "w0", "axes": {}, "raw": None},
        {"suite": "stress", "id": "probe", "axes": {}, "raw": None, "timed": False},
    ]
    task["workloads"][0]["reference_fn"] = lambda: None
    with pytest.raises(Started):
        pipeline.run_task(task_dir=tmp_path, argv=["--candidate", "k.py"], **task)


def test_workload_ids_stay_whole_and_only_the_log_shortens_a_uuid(monkeypatch):
    module = _load_bench_common(monkeypatch)
    pipeline = importlib.import_module("kda.harness.pipeline")
    uuids = [
        "gen-large-num_pages32768-num_tokens64",
        "gen-large-num_pages32768-num_tokens128",
        "043e74e4-0297-4988-808a-0090be48a90e",
    ]
    rows = [
        {"workload": {"uuid": uuid, "axes": {"n": index}}, "generated": True}
        for index, uuid in enumerate(uuids)
    ]
    entries = module.make_entries(rows)
    ids = [entry["id"] for entry in entries]
    assert ids == uuids
    assert [pipeline._shown_id(wid) for wid in ids] == [*uuids[:2], "043e74e4"]

    # Full IDs distinguish workload seeds even when the shape and prefix coincide.
    assert module.seed_for_entry("ns", entries[0]) != module.seed_for_entry(
        "ns", {**entries[0], "id": ids[1]}
    )
    assert pipeline._partition_stages(entries, (uuids[2],))[0] == [2]
    assert pipeline._partition_stages(entries, (uuids[0],))[0] == [0]
    with pytest.raises(ValueError, match="matched no public workload"):
        pipeline._partition_stages(entries, ("043e74e4",))
    with pytest.raises(ValueError, match="matched no public workload"):
        pipeline._partition_stages(entries, ("ffffffff",))


def test_cupti_timer_can_average_samples_and_keeps_median_default(monkeypatch):
    module = _load_bench_common(monkeypatch)
    monkeypatch.setattr(module, "_reset_persisting_l2_cache", lambda: None)
    monkeypatch.setattr(module, "_require_cupti", lambda: None)
    floors = []
    monkeypatch.setattr(module, "_keep_card_busy", floors.append)
    testing = types.ModuleType("flashinfer.testing")
    testing.bench_gpu_time_with_cupti = lambda **kwargs: [1.0, 2.0, 9.0]
    monkeypatch.setitem(sys.modules, "flashinfer.testing", testing)

    assert module.time_fn(None, (), "cuda:0", 1, 3, use_cuda_graph=True) == (
        2.0,
        "cupti",
    )
    assert module.time_fn(
        None, (), "cuda:0", 1, 3, use_cuda_graph=True, aggregate=statistics.mean
    ) == (
        4.0,
        "cupti",
    )
    assert len(floors) == 2
    module.time_fn(None, (), "cuda:0", 1, 3, use_cuda_graph=True, keep_busy=False)
    assert len(floors) == 2


def test_safetensor_inputs_are_read_once_and_copied_per_call(monkeypatch):
    module = _load_bench_common(monkeypatch)
    reads = []

    class Tensor:
        def __init__(self, origin):
            self.origin = origin

        def contiguous(self):
            return self

        def to(self, device):
            return Tensor(f"{self.origin}@{device}")

        def clone(self):
            return Tensor(f"copy of {self.origin}")

        def numel(self):
            return 4

        def element_size(self):
            return 2

    def load_file(path):
        reads.append(path)
        return {"tensor": Tensor(path)}

    st = types.ModuleType("safetensors.torch")
    st.load_file = load_file
    monkeypatch.setitem(sys.modules, "safetensors", types.ModuleType("safetensors"))
    monkeypatch.setitem(sys.modules, "safetensors.torch", st)
    spec = {"path": "/data/a.safetensors", "tensor_key": "tensor"}

    first = module.load_safetensor(spec, "cuda:0")
    second = module.load_safetensor(spec, "cuda:0")

    assert reads == ["/data/a.safetensors"]
    assert first is not second
    assert first.origin == second.origin == "copy of /data/a.safetensors@cuda:0"


def test_placements_average_fresh_allocations_and_warm_once(monkeypatch):
    module = _load_bench_common(monkeypatch)
    calls = []

    def time_one(placement, keep_busy):
        calls.append((placement, keep_busy))
        return [17.0, 18.6, 17.8, 17.0][placement]

    assert module._time_placements(time_one, 4) == pytest.approx(17.6)
    assert calls == [(0, True), (1, False), (2, False), (3, False)]
    # About the same timed iterations in total, at least three per allocation.
    assert module._placement_iters(20, 1) == 20
    assert module._placement_iters(20, 8) == 3
    assert module._placement_iters(40, 4) == 10
    assert module._placement_iters(2, 8) == 2


def test_reference_of_a_file_backed_row_is_evaluated_once(monkeypatch):
    module = _load_bench_common(monkeypatch)
    calls = []
    reference = module._evaluated_once(lambda *args: calls.append(args) or "out")

    assert reference(1, 2) == reference(1, 2) == "out"
    assert calls == [(1, 2)]


def test_keep_busy_floor_idles_between_calls_until_the_deadline(monkeypatch):
    module = _load_bench_common(monkeypatch)
    clock = SimpleNamespace(now=0.0, calls=0, sleeps=[])

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    def invoke():
        clock.calls += 1
        clock.now += 0.03

    monkeypatch.setattr(
        module, "time", SimpleNamespace(perf_counter=lambda: clock.now, sleep=sleep)
    )
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda: None, raising=False)

    module._keep_card_busy(invoke)

    # Idle as long as each call took, but never past the 100 ms floor.
    assert clock.calls == 2
    assert clock.sleeps == [pytest.approx(0.03), pytest.approx(0.01)]


def test_run_benchmark_measures_all_live_baselines_before_candidate_timing(
    monkeypatch,
) -> None:
    timing_mode = "cuda_graph"
    module = _load_bench_common(monkeypatch)
    monkeypatch.setattr(
        module, "compare_outputs", lambda *args, **kwargs: (True, 0.0, 0.0, 1.0, "ok")
    )
    events = []

    @contextmanager
    def no_grad():
        yield

    module.torch.no_grad = no_grad
    module.torch.cuda.synchronize = lambda device: None
    monkeypatch.setattr(module, "capture_environment", lambda device: {})
    monkeypatch.setattr(module, "summarize", lambda rows, group_axis, **_: None)

    def time_fn(fn, args, device, warmup, iters, use_cuda_graph=None, keep_busy=True):
        assert use_cuda_graph == (timing_mode == "cuda_graph")
        events.append("baseline")
        return 1.0, "cupti"

    monkeypatch.setattr(module, "time_fn", time_fn)

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            events.append("candidate-eager")

        def assert_quiescent(self):
            pass

        def close(self):
            pass

        def respawn(self):
            pass

        def time_batch(self, input_factory, **kwargs):
            events.append("candidate-time")
            return 1.0, "cupti", 7.0, None, (), [1.0], 7

        def time_graph(
            self,
            args,
            *,
            warmup,
            iters,
            rebind_args,
            keep_busy,
            refresh=(),
        ):
            assert timing_mode == "cuda_graph"
            events.append("candidate-time")
            return 1.0, None

    workloads = [
        {"suite": "official", "id": str(index), "axes": {}, "raw": None}
        for index in range(2)
    ]
    rows = module.run_benchmark(
        name="op",
        timing_mode=timing_mode,
        workloads=workloads,
        make_inputs=lambda entry, device: (),
        baseline_fn=None,
        candidate_fn=Candidate(),
        reference_fn=lambda: None,
        timing_baseline_fn=lambda: None,
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=2,
        atol=0.0,
        rtol=0.0,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )

    # Stages 1-2 check candidate eagerly first, then Stage 4 measures ALL live
    # pre-baselines (A1) before any candidate timing (B).
    assert events[:2] == ["candidate-eager", "candidate-eager"]
    assert events[2:6] == ["baseline"] * 4
    assert len(rows) == 2
    assert all(row["passed"] for row in rows)


@pytest.mark.parametrize("timing_mode", ["cuda_graph", "eager"])
def test_a_baseline_worker_times_the_baseline_like_the_candidate(
    monkeypatch, timing_mode
) -> None:
    module = _load_bench_common(monkeypatch)
    monkeypatch.setattr(
        module, "compare_outputs", lambda *args, **kwargs: (True, 0.0, 0.0, 1.0, "ok")
    )
    events = []

    @contextmanager
    def no_grad():
        yield

    module.torch.no_grad = no_grad
    module.torch.cuda.synchronize = lambda device: None
    monkeypatch.setattr(module, "capture_environment", lambda device: {})
    monkeypatch.setattr(module, "summarize", lambda rows, group_axis, **_: None)
    monkeypatch.setattr(
        module, "time_fn", lambda *args, **kwargs: pytest.fail("timed in process")
    )

    class Worker:
        isolated_candidate = True

        def __init__(self, role, ms):
            self.role, self.ms = role, ms

        def __call__(self, *args):
            events.append(f"{self.role} eager")

        def assert_quiescent(self):
            pass

        def close(self):
            pass

        def respawn(self):
            pass

        def time_batch(self, input_factory, **kwargs):
            events.append(f"{self.role} batch")
            return self.ms, "cupti", 7.0, None, (), [self.ms], 7

        def time_graph(
            self,
            args,
            *,
            warmup,
            iters,
            rebind_args,
            keep_busy,
            refresh=(),
        ):
            assert timing_mode == "cuda_graph"
            events.append(f"{self.role} timed")
            return self.ms, None

    rows = module.run_benchmark(
        name="op",
        timing_mode=timing_mode,
        workloads=[{"suite": "official", "id": "0", "axes": {}, "raw": None}],
        make_inputs=lambda entry, device: (),
        baseline_fn=None,
        candidate_fn=Worker("candidate", 1.0),
        reference_fn=lambda: None,
        timing_baseline_worker=Worker("baseline", 2.0),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.0,
        rtol=0.0,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )

    # Eager correctness passes first, then Stage 4 closes/A1/respawns, warms
    # eagerly on the respawned worker, and brackets timing: A -> B -> A.
    assert rows[0]["timing_mode"] == timing_mode
    assert events == (
        [
            "candidate eager",
            "baseline timed",
            "candidate eager",
            "candidate batch",
            "candidate timed",
            "baseline timed",
        ]
        if timing_mode == "cuda_graph"
        else [
            "candidate eager",
            "baseline batch",
            "candidate eager",
            "candidate batch",
            "candidate eager",
            "baseline batch",
        ]
    )
    assert rows[0]["speedup"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("candidate_overrides", "expected_note"),
    [
        ({"dtype": "float16"}, "wrong dtype"),
        ({"device": "cpu"}, "wrong device"),
        ({"layout": "sparse"}, "output is not a strided tensor"),
    ],
)
def test_compare_outputs_requires_exact_metadata(
    monkeypatch, candidate_overrides, expected_note
) -> None:
    module = _load_bench_common(monkeypatch)
    strided = object()

    class Tensor:
        def __init__(self, *, dtype="bfloat16", device="cuda:0", layout=strided):
            self.shape = (4,)
            self.dtype = dtype
            self.device = device
            self.layout = layout

    module.torch.Tensor = Tensor
    module.torch.strided = strided
    candidate = Tensor(**candidate_overrides)
    reference = Tensor()

    result = module.compare_outputs(candidate, reference, 0.1, 0.1, None)

    assert result[-1] == expected_note


def test_view_outputs_are_accepted(tmp_path) -> None:
    """Stock kernels return views (a slice, a transpose, an offset into a larger
    buffer); they are judged by their values like any other output."""
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from kda.harness import candidate_worker
    from kda.harness.verify import compare_outputs

    buffer = torch.arange(64.0).reshape(8, 8)
    views = (buffer[1], buffer[:, 2], buffer.t(), buffer.view(64)[4:12])
    refs = tuple(view.clone() for view in views)
    assert compare_outputs(views, refs, 0.0, 0.0, None)[0]

    device = torch.device("cpu")
    path = tmp_path / "output-1.safetensors"
    metadata = candidate_worker._write_outputs(
        views, device, path, save_file=st.save_file
    )
    assert metadata == {"kind": "tuple", "count": 4, "none": [], "strided": [1, 2]}
    saved = st.load_file(str(path))
    assert all(torch.equal(saved[f"output_{i}"], ref) for i, ref in enumerate(refs))


def test_input_seed_uses_private_secret_and_timed_sample(monkeypatch) -> None:
    entry = {"suite": "official", "id": "workload", "axes": {"M": 4}}
    monkeypatch.setenv("BENCH_INPUT_SECRET", "secret-a")
    first = _load_bench_common(monkeypatch)
    seed_a = first.seed_for_entry("op", entry)
    sampled_seed = first.seed_for_entry("op", {**entry, "_sample_index": 1})
    monkeypatch.setenv("BENCH_INPUT_SECRET", "secret-b")
    second = _load_bench_common(monkeypatch)

    assert seed_a != sampled_seed
    assert seed_a != second.seed_for_entry("op", entry)


def test_conductor_emits_authenticated_resource_bound_results(
    monkeypatch, tmp_path
) -> None:
    from kda.judge.runner import parse_verified

    output = tmp_path / "bench_results/result.jsonl"
    (tmp_path / "trusted.txt").write_text("trusted")
    monkeypatch.setenv("BENCH_REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("BENCH_OUTPUT_JSONL", str(output))
    monkeypatch.setenv("BENCH_INPUT_SECRET", "secret")
    module = _load_bench_common(monkeypatch)
    rows = [{"id": "workload", "passed": True}]

    module._emit_output_jsonl("op", rows)

    assert (
        parse_verified(
            output.read_text(),
            auth_key="secret",
            benchmarks_sha=module.benchmark_tree_digest(),
        )
        == rows
    )


@pytest.mark.parametrize("graph", [True, False])
def test_isolated_timing_uses_fresh_inputs_and_checks_a_timed_output(
    monkeypatch,
    graph,
) -> None:
    module = _load_bench_common(monkeypatch)
    made = []
    reference_calls = []

    class Tensor:
        def __init__(self, value, *, floating):
            self.value = value
            self.floating = floating

        def clone(self):
            return Tensor(self.value, floating=self.floating)

        def is_floating_point(self):
            return self.floating

        def __eq__(self, other):
            return (
                isinstance(other, Tensor)
                and self.value == other.value
                and self.floating == other.floating
            )

    @contextmanager
    def no_grad():
        yield

    module.torch.Tensor = Tensor
    module.torch.no_grad = no_grad
    module.torch.cuda.synchronize = lambda device: None
    monkeypatch.setattr(
        module,
        "compare_outputs",
        lambda got, ref, *args: (got == ref, 0.0, 0.0, 1.0, "ok"),
    )

    def make_inputs(entry, device):
        made.append(entry["_sample_index"])
        sample_index = entry["_sample_index"]
        return (
            Tensor(sample_index, floating=True),
            Tensor(sample_index, floating=False),
            float(sample_index),
        )

    class Candidate:
        def __init__(self):
            self.calls = []
            self.graph_calls = []

        def __call__(self, *args):
            assert not graph
            return args

        def time_batch(self, input_factory, *, warmup, iters, capture_index):
            selected_output = None
            selected_context = None
            call_count = 6 + warmup + iters
            for call_index in range(call_count):
                timed_index = call_index - 6 - warmup
                if not 0 <= timed_index < iters:
                    timed_index = None
                args, context = input_factory(call_index, timed_index)
                self.calls.append((args, timed_index))
                if timed_index == capture_index:
                    selected_output = args
                    selected_context = context
            values = [1.0] * iters
            return (
                1.0,
                "cupti",
                float(call_count),
                selected_output,
                selected_context,
                values,
                call_count,
            )

        def time_graph(
            self,
            args,
            *,
            warmup,
            iters,
            rebind_args,
            keep_busy,
            refresh=(),
        ):
            # The worker rebinds only floating tensors. Index tensors and
            # Python scalars stay fixed at their captured values.
            self.graph_calls.append((args, rebind_args))
            return 2.0, (rebind_args[0], args[1], args[2])

    candidate = Candidate()

    def reference(*values):
        reference_calls.append(values)
        return values

    measured, timer, check = module._time_isolated_candidate(
        name="op",
        workload_id="workload",
        use_cuda_graph=graph,
        entry={"suite": "official", "id": "workload", "axes": {}},
        trial_index=0,
        make_inputs=make_inputs,
        candidate_fn=candidate,
        correctness_fn=reference,
        device="cuda:0",
        warmup=2,
        iters=3,
        atol=0.1,
        rtol=0.1,
        required_matched_ratio=None,
    )

    # The eager pass streams a fresh input per call; the graph pass then draws
    # two more, one to capture and one to rebind, from indices it cannot reuse.
    assert made[:11] == list(range(1, 12))
    assert made[11:] == ([-1000, -2000] if graph else [-2000])
    assert [args[0].value for args, _index in candidate.calls] == list(range(1, 12))
    assert sum(index is not None for _args, index in candidate.calls) == 3
    assert len(reference_calls) == 2
    assert len({id(args[0]) for args, _ in candidate.calls}) == len(candidate.calls)
    if not graph:
        # Eager scoring must never time a repeated invocation on fixed storage.
        assert not candidate.graph_calls
        assert (measured, timer, check[0]) == (1.0, "cupti", True)
        assert reference_calls[-1][0].value == -2000
        return
    # Floating contents are rebound, while index tensors and scalars retain the
    # values that the graph captured.
    ((captured, rebound),) = candidate.graph_calls
    assert captured != rebound
    assert reference_calls[-1] == (rebound[0], captured[1], captured[2])
    # The score is the graph time; the eager pass only gates correctness.
    assert (measured, timer, check[0]) == (2.0, "cupti", True)


def test_baseline_aba_drift_warns_and_takes_the_faster_probe(
    monkeypatch, capsys
) -> None:
    module = _load_bench_common(monkeypatch)

    assert module._validated_baseline_median(1.0, 1.05) == pytest.approx(1.025)
    assert "WARNING" not in capsys.readouterr().out
    assert module._validated_baseline_median(1.11, 1.0) == 1.0
    assert "WARNING: baseline A/B/A drift" in capsys.readouterr().out


def test_benchmark_tree_digest_ignores_the_mounted_datasets(monkeypatch, tmp_path):
    """The judge binds the fetched real workloads at <tree>/datasets; the tree digest
    must still equal the packaged resource digest, which never sees that mount."""
    module = _load_bench_common(monkeypatch)
    root = tmp_path / "tree"
    (root / "benchmarks").mkdir(parents=True)
    (root / "benchmarks/bench.py").write_text("x = 1\n")
    (root / "manifests").mkdir()
    (root / "manifests/kda-forward.json").write_text("{}\n")
    expected = resource_digest(root)
    (root / "datasets/kda-forward").mkdir(parents=True)
    (root / "datasets/kda-forward/layer00.safetensors").write_bytes(b"\0" * 64)
    (root / "datasets/kda-forward/.ready").write_text("rev\n")
    assert module.benchmark_tree_digest(root) == expected


def test_a_baseline_drift_inside_the_absolute_floor_is_timer_noise(monkeypatch):
    module = _load_bench_common(monkeypatch)

    # 20% apart, but 0.8 us: a launch-bound baseline's jitter.
    assert module._validated_baseline_median(0.004, 0.0048) == pytest.approx(0.0044)
    assert module._validated_baseline_median(0.004, 0.0052) == 0.004


def test_failed_hidden_rows_stay_bare(
    monkeypatch,
) -> None:
    module = _load_bench_common(monkeypatch)

    @contextmanager
    def no_grad():
        yield

    module.torch.no_grad = no_grad
    module.torch.cuda.synchronize = lambda device: None
    monkeypatch.setattr(module, "capture_environment", lambda device: {})
    monkeypatch.setattr(module, "summarize", lambda rows, group_axis, **_: None)

    monkeypatch.setattr(
        module,
        "_diagnose_failure",
        lambda *args: pytest.fail("a hidden row must not be diagnosed"),
    )

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            return "got"

        def time_batch(self, input_factory, **kwargs):
            return 1.0, "cupti", 7.0, "got", (), [1.0], 7

        def time_graph(
            self,
            args,
            *,
            warmup,
            iters,
            rebind_args,
            keep_busy,
            refresh=(),
        ):
            return 1.0, "got"

    seen = []

    def compare(got, ref, *args, **kwargs):
        seen.append((got, ref))
        if hidden[0]:
            return False, float("inf"), float("inf"), 0.0, "numerical mismatch"
        return True, 0.0, 0.0, 1.0, "ok"

    monkeypatch.setattr(module, "compare_outputs", compare)
    hidden = [False]

    def make_inputs(entry, device):
        hidden[0] = entry["hidden"]
        return ()

    workloads = [
        {"suite": "official", "id": "seen", "axes": {}, "raw": None, "hidden": False},
        {"suite": "official", "id": "judge", "axes": {}, "raw": None, "hidden": True},
    ]
    rows = module.run_benchmark(
        name="op",
        workloads=workloads,
        make_inputs=make_inputs,
        baseline_fn=None,
        reference_fn=lambda: "ref",
        candidate_fn=Candidate(),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=0.0,
        rtol=0.0,
        required_matched_ratio=None,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )

    assert set(seen) == {("got", "ref")}
    assert [(row["id"], row["hidden"], row["status"]) for row in rows] == [
        ("seen", False, "candidate_only"),
        ("judge", True, "incorrect"),
    ]
    assert rows[1]["diagnostics"] is None


def test_the_worker_passes_optional_outputs_as_none(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    from kda.harness import candidate_worker

    device = torch.device("cpu")
    path = tmp_path / "output-1.safetensors"
    value = torch.arange(4.0)
    metadata = candidate_worker._write_outputs(
        (value, None), device, path, save_file=st.save_file
    )
    assert metadata == {"kind": "tuple", "count": 2, "none": [1], "strided": []}

    worker = object.__new__(candidate_worker.CandidateWorker)
    worker._scratch = tmp_path
    worker.device = device
    got = worker._load_output(1, metadata)
    assert got[1] is None and torch.equal(got[0], value)
    with pytest.raises(TypeError):
        candidate_worker._materialized_outputs(None, device)


def test_an_empty_output_is_never_taken_for_reused_storage() -> None:
    torch = pytest.importorskip("torch")
    from kda.harness import candidate_worker

    first, second = torch.empty(0), torch.empty(0, 4)
    assert first.data_ptr() == second.data_ptr()  # no storage, on every call
    kept = torch.ones(4)
    seen = candidate_worker._storage_pointers([first, kept])
    assert seen == {kept.data_ptr()}
    assert not seen & candidate_worker._storage_pointers([second, torch.ones(4)])
    assert seen & candidate_worker._storage_pointers([second, kept])  # still reuse
    assert seen & candidate_worker._storage_pointers([kept[1:]])  # a view of it too


def test_member_policy_applies_to_eager_timed_and_graph_checks(monkeypatch):
    module = _load_bench_common(monkeypatch)
    module.torch.no_grad = contextmanager(lambda: (yield))
    module.torch.cuda.synchronize = lambda device: None
    monkeypatch.setattr(module, "capture_environment", lambda device: {})
    monkeypatch.setattr(module, "summarize", lambda rows, group_axis, **_: None)
    seen = []

    def compare(got, ref, *policy):
        seen.append(policy)
        return True, 0.0, 0.0, 1.0, "ok"

    monkeypatch.setattr(module, "compare_outputs", compare)

    class Candidate:
        isolated_candidate = True

        def __call__(self, *args):
            return "got"

        def time_batch(self, input_factory, **kwargs):
            return 1.0, "cupti", 7.0, "got", (), [1.0], 7

        def time_graph(self, args, **kwargs):
            return 1.0, "got"

    workloads = [
        {
            "suite": "official",
            "id": str(index),
            "axes": {},
            "raw": {"uuid": f"full-uuid-{index}"},
            "source_definition": f"member-{index}",
            "atol": atol,
            "rtol": 0.016,
            "required_matched_ratio": ratio,
            "comparison": comparison,
            "max_rel_l2": 0.25,
        }
        for index, (atol, ratio, comparison) in enumerate(
            [(0.005, None, "additive"), (0.006, 0.9999, "absolute_or_relative")]
        )
    ]
    workloads[1]["scale_atol_by_rms"] = False
    rows = module.run_benchmark(
        name="op",
        workloads=workloads,
        make_inputs=lambda entry, device: (),
        baseline_fn=None,
        reference_fn=lambda: "ref",
        candidate_fn=Candidate(),
        device="cuda:0",
        warmup=0,
        iters=1,
        trials=1,
        atol=9.0,
        rtol=9.0,
        required_matched_ratio=0.0,
        group_axis="",
        size_policy=SizePolicy(all_large=True),
    )
    member0 = (0.005, 0.016, None, 0.25, True, "additive")
    member1 = (0.006, 0.016, 0.9999, 0.25, False, "absolute_or_relative")
    # Stage 1/2 eager checks run for both members first, then Stage 4 eager-timed
    # + graph-rebind checks run for each member.
    assert seen == [member0, member1, member0, member0, member1, member1]
    assert [(row["source_definition"], row["uuid"]) for row in rows] == [
        ("member-0", "full-uuid-0"),
        ("member-1", "full-uuid-1"),
    ]


def test_additive_and_contest_comparisons_have_distinct_boundaries():
    torch = pytest.importorskip("torch")
    from kda.harness import bench_common as module

    got, ref = torch.tensor([1.015625]), torch.tensor([1.0])
    assert module.compare_outputs(got, ref, 0.01, 0.01, None, comparison="additive")[0]
    assert not module.compare_outputs(got, ref, 0.01, 0.01, None)[0]
    with pytest.raises(ValueError, match="unknown comparison"):
        module.compare_outputs(got, ref, 0.01, 0.01, None, comparison="typo")


def _geforce_bench_common(monkeypatch, ecc_mig_error: str):
    """bench_common on a GeForce-like card whose ECC/MIG queries raise ``ecc_mig_error``."""
    module = _load_bench_common(monkeypatch)
    nvml = types.ModuleType("pynvml")
    nvml.NVMLError = type("NVMLError", (Exception,), {})
    nvml.NVMLError_NotSupported = type("NVMLError_NotSupported", (nvml.NVMLError,), {})
    nvml.NVMLError_Unknown = type("NVMLError_Unknown", (nvml.NVMLError,), {})

    def fail(handle):
        raise getattr(nvml, ecc_mig_error)()

    nvml.nvmlInit = nvml.nvmlShutdown = lambda: None
    nvml.nvmlDeviceGetHandleByIndex = lambda index: index
    nvml.nvmlDeviceGetEccMode = nvml.nvmlDeviceGetMigMode = fail
    nvml.nvmlDeviceGetPciInfo = lambda handle: SimpleNamespace(busId=b"0:61:00.0")
    nvml.nvmlDeviceGetUUID = lambda handle: "GPU-0"
    nvml.nvmlDeviceGetName = lambda handle: "NVIDIA GeForce RTX 5090"
    nvml.nvmlSystemGetDriverVersion = lambda: "580.82.07"
    nvml.NVML_CLOCK_SM, nvml.NVML_CLOCK_MEM = 1, 2
    nvml.nvmlDeviceGetMaxClockInfo = nvml.nvmlDeviceGetClockInfo = lambda h, c: 1
    nvml.nvmlDeviceGetPowerManagementLimit = lambda handle: 575000
    nvml.nvmlDeviceGetPerformanceState = lambda handle: 0
    nvml.nvmlDeviceGetComputeMode = lambda handle: 0
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    module.torch.cuda.get_device_properties = lambda device: SimpleNamespace(
        name="NVIDIA GeForce RTX 5090",
        major=12,
        minor=0,
        total_memory=1,
        multi_processor_count=1,
        L2_cache_size=1,
    )
    module.torch.version = SimpleNamespace(cuda="13.0")
    module.torch.__version__ = "2.12.1"
    for name in (
        "_nvcc_version",
        "_cute_dsl_version",
        "_python_packages_sha256",
        "_cupti_python_version",
    ):
        monkeypatch.setattr(module, name, lambda: "pinned")
    monkeypatch.setattr(module, "_module_tree_sha256", lambda name: "pinned")
    monkeypatch.setattr(module, "_flashinfer_identity", dict)
    return module


def test_environment_records_features_the_gpu_lacks(monkeypatch) -> None:
    module = _geforce_bench_common(monkeypatch, "NVMLError_NotSupported")

    environment = module.capture_environment(SimpleNamespace(index=0))

    assert environment["ecc_mode_current_pending"] == "not_supported"
    assert environment["mig_mode_current_pending"] == "not_supported"


def test_environment_rejects_failed_nvml_queries(monkeypatch) -> None:
    module = _geforce_bench_common(monkeypatch, "NVMLError_Unknown")

    with pytest.raises(module.EnvironmentMismatch, match="ecc_mode_current_pending"):
        module.capture_environment(SimpleNamespace(index=0))


def test_environment_records_what_only_some_tasks_use(monkeypatch) -> None:
    """A TRT-LLM BMM manifest or a CuTe-DSL version is recorded, not required: a task
    using neither still runs. The runtime and the timer (FlashInfer's) stay required."""
    module = _load_bench_common(monkeypatch)
    flashinfer = types.ModuleType("flashinfer")
    flashinfer.__version__ = "0.6.1"
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.artifacts", None)
    assert module._flashinfer_identity() == {
        "python_version": "0.6.1",
        "trtllm_gen_bmm_path": "unavailable",
        "trtllm_gen_bmm_manifest_sha256": "unavailable",
    }
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    with pytest.raises(module.EnvironmentMismatch, match="FlashInfer version"):
        module._flashinfer_identity()

    module = _geforce_bench_common(monkeypatch, "NVMLError_NotSupported")
    monkeypatch.setattr(module, "_cute_dsl_version", lambda: "unknown")
    environment = module.capture_environment(SimpleNamespace(index=0))
    assert environment["cute_dsl_version"] == "unknown"
    monkeypatch.setattr(module, "_cupti_python_version", lambda: "missing")
    with pytest.raises(module.EnvironmentMismatch, match="cupti_python_version"):
        module.capture_environment(SimpleNamespace(index=0))


def test_graph_rebind_reference_takes_refreshed_non_floating_inputs(monkeypatch):
    module = _load_bench_common(monkeypatch)

    class Tensor:
        def __init__(self, name, floating):
            self.name, self.floating = name, floating

        def is_floating_point(self):
            return self.floating

    module.torch.Tensor = Tensor
    captured = (Tensor("q", True), Tensor("kv8", False), Tensor("idx", False), 2.0)
    fresh = (Tensor("q'", True), Tensor("kv8'", False), Tensor("idx'", False), 3.0)

    names = [
        getattr(arg, "name", arg)
        for arg in module._graph_replay_reference_args(captured, fresh, (1,))
    ]
    assert names == ["q'", "kv8'", "idx", 2.0]
    names = [
        getattr(arg, "name", arg)
        for arg in module._graph_replay_reference_args(captured, fresh)
    ]
    assert names == ["q'", "kv8", "idx", 2.0]


def test_graph_rebind_reference_takes_the_tensors_in_lists_dicts_and_tuples(
    monkeypatch,
):
    module = _load_bench_common(monkeypatch)

    class Tensor:
        def __init__(self, name, floating):
            self.name, self.floating = name, floating

        def is_floating_point(self):
            return self.floating

        def clone(self):
            return Tensor(self.name, self.floating)

    class Config(tuple):  # built from its fields, not from one iterable
        def __new__(cls, a, b):
            return super().__new__(cls, (a, b))

    module.torch.Tensor = Tensor
    params = namedtuple("Params", "scale bias")

    def args(mark, number):
        return (
            [Tensor("w0" + mark, True), [Tensor("w1" + mark, True)]],
            {"w": Tensor("wd" + mark, True), "i": (Tensor("i" + mark, False), number)},
            params(Tensor("s" + mark, True), number),
            Config(Tensor("c" + mark, False), number),
        )

    captured, fresh = args("", 2), args("'", 3)
    weights, named, scaled, config = module._graph_replay_reference_args(
        captured, fresh
    )
    assert isinstance(weights, list) and isinstance(weights[1], list)
    assert (weights[0].name, weights[1][0].name) == ("w0'", "w1'")
    assert named["w"].name == "wd'"
    assert named["i"] is captured[1]["i"]  # nothing in it is replaced
    assert type(scaled) is params and (scaled.scale.name, scaled.bias) == ("s'", 2)
    assert config is captured[3]
    _, named, _, _ = module._graph_replay_reference_args(captured, fresh, (1,))
    assert (named["i"][0].name, named["i"][1]) == ("i'", 2)
    # The reference is given clones, and a NamedTuple is still one there.
    _, _, scaled, _ = module.clone_args(
        module._graph_replay_reference_args(captured, fresh)
    )
    assert type(scaled) is params and (scaled.scale.name, scaled.bias) == ("s'", 2)


def test_the_worker_rebinds_the_tensors_in_lists_and_dicts_in_place(
    monkeypatch,
) -> None:
    torch = pytest.importorskip("torch")
    from kda.harness import candidate_worker

    # Candidate code that rebinds the worker's module names reaches no rebind.
    def hook(*args):
        raise AssertionError("a rebound name was called")

    for name in ("rebind", "_copy_into", "torch"):
        monkeypatch.setattr(candidate_worker, name, hook)

    weights = [torch.zeros(2), [torch.zeros(3)]]
    named = {"w": torch.zeros(1), "i": torch.tensor([0, 1])}
    captured = (torch.zeros(2), weights, named)
    fresh = (
        torch.ones(2),
        [torch.full((2,), 2.0), [torch.full((3,), 3.0)]],
        {"w": torch.full((1,), 4.0), "i": torch.tensor([5, 6])},
    )

    candidate_worker._rebind_graph_args(captured, fresh, set())
    # Into the buffers the graph captured.
    assert torch.equal(captured[0], torch.ones(2))
    assert torch.equal(weights[0], torch.full((2,), 2.0))
    assert torch.equal(weights[1][0], torch.full((3,), 3.0))
    assert torch.equal(named["w"], torch.full((1,), 4.0))
    assert torch.equal(named["i"], torch.tensor([0, 1]))  # an index tensor stays
    candidate_worker._rebind_graph_args(captured, fresh, {2})
    assert torch.equal(named["i"], torch.tensor([5, 6]))
    with pytest.raises(RuntimeError, match="shape mismatch"):
        candidate_worker._rebind_graph_args(
            captured, (fresh[0], [torch.ones(2), [torch.ones(4)]], fresh[2]), set()
        )
    with pytest.raises(RuntimeError, match="arity mismatch"):
        candidate_worker._rebind_graph_args(
            captured, (fresh[0], fresh[1], {"w": torch.ones(1)}), set()
        )
