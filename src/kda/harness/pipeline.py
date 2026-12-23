# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Progressive fail-fast evaluation pipeline and unified task entrypoint.

Executes a candidate evaluation in ordered stages inside a single GPU run so
broken submissions fail cheaply before any baseline or candidate timing runs:

1. **Stage 1 (smoke)**: the first public workload (or explicit ``smoke_ids``)
   checked eagerly; fails fast immediately on the first broken workload.
2. **Stage 2 (public / stress / real)**: remaining public workloads — official,
   real-workload, synthetic stress, and exact-reference probes — checked eagerly
   so a submission gets complete public diagnostics before stopping prior to
   Stage 3 and Stage 4.
3. **Stage 3 (private)**: judge-only ``*.hidden.jsonl`` rows and secret-seeded
   ``holdout.py`` probes (opaque pass/fail, zero diagnostics leaked; fails fast).
4. **Stage 4 (timing & replay anti-cheat)**: ONLY reached once Stages 1-3 all
   pass. Closes the candidate worker so live pre-baselines (A1) run on a
   candidate-free GPU, respawns the worker for isolated candidate eager
   anti-caching + perturbed ``rebind`` verification + multi-placement
   CUPTI timing (B), and finishes with post-candidate baseline probes (A2).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import statistics
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import accuracy
from . import size_policy as _size_policy
from .verify import (
    DEFAULT_ATOL,
    DEFAULT_MAX_REL_L2,
    DEFAULT_RTOL,
    DEFAULT_SCALE_ATOL_BY_RMS,
    OutputCheck,
    PerOutputVerifier,
    VerifierError,
    entry_verifier_overrides,
    is_correctness_failure,
    make_verify_fn,
    normalize_verifier,
)


def _partition_stages(
    workloads: Sequence[dict[str, Any]],
    smoke_ids: Sequence[str] | None,
) -> tuple[list[int], list[int], list[int], dict[int, str]]:
    """Split workload indices into Stage 1 (smoke), Stage 2 (public), Stage 3 (private)."""
    hidden_indices: list[int] = []
    public_all: list[int] = []
    stage_of: dict[int, str] = {}

    for idx, entry in enumerate(workloads):
        if entry.get("hidden"):
            hidden_indices.append(idx)
            stage_of[idx] = "private"
        else:
            public_all.append(idx)

    if smoke_ids:
        wanted = set(smoke_ids)
        smoke_indices = [idx for idx in public_all if workloads[idx]["id"] in wanted]
        missing = wanted.difference(workloads[idx]["id"] for idx in smoke_indices)
        if missing and public_all:
            raise ValueError(
                f"smoke_ids {sorted(missing)!r} matched no public workload"
            )
    else:
        smoke_indices = public_all[:1]

    smoke_set = set(smoke_indices)
    public_indices = [idx for idx in public_all if idx not in smoke_set]

    for idx in smoke_indices:
        stage_of[idx] = "smoke"
    for idx in public_indices:
        suite = workloads[idx].get("suite")
        if suite in ("stress", "exact"):
            stage_of[idx] = "stress"
        elif suite == "real":
            stage_of[idx] = "real"
        else:
            stage_of[idx] = "public"

    return smoke_indices, public_indices, hidden_indices, stage_of


def _shown_id(workload_id: Any) -> str:
    """A workload's id as the log shows it: a UUID by its first 8 characters."""
    text = str(workload_id)
    try:
        uuid.UUID(text)
    except ValueError:
        return text
    return text[:8]


def _require_references(
    workloads: Sequence[dict[str, Any]],
    correctness_fn: Callable | None,
    times_baseline: bool,
) -> None:
    """A scored run (one that times a baseline) checks every timed row against a
    reference; an untimed row (a launch-only probe) may go unchecked."""
    if not times_baseline:
        return
    missing = [
        entry["id"]
        for entry in workloads
        if entry.get("timed", True)
        and (entry.get("reference_fn") or correctness_fn) is None
    ]
    if missing:
        raise ValueError(
            "a scored run needs a correctness reference (reference_fn or baseline_fn) "
            f"for every timed workload; {missing!r} have none"
        )


def _build_row(
    entry: Mapping[str, Any],
    *,
    name: str,
    policy: _size_policy.SizePolicy,
    stage: str,
    passed: bool,
    note: str,
    baseline_ms: float | None,
    kernel_ms: float | None,
    speedup: float | None,
    diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    hidden = bool(entry.get("hidden"))
    if not passed:
        status = "incorrect" if is_correctness_failure(note) else "error"
    elif speedup is None:
        status = "candidate_only"
    else:
        status = "ok"
    return {
        "suite": entry["suite"],
        "id": entry["id"],
        "stage": stage,
        "axes": entry["axes"],
        **(
            {
                "source_definition": entry["source_definition"],
                "uuid": entry["raw"]["uuid"],
            }
            if "source_definition" in entry
            else {}
        ),
        "hidden": hidden,
        # A hidden scoring row's: what the judge's score needs to check it is complete.
        **(
            {"timed": entry.get("timed", True), "weight": entry["weight"]}
            if "weight" in entry
            else {}
        ),
        "size_class": policy.classify(
            entry["axes"], row_size_class=entry.get("size_class"), task_name=name
        ),
        "passed": passed,
        "status": status,
        "note": note,
        "baseline_ms": baseline_ms,
        "kernel_ms": kernel_ms,
        "speedup": speedup,
        "diagnostics": diagnostics,
    }


def run_layered_benchmark(
    *,
    name: str,
    workloads: list[dict[str, Any]],
    make_inputs: Callable[[dict[str, Any], Any], Any],
    baseline_fn: Callable | None,
    candidate_fn: Any,
    reference_fn: Callable | None = None,
    timing_baseline_fn: Callable | None = None,
    device: Any,
    warmup: int,
    iters: int,
    trials: int,
    atol: float,
    rtol: float,
    required_matched_ratio: float | None,
    group_axis: str,
    diagnose_fn: Callable | None = None,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    verifier: PerOutputVerifier
    | OutputCheck
    | Mapping[str, OutputCheck]
    | Sequence[OutputCheck]
    | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    placements: int = 1,
    timing_mode: str = "cuda_graph",
    comparison: str = "absolute_or_relative",
    timing_baseline_worker: Any = None,
    size_policy: _size_policy.SizePolicy | None = None,
    holdout_fn: Callable[[Any, Any], dict[str, Any] | None] | None = None,
    smoke_ids: Sequence[str] | None = None,
    advisory_summary: bool = False,
) -> list[dict[str, Any]]:
    """Run the 4-stage progressive funnel: smoke -> public -> private -> timing."""
    from . import bench_common as common

    if not getattr(candidate_fn, "isolated_candidate", False):
        raise RuntimeError("candidate execution must use the isolated worker")

    if timing_mode not in ("cuda_graph", "eager"):
        raise ValueError(
            f"unknown timing mode {timing_mode!r}, expected cuda_graph or eager"
        )
    use_cuda_graph = timing_mode == "cuda_graph"
    torch = common.torch
    policy = size_policy if size_policy is not None else common._default_size_policy()
    active_verifier = normalize_verifier(verifier)
    resolved_input_names = tuple(input_names) if input_names is not None else None
    resolved_output_names = tuple(output_names) if output_names is not None else None
    verify_fn = make_verify_fn(
        verifier=active_verifier,
        compare_outputs_fn=common.compare_outputs,
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        max_rel_l2=max_rel_l2,
        scale_atol_by_rms=scale_atol_by_rms,
        comparison=comparison,
        input_names=resolved_input_names,
        output_names=resolved_output_names,
    )

    print(f"OP: {name}")
    print(f"workloads: {len(workloads)}")
    print(f"device: {device}")
    print(f"environment: {common.capture_environment(device)}")
    print(f"warmup/iters/trials: {warmup}/{iters}/{trials}")
    print(f"CUPTI timing mode: {timing_mode}")
    print()

    correctness_fn = baseline_fn if reference_fn is None else reference_fn
    timing_base_fn = baseline_fn if timing_baseline_fn is None else timing_baseline_fn
    times_baseline = timing_base_fn is not None or timing_baseline_worker is not None
    if not use_cuda_graph and times_baseline and timing_baseline_worker is None:
        raise ValueError("eager scoring requires an isolated module baseline")
    _require_references(workloads, correctness_fn, times_baseline)

    smoke_indices, public_indices, hidden_indices, stage_of = _partition_stages(
        workloads, smoke_ids
    )
    if active_verifier is not None:
        # Validate entry-level verifier overrides before running Stage 1 so task
        # misconfiguration fails immediately instead of blaming the candidate.
        for entry in workloads:
            active_verifier.with_overrides(entry_verifier_overrides(entry))
    timed_indices = [
        idx for idx, entry in enumerate(workloads) if entry.get("timed", True)
    ]
    untimed_indices = [
        idx for idx, entry in enumerate(workloads) if not entry.get("timed", True)
    ]

    # Per-entry cached reference functions (evicted once each row completes) and
    # eager-check results.
    entry_refs: dict[int, tuple[Callable | None, Callable | None]] = {}
    eager_metrics: dict[int, tuple[float, float, float]] = {}
    rows_by_index: dict[int, dict[str, Any]] = {}
    holdout_row: dict[str, Any] | None = None
    holdout_checked = False
    # Retain earlier comparisons even if a later timing failure drops a score row.
    log_accuracy = bool(common._BENCH_OUTPUT_JSONL)
    measurements = [[] for _ in workloads]
    probes = []

    def _verify(index, phase, trial=None):
        if not log_accuracy:
            return verify_fn

        def run(got, ref, *, entry, inputs, is_rebind):
            events = measurements[index]
            label = "rebind" if is_rebind else phase
            before = len(events)
            with accuracy.capture(events, label, trial):
                result = verify_fn(
                    got, ref, entry=entry, inputs=inputs, is_rebind=is_rebind
                )
                if len(events) == before:
                    accuracy.begin()
            events[-1]["passed"] = bool(result[0])
            return result

        return run

    def _holdout(phase):
        with accuracy.capture(probes if log_accuracy else None, phase):
            return holdout_fn(candidate_fn, device)

    def _entry_ref_fns(entry_index: int) -> tuple[Callable | None, Callable | None]:
        if entry_index in entry_refs:
            return entry_refs[entry_index]
        entry = workloads[entry_index]
        base_ref = entry.get("reference_fn") or correctness_fn
        entry_correctness_fn = base_ref
        entry_rebind_fn = None
        if (
            use_cuda_graph
            and entry.get("deterministic_inputs")
            and base_ref is not None
        ):
            entry_correctness_fn = common._evaluated_once(base_ref)
            if entry.get("perturbed_rebind"):
                entry_rebind_fn = common._evaluated_once(base_ref)
        entry_refs[entry_index] = (entry_correctness_fn, entry_rebind_fn)
        return entry_correctness_fn, entry_rebind_fn

    def _check_entry_eager(
        entry_index: int,
        *,
        keep_ref: bool = False,
        stage_override: str | None = None,
        quiet: bool = False,
    ) -> bool:
        entry = workloads[entry_index]
        stage = stage_override or stage_of[entry_index]
        suite = entry["suite"]
        wid = _shown_id(entry["id"])
        axes = entry["axes"]
        hidden = bool(entry.get("hidden"))
        timed = entry.get("timed", True)
        if not hidden and not quiet:
            print(
                f"[{entry_index + 1:03d}/{len(workloads):03d}] "
                f"({stage}) {suite}:{wid} axes={axes}"
            )
        entry_correctness_fn, _ = _entry_ref_fns(entry_index)
        args = got = ref = None
        try:
            args = tuple(make_inputs(entry, device))
            candidate_args = common.clone_args(args)
            reference_args = common.clone_args(args)
            with torch.no_grad():
                if entry_correctness_fn is None:
                    got = candidate_fn(*candidate_args)
                    ref = got
                else:
                    ref = entry_correctness_fn(*reference_args)
                    got = candidate_fn(*candidate_args)
            torch.cuda.synchronize(device)
            if entry_correctness_fn is None:
                ok, abs_err, rel_err, matched, note = True, 0.0, 0.0, 1.0, "unchecked"
            else:
                phase = (
                    "eager"
                    if not stage_override
                    else ("warmup" if keep_ref else "post_timing")
                )
                ok, abs_err, rel_err, matched, note = _verify(entry_index, phase)(
                    got,
                    ref,
                    entry=entry,
                    inputs=args,
                    is_rebind=False,
                )
        except VerifierError:
            entry_refs.pop(entry_index, None)
            raise
        except Exception as exc:  # noqa: BLE001 - record candidate failure.
            ok = False
            abs_err = float("inf")
            rel_err = float("inf")
            matched = 0.0
            note = f"{type(exc).__name__}: {exc}"

        eager_metrics[entry_index] = (abs_err, rel_err, matched)
        if not ok:
            entry_refs.pop(entry_index, None)
            diagnostics = None
            if is_correctness_failure(note) and not hidden:
                entry_atol = entry.get("atol", atol)
                entry_rtol = entry.get("rtol", rtol)
                diagnostics, problem = common._diagnose_failure(
                    entry,
                    (args, got, ref),
                    diagnose_fn,
                    entry_atol,
                    entry_rtol,
                    scale_atol_by_rms,
                    comparison,
                    active_verifier,
                )
                for line in common.format_diagnostics(diagnostics or {}):
                    print(f"    {line}")
                if problem:
                    print(f"    diagnostics unavailable: {problem}")
            if not hidden:
                print(
                    f"  correct:  FAIL {note} max_abs={abs_err:.3e} "
                    f"max_rel={rel_err:.3e} matched={matched:.4f}"
                )
                print()
            rows_by_index[entry_index] = _build_row(
                entry,
                name=name,
                policy=policy,
                stage=stage,
                passed=False,
                note=note,
                baseline_ms=None,
                kernel_ms=None,
                speedup=None,
                diagnostics=diagnostics,
            )
            return False

        # Evict cached reference outputs after eager checks so Stage 3 and A1
        # never accumulate references across workloads; Stage 4 warmups pass
        # keep_ref=True to reuse only the current row's cache during its trials.
        if not keep_ref:
            entry_refs.pop(entry_index, None)
        if not timed and not hidden and not quiet:
            print(
                f"  correct:  PASS (correctness only) max_abs={abs_err:.3e} "
                f"max_rel={rel_err:.3e} matched={matched:.4f}"
            )
            print()
        if stage_override is None:
            rows_by_index[entry_index] = _build_row(
                entry,
                name=name,
                policy=policy,
                stage=stage,
                passed=True,
                note=note,
                baseline_ms=None,
                kernel_ms=None,
                speedup=None,
                diagnostics=None,
            )
        return True

    def _finalize(timer_name: str | None = None) -> list[dict[str, Any]]:
        rows = [
            rows_by_index[idx] for idx in range(len(workloads)) if idx in rows_by_index
        ]
        if holdout_row is not None:
            rows.append(holdout_row)
        has_failure = any(not r["passed"] for r in rows)
        if not has_failure:
            if len(rows_by_index) != len(workloads):
                raise RuntimeError(
                    f"incomplete benchmark result: {len(rows_by_index)}/{len(workloads)} "
                    "workloads recorded without a recorded failure"
                )
            if holdout_fn is not None and not holdout_checked:
                raise RuntimeError(
                    "incomplete benchmark result: Stage 3 holdout was skipped without a failure"
                )
            missing_timing = [
                rows_by_index[idx]["id"]
                for idx in timed_indices
                if rows_by_index[idx]["kernel_ms"] is None
            ]
            if missing_timing:
                raise RuntimeError(
                    "incomplete benchmark result: timed workloads missing timing "
                    f"{missing_timing!r}"
                )
        if timer_name:
            print(f"timer: {timer_name}")
        common.summarize(rows, group_axis, advisory=advisory_summary)
        for row in rows:
            row["timing_mode"] = timing_mode
        if log_accuracy:
            details = []
            for idx, entry in enumerate(workloads):
                row = rows_by_index.get(idx)
                events = measurements[idx]
                wid = entry["id"]
                if "source_definition" in entry:
                    wid = f"{entry['source_definition']}:{entry['raw']['uuid']}"
                details.append(
                    {
                        "workload_id": str(wid),
                        "hidden": bool(entry.get("hidden")),
                        "stage": stage_of[idx],
                        "status": row["status"]
                        if row
                        else ("incomplete" if events else "not_run"),
                        "checks": events,
                    }
                )
            if holdout_row is not None:
                details.append(
                    {
                        "workload_id": "holdout",
                        "hidden": True,
                        "stage": "private",
                        "status": holdout_row["status"],
                        "checks": probes,
                    }
                )
            common._emit_output_jsonl(name, rows, accuracy=details)
        else:
            common._emit_output_jsonl(name, rows)
        return rows

    # ------------------------------------------------- Stage 1: Smoke public
    if smoke_indices:
        print(f"=== Stage 1: Smoke Correctness ({len(smoke_indices)} workload(s)) ===")
        for idx in smoke_indices:
            if not _check_entry_eager(idx):
                entry_refs.clear()
                return _finalize()

    # ------------------------------------------------- Stage 2: Full public
    if public_indices:
        print(
            f"=== Stage 2: Public Correctness ({len(public_indices)} workload(s)) ==="
        )
        stage2_failed = False
        for idx in public_indices:
            if not _check_entry_eager(idx):
                stage2_failed = True
        if stage2_failed:
            entry_refs.clear()
            return _finalize()

    # ------------------------------------------------- Stage 3: Private holdout
    if hidden_indices or holdout_fn is not None:
        print("=== Stage 3: Private Holdout ===")
        for idx in hidden_indices:
            if not _check_entry_eager(idx):
                entry_refs.clear()
                return _finalize()
        if holdout_fn is not None:
            raw_holdout = _holdout("holdout")
            holdout_checked = True
            if raw_holdout is not None:
                holdout_row = {**raw_holdout, "stage": "private"}
                if not holdout_row.get("passed"):
                    entry_refs.clear()
                    return _finalize()

    # ------------------------------------------------- Stage 4: Timing & replay
    if not timed_indices:
        return _finalize()

    print(f"=== Stage 4: Performance Timing ({len(timed_indices)} workload(s)) ===")

    def baseline_probe_inputs(entry: dict[str, Any], trial_index: int, placement: int):
        sample = -(trials + trial_index + 1 + 2 * trials * placement)
        return tuple(make_inputs(common._sampled_entry(entry, sample), device))

    def time_baseline(entry: dict[str, Any], trial_index: int) -> float:
        def time_one(placement: int, keep_busy: bool) -> float:
            if timing_baseline_worker is not None:
                count = common._placement_iters(iters, placements)
                if not use_cuda_graph:

                    def input_factory(call_index, timed_index):
                        args = baseline_probe_inputs(
                            entry, trial_index, placement + call_index * placements
                        )
                        context = (
                            common.clone_args(args) if timed_index is not None else None
                        )
                        torch.cuda.synchronize(device)
                        return args, context

                    return timing_baseline_worker.time_batch(
                        input_factory, warmup=warmup, iters=count, capture_index=None
                    )[0]
                args = baseline_probe_inputs(entry, trial_index, placement)
                return timing_baseline_worker.time_graph(
                    args,
                    warmup=warmup,
                    iters=count,
                    rebind_args=args,
                    keep_busy=keep_busy,
                )[0]
            return common.time_fn(
                timing_base_fn,
                baseline_probe_inputs(entry, trial_index, placement),
                device,
                warmup,
                common._placement_iters(iters, placements),
                use_cuda_graph=use_cuda_graph,
                keep_busy=keep_busy and use_cuda_graph,
            )[0]

        return common._time_placements(time_one, placements)

    def _record_isolation_failure(exc: Exception) -> list[dict[str, Any]]:
        first_idx = timed_indices[0]
        rows_by_index[first_idx] = _build_row(
            workloads[first_idx],
            name=name,
            policy=policy,
            stage="timing",
            passed=False,
            note=f"{type(exc).__name__}: {exc}",
            baseline_ms=None,
            kernel_ms=None,
            speedup=None,
            diagnostics=None,
        )
        for pending_idx in timed_indices[1:]:
            rows_by_index.pop(pending_idx, None)
            entry_refs.pop(pending_idx, None)
        entry_refs.clear()
        return _finalize()

    # Terminate the candidate worker before A1 baselines and verify no candidate
    # child/orphan process survived, so A1 runs on a strictly candidate-free GPU.
    respawn_candidate = times_baseline
    if respawn_candidate:
        try:
            candidate_fn.assert_quiescent()
            candidate_fn.close()
            candidate_fn.assert_quiescent()
        except VerifierError:
            raise
        except Exception as exc:  # noqa: BLE001 - candidate violated isolation.
            return _record_isolation_failure(exc)

    # Measure ALL live baselines (A1) on a candidate-free GPU before timing.
    baseline_probes: dict[tuple[int, int], float] = {}
    baseline_probe_errors: dict[tuple[int, int], str] = {}
    if times_baseline:
        for entry_index in timed_indices:
            entry = workloads[entry_index]
            for trial_index in range(trials):
                key = (entry_index, trial_index)
                try:
                    baseline_probes[key] = time_baseline(entry, trial_index)
                except Exception as exc:  # noqa: BLE001 - recorded per workload.
                    baseline_probe_errors[key] = f"{type(exc).__name__}: {exc}"

    if respawn_candidate:
        try:
            candidate_fn.respawn()
        except VerifierError:
            raise
        except Exception as exc:  # noqa: BLE001 - orphan detected across A1.
            return _record_isolation_failure(exc)

    timer_name: str | None = None
    for pos, entry_index in enumerate(timed_indices):
        entry = workloads[entry_index]
        hidden = bool(entry.get("hidden"))
        suite = entry["suite"]
        wid = entry["id"]
        axes = entry["axes"]
        # The respawned worker is cold: warm module import / lazy per-shape JIT
        # compilation and re-verify correctness outside time_batch's wall bound.
        if respawn_candidate and not _check_entry_eager(
            entry_index, keep_ref=True, stage_override="timing", quiet=True
        ):
            for pending_idx in timed_indices[pos + 1 :]:
                rows_by_index.pop(pending_idx, None)
                entry_refs.pop(pending_idx, None)
            entry_refs.clear()
            return _finalize(timer_name)
        entry_correctness_fn, entry_rebind_fn = _entry_ref_fns(entry_index)
        max_abs, max_rel, matched = eager_metrics.get(entry_index, (0.0, 0.0, 1.0))
        entry_atol = entry.get("atol", atol)
        entry_rtol = entry.get("rtol", rtol)
        entry_max_rel_l2 = entry.get("max_rel_l2", max_rel_l2)
        entry_matched_ratio = entry.get(
            "required_matched_ratio", required_matched_ratio
        )
        entry_comparison = entry.get("comparison", comparison)

        trial_baseline: list[float] = []
        trial_kernel: list[float] = []
        passed = True
        note = "ok"

        for trial_index in range(trials):
            baseline_probe_ms = None
            if times_baseline:
                key = (entry_index, trial_index)
                if key in baseline_probe_errors:
                    passed = False
                    note = f"baseline probe {baseline_probe_errors[key]}"
                    break
                baseline_probe_ms = baseline_probes[key]
            try:
                base_ms = baseline_probe_ms if times_baseline else None
                kernel_ms, timer, timed_check = common._time_isolated_candidate(
                    name=name,
                    workload_id=wid,
                    entry=entry,
                    trial_index=trial_index,
                    make_inputs=make_inputs,
                    candidate_fn=candidate_fn,
                    correctness_fn=entry_correctness_fn,
                    device=device,
                    warmup=warmup,
                    iters=iters,
                    atol=entry_atol,
                    rtol=entry_rtol,
                    required_matched_ratio=entry_matched_ratio,
                    max_rel_l2=entry_max_rel_l2,
                    comparison=entry_comparison,
                    scale_atol_by_rms=scale_atol_by_rms,
                    verifier=active_verifier,
                    verify_fn=_verify(entry_index, "timed_sample", trial_index),
                    input_names=resolved_input_names,
                    output_names=resolved_output_names,
                    placements=placements,
                    use_cuda_graph=use_cuda_graph,
                    rebind_correctness_fn=entry_rebind_fn,
                )
                timed_ok, timed_abs, timed_rel, timed_matched, timed_note = timed_check
                max_abs = max(max_abs, timed_abs)
                max_rel = max(max_rel, timed_rel)
                matched = min(matched, timed_matched)
                if not timed_ok:
                    passed = False
                    note = timed_note
                    break
                if baseline_probe_ms is not None:
                    baseline_after_ms = time_baseline(entry, trial_index)
                    base_ms = common._validated_baseline_median(
                        baseline_probe_ms, baseline_after_ms
                    )
            except VerifierError:
                entry_refs.pop(entry_index, None)
                raise
            except Exception as exc:  # noqa: BLE001 - record candidate failure.
                passed = False
                note = f"{type(exc).__name__}: {exc}"
                break
            timer_name = timer_name or timer
            if base_ms is not None:
                trial_baseline.append(base_ms)
            trial_kernel.append(kernel_ms)

        # Evict any cached reference output and clear loop locals as soon as
        # this row finishes Stage 4 so references are never held into the next row.
        entry_refs.pop(entry_index, None)
        entry_correctness_fn = None
        entry_rebind_fn = None

        if passed and trial_baseline:
            baseline_ms = statistics.median(trial_baseline)
            kernel_ms = statistics.median(trial_kernel)
            speedup = baseline_ms / kernel_ms
            if not hidden:
                print(
                    f"[{entry_index + 1:03d}/{len(workloads):03d}] "
                    f"{suite}:{_shown_id(wid)} axes={axes}"
                )
                print(f"  baseline: {baseline_ms:.6f} ms")
                print(f"  kernel:   {kernel_ms:.6f} ms")
                print(f"  speedup:  {speedup:.4f}x")
                print(
                    f"  correct:  PASS max_abs={max_abs:.3e} "
                    f"max_rel={max_rel:.3e} matched={matched:.4f}"
                )
                print()
        elif passed and trial_kernel:
            baseline_ms = None
            kernel_ms = statistics.median(trial_kernel)
            speedup = None
            if not hidden:
                print(
                    f"[{entry_index + 1:03d}/{len(workloads):03d}] "
                    f"{suite}:{_shown_id(wid)} axes={axes}"
                )
                print("  baseline: unavailable")
                print(f"  kernel:   {kernel_ms:.6f} ms")
                print(
                    f"  correct:  PASS max_abs={max_abs:.3e} "
                    f"max_rel={max_rel:.3e} matched={matched:.4f}"
                )
                print()
        else:
            baseline_ms = None
            kernel_ms = None
            speedup = None
            if not hidden:
                print(
                    f"[{entry_index + 1:03d}/{len(workloads):03d}] "
                    f"{suite}:{_shown_id(wid)} axes={axes}"
                )
                print(
                    f"  correct:  FAIL {note} max_abs={max_abs:.3e} "
                    f"max_rel={max_rel:.3e} matched={matched:.4f}"
                )
                print()

        rows_by_index[entry_index] = _build_row(
            entry,
            name=name,
            policy=policy,
            stage="timing" if not passed else stage_of[entry_index],
            passed=passed,
            note=note,
            baseline_ms=baseline_ms,
            kernel_ms=kernel_ms,
            speedup=speedup,
            diagnostics=None,
        )
        if not passed:
            # Drop timed rows that have not yet run Stage 4 anti-cache/rebind checks
            # so they are never reported as passed alongside a Stage 4 failure.
            for pending_idx in timed_indices[pos + 1 :]:
                rows_by_index.pop(pending_idx, None)
                entry_refs.pop(pending_idx, None)
            return _finalize(timer_name)

    # Post-timing spot check in the respawned worker so a candidate cannot detect
    # Stage 4 respawn and switch to a fast path that fails stress/holdout probes.
    if respawn_candidate:
        if untimed_indices:
            pick = common._timed_verification_index(
                name, "post-timing-probe", 0, len(untimed_indices)
            )
            chosen_idx = untimed_indices[pick]
            if not _check_entry_eager(
                chosen_idx, keep_ref=False, stage_override="timing", quiet=True
            ):
                return _finalize(timer_name)
        if holdout_fn is not None:
            raw_post_holdout = _holdout("post_timing")
            if raw_post_holdout is not None and not raw_post_holdout.get("passed"):
                holdout_row = {**raw_post_holdout, "stage": "private"}
                return _finalize(timer_name)

    return _finalize(timer_name)


def load_holdout_fn(
    task_dir: Path,
    reference_fn: Callable,
    /,
    *extra_args: Any,
    **kwargs: Any,
) -> Callable[[Any, Any], dict[str, Any] | None]:
    """Build a Stage-3 ``holdout_fn(candidate, device)`` backed by ``task_dir/holdout.py``.

    In a staged agent workspace ``holdout.py`` is excluded, so the returned
    callable gracefully returns ``None``.
    """

    def _run_holdout(candidate: Any, device: Any) -> dict[str, Any] | None:
        holdout_path = Path(task_dir) / "holdout.py"
        if not holdout_path.is_file():
            return None
        resolved = holdout_path.resolve()
        digest = hashlib.sha256(str(resolved).encode()).hexdigest()[:8]
        mod_name = f"_kda_holdout_{resolved.parent.name}_{digest}"
        spec = importlib.util.spec_from_file_location(mod_name, resolved)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module.verify_holdout(
            candidate, reference_fn, *extra_args, device, **kwargs
        )

    return _run_holdout


def _resolve_workloads(
    workloads: Callable[..., list[dict[str, Any]]] | list[dict[str, Any]],
    *,
    fast: bool,
    size_policy: _size_policy.SizePolicy | None,
) -> list[dict[str, Any]]:
    if not callable(workloads):
        return list(workloads)
    sig = inspect.signature(workloads)
    call_kwargs: dict[str, Any] = {}
    if "fast" in sig.parameters:
        call_kwargs["fast"] = fast
    if "size_policy" in sig.parameters:
        call_kwargs["size_policy"] = size_policy
    return list(workloads(**call_kwargs))


def run_task(
    *,
    name: str,
    task_dir: Path,
    workloads: Callable[..., list[dict[str, Any]]] | list[dict[str, Any]],
    make_inputs: Callable[[dict[str, Any], Any], Any],
    baseline_fn: Callable | None = None,
    reference_fn: Callable | None = None,
    timing_baseline_fn: Callable | None = None,
    verifier: PerOutputVerifier
    | OutputCheck
    | Mapping[str, OutputCheck]
    | Sequence[OutputCheck]
    | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    required_matched_ratio: float | None = None,
    max_rel_l2: float = DEFAULT_MAX_REL_L2,
    scale_atol_by_rms: bool = DEFAULT_SCALE_ATOL_BY_RMS,
    comparison: str = "absolute_or_relative",
    diagnose_fn: Callable | None = None,
    group_axis: str = "",
    warmup: int = 3,
    iters: int = 30,
    trials: int = 3,
    fast_warmup: int = 1,
    fast_iters: int = 10,
    fast_trials: int = 1,
    placements: int = 1,
    timing_mode: str = "cuda_graph",
    holdout_fn: Callable[[Any, Any], dict[str, Any] | None] | None = None,
    prewarm_fn: Callable[..., None] | None = None,
    setup_device_fn: Callable[[Any], None] | None = None,
    candidate_module_name: str | None = None,
    smoke_ids: Sequence[str] | None = None,
    argv: list[str] | None = None,
    description: str | None = None,
) -> list[dict[str, Any]] | None:
    """Unified CLI entrypoint for script tasks using the layered judge pipeline."""
    from . import bench_common as common

    parser = argparse.ArgumentParser(description=description or name)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--prewarm", action="store_true")
    parser.add_argument("--device", default=common.env_str("BENCH_DEVICE", "auto"))
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--iters", type=int)
    parser.add_argument("--trials", type=int)
    args = parser.parse_args(argv)
    if not args.prewarm and args.candidate is None:
        parser.error("--candidate is required unless --prewarm")

    task_root = Path(task_dir).resolve()
    task_toml = task_root / "task.toml"
    policy = (
        _size_policy.SizePolicy.load_from_task_toml(task_toml)
        if task_toml.is_file()
        else None
    )

    if args.prewarm:
        if prewarm_fn is None:
            return None
        if not common.torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        device = common.choose_device(args.device)
        if setup_device_fn is not None:
            setup_device_fn(device)
        sig = inspect.signature(prewarm_fn)
        prewarm_kwargs: dict[str, Any] = {}
        if "size_policy" in sig.parameters:
            prewarm_kwargs["size_policy"] = policy
        prewarm_fn(device, **prewarm_kwargs)
        common.torch.cuda.synchronize(device)
        return None

    if not common.torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    device = common.choose_device(args.device)
    if setup_device_fn is not None:
        setup_device_fn(device)

    resolved_workloads = _resolve_workloads(
        workloads, fast=args.fast, size_policy=policy
    )
    eff_warmup = (
        args.warmup
        if args.warmup is not None
        else (fast_warmup if args.fast else warmup)
    )
    eff_iters = (
        args.iters if args.iters is not None else (fast_iters if args.fast else iters)
    )
    eff_trials = (
        args.trials
        if args.trials is not None
        else (fast_trials if args.fast else trials)
    )
    # Before the candidate's worker starts: a task without a reference is misconfigured.
    _require_references(
        resolved_workloads,
        baseline_fn if reference_fn is None else reference_fn,
        (timing_baseline_fn or baseline_fn) is not None,
    )
    baseline_worker = None
    if timing_mode == "eager" and (timing_baseline_fn or baseline_fn) is not None:
        # Use the published baseline through the same worker protocol as the
        # candidate. A direct callback has different synchronization and IPC costs.
        import tomllib

        workspace = (
            tomllib.loads(task_toml.read_text()).get("workspace", {})
            if task_toml.is_file()
            else {}
        )
        baseline_path = (task_root / workspace.get("baseline", "baseline.py")).resolve()
        if baseline_path.is_dir():
            baseline_path = (baseline_path / "kernel.py").resolve()
        if not baseline_path.is_relative_to(task_root) or not baseline_path.is_file():
            raise ValueError(
                "eager scoring requires a task-local workspace.baseline module"
            )
        baseline_worker = common.load_candidate(
            baseline_path, "script_baseline", device, trusted=True
        )
    candidate = common.load_candidate(
        args.candidate, candidate_module_name or f"candidate_{name}", device
    )
    return common.run_benchmark(
        name=name,
        workloads=resolved_workloads,
        make_inputs=make_inputs,
        baseline_fn=baseline_fn,
        candidate_fn=candidate,
        reference_fn=reference_fn,
        timing_baseline_fn=timing_baseline_fn,
        timing_baseline_worker=baseline_worker,
        device=device,
        warmup=eff_warmup,
        iters=eff_iters,
        trials=eff_trials,
        atol=atol,
        rtol=rtol,
        required_matched_ratio=required_matched_ratio,
        group_axis=group_axis,
        diagnose_fn=diagnose_fn,
        max_rel_l2=max_rel_l2,
        scale_atol_by_rms=scale_atol_by_rms,
        verifier=verifier,
        input_names=input_names,
        output_names=output_names,
        placements=placements,
        timing_mode=timing_mode,
        comparison=comparison,
        size_policy=policy,
        holdout_fn=None if args.fast else holdout_fn,
        smoke_ids=None if args.fast else smoke_ids,
    )


__all__ = [
    "entry_verifier_overrides",
    "load_holdout_fn",
    "normalize_verifier",
    "run_layered_benchmark",
    "run_task",
]
