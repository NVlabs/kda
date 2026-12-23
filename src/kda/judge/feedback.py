# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent-facing feedback for a submission.

The concise text the docker-side submit tool returns to the agent after the
external judge finishes: whether it passed, the three geomeans if it did, and
the ledger row of the authoritative record -- never a host path, which would name
the experiment the agent runs in. A rejection lists every failed workload
observed before the funnel stopped (Stage 1 smoke, Stage 3 private, and Stage 4
timing/replay fail fast on the first failing workload; Stage 2 checks all public
workloads so public failures are reported together) with its note and, for
public workloads, the coarse failure diagnostics the harness recorded
(per-tensor statistics and failing fractions per structural bin). Nothing about
the private holdout beyond pass/fail is ever rendered, and a hidden (judge-only)
workload is named by neither its id nor its note (nor does the header count leak
which hidden workload failed first); the full per-workload numbers live in the
ledger's per-workload CSV.

A task scored on hidden shapes passes with exactly its score and the visible
rows' speeds, nothing per hidden row, and its rejections give no workload
counts.
"""

from __future__ import annotations

from dataclasses import asdict


def _as_dict(report) -> dict:
    return report if isinstance(report, dict) else asdict(report)


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.4f}x"


def _times(value) -> str:
    return "n/a" if value is None else f"{value:.2f}×"


def _ms(value) -> str:
    return "n/a" if value is None else f"{value:.3g}"


# A small-geomean this far below the best seen counts as a guardrail regression.
_SMALL_REGRESSION_TOL = 0.01


def _diagnostic_lines(diagnostics) -> list[str]:
    """Render a public workload's failure diagnostics: per-tensor statistics and
    the failing fraction per structural bin. Element coordinates are never
    rendered here, whatever the row carries; the holdout has no diagnostics."""
    if not isinstance(diagnostics, dict):
        return []
    lines = []
    for tensor in diagnostics.get("tensors", []):
        lines.append(
            f"{tensor.get('name')}: matched={tensor.get('matched')} "
            f"rel_l2={tensor.get('rel_l2')} max_abs={tensor.get('max_abs')} "
            f"non_finite={tensor.get('non_finite')}"
        )
        for bin_name, fractions in (tensor.get("bins") or {}).items():
            cells = " | ".join(
                f"{label} {frac:.2f}" for label, frac in fractions.items()
            )
            lines.append(f"  failing fraction by {bin_name}: {cells}")
    return lines


def _render_hidden_accepted(data, where) -> str:
    """The score and a table of the visible timed rows; no hidden row appears."""
    visible = [
        w
        for w in data["workloads"]
        if not w.get("hidden") and w.get("kernel_ms") is not None
    ]
    width = max([len("workload"), *(len(w["workload_id"]) for w in visible)])
    lines = [
        f"SUBMISSION ACCEPTED — correctness passed. {where}.",
        f"Score (hidden shapes): {_times(data['score'])}",
        "Visible shapes (not scored):",
        f"  {'workload':<{width}}  {'baseline ms':>11}  {'kernel ms':>11}  speedup",
    ]
    for w in visible:
        lines.append(
            f"  {w['workload_id']:<{width}}  {_ms(w.get('baseline_ms')):>11}  "
            f"{_ms(w['kernel_ms']):>11}  {_times(w.get('speedup'))}"
        )
    return "\n".join(lines)


def render_feedback(report, ledger_ref, *, prior_best_small=None) -> str:
    data = _as_dict(report)
    workloads = data["workloads"]
    total = len(workloads)
    passed = sum(1 for w in workloads if w["passed"])
    where = f"authoritative record: ledger row {ledger_ref.row_index}"
    if timing_mode := data.get("provenance", {}).get("timing_mode"):
        where += f" ({timing_mode})"
    if not data["correctness_passed"]:
        has_hidden_failure = any(not w["passed"] and w.get("hidden") for w in workloads)
        header = (
            f"SUBMISSION REJECTED — correctness failed; speed not ranked. {where}."
            if has_hidden_failure or data.get("scoring_mode") == "hidden"
            else (
                f"SUBMISSION REJECTED — correctness failed ({passed}/{total} "
                f"workloads passed); speed not ranked. {where}."
            )
        )
        lines = [
            header,
            "Failures:",
        ]
        for workload in workloads:
            if workload["passed"]:
                continue
            if workload.get("hidden"):
                # Neither the row's id nor its note: the note can be the candidate's
                # own exception text, a channel for the row's shapes or values.
                lines.append(f"  a judge-only workload: {workload['status']}")
                continue
            stage = workload.get("stage")
            prefix = (
                f"[{stage}] "
                if isinstance(stage, str) and stage and stage != "private"
                else ""
            )
            lines.append(
                f"  {prefix}{workload['workload_id']}: {workload.get('note') or 'failed'}"
            )
            lines.extend(
                f"    {line}" for line in _diagnostic_lines(workload.get("diagnostics"))
            )
        return "\n".join(lines)
    if data.get("scoring_mode") == "hidden":
        return _render_hidden_accepted(data, where)
    g = data["geomeans"]
    guardrail = ""
    small = g["small"]
    if (
        prior_best_small is not None
        and small is not None
        and small < prior_best_small * (1 - _SMALL_REGRESSION_TOL)
    ):
        # Primary ranking is the large geomean; flag a quiet small-workload
        # regression so it is not masked by a large-workload gain.
        guardrail = (
            f" ⚠ small-geomean guardrail regressed: {_fmt(small)} < "
            f"best {_fmt(prior_best_small)}."
        )
    return (
        f"SUBMISSION ACCEPTED — correctness {passed}/{total} passed. "
        f"geomean speedup vs baseline — large (primary): {_fmt(g['large'])}, "
        f"small (guardrail): {_fmt(small)}, all: {_fmt(g['all'])}. "
        f"{where}.{guardrail}"
    )
