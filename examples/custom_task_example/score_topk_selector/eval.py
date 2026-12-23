# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal example task using the layered judge and per-output verifiers."""

from __future__ import annotations

from pathlib import Path

import torch

from kda.harness.bench_common import load_kernel, seed_for_entry
from kda.harness.pipeline import load_holdout_fn, run_task
from kda.harness.verify import allclose, per_output, topk

TASK_DIR = Path(__file__).resolve().parent
BASELINE_PATH = TASK_DIR / "baseline.py"
BENCHMARK_NAME = "score_topk_selector_k16_bf16"
INPUT_NAMES = ("scores", "row_scale", "k")

# Timed official workloads (small + large).
OFFICIAL_CASES = [
    ("r32-c256", 32, 256, 16),
    ("r256-c1024", 256, 1024, 16),
    ("r1024-c4096", 1024, 4096, 16),
]

# Untimed stricter synthetic stress probes (Stage 2 correctness only).
STRESS_CASES = [
    ("stress-outliers", 128, 1024, 16, "outliers"),
    ("stress-ties", 128, 512, 16, "ties"),
    ("stress-unaligned", 65, 317, 16, "normal"),
    ("stress-near-zero", 64, 512, 16, "near_zero"),
]

# Independent verification per output tensor:
#   - ``values`` uses a fixed absolute term and an additive relative term;
#   - ``indices`` uses tie-aware top-k matching with uniqueness enforcement.
VERIFIER = per_output(
    {
        "values": allclose(
            atol=1e-2,
            rtol=1e-2,
            scale_atol_by_rms=False,
            comparison="additive",
            max_rel_l2=0.05,
        ),
        "indices": topk(
            min_recall=1.0,
            ordered=True,
            require_unique=True,
            tie_scores_input="scores",
            tie_rtol=1e-5,
        ),
    }
)


def make_workloads(*, fast: bool = False) -> list[dict]:
    official = [
        {
            "suite": "official",
            "id": wid,
            "axes": {"num_rows": rows, "num_cols": cols, "k": k},
            "regime": "normal",
            "raw": None,
        }
        for wid, rows, cols, k in (OFFICIAL_CASES[:2] if fast else OFFICIAL_CASES)
    ]
    stress = [
        {
            "suite": "stress",
            "id": wid,
            "axes": {"num_rows": rows, "num_cols": cols, "k": k},
            "regime": regime,
            "timed": False,
            "raw": None,
        }
        for wid, rows, cols, k, regime in STRESS_CASES
    ]
    return official + stress


def make_inputs(entry: dict, device: torch.device) -> list:
    axes = entry["axes"]
    rows, cols, k = axes["num_rows"], axes["num_cols"], axes["k"]
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_for_entry("score-topk", entry))
    scores = torch.randn(
        (rows, cols), dtype=torch.float32, device=device, generator=gen
    )
    row_scale = (
        torch.rand((rows,), dtype=torch.float32, device=device, generator=gen) * 1.5
        + 0.25
    )
    regime = entry.get("regime", "normal")
    if regime == "outliers":
        mask = torch.rand(scores.shape, device=device, generator=gen) < 0.005
        scores = torch.where(mask, scores * 64.0, scores)
    elif regime == "ties":
        # Quantize to 8 discrete buckets so every row has heavy score ties.
        scores = torch.round(scores * 2.0) / 2.0
    elif regime == "near_zero":
        scores = scores * 1e-4
    return [scores.to(torch.bfloat16), row_scale, k]


def reference_fn(
    scores: torch.Tensor, row_scale: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference independent of bf16 rounding tricks."""
    scaled = scores.double() * row_scale.double()[:, None]
    vals, idx = torch.topk(scaled, k=int(k), dim=-1, largest=True, sorted=True)
    return vals.to(torch.bfloat16).contiguous(), idx.to(torch.int64).contiguous()


_BASELINE_RUN = None


def baseline_fn(
    scores: torch.Tensor, row_scale: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_kernel(BASELINE_PATH, "example_score_topk_baseline")
    return _BASELINE_RUN(scores, row_scale, k)


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=TASK_DIR,
        workloads=make_workloads,
        make_inputs=make_inputs,
        reference_fn=reference_fn,
        timing_baseline_fn=baseline_fn,
        verifier=VERIFIER,
        input_names=INPUT_NAMES,
        warmup=3,
        iters=30,
        trials=3,
        group_axis="num_rows",
        holdout_fn=load_holdout_fn(TASK_DIR, reference_fn, VERIFIER, INPUT_NAMES),
        smoke_ids=("r32-c256",),
        argv=argv,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
