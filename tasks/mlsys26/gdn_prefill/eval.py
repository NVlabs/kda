# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained benchmark evaluator for MLSys26 GDN prefill."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from kda.harness.bench_common import (
    load_safetensor,
    load_solution_json,
    load_workloads,
    make_entries,
    seed_for_entry,
)
from kda.harness.pipeline import run_task
from kda.harness.size_policy import SizePolicy

TASK_DIR = Path(__file__).resolve().parent
WORKLOADS_PATH = TASK_DIR / "workloads" / "workloads.jsonl"
BASELINE_SOLUTION_JSON = TASK_DIR / "baseline" / "baseline_solution.json"

BENCHMARK_NAME = "gdn_prefill_qk4_v8_d128_k_last"
ATOL = 1e-2
RTOL = 1e-2
REQUIRED_MATCHED_RATIO = None

_BASELINE_RUN = None


def make_workloads(*, fast: bool, size_policy: SizePolicy) -> list:
    return make_entries(
        load_workloads(WORKLOADS_PATH, 0),
        fast_mix=4 if fast else 0,
        size_policy=size_policy,
        task_name=BENCHMARK_NAME,
    )


def _balanced_cu_seqlens(total_seq_len: int, num_seqs: int, device):
    base = total_seq_len // num_seqs
    rem = total_seq_len % num_seqs
    lens = torch.full((num_seqs,), base, dtype=torch.int64, device=device)
    if rem:
        lens[:rem] += 1
    return torch.cat([torch.zeros(1, dtype=torch.int64, device=device), lens.cumsum(0)])


def _entry_seed(entry: dict) -> int:
    return seed_for_entry("gdn-prefill", entry)


def make_inputs(entry: dict, device: torch.device) -> list:
    axes = entry["axes"]
    total_seq_len = axes["total_seq_len"]
    num_seqs = axes["num_seqs"]
    scale = 1.0 / math.sqrt(128)
    # The host already has the offsets. Compute the scalar for each layout
    # before copying the original tensor to the GPU.
    if entry["raw"] is not None:
        inputs = entry["raw"]["inputs"]
        offsets = load_safetensor(inputs["cu_seqlens"], torch.device("cpu"))
        max_seq_len = int(offsets.diff().max())
        cu_seqlens = offsets.to(device)
        scale = float(inputs["scale"]["value"])
    else:
        cu_seqlens = _balanced_cu_seqlens(total_seq_len, num_seqs, device)
        max_seq_len = (total_seq_len + num_seqs - 1) // num_seqs

    torch.manual_seed(_entry_seed(entry))
    return [
        (
            torch.randn((total_seq_len, 4, 128), dtype=torch.float32, device=device)
            * 0.1
        ).to(torch.bfloat16),
        (
            torch.randn((total_seq_len, 4, 128), dtype=torch.float32, device=device)
            * 0.1
        ).to(torch.bfloat16),
        (
            torch.randn((total_seq_len, 8, 128), dtype=torch.float32, device=device)
            * 0.15
        ).to(torch.bfloat16),
        torch.randn((num_seqs, 8, 128, 128), dtype=torch.float32, device=device) * 0.01,
        torch.rand((8,), dtype=torch.float32, device=device) * 2.0 - 1.0,
        (torch.randn((total_seq_len, 8), dtype=torch.float32, device=device) * 1.5).to(
            torch.bfloat16
        ),
        torch.rand((8,), dtype=torch.float32, device=device) * 6.0 - 4.0,
        torch.randn((total_seq_len, 8), dtype=torch.float32, device=device).to(
            torch.bfloat16
        ),
        cu_seqlens,
        scale,
        max_seq_len,
    ]


def baseline_prefill(
    q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, scale, max_seq_len
):
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_solution_json(
            BASELINE_SOLUTION_JSON, "embedded_gdn_prefill_baseline"
        )
    return _BASELINE_RUN(
        q, k, v, state, A_log, a, dt_bias, b, cu_seqlens, float(scale), max_seq_len
    )


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=TASK_DIR,
        workloads=make_workloads,
        make_inputs=make_inputs,
        reference_fn=baseline_prefill,
        timing_baseline_fn=baseline_prefill,
        warmup=3,
        iters=50,
        trials=5,
        atol=ATOL,
        scale_atol_by_rms=False,
        rtol=RTOL,
        required_matched_ratio=REQUIRED_MATCHED_RATIO,
        group_axis="total_seq_len",
        candidate_module_name="candidate_gdn_prefill",
        smoke_ids=("043e74e4-0297-4988-808a-0090be48a90e",),
        argv=argv,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
