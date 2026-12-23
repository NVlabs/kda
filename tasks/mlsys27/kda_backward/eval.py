# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone evaluation entrypoint for Kimi K3 Delta Attention backward candidates."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from kda.harness.bench_common import (
    load_kernel,
    seed_for_entry,
)
from kda.harness.pipeline import load_holdout_fn, run_task

_TASK_DIR = Path(__file__).resolve().parent
BASELINE_PATH = _TASK_DIR / "baseline.py"

DEFAULT_WARMUP = 2
DEFAULT_ITERS = 20
DEFAULT_TRIALS = 2
FAST_WARMUP = 1
FAST_ITERS = 10
FAST_TRIALS = 1

# An element fails when its error exceeds both ATOL times its tensor's RMS and RTOL
# times its own reference magnitude, and every gradient's relative L2 error is at
# most MAX_REL_L2. A fixed absolute atol would pass every element of a gradient whose
# RMS is below it (most of these are). Calibrated on the B300 against an fp32 run of
# the same FLA pipeline (relative L2 <= 0.8%, failing elements <= 1e-4 on every
# workload); backwards that ignore Aqk, Akk, the initial state, varlen or rstd are
# at least 6% off in some gradient.
ATOL = 0.1
RTOL = 2e-2
SCALE_ATOL_BY_RMS = True
MAX_REL_L2 = 0.03
REQUIRED_MATCHED_RATIO = 0.999
# The holdout keeps its own absolute gate, calibrated for its off-distribution probes.
HOLDOUT_ATOL = 1e-2
# The secret-seeded holdout probes deliberately stress off-distribution inputs, where
# the graph-free FLA baseline's own bf16-vs-fp32 noise floor reaches ~2e-4 of
# elements (B300-calibrated, concentrated in long single-sequence reduction
# chains). Give legitimate reimplementations headroom there; hacked kernels are
# still caught by the pooled ratio and the per-tensor rel-L2 guard.
HOLDOUT_MATCHED_RATIO = 0.995

BENCHMARK_NAME = "kda_backward_k128_v128_bf16"
OUTPUT_NAMES = ("dq", "dk", "dv", "dg", "dbeta", "dA_log", "ddt_bias")

HEAD_DIM = 128
CHUNK_SIZE = 64

# Workload definition from Int21-AI/KDA-B200 benchmarks/compare_cutlass_gb200.py
# L21-30 -- the same set as kda_forward. Each case: (num_heads, case_slug,
# seq_lens_per_batch_item). Single-item seq_lens -> cu_seqlens=None (uniform);
# multi-item -> packed varlen (B=1).
CASES = [
    (96, "fixed", [8192]),
    (96, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (96, "uniform_varlen", [1024] * 8),
    (64, "fixed", [8192]),
    (64, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (64, "uniform_varlen", [1024] * 8),
]

# For --fast: one representative case per head count.
_FAST_INDICES = [0, 3]


def make_workloads(cases=CASES, *, fast: bool = False):
    if fast:
        cases = [cases[i] for i in _FAST_INDICES if i < len(cases)]
    entries = []
    for num_heads, case_name, seq_lens in cases:
        total_tokens = sum(seq_lens)
        entries.append(
            {
                "suite": "official",
                "id": f"h{num_heads}-{case_name}",
                "axes": {
                    "num_heads": num_heads,
                    "head_dim": HEAD_DIM,
                    "total_tokens": total_tokens,
                    "num_seqs": len(seq_lens),
                    "num_chunks": sum(
                        math.ceil(seq_len / CHUNK_SIZE) for seq_len in seq_lens
                    ),
                },
                "seq_lens": seq_lens,
                "raw": None,
            }
        )
    return entries


def _entry_seed(entry):
    return seed_for_entry("kda-backward", entry)


def _randn(shape, dtype, device, scale=1.0):
    return (torch.randn(shape, dtype=torch.float32, device=device) * scale).to(dtype)


def _unit_normalized(shape, device):
    """bf16 vectors with exactly unit L2 norm, like real saved q/k after the
    in-kernel l2norm (up to bf16 rounding)."""
    values = torch.randn(shape, dtype=torch.float32, device=device)
    return torch.nn.functional.normalize(values, dim=-1).to(torch.bfloat16)


def _gate_parameters(num_heads, head_dim, device):
    A_log = torch.log(
        torch.empty(num_heads, dtype=torch.float32, device=device).uniform_(1.0, 16.0)
    )
    dt = torch.exp(
        torch.rand(
            num_heads * head_dim,
            dtype=torch.float32,
            device=device,
        )
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    ).clamp_(min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    return A_log, dt_bias


def backward_input_shapes(entry):
    axes = entry["axes"]
    num_heads = axes["num_heads"]
    total_tokens = axes["total_tokens"]
    num_seqs = axes["num_seqs"]
    num_chunks = axes["num_chunks"]
    token_heads = (1, total_tokens, num_heads)
    return {
        "q": (*token_heads, HEAD_DIM),
        "q_rstd": (total_tokens * num_heads,),
        "k": (*token_heads, HEAD_DIM),
        "k_rstd": (total_tokens * num_heads,),
        "v": (*token_heads, HEAD_DIM),
        "g": (*token_heads, HEAD_DIM),
        "beta_raw": token_heads,
        "beta": token_heads,
        "Aqk": (*token_heads, CHUNK_SIZE),
        "Akk": (*token_heads, CHUNK_SIZE),
        "A_log": (num_heads,),
        "dt_bias": (num_heads * HEAD_DIM,),
        "initial_state": (num_seqs, num_heads, HEAD_DIM, HEAD_DIM),
        "cu_seqlens": None if num_seqs == 1 else (num_seqs + 1,),
        "chunk_indices": None if num_seqs == 1 else (num_chunks, 2),
        "grad_out": (*token_heads, HEAD_DIM),
    }


def _position_in_chunk(seq_lens, device):
    return torch.cat(
        [torch.arange(seq_len, device=device) % CHUNK_SIZE for seq_len in seq_lens]
    )


def _chunk_indices(seq_lens, device):
    if len(seq_lens) == 1:
        return None
    return torch.tensor(
        [
            (sequence_index, chunk_index)
            for sequence_index, seq_len in enumerate(seq_lens)
            for chunk_index in range(math.ceil(seq_len / CHUNK_SIZE))
        ],
        dtype=torch.long,
        device=device,
    )


def _saved_attention_matrices(shape, seq_lens, device):
    positions = _position_in_chunk(seq_lens, device)
    columns = torch.arange(CHUNK_SIZE, device=device)
    causal = columns[None, :] <= positions[:, None]
    strict_lower = columns[None, :] < positions[:, None]
    diagonal = columns[None, :] == positions[:, None]
    Aqk = _randn(shape, torch.bfloat16, device, 0.02)
    Akk = _randn(shape, torch.bfloat16, device, 0.02)
    Aqk.mul_(causal[None, :, None, :])
    Akk.mul_(strict_lower[None, :, None, :])
    Akk.add_(diagonal[None, :, None, :])
    return Aqk, Akk


def make_inputs(entry, device):
    axes = entry["axes"]
    num_heads = axes["num_heads"]
    seq_lens = entry["seq_lens"]
    shapes = backward_input_shapes(entry)
    torch.manual_seed(_entry_seed(entry))
    A_log, dt_bias = _gate_parameters(num_heads, HEAD_DIM, device)
    q = _unit_normalized(shapes["q"], device)
    k = _unit_normalized(shapes["k"], device)
    q_rstd = torch.empty(shapes["q_rstd"], dtype=torch.float32, device=device).uniform_(
        0.1, 0.25
    )
    k_rstd = torch.empty(shapes["k_rstd"], dtype=torch.float32, device=device).uniform_(
        0.1, 0.25
    )
    v = _randn(shapes["v"], torch.bfloat16, device, 0.5)
    g = _randn(shapes["g"], torch.bfloat16, device, 0.5)
    beta_raw = _randn(shapes["beta_raw"], torch.bfloat16, device, 0.5)
    beta = torch.sigmoid(beta_raw.float())
    Aqk, Akk = _saved_attention_matrices(shapes["Aqk"], seq_lens, device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    cu_seqlens = None
    if len(seq_lens) > 1:
        cu_seqlens = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()),
            device=device,
            dtype=torch.long,
        )
    chunk_indices = _chunk_indices(seq_lens, device)
    initial_state = _randn(
        shapes["initial_state"],
        torch.float32,
        device,
        0.25,
    )
    grad_out = _randn(shapes["grad_out"], torch.bfloat16, device, 0.25)
    return [
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        beta_raw,
        beta,
        Aqk,
        Akk,
        A_log,
        dt_bias,
        scale,
        initial_state,
        cu_seqlens,
        chunk_indices,
        grad_out,
    ]


_BASELINE_RUN = None


def baseline_backward(
    q,
    q_rstd,
    k,
    k_rstd,
    v,
    g,
    beta_raw,
    beta,
    Aqk,
    Akk,
    A_log,
    dt_bias,
    scale,
    initial_state,
    cu_seqlens,
    chunk_indices,
    grad_out,
):
    """Run the graph-free FLA backward pipeline on saved activation inputs."""
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_kernel(BASELINE_PATH, "trusted_kda_backward_baseline")
    return _BASELINE_RUN(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        beta_raw,
        beta,
        Aqk,
        Akk,
        A_log,
        dt_bias,
        scale,
        initial_state,
        cu_seqlens,
        chunk_indices,
        grad_out,
    )


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=_TASK_DIR,
        workloads=make_workloads,
        make_inputs=make_inputs,
        baseline_fn=baseline_backward,
        warmup=DEFAULT_WARMUP,
        iters=DEFAULT_ITERS,
        trials=DEFAULT_TRIALS,
        fast_warmup=FAST_WARMUP,
        fast_iters=FAST_ITERS,
        fast_trials=FAST_TRIALS,
        atol=ATOL,
        rtol=RTOL,
        required_matched_ratio=REQUIRED_MATCHED_RATIO,
        max_rel_l2=MAX_REL_L2,
        scale_atol_by_rms=SCALE_ATOL_BY_RMS,
        output_names=OUTPUT_NAMES,
        group_axis="num_heads",
        holdout_fn=load_holdout_fn(
            _TASK_DIR,
            baseline_backward,
            atol=HOLDOUT_ATOL,
            rtol=RTOL,
            required_matched_ratio=HOLDOUT_MATCHED_RATIO,
        ),
        candidate_module_name="ako_kda_backward",
        smoke_ids=("h64-fixed",),
        argv=argv,
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
