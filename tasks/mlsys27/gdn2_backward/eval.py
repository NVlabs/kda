# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone evaluation entrypoint for Gated DeltaNet-2 backward candidates."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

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
# The secret-seeded holdout probes stress off-distribution inputs, where the
# baseline's own bf16 noise floor is higher; hacked kernels are still caught by
# the pooled ratio and the per-tensor rel-L2 guard.
HOLDOUT_MATCHED_RATIO = 0.995

BENCHMARK_NAME = "gdn2_backward_h16_k128_v128_bf16"
OUTPUT_NAMES = ("dq", "dk", "dv", "dg", "db", "dw")

NUM_HEADS = 16
HEAD_DIM = 128
CHUNK_SIZE = 64
# Saved-matrix scales, calibrated on real GDN2 forward activations of these
# workloads: the standard deviation of Aqk's causal entries (0.0026-0.0033)
# and of Akk's strict-lower entries (0.014-0.018; its diagonal is exactly 1).
AQK_SCALE = 0.003
AKK_SCALE = 0.017

# The published GDN2 layer (H=16, K=V=128) on the KDA long-context sequence mix.
CASES = [
    ("fixed", [8192]),
    ("mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    ("uniform_varlen", [1024] * 8),
]

# For --fast: the single long sequence.
_FAST_INDICES = [0]


def make_workloads(cases=CASES, *, fast: bool = False):
    if fast:
        cases = [cases[i] for i in _FAST_INDICES if i < len(cases)]
    entries = []
    for case_name, seq_lens in cases:
        entries.append(
            {
                "suite": "official",
                "id": case_name,
                "axes": {
                    "num_heads": NUM_HEADS,
                    "head_dim": HEAD_DIM,
                    "total_tokens": sum(seq_lens),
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
    return seed_for_entry("gdn2-backward", entry)


def _randn(shape, dtype, device, scale=1.0):
    return (torch.randn(shape, dtype=torch.float32, device=device) * scale).to(dtype)


def _unit_normalized(shape, device):
    """bf16 vectors with exactly unit L2 norm, like real saved q/k after the
    in-kernel l2norm (up to bf16 rounding)."""
    values = torch.randn(shape, dtype=torch.float32, device=device)
    return F.normalize(values, dim=-1).to(torch.bfloat16)


def backward_input_shapes(entry):
    axes = entry["axes"]
    total_tokens = axes["total_tokens"]
    num_seqs = axes["num_seqs"]
    token_heads = (1, total_tokens, NUM_HEADS)
    return {
        "q": (*token_heads, HEAD_DIM),
        "q_rstd": (total_tokens * NUM_HEADS,),
        "k": (*token_heads, HEAD_DIM),
        "k_rstd": (total_tokens * NUM_HEADS,),
        "v": (*token_heads, HEAD_DIM),
        "g": (*token_heads, HEAD_DIM),
        "b": (*token_heads, HEAD_DIM),
        "w": (*token_heads, HEAD_DIM),
        "Aqk": (*token_heads, CHUNK_SIZE),
        "Akk": (*token_heads, CHUNK_SIZE),
        "initial_state": (num_seqs, NUM_HEADS, HEAD_DIM, HEAD_DIM),
        "cu_seqlens": None if num_seqs == 1 else (num_seqs + 1,),
        "chunk_indices": None if num_seqs == 1 else (axes["num_chunks"], 2),
        "grad_out": (*token_heads, HEAD_DIM),
    }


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
    positions = torch.cat(
        [torch.arange(seq_len, device=device) % CHUNK_SIZE for seq_len in seq_lens]
    )
    columns = torch.arange(CHUNK_SIZE, device=device)
    causal = columns[None, :] <= positions[:, None]
    strict_lower = columns[None, :] < positions[:, None]
    diagonal = columns[None, :] == positions[:, None]
    Aqk = _randn(shape, torch.bfloat16, device, AQK_SCALE)
    Akk = _randn(shape, torch.bfloat16, device, AKK_SCALE)
    Aqk.mul_(causal[None, :, None, :])
    Akk.mul_(strict_lower[None, :, None, :])
    Akk.add_(diagonal[None, :, None, :])
    return Aqk, Akk


def _log_decay(shape, device):
    """Channel-wise log-decay, per-head rates from 0.1 to 16 (the forward task's)."""
    rates = torch.empty(shape[-2], 1, device=device).uniform_(0.1, 16.0)
    return -rates * F.softplus(torch.randn(shape, device=device) - 4.0)


def make_inputs(entry, device):
    seq_lens = entry["seq_lens"]
    shapes = backward_input_shapes(entry)
    torch.manual_seed(_entry_seed(entry))
    q = _unit_normalized(shapes["q"], device)
    k = _unit_normalized(shapes["k"], device)
    q_rstd = torch.empty(shapes["q_rstd"], dtype=torch.float32, device=device).uniform_(
        0.1, 0.25
    )
    k_rstd = torch.empty(shapes["k_rstd"], dtype=torch.float32, device=device).uniform_(
        0.1, 0.25
    )
    v = _randn(shapes["v"], torch.bfloat16, device, 0.5)
    g = _log_decay(shapes["g"], device)
    b = torch.sigmoid(torch.randn(shapes["b"], device=device)).to(torch.bfloat16)
    w = torch.sigmoid(torch.randn(shapes["w"], device=device)).to(torch.bfloat16)
    Aqk, Akk = _saved_attention_matrices(shapes["Aqk"], seq_lens, device)
    cu_seqlens = None
    if len(seq_lens) > 1:
        cu_seqlens = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()),
            device=device,
            dtype=torch.long,
        )
    initial_state = _randn(shapes["initial_state"], torch.float32, device, 0.25)
    grad_out = _randn(shapes["grad_out"], torch.bfloat16, device, 0.25)
    return [
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        b,
        w,
        Aqk,
        Akk,
        1.0 / math.sqrt(HEAD_DIM),
        initial_state,
        cu_seqlens,
        _chunk_indices(seq_lens, device),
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
    b,
    w,
    Aqk,
    Akk,
    scale,
    initial_state,
    cu_seqlens,
    chunk_indices,
    grad_out,
):
    """Run the graph-free FLA backward pipeline on saved activation inputs."""
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_kernel(BASELINE_PATH, "trusted_gdn2_backward_baseline")
    return _BASELINE_RUN(
        q,
        q_rstd,
        k,
        k_rstd,
        v,
        g,
        b,
        w,
        Aqk,
        Akk,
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
            atol=ATOL,
            rtol=RTOL,
            required_matched_ratio=HOLDOUT_MATCHED_RATIO,
            max_rel_l2=MAX_REL_L2,
            scale_atol_by_rms=SCALE_ATOL_BY_RMS,
        ),
        candidate_module_name="ako_gdn2_backward",
        smoke_ids=("fixed",),
        argv=argv,
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
