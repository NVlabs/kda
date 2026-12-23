# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLA's Triton chunk_kda for Kimi K3 KDA forward: the correct reference.

The timed baseline, FlashKDA, fails the correctness gate on one real-workload
probe (its bf16 recurrent state); this fp32-state path meets it, so the
self-check judges it in the baseline's place.

Returns both operator outputs: the bf16 output and the fp32 final recurrent
state (``output_final_state=True``).
"""

from __future__ import annotations

import os

import torch

# FLA's Triton path (fp32 recurrent state), not the FlashKDA or TileLang backends.
os.environ["FLA_FLASH_KDA"] = "0"
os.environ["FLA_TILELANG"] = "0"

from fla.ops.kda import chunk_kda


@torch.no_grad()
def run(q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens=None):
    # The standalone harness evaluates the native reference in the same process,
    # so restore this solution's measured backend choice for every invocation.
    os.environ["FLA_FLASH_KDA"] = "0"
    os.environ["FLA_TILELANG"] = "0"
    output, final_state = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=float(scale),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        state_v_first=True,
        safe_gate=True,
        lower_bound=-5.0,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    return output, final_state
