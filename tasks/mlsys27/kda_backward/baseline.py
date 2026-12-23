# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLA low-level backward baseline for Kimi K3 KDA."""

from __future__ import annotations

import os

import torch

# Keep the baseline on FLA's default Triton implementation regardless of
# optional backends installed in the benchmark environment.
os.environ["FLA_FLASH_KDA"] = "0"
os.environ["FLA_TILELANG"] = "0"

from fla.modules.l2norm import l2norm_bwd
from fla.ops.common.gate import fused_beta_sigmoid_bwd
from fla.ops.kda.chunk_bwd import chunk_kda_bwd


def run(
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
    os.environ["FLA_FLASH_KDA"] = "0"
    os.environ["FLA_TILELANG"] = "0"
    with torch.no_grad():
        dq, dk, dv, dbeta, dg, _, dA_log, ddt_bias = chunk_kda_bwd(
            q=q,
            k=k,
            v=v,
            beta=beta,
            Aqk=Aqk,
            Akk=Akk,
            scale=float(scale),
            initial_state=initial_state,
            do=grad_out,
            dht=None,
            g=None,
            g_org=g,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
            safe_gate=True,
            lower_bound=-5.0,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            disable_recompute=False,
        )
        gradients = (
            l2norm_bwd(q, q_rstd, dq),
            l2norm_bwd(k, k_rstd, dk),
            dv.to(v),
            dg.to(g),
            fused_beta_sigmoid_bwd(beta_raw, dbeta),
            dA_log,
            ddt_bias,
        )
        return tuple(gradient.clone() for gradient in gradients)
