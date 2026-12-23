# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FLA low-level backward baseline for Gated DeltaNet-2."""

from __future__ import annotations

import torch
from fla.modules.l2norm import l2norm_bwd
from fla.ops.gdn2.chunk_bwd import chunk_gdn2_bwd
from fla.ops.utils import chunk_local_cumsum
from fla.ops.utils.constant import RCP_LN2


def run(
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
    with torch.no_grad():
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=64,
            scale=RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        dq, dk, dv, db, dw, dg, *_ = chunk_gdn2_bwd(
            q=q,
            k=k,
            v=v,
            b=b,
            w_gate=w,
            Aqk=Aqk,
            Akk=Akk,
            scale=float(scale),
            initial_state=initial_state,
            do=grad_out,
            dht=None,
            g=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=64,
            disable_recompute=False,
        )
        gradients = (
            l2norm_bwd(q, q_rstd, dq),
            l2norm_bwd(k, k_rstd, dk),
            dv.to(v),
            dg.to(g),
            db.to(b),
            dw.to(w),
        )
        return tuple(gradient.clone() for gradient in gradients)
