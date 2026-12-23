# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baseline-as-candidate wrapper for the dsa_attention kernel.

This calls the same FlashInfer kernel as ``baseline_attention`` in ``eval.py``.
The judge returns ``output.squeeze(1)``, a view. The candidate must return
a tensor it owns, so this wrapper allocates ``[T, H, ckv]`` once and passes
a view of it to FlashInfer via ``out=``.
The timed call computes per-row lengths on the device. The host supplies the
exact maximum for this batch and the scale as Python scalars.

Usage:
    bash scripts/bench_kernel.sh baseline_kernels/dsa_attention.py
"""

from __future__ import annotations

import flashinfer.decode
import torch

_WORKSPACE_SIZE_BYTES = 128 * 1024 * 1024
_workspace_cache = {}

QK_NOPE_HEAD_DIM = 128
KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
TOPK = 2048


def _get_workspace(device):
    key = str(device)
    buf = _workspace_cache.get(key)
    if buf is None:
        buf = torch.zeros(_WORKSPACE_SIZE_BYTES, dtype=torch.uint8, device=device)
        _workspace_cache[key] = buf
    return buf


def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, max_seq_len):
    num_tokens, num_heads, _ = q_nope.shape
    device = q_nope.device
    bmm1_scale = float(sm_scale)
    block_tables = sparse_indices.unsqueeze(1)  # [T, 1, topk]
    # seq_lens = number of valid (non -1) entries per token; valid entries are
    # already contiguous at the front.
    seq_lens = (sparse_indices != -1).sum(dim=1).to(torch.int32)
    workspace = _get_workspace(device)

    query = torch.cat([q_nope, q_pe], dim=-1).unsqueeze(1)  # [T, 1, H, ckv+kpe]
    # [num_pages, page_size, ckv+kpe]
    kv_cache = torch.cat([ckv_cache, kpe_cache], dim=-1)
    output = torch.empty(
        num_tokens, num_heads, KV_LORA_RANK, dtype=torch.bfloat16, device=device
    )
    flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=workspace,
        qk_nope_head_dim=QK_NOPE_HEAD_DIM,
        kv_lora_rank=KV_LORA_RANK,
        qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        sparse_mla_top_k=TOPK,
        out=output.unsqueeze(1),  # [T, 1, H, ckv], a view of output
        bmm1_scale=bmm1_scale,
    )
    return (output,)
