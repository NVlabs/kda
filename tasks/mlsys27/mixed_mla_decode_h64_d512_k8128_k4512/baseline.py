# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang baseline for mixed_mla_decode_h64_d512_k8128_k4512.

SGLang 684fea8a, DeepSeek-V4.1 decode on Blackwell:
``DeepseekV4AttnBackend._forward_attention``
(sglang/srt/layers/attention/deepseek_v4_backend.py:3615) fills the batch's
FlashMLA split schedule once with ``_maybe_precompute_flashmla_sched_meta``
(:210, call :3818; the metadata comes from ``_create_flashmla_metadata``, :187,
once per batch, :878-898) and calls
``sgl_kernel.flash_mla.flash_mla_with_kvcache(..., is_fp8_kvcache=True, ...)``
(:3826) on the FP8 window cache and the FP4 extra cache.

The capture ran ``--tp-size 4``: each rank passed its 16 query heads in a
zero-filled 64-head buffer (models/deepseek_v4.py:2342, width :1054), the
kernel's head count. This operator holds all 64 heads, so they go to the kernel
in one call, as on one GPU (``--tp-size 1``).

Adapter:

- the definition's pages are passed as SGLang's ``[pages, page_size, 1, bytes]``
  uint8 view (deepseek_v4_backend.py:3660), without the pool's page padding;
- the definition has no ``topk_length``: a request's length is its last valid
  slot + 1, at least 1 (the capture set every slot past the engine's length to
  -1);
- this standalone call computes lengths and the split schedule inside
  ``run``. The engine can instead share the schedule across layers.
"""

import torch
from sgl_kernel.flash_mla import flash_mla_with_kvcache
from sglang.srt.layers.attention.deepseek_v4_backend import (
    _create_flashmla_metadata,
    _maybe_precompute_flashmla_sched_meta,
)


def _topk_length(indices):
    slots = torch.arange(1, indices.shape[-1] + 1, device=indices.device)
    last = torch.where(indices[:, 0] >= 0, slots, 0).amax(1)
    return last.clamp_min(1).to(torch.int32)


def run(Q, KV8, KV4, indices8, indices4, attn_sink, sm_scale):
    k_cache = KV8.view(torch.uint8)
    extra_k_cache = KV4.view(torch.uint8)
    topk_length = _topk_length(indices8)
    extra_topk_length = _topk_length(indices4)
    metadata = _create_flashmla_metadata()
    _maybe_precompute_flashmla_sched_meta(
        metadata,
        q=Q,
        indices=indices8,
        topk_length=topk_length,
        extra_indices=indices4,
        extra_topk_length=extra_topk_length,
    )

    return flash_mla_with_kvcache(
        q=Q,
        k_cache=k_cache,
        head_dim_v=Q.shape[-1],
        block_table=None,
        cache_seqlens=None,
        tile_scheduler_metadata=metadata,
        softmax_scale=float(sm_scale),
        is_fp8_kvcache=True,
        indices=indices8,
        topk_length=topk_length,
        attn_sink=attn_sink,
        extra_k_cache=extra_k_cache,
        extra_indices_in_kvcache=indices4,
        extra_topk_length=extra_topk_length,
    )[0]
