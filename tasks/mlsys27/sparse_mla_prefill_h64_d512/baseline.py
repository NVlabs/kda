# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang baseline for sparse_mla_prefill_h64_d512 (TopK 128 or 640).

SGLang 684fea8a, DeepSeek-V4.1 sparse prefill:
``DeepseekV4AttnBackend._forward_prefill_sparse``
(sglang/srt/layers/attention/deepseek_v4_backend.py:3848) calls
``sgl_kernel.flash_mla.flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v,
attn_sink, topk_length)`` (:3916) on the BF16 workspace.

The capture ran ``--tp-size 4``: each rank passed its 16 query heads in a
zero-filled 64-head buffer (models/deepseek_v4.py:2342, width :1054), the
kernel's head count. This operator holds all 64 heads, so they go to the kernel
in one call, as on one GPU (``--tp-size 1``).
"""

from sgl_kernel.flash_mla import flash_mla_sparse_fwd


def run(Q, KV, indices, topk_length, attn_sink, sm_scale):
    return flash_mla_sparse_fwd(
        q=Q,
        kv=KV,
        indices=indices,
        sm_scale=float(sm_scale),
        d_v=Q.shape[-1],
        attn_sink=attn_sink,
        topk_length=topk_length,
    )[0]
