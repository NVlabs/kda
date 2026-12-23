# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reference PyTorch baseline for fused score scaling + top-k selection."""

from __future__ import annotations

import torch


@torch.no_grad()
def run(
    scores: torch.Tensor, row_scale: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    scaled = scores.float() * row_scale[:, None]
    vals, idx = torch.topk(scaled, k=int(k), dim=-1, largest=True, sorted=True)
    return vals.to(torch.bfloat16).contiguous(), idx.to(torch.int64).contiguous()
