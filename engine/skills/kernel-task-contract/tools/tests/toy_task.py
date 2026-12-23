# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""to_inputs for the toy task of test_package.py: pad x to the served M with zero rows."""

import torch


def to_inputs(t, axes, row):
    x = t["in.x"]
    m = axes["M"]
    if x.shape[0] < m:
        x = torch.cat([x, x.new_zeros(m - x.shape[0], x.shape[1])])
    return {"x": x[:m], "w": t["in.w"], "scale": 0.5}
