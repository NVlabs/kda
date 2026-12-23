# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A toy 'engine' for kcap's tests: two layers, each calling op() once."""

import torch


def op(x, w, scale=1.0):
    return torch.relu(x @ w) * scale


def op_inplace(x, out):
    out.copy_(x * 2)
    return None


Routing = __import__("collections").namedtuple("Routing", ["ids", "weights", "k"])


class Expert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(4, 4), requires_grad=False)
        self.layer_id = 7

    def forward(self, x, routing):
        return (x @ self.w) * routing.weights[:, :1], routing.ids


class Block(torch.nn.Module):
    def __init__(self, d, device):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(d, d, device=device) / d**0.5, requires_grad=False)

    def forward(self, x):
        return op(x, self.w, scale=0.5)


class Model(torch.nn.Module):
    def __init__(self, d=16, device="cpu"):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(d, device) for _ in range(2)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def experts_touched(bound, out):
    return {"pos": int((out > 0).sum().item() > 0)}


def op_table(x, table):
    """A call with a large plain-tensor argument (a rope cache, a weight left as a plain tensor)."""
    return x + table[: x.shape[0]]


def op_accum(x, acc):
    """A call that updates a large argument in place (a residual stream, a KV page pool)."""
    acc += x
    return acc.sum()
