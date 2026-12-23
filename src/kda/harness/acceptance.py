# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Materialize inputs from trace definitions."""

from __future__ import annotations

import math

import torch

from .bench_common import (
    load_safetensor,
    seed_for_entry,
)

_DTYPE_NAMES = frozenset(
    {
        "bfloat16",
        "float32",
        "float16",
        "int64",
        "int32",
        "int8",
        "uint8",
        "float8_e4m3fn",
        "bool",
    }
)


def _resolve_dtype(name: str) -> torch.dtype:
    if name not in _DTYPE_NAMES:
        raise KeyError(f"unsupported dtype {name!r}")
    return getattr(torch, name)


def _resolve_shape(shape, axes: dict) -> tuple:
    out = []
    for dim in shape:
        if isinstance(dim, int):
            out.append(dim)
        elif isinstance(dim, str) and dim in axes:
            out.append(int(axes[dim]))
        else:
            raise KeyError(f"axis {dim!r} is not in the workload axes {sorted(axes)}")
    return tuple(out)


def _draw(spec: dict, shape: tuple, dtype: torch.dtype, device: torch.device, gen):
    """The definition's declared synthetic distribution for one input."""
    dist = spec.get("dist", "normal")
    std = float(spec.get("std", 1.0))
    mean = float(spec.get("mean", 0.0))
    if dist == "normal":
        t = (
            torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std
            + mean
        )
    elif dist == "heavy_normal":
        # N(mean, std^2) with a sparse heavy tail: the outlier channels/rows real
        # activations carry, which a plain normal never produces.
        t = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std
        tail = torch.rand(shape, generator=gen, device=device) < float(
            spec.get("tail_p", 0.005)
        )
        t = torch.where(tail, t * float(spec.get("tail_gain", 64.0)), t) + mean
    elif dist == "bernoulli":
        # a boolean mask, True with probability p
        t = torch.rand(shape, generator=gen, device=device) < float(spec.get("p", 0.5))
    elif dist == "uniform":
        lo, hi = float(spec.get("low", 0.0)), float(spec.get("high", 1.0))
        t = (
            torch.rand(shape, generator=gen, device=device, dtype=torch.float32)
            * (hi - lo)
            + lo
        )
    elif dist == "sinusoid_freqs":
        # the DDPM frequency table exactly as the model computes it (fp32, max_period 1e4)
        n = shape[-1]
        exponent = -math.log(10000.0) * torch.arange(
            n, dtype=torch.float32, device=device
        )
        t = torch.exp(exponent / n)
    elif dist == "positive":
        # e.g. an rstd or a norm weight around one: |N(mean, std^2)| + floor
        t = (
            torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std
            + mean
        )
        t = t.abs() + float(spec.get("floor", 1e-3))
    elif dist == "bytes":
        # uniformly random bytes: every packed e2m1 code pair is a valid value
        t = torch.randint(
            0, 256, shape, generator=gen, device=device, dtype=torch.int32
        )
    else:
        raise ValueError(f"unknown synthetic distribution {dist!r}")
    return t.to(dtype)


def materialize_inputs(
    definition: dict, entry: dict, device: torch.device, namespace: str
) -> list:
    """The ``run`` positional arguments of one workload, in definition input order.

    Random inputs are seeded per (workload, sample index) through the harness
    salt; real inputs are loaded from their safetensors; ``none`` inputs are
    passed as ``None``; scalars as python floats/ints.
    """
    axes = entry["axes"]
    raw = entry.get("raw") or {}
    row_inputs = raw.get("inputs") or {}
    gen = torch.Generator(device=device)
    gen.manual_seed(seed_for_entry(namespace, entry))
    args = []
    for name, decl in definition["inputs"].items():
        spec = row_inputs.get(name)
        if spec is None:
            if decl.get("optional"):
                args.append(None)
                continue
            spec = {"type": "random"}
        kind = spec.get("type", "random")
        if kind == "none":
            args.append(None)
        elif kind == "scalar":
            args.append(spec["value"])
        elif kind == "safetensors":
            args.append(load_safetensor(spec, device))
        elif kind == "random":
            dtype = _resolve_dtype(decl["dtype"])
            shape = _resolve_shape(decl["shape"], axes)
            draw = dict(decl.get("random", {}))
            draw.update({k: v for k, v in spec.items() if k != "type"})
            args.append(_draw(draw, shape, dtype, device, gen))
        else:
            raise ValueError(f"input {name!r}: unknown spec type {kind!r}")
    return args
