# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private secret-seeded correctness probes for the authoritative KDA backward judge."""

from __future__ import annotations

import hashlib
import hmac
import math
import random
from itertools import accumulate

import torch

from kda.harness import bench_common as common

_HEAD_DIM = 128
_CHUNK_SIZE = 64
_PROBE_COUNT = 6
_DISTRIBUTIONS = ("normal", "uniform", "rademacher", "laplace")
_OPAQUE_AXES = {"total_tokens": 4096}
# Per-slot spread ranges (q, k, v, g, beta_raw, grad_out, initial_state).
# Gradients are linear in grad_out and compound in v/initial_state/rstd, so the
# magnitude-carrying slots stay near official scale to keep the baseline's own
# bf16 noise floor far below the gate ratio; q/k are normalized away and
# beta_raw is sigmoid-squashed, so those stay wide.
_SPREAD_RANGES = (
    (0.12, 0.75),
    (0.12, 0.75),
    (0.12, 0.60),
    (0.12, 0.60),
    (0.12, 0.75),
    (0.08, 0.30),
    (0.10, 0.40),
)


def _secret_seed(label: str) -> int | None:
    secret = common._BENCH_INPUT_SECRET
    if not secret:
        return None
    digest = hmac.new(
        secret.encode(), f"kda-backward-holdout\0{label}".encode(), hashlib.sha256
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _partition(total_tokens: int, num_seqs: int, rng: random.Random) -> tuple[int, ...]:
    if num_seqs == 1:
        return (total_tokens,)
    minimum = 64
    remaining = total_tokens - minimum * num_seqs
    weights = [rng.random() + 0.125 for _ in range(num_seqs)]
    extras = [int(remaining * weight / sum(weights)) for weight in weights]
    extras[-1] += remaining - sum(extras)
    return tuple(minimum + extra for extra in extras)


def _holdout_specs(shape: tuple[int, int] | None = None) -> tuple[dict, ...]:
    """Secret-seeded probes, optionally pinned to one (heads, tokens) fixed shape."""
    layout_seed = _secret_seed("layout")
    if layout_seed is None:
        return ()
    rng = random.Random(layout_seed)
    heads = [64, 64, 96, 96, 64, 96]
    sequence_counts = [1, 3, 5, 7]
    distribution_offsets = list(range(len(_DISTRIBUTIONS)))
    rng.shuffle(heads)
    rng.shuffle(sequence_counts)
    # Keep the two 8192-token packed probes at the end so shape-pinned variants
    # can retain their original four single-sequence probes.
    sequence_counts.extend((6, 8))
    rng.shuffle(distribution_offsets)

    specs = []
    probe_count = 4 if shape is not None else _PROBE_COUNT
    for index in range(probe_count):
        if shape is not None:
            total_tokens = shape[1]
        elif index >= 4:
            total_tokens = 8192
        else:
            total_tokens = 4097 + 512 * index + rng.randrange(512)
        locations = tuple(rng.uniform(-0.35, 0.35) for _ in range(7))
        spreads = tuple(rng.uniform(low, high) for low, high in _SPREAD_RANGES)
        dt_min = 10 ** rng.uniform(-4.0, -2.7)
        dt_max = 10 ** rng.uniform(-1.5, -1.0)
        rstd_lo = rng.uniform(0.03, 0.12)
        specs.append(
            {
                "num_heads": heads[index] if shape is None else shape[0],
                "seq_lens": (
                    _partition(total_tokens, sequence_counts[index], rng)
                    if shape is None
                    else (shape[1],)
                ),
                "distribution_offset": distribution_offsets[
                    index % len(distribution_offsets)
                ],
                "locations": locations,
                "spreads": spreads,
                "a_min": rng.uniform(0.5, 3.0),
                "a_max": rng.uniform(10.0, 24.0),
                "dt_min": dt_min,
                "dt_max": max(dt_max, dt_min * 8.0),
                "rstd_lo": rstd_lo,
                "rstd_hi": rstd_lo + rng.uniform(0.08, 0.25),
                "aqk_scale": rng.uniform(0.005, 0.08),
                # The synthetic Akk lacks the delta-rule coupling that keeps the
                # real recurrence contractive; keep the strict-lower magnitude
                # modest so no secret-seeded draw can blow up a long no-decay chain.
                "akk_scale": rng.uniform(0.005, 0.04),
                "value_seed": _secret_seed(f"values-{index}"),
            }
        )
    return tuple(specs)


def _draw(spec: dict, slot: int, shape, dtype, device, generator):
    location = spec["locations"][slot]
    spread = spec["spreads"][slot]
    distribution = _DISTRIBUTIONS[
        (spec["distribution_offset"] + slot) % len(_DISTRIBUTIONS)
    ]
    if distribution == "normal":
        values = (
            torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
            .mul_(spread)
            .add_(location)
        )
    elif distribution == "uniform":
        values = (
            torch.rand(shape, dtype=torch.float32, device=device, generator=generator)
            .mul_(2.0 * spread)
            .add_(location - spread)
        )
    elif distribution == "rademacher":
        values = (
            torch.randint(
                0,
                2,
                shape,
                dtype=torch.int8,
                device=device,
                generator=generator,
            )
            .float()
            .mul_(2.0)
            .sub_(1.0)
            .mul_(spread)
            .add_(location)
        )
    else:
        centered = (
            torch.rand(shape, dtype=torch.float32, device=device, generator=generator)
            - 0.5
        ).clamp_(-0.499, 0.499)
        values = location - spread * torch.sign(centered) * torch.log1p(
            -2.0 * torch.abs(centered)
        )
    return values.clamp_(-3.0, 3.0).to(dtype)


def _unit_normalized(spec: dict, slot: int, shape, device, generator):
    # Zero-location draw: a common direction bias across normalized q/k rows
    # feeds the same state subspace every chunk, which can destabilize the
    # saved recurrence on long no-decay chains.
    centered = {**spec, "locations": (0.0,) * len(spec["locations"])}
    values = _draw(centered, slot, shape, torch.float32, device, generator)
    return torch.nn.functional.normalize(values, dim=-1).to(torch.bfloat16)


def _saved_attention_matrices(spec: dict, seq_lens, num_heads, device, generator):
    total_tokens = sum(seq_lens)
    positions = torch.cat(
        [torch.arange(seq_len, device=device) % _CHUNK_SIZE for seq_len in seq_lens]
    )
    columns = torch.arange(_CHUNK_SIZE, device=device)
    causal = columns[None, :] <= positions[:, None]
    strict_lower = columns[None, :] < positions[:, None]
    diagonal = columns[None, :] == positions[:, None]
    shape = (1, total_tokens, num_heads, _CHUNK_SIZE)
    Aqk = (
        torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
        .mul_(spec["aqk_scale"])
        .to(torch.bfloat16)
    )
    Akk = (
        torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
        .mul_(spec["akk_scale"])
        .to(torch.bfloat16)
    )
    Aqk.mul_(causal[None, :, None, :])
    Akk.mul_(strict_lower[None, :, None, :])
    Akk.add_(diagonal[None, :, None, :])
    return Aqk, Akk


def _make_inputs(spec: dict, device):
    num_heads = spec["num_heads"]
    seq_lens = spec["seq_lens"]
    total_tokens = sum(seq_lens)
    generator = torch.Generator(device=device)
    generator.manual_seed(spec["value_seed"])
    shape = (1, total_tokens, num_heads, _HEAD_DIM)
    q = _unit_normalized(spec, 0, shape, device, generator)
    k = _unit_normalized(spec, 1, shape, device, generator)
    q_rstd = (
        torch.rand(
            total_tokens * num_heads,
            dtype=torch.float32,
            device=device,
            generator=generator,
        ).mul_(spec["rstd_hi"] - spec["rstd_lo"])
        + spec["rstd_lo"]
    )
    k_rstd = (
        torch.rand(
            total_tokens * num_heads,
            dtype=torch.float32,
            device=device,
            generator=generator,
        ).mul_(spec["rstd_hi"] - spec["rstd_lo"])
        + spec["rstd_lo"]
    )
    v = _draw(spec, 2, shape, torch.bfloat16, device, generator)
    g = _draw(spec, 3, shape, torch.bfloat16, device, generator)
    beta_raw = _draw(
        spec,
        4,
        (1, total_tokens, num_heads),
        torch.bfloat16,
        device,
        generator,
    )
    beta = torch.sigmoid(beta_raw.float())
    Aqk, Akk = _saved_attention_matrices(spec, seq_lens, num_heads, device, generator)
    A_log = torch.log(
        torch.rand(
            num_heads, dtype=torch.float32, device=device, generator=generator
        ).mul_(spec["a_max"] - spec["a_min"])
        + spec["a_min"]
    )
    dt = torch.exp(
        torch.rand(
            num_heads * _HEAD_DIM,
            dtype=torch.float32,
            device=device,
            generator=generator,
        ).mul_(math.log(spec["dt_max"]) - math.log(spec["dt_min"]))
        + math.log(spec["dt_min"])
    ).clamp_(min=1e-5)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    cu_seqlens = None
    chunk_indices = None
    if len(seq_lens) > 1:
        cu_seqlens = torch.tensor(
            [0, *accumulate(seq_lens)], device=device, dtype=torch.long
        )
        chunk_indices = torch.tensor(
            [
                (sequence_index, chunk_index)
                for sequence_index, seq_len in enumerate(seq_lens)
                for chunk_index in range(math.ceil(seq_len / _CHUNK_SIZE))
            ],
            dtype=torch.long,
            device=device,
        )
    initial_state = _draw(
        spec,
        6,
        (len(seq_lens), num_heads, _HEAD_DIM, _HEAD_DIM),
        torch.float32,
        device,
        generator,
    )
    grad_out = _draw(spec, 5, shape, torch.bfloat16, device, generator)
    return (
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
        1.0 / math.sqrt(_HEAD_DIM),
        initial_state,
        cu_seqlens,
        chunk_indices,
        grad_out,
    )


def _all_finite(outputs) -> bool:
    return all(torch.isfinite(output.float()).all().item() for output in outputs)


def verify_holdout(
    candidate_fn,
    reference_fn,
    device,
    *,
    atol: float,
    rtol: float,
    required_matched_ratio: float,
    shape: tuple[int, int] | None = None,
) -> dict | None:
    """Return one opaque, unscored gate row, or None outside the secret-seeded judge."""
    specs = _holdout_specs(shape)
    if not specs:
        return None

    passed = True
    for spec in specs:
        args = _make_inputs(spec, device)
        with torch.no_grad():
            reference = reference_fn(*common.clone_args(args))
        torch.cuda.synchronize(device)
        if not _all_finite(reference):
            # A broken probe would fail every candidate; surface it as a judge
            # infrastructure error instead.
            raise RuntimeError("holdout reference produced non-finite outputs")
        try:
            with torch.no_grad():
                candidate = candidate_fn(*common.clone_args(args))
            torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001 - hide holdout details from the submission.
            passed = False
            break
        if not common.compare_outputs(
            candidate,
            reference,
            atol,
            rtol,
            required_matched_ratio,
            scale_atol_by_rms=False,
        )[0]:
            passed = False
            break

    note = "ok" if passed else "numerical mismatch"
    print(f"holdout correctness: {'PASS' if passed else 'FAIL numerical mismatch'}")
    return {
        "suite": "holdout",
        "id": "holdout",
        "axes": dict(_OPAQUE_AXES),
        "size_class": "large",
        "passed": passed,
        "status": "candidate_only" if passed else "incorrect",
        "note": note,
        "baseline_ms": None,
        "kernel_ms": None,
        "speedup": None,
    }
