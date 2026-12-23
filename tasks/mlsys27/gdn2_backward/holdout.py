# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private secret-seeded correctness probes for the authoritative GDN2 backward judge."""

from __future__ import annotations

import hashlib
import hmac
import math
import random
from itertools import accumulate

import torch

from kda.harness import bench_common as common

_NUM_HEADS = 16
_HEAD_DIM = 128
_CHUNK_SIZE = 64
_PROBE_COUNT = 6
_DISTRIBUTIONS = ("normal", "uniform", "rademacher", "laplace")
_OPAQUE_AXES = {"total_tokens": 4096}
# Per-slot spread ranges (q, k, v, b, w, grad_out, initial_state). Gradients are
# linear in grad_out and compound in v/initial_state/rstd, so the
# magnitude-carrying slots stay near official scale; q/k are normalized away and
# the gates are sigmoid-squashed, so those stay wide.
_SPREAD_RANGES = (
    (0.12, 0.75),
    (0.12, 0.75),
    (0.12, 0.60),
    (0.50, 2.00),
    (0.50, 2.00),
    (0.08, 0.30),
    (0.10, 0.40),
)
# Every gradient is linear in grad_out, so scaling it is a holdout-only tighter
# atol: real-scale gradients sit near atol, where a backward that ignores Akk
# would pass. A power of two keeps the bf16 draw exactly scaled.
_GRAD_OUT_SCALE = 8.0


def _secret_seed(label: str) -> int | None:
    secret = common._BENCH_INPUT_SECRET
    if not secret:
        return None
    digest = hmac.new(
        secret.encode(), f"gdn2-backward-holdout\0{label}".encode(), hashlib.sha256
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


def _holdout_specs() -> tuple[dict, ...]:
    """Secret-seeded probes: off-distribution lengths, layouts and value ranges."""
    layout_seed = _secret_seed("layout")
    if layout_seed is None:
        return ()
    rng = random.Random(layout_seed)
    sequence_counts = [1, 3, 5, 7]
    distribution_offsets = list(range(len(_DISTRIBUTIONS)))
    rng.shuffle(sequence_counts)
    # The last two probes are 8192-token packs unlike the official ones.
    sequence_counts.extend((6, 8))
    rng.shuffle(distribution_offsets)

    specs = []
    for index in range(_PROBE_COUNT):
        if index >= 4:
            total_tokens = 8192
        else:
            total_tokens = 4097 + 512 * index + rng.randrange(512)
        specs.append(
            {
                "seq_lens": _partition(total_tokens, sequence_counts[index], rng),
                "distribution_offset": distribution_offsets[
                    index % len(distribution_offsets)
                ],
                "locations": tuple(rng.uniform(-0.35, 0.35) for _ in range(7)),
                "spreads": tuple(
                    rng.uniform(low, high) for low, high in _SPREAD_RANGES
                ),
                "rate_min": rng.uniform(0.02, 0.5),
                "rate_max": rng.uniform(4.0, 24.0),
                "rstd_lo": (rstd_lo := rng.uniform(0.03, 0.12)),
                "rstd_hi": rstd_lo + rng.uniform(0.08, 0.25),
                # A quarter to four times the official (real-activation) scale.
                "aqk_scale": rng.uniform(0.00075, 0.012),
                # Synthetic Akk lacks the coupling that keeps the real recurrence
                # contractive; keep the strict-lower magnitude modest (a quarter
                # to twice the official scale) so no draw can blow up a long
                # slowly decaying chain.
                "akk_scale": rng.uniform(0.004, 0.034),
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
    # feeds the same state subspace every chunk.
    centered = {**spec, "locations": (0.0,) * len(spec["locations"])}
    values = _draw(centered, slot, shape, torch.float32, device, generator)
    return torch.nn.functional.normalize(values, dim=-1).to(torch.bfloat16)


def _saved_attention_matrices(spec: dict, seq_lens, device, generator):
    total_tokens = sum(seq_lens)
    positions = torch.cat(
        [torch.arange(seq_len, device=device) % _CHUNK_SIZE for seq_len in seq_lens]
    )
    columns = torch.arange(_CHUNK_SIZE, device=device)
    causal = columns[None, :] <= positions[:, None]
    strict_lower = columns[None, :] < positions[:, None]
    diagonal = columns[None, :] == positions[:, None]
    shape = (1, total_tokens, _NUM_HEADS, _CHUNK_SIZE)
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
    seq_lens = spec["seq_lens"]
    total_tokens = sum(seq_lens)
    generator = torch.Generator(device=device)
    generator.manual_seed(spec["value_seed"])
    shape = (1, total_tokens, _NUM_HEADS, _HEAD_DIM)
    q = _unit_normalized(spec, 0, shape, device, generator)
    k = _unit_normalized(spec, 1, shape, device, generator)
    q_rstd, k_rstd = (
        torch.rand(
            total_tokens * _NUM_HEADS,
            dtype=torch.float32,
            device=device,
            generator=generator,
        ).mul_(spec["rstd_hi"] - spec["rstd_lo"])
        + spec["rstd_lo"]
        for _ in range(2)
    )
    v = _draw(spec, 2, shape, torch.bfloat16, device, generator)
    rates = (
        torch.rand(_NUM_HEADS, 1, device=device, generator=generator)
        .mul_(spec["rate_max"] - spec["rate_min"])
        .add_(spec["rate_min"])
    )
    g = -rates * torch.nn.functional.softplus(
        torch.randn(shape, device=device, generator=generator) - 4.0
    )
    b = torch.sigmoid(_draw(spec, 3, shape, torch.float32, device, generator)).to(
        torch.bfloat16
    )
    w = torch.sigmoid(_draw(spec, 4, shape, torch.float32, device, generator)).to(
        torch.bfloat16
    )
    Aqk, Akk = _saved_attention_matrices(spec, seq_lens, device, generator)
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
        (len(seq_lens), _NUM_HEADS, _HEAD_DIM, _HEAD_DIM),
        torch.float32,
        device,
        generator,
    )
    grad_out = (
        _draw(spec, 5, shape, torch.float32, device, generator) * _GRAD_OUT_SCALE
    ).to(torch.bfloat16)
    return (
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
    max_rel_l2: float,
    scale_atol_by_rms: bool,
) -> dict | None:
    """Return one opaque, unscored gate row, or None outside the secret-seeded judge."""
    specs = _holdout_specs()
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
            max_rel_l2,
            scale_atol_by_rms,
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
