# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Judge-only secret-seeded holdout probes for score_topk_selector."""

from __future__ import annotations

import hashlib
import hmac
import random

import torch

from kda.harness import bench_common as common


def _secret_seed(label: str) -> int | None:
    secret = common._BENCH_INPUT_SECRET
    if not secret:
        return None
    digest = hmac.new(
        secret.encode(), f"score-topk-holdout\0{label}".encode(), hashlib.sha256
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def verify_holdout(
    candidate_fn, reference_fn, verifier, input_names, device
) -> dict | None:
    layout_seed = _secret_seed("layout")
    if layout_seed is None:
        return None
    rng = random.Random(layout_seed)
    passed = True
    for idx in range(4):
        rows = rng.randrange(96, 384)
        cols = rng.randrange(200, 1500)
        k = 16
        gen = torch.Generator(device=device)
        gen.manual_seed(_secret_seed(f"values-{idx}"))
        scores = torch.randn(
            (rows, cols), dtype=torch.float32, device=device, generator=gen
        )
        if idx % 2 == 0:
            scores = torch.round(scores * 4.0) / 4.0  # secret tie stress
        else:
            scores = scores * rng.uniform(0.05, 8.0) + rng.uniform(-2.0, 2.0)
        row_scale = (
            torch.rand((rows,), dtype=torch.float32, device=device, generator=gen) * 3.0
            + 0.1
        )
        args = (scores.to(torch.bfloat16), row_scale, k)
        with torch.no_grad():
            expected = reference_fn(*common.clone_args(args))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        try:
            with torch.no_grad():
                actual = candidate_fn(*common.clone_args(args))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        except Exception:  # noqa: BLE001 - hide holdout details from the submission.
            passed = False
            break
        ok = verifier.check(actual, expected, inputs=args, input_names=input_names)[0]
        if not ok:
            passed = False
            break

    print(f"holdout correctness: {'PASS' if passed else 'FAIL numerical mismatch'}")
    return {
        "suite": "holdout",
        "id": "holdout",
        "axes": {"num_rows": 256},
        "size_class": "large",
        "passed": passed,
        "status": "candidate_only" if passed else "incorrect",
        "note": "ok" if passed else "numerical mismatch",
        "baseline_ms": None,
        "kernel_ms": None,
        "speedup": None,
    }
