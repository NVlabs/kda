# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The KDA forward suite's synthetic stress and exact probes: their cases and inputs.

``eval.py`` loads this module to construct and materialize the adversarial
stress and exact probes.
"""

from __future__ import annotations

import math

import torch

# Correctness-only probes at the operator's numerical edge. Their inputs are
# adversarial rather than K3-realistic: ``saturated`` holds every channel at the
# bounded gate's floor (-5 nats, 7.21 bits of decay per token, 461.7 per 64-token
# chunk); ``strong`` is the K3 form with ``A_log = 0`` and ``dt_bias = 0`` (about
# 231 bits per chunk); ``mixed_depth`` saturates half the channels of every head;
# ``switch`` alternates saturated and realistic 128-token bands; ``boundary``
# holds every channel at a constant 2.72 bits per token (174 bits per chunk), a
# moderate depth where a factorisation that is exact only for realistic gates
# already fails; ``correlated`` repeats one unit key and query for every token
# with beta ~ 0.95 and no decay, where a bf16 power-series inverse of the
# intra-chunk system loses its cancellation; ``random_depth`` is the input
# recipe of FLA's own KDA tests (``A_log``, ``dt_bias``, ``g`` and the beta
# logits all standard normal), which mixes every decay depth from none to
# saturated across the channels of one head. They are never timed and never
# enter a geomean: a candidate must simply match the reference.
# Each case: (num_heads, regime, seq_lens_per_batch_item).
_STRESS_PACKED = [1300, 65, 1, 2048, 682]
STRESS_CASES = [
    (64, "saturated", _STRESS_PACKED),
    (96, "saturated", [4096]),
    (64, "strong", [4096]),
    (96, "strong", _STRESS_PACKED),
    (64, "mixed_depth", [1024] * 4),
    (96, "switch", _STRESS_PACKED),
    (64, "boundary", [64, 4032]),
    (96, "correlated", [65, 321, 3710]),
    (64, "random_depth", _STRESS_PACKED),
    (96, "random_depth", [4096]),
]
# The ``correlated`` regime is ill-conditioned by construction: with no decay
# and one repeated unit key, every state entry is the sum of 64 residuals per
# chunk, each larger than the sum, so the bf16 rounding of those residuals
# alone costs the FLA reference 2% and an fp32-solve kernel 4% of relative L2
# against the fp64 recurrence (locally up to 65% of the RMS). Those probes
# only reject deviations beyond the tensor's RMS and a relative L2 of 0.15: a
# series inverse that loses its cancellation is off by 20 orders of magnitude.
# (eval.CORRELATED_TOLERANCE).
# Exact probes: checked against an fp64 token-by-token recurrence of the
# operator definition instead of the FLA reference, so the verdict on these
# regimes does not depend on any production kernel. Short layouts keep the
# recurrence cheap.
EXACT_CASES = [
    (64, "random_depth", [1, 17, 63, 64, 65, 127, 128, 129]),
    (96, "correlated", [65, 321, 96]),
]

_SATURATED_A_LOG = math.log(16.0)
_SATURATED_GATE = 3.0  # with dt_bias = 0: exp(A_log) * g = 48, sigmoid saturated
_SWITCH_BAND = 128  # tokens per band
_SWITCH_GATE = 10.0  # saturates against the realistic dt_bias floor (-6.9)
_BOUNDARY_GATE = -0.5  # with A_log = dt_bias = 0: -5 sigmoid(-0.5) = -2.72 bits/token
_CORRELATED_BETA = 3.0  # sigmoid(3) = 0.953
_CORRELATED_GATE = -3.0  # with A_log = log 16, dt_bias = 0: sigmoid(-48) ~ 0, no decay


def apply_stress_regime(regime, q, k, g, beta, A_log, dt_bias):
    """Push the inputs of a stress probe into its regime (in place)."""
    heads = A_log.shape[0]
    if regime == "saturated":
        A_log.fill_(_SATURATED_A_LOG)
        dt_bias.zero_()
        g.fill_(_SATURATED_GATE)
    elif regime == "strong":
        A_log.zero_()
        dt_bias.zero_()
    elif regime == "mixed_depth":
        A_log.fill_(_SATURATED_A_LOG)
        deep = torch.rand(heads, g.shape[-1], device=g.device) < 0.5
        dt_bias.view(heads, g.shape[-1]).masked_fill_(deep, 0.0)
        g.masked_fill_(deep[None, None], _SATURATED_GATE)
    elif regime == "switch":
        A_log.fill_(_SATURATED_A_LOG)
        tokens = torch.arange(g.shape[1], device=g.device)
        deep = (tokens // _SWITCH_BAND) % 2 == 0
        g.masked_fill_(deep[None, :, None, None], _SWITCH_GATE)
    elif regime == "boundary":
        A_log.zero_()
        dt_bias.zero_()
        g.fill_(_BOUNDARY_GATE)
    elif regime == "correlated":
        q.zero_()
        q[..., 0] = 1.0
        k.copy_(q)
        beta.fill_(_CORRELATED_BETA)
        A_log.fill_(_SATURATED_A_LOG)
        dt_bias.zero_()
        g.fill_(_CORRELATED_GATE)
    elif regime == "random_depth":
        A_log.normal_()
        dt_bias.normal_()
        g.copy_(torch.randn(g.shape, dtype=torch.float32, device=g.device))
        beta.copy_(torch.randn(beta.shape, dtype=torch.float32, device=beta.device))
    else:
        raise ValueError(f"unknown stress regime {regime!r}")
