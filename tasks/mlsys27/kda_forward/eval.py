# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone evaluation entrypoint for Kimi K3 Delta Attention forward candidates.

Candidates return two tensors, ``(output, final_state)``: the bf16 output
``[1, total_tokens, H, 128]`` and the fp32 final recurrent state
``[num_seqs, H, 128, 128]`` in ``initial_state``'s V-first layout. Both are
scored by the same elementwise gate, so a correct output with a wrong or
missing state fails the workload. The synthetic stress and exact probes are in
``stress_probes.py``.
"""

from __future__ import annotations

import json
import math
import os
import sys
from itertools import pairwise
from pathlib import Path

import torch

from kda.harness.bench_common import (
    dataset_root,
    load_dataset_tensors,
    seed_for_entry,
)
from kda.harness.pipeline import load_holdout_fn, run_task
from kda.harness.verify import allclose, per_output

_TASK_DIR = Path(__file__).resolve().parent

DEFAULT_WARMUP = 3
DEFAULT_ITERS = 30
DEFAULT_TRIALS = 3
FAST_WARMUP = 1
FAST_ITERS = 10
FAST_TRIALS = 1

# Correctness gate on both returned tensors, every element: an element fails
# when its error exceeds ATOL times the RMS of the reference tensor and RTOL
# times its own reference magnitude; a tensor fails when its relative L2 error
# exceeds MAX_REL_L2. Calibrated on the B300 against FLA over every workload,
# probe and holdout mode: an fp32-state kernel with bf16 operands uses at most
# half of the elementwise tolerance and reaches relative L2 0.0104, and FLA
# itself sits at the bf16 floor of about 0.005 against the fp64 recurrence;
# the clamped-decay kernel's moderate corruption (relative L2 0.075 on the
# output, 0.81 on the state) and every localized fault are out.
#
# Baseline accuracy exception: the timed FlashKDA baseline (bf16 recurrent
# state) passes all official workloads and synthetic probes (rel L2 <= 0.0102),
# but exceeds the 0.03 rel-L2 gate on the 8183-token real-workload probe
# (3.4-3.7% rel L2), so a full run of ``baseline.py`` stops in Stage 2; FLA's
# fp32-state correctness reference (``baseline_forward``) passes every probe.
ATOL = 0.5
RTOL = 0.05
REQUIRED_MATCHED_RATIO = 1.0
MAX_REL_L2 = 0.03
# Looser tolerance for the suite's ill-conditioned probes (stress_probes.py).
CORRELATED_TOLERANCE = {"atol": 1.0, "rtol": 0.2, "max_rel_l2": 0.15}

BENCHMARK_NAME = "kda_forward_k128_v128_bf16"

HEAD_DIM = 128

# Workload definition from Int21-AI/KDA-B200 benchmarks/compare_cutlass_gb200.py L21-30.
# Each case: (num_heads, case_slug, seq_lens_per_batch_item).
# Single-item seq_lens -> cu_seqlens=None (uniform); multi-item -> packed varlen (B=1).
CASES = [
    (96, "fixed", [8192]),
    (96, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (96, "uniform_varlen", [1024] * 8),
    (64, "fixed", [8192]),
    (64, "mixed_varlen", [1300, 547, 2048, 963, 271, 3063]),
    (64, "uniform_varlen", [1024] * 8),
]

# For --fast: one representative case per head count.
_FAST_INDICES = [0, 3]

# Real workloads: what Kimi-Linear-48B-A3B-Instruct's KDA layers handed to
# chunk_kda while prefilling GSM8K / MATH-500 prompts (dataset ``kda-forward``,
# see manifest.json and the dataset's README). Its heads are independent, so
# layers are stacked along the head axis to reach a workload's head count;
# ``split`` runs the tail of a sequence from the FLA final state of its head, a
# real non-zero initial state with a partial last chunk. Like the stress probes
# they are never timed; the FLA reference judges them except the ``-exact``
# probe, which is checked against the fp64 recurrence.
REAL_DATASET = "kda-forward"
_REAL_LAYERS = {32: (0,), 64: (0, 25), 96: (0, 14, 25)}
# Each case: (id, sample directory, num_heads, split token or None, exact).
REAL_CASES = [
    ("math500-8183", "math500-multi-8192", 96, None, False),
    ("math500-batch32", "math500-batch32", 64, None, False),
    ("gsm8k-batch32", "gsm8k-batch32", 96, None, False),
    ("math500-4094-split1000", "math500-multi-4096", 64, 1000, False),
    ("gsm8k-8shot", "gsm8k-8shot", 32, None, True),
]
_REAL_EPS = 1e-6
_LOG2E = 1.0 / math.log(2.0)
_CHUNK = 64
_DEPTH_EDGES = (64.0, 126.0, 190.0, 252.0)
_DEPTH_LABELS = (">-64", "-64..-126", "-126..-190", "-190..-252", "<-252")


def _ensure_task_dir_on_path() -> None:
    task_dir = str(_TASK_DIR)
    if task_dir not in sys.path:
        sys.path.insert(0, task_dir)


def make_workloads(cases=CASES, *, fast: bool = False):
    if fast:
        cases = [cases[i] for i in _FAST_INDICES if i < len(cases)]
    entries = []
    for num_heads, case_name, seq_lens in cases:
        total_tokens = sum(seq_lens)
        entries.append(
            {
                "suite": "official",
                "id": f"h{num_heads}-{case_name}",
                "axes": {
                    "num_heads": num_heads,
                    "head_dim": HEAD_DIM,
                    "total_tokens": total_tokens,
                    "num_seqs": len(seq_lens),
                },
                "seq_lens": seq_lens,
                "raw": None,
            }
        )
    return entries


def make_stress_workloads():
    """Correctness-only probes at the operator's numerical edge."""
    _ensure_task_dir_on_path()
    from stress_probes import EXACT_CASES, STRESS_CASES

    entries = {}
    for exact, cases in ((False, STRESS_CASES), (True, EXACT_CASES)):
        for num_heads, regime, seq_lens in cases:
            entry_id = f"h{num_heads}-{regime}" + ("-exact" if exact else "")
            if entry_id in entries:
                continue
            entries[entry_id] = {
                "suite": "stress",
                "id": entry_id,
                "axes": {
                    "num_heads": num_heads,
                    "head_dim": HEAD_DIM,
                    "total_tokens": sum(seq_lens),
                    "num_seqs": len(seq_lens),
                },
                "seq_lens": list(seq_lens),
                "regime": regime,
                "timed": False,
                "raw": None,
            }
            if exact:
                entries[entry_id]["reference_fn"] = recurrence_forward
            if regime == "correlated":
                entries[entry_id].update(CORRELATED_TOLERANCE)
    return list(entries.values())


def make_real_workloads():
    """Correctness-only probes on the captured real workloads."""
    root = dataset_root(REAL_DATASET)
    entries = []
    for case_id, sample, num_heads, split, exact in REAL_CASES:
        meta = json.loads((root / sample / "meta.json").read_text(encoding="utf-8"))
        seq_lens = list(meta["seq_lens"])
        if split is not None:
            seq_lens = [seq_lens[0] - split]
        entry = {
            "suite": "real",
            "id": f"real-kimilinear-{case_id}-h{num_heads}"
            + ("-exact" if exact else ""),
            "axes": {
                "num_heads": num_heads,
                "head_dim": HEAD_DIM,
                "total_tokens": sum(seq_lens),
                "num_seqs": len(seq_lens),
            },
            "seq_lens": seq_lens,
            "real": {
                "sample": sample,
                "layers": _REAL_LAYERS[num_heads],
                "split": split,
            },
            "timed": False,
            "raw": None,
        }
        if exact:
            entry["reference_fn"] = recurrence_forward
        entries.append(entry)
    return entries


def _entry_seed(entry):
    return seed_for_entry("kda-forward", entry)


def _randn(shape, dtype, device, scale=1.0):
    return (torch.randn(shape, dtype=torch.float32, device=device) * scale).to(dtype)


def _gate_parameters(num_heads, head_dim, device):
    A_log = torch.log(
        torch.empty(num_heads, dtype=torch.float32, device=device).uniform_(1.0, 16.0)
    )
    dt = torch.exp(
        torch.rand(
            num_heads * head_dim,
            dtype=torch.float32,
            device=device,
        )
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    ).clamp_(min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    return A_log, dt_bias


def make_inputs(entry, device):
    if entry.get("real"):
        return _real_inputs(entry, device)
    axes = entry["axes"]
    num_heads = axes["num_heads"]
    total_tokens = axes["total_tokens"]
    seq_lens = entry["seq_lens"]
    torch.manual_seed(_entry_seed(entry))
    A_log, dt_bias = _gate_parameters(num_heads, HEAD_DIM, device)
    q = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    k = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    v = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    g = _randn((1, total_tokens, num_heads, HEAD_DIM), torch.bfloat16, device, 0.5)
    beta = _randn((1, total_tokens, num_heads), torch.bfloat16, device, 0.5)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    cu_seqlens = None
    if len(seq_lens) > 1:
        cu_seqlens = torch.tensor(
            [0] + list(torch.cumsum(torch.tensor(seq_lens), 0).tolist()),
            device=device,
            dtype=torch.long,
        )
    initial_state = _randn(
        (len(seq_lens), num_heads, HEAD_DIM, HEAD_DIM),
        torch.float32,
        device,
        0.25,
    )
    if entry.get("regime"):
        _ensure_task_dir_on_path()
        from stress_probes import apply_stress_regime

        apply_stress_regime(entry["regime"], q, k, g, beta, A_log, dt_bias)
    return [q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens]


def _real_inputs(entry, device):
    """Task-ABI inputs from the captured KDA-layer tensors.

    The model's gate is Kimi Linear's softplus form, captured as the per-channel
    log-decay ``g`` in nats. With ``A_log = dt_bias = 0`` and ``g' = logit(-g / 5)``
    the K3 gate ``-5 sigmoid(g')`` reproduces it exactly inside (-5, 0) nats and
    clips the 2-3% of entries decaying faster than 5 nats per token at K3's floor.
    ``beta`` was captured after its sigmoid, so it goes back through logit. Both
    are rounded to bf16 like every other input, and the reference sees the same
    rounded values.
    """
    spec = entry["real"]
    root = dataset_root(REAL_DATASET) / spec["sample"]
    names = ("q", "k", "v", "g", "beta")
    parts = {name: [] for name in names}
    cu_seqlens = None
    for layer in spec["layers"]:
        tensors = load_dataset_tensors(
            root / f"layer{layer:02d}.safetensors", (*names, "cu_seqlens"), device
        )
        for name in names:
            parts[name].append(tensors[name])
        cu_seqlens = tensors.get("cu_seqlens")
    q, k, v = (torch.cat(parts[name], dim=2) for name in ("q", "k", "v"))
    decay = torch.cat(parts["g"], dim=2).float()
    beta = torch.cat(parts["beta"], dim=2).float()
    g = torch.logit((-decay / 5.0).clamp(_REAL_EPS, 1 - _REAL_EPS)).to(torch.bfloat16)
    beta = torch.logit(beta.clamp(_REAL_EPS, 1 - _REAL_EPS)).to(torch.bfloat16)
    num_heads = q.shape[2]
    A_log = torch.zeros(num_heads, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(num_heads * HEAD_DIM, dtype=torch.float32, device=device)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    num_seqs = 1 if cu_seqlens is None else int(cu_seqlens.numel()) - 1
    initial_state = torch.zeros(
        num_seqs, num_heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device
    )
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.to(torch.int64)
    split = spec["split"]
    if split is None:
        return [q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens]
    if cu_seqlens is not None:
        raise ValueError("a split real workload must be a single sequence")
    head = [x[:, :split].contiguous() for x in (q, k, v, g, beta)]
    with torch.no_grad():
        _, initial_state = baseline_forward(
            *head, A_log, dt_bias, scale, initial_state, None
        )
    tail = [x[:, split:].contiguous() for x in (q, k, v, g, beta)]
    return [*tail, A_log, dt_bias, scale, initial_state.contiguous(), None]


def diagnostic_structure(entry, args):
    """Structural bins for ``diagnose_outputs`` on this operator's two tensors.

    Every bin is a function of the inputs' gates and of the sequence layout,
    never of the reference: a token's position in its 64-token chunk, the
    chunk's place in its sequence, and the decay each channel accumulates over
    that chunk (bits), which is what a chunked factorisation has to survive.
    """
    g, A_log, dt_bias = args[3], args[5], args[6]
    seq_lens = entry["seq_lens"]
    device = g.device
    total, heads = g.shape[1], g.shape[2]
    x = A_log.float().exp()[None, :, None] * (
        g[0].float() + dt_bias.float().view(1, heads, HEAD_DIM)
    )
    per_token = -5.0 * torch.sigmoid(x) * _LOG2E  # [T, H, 128] bits, <= 0
    position = torch.zeros(total, dtype=torch.long, device=device)
    chunk = torch.zeros(total, dtype=torch.long, device=device)
    kind = torch.zeros(total, dtype=torch.long, device=device)
    last_chunk = torch.zeros(len(seq_lens), dtype=torch.long, device=device)
    last_partial = torch.zeros(len(seq_lens), dtype=torch.long, device=device)
    offset = 0
    base = 0
    for index, length in enumerate(seq_lens):
        chunks = max(1, -(-length // _CHUNK))
        t = torch.arange(length, device=device)
        c = t // _CHUNK
        position[offset : offset + length] = t % _CHUNK
        chunk[offset : offset + length] = base + c
        place = torch.ones_like(c)  # middle
        place[c == 0] = 0  # first
        place[c == chunks - 1] = 3 if length % _CHUNK else 2  # partial / last
        kind[offset : offset + length] = place
        last_chunk[index] = base + chunks - 1
        last_partial[index] = int(length % _CHUNK != 0)
        offset += length
        base += chunks
    depth = torch.zeros(base, heads, HEAD_DIM, device=device)
    depth.index_add_(0, chunk, per_token)  # [chunks, H, 128]
    edges = torch.tensor(_DEPTH_EDGES, device=device)

    def structure(index):
        if index == 0:  # output [1, T, H, V]
            deepest = depth[chunk].min(dim=-1).values  # [T, H]
            return "output", {
                "token in chunk": (
                    (position // 16).view(1, total, 1, 1),
                    ("0-15", "16-31", "32-47", "48-63"),
                ),
                "chunk in sequence": (
                    kind.view(1, total, 1, 1),
                    ("first", "middle", "last", "partial"),
                ),
                "deepest channel decay in chunk (bits)": (
                    torch.bucketize(-deepest, edges).view(1, total, heads, 1),
                    _DEPTH_LABELS,
                ),
            }
        return "final_state", {  # [num_seqs, H, V, K]
            "channel decay in last chunk (bits)": (
                torch.bucketize(-depth[last_chunk], edges).view(
                    len(seq_lens), heads, 1, HEAD_DIM
                ),
                _DEPTH_LABELS,
            ),
            "last chunk": (last_partial.view(-1, 1, 1, 1), ("full", "partial")),
        }

    return structure


def recurrence_forward(
    q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens
):
    """The operator definition itself, evaluated token by token in fp64: the
    exact reference for the ``-exact`` probes, independent of every production
    kernel. Returns the bf16 output and the fp32 V-first final state."""
    heads = A_log.shape[0]
    q, k = q[0].double(), k[0].double()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    x = A_log.double().exp()[None, :, None] * (
        g[0].double() + dt_bias.double().view(1, heads, HEAD_DIM)
    )
    decay = torch.exp(-5.0 * torch.sigmoid(x))
    weight = beta[0].double().sigmoid()
    output = torch.empty(v.shape[1:], dtype=torch.float64, device=v.device)
    final_state = torch.empty(initial_state.shape, dtype=torch.float64, device=v.device)
    bounds = [0, v.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
    for seq, (start, end) in enumerate(pairwise(bounds)):
        state = initial_state[seq].double()  # [H, V, K]
        for t in range(start, end):
            state = state * decay[t, :, None, :]
            delta = (v[0, t].double() - (state * k[t, :, None, :]).sum(-1)) * weight[
                t, :, None
            ]
            state = state + delta[:, :, None] * k[t, :, None, :]
            output[t] = (state * q[t, :, None, :]).sum(-1) * scale
        final_state[seq] = state
    return output[None].to(torch.bfloat16), final_state.to(torch.float32)


def baseline_forward(
    q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens
):
    """FLA's Triton chunk_kda -- the correctness reference (NOT the timed baseline)."""
    os.environ["FLA_FLASH_KDA"] = "0"
    os.environ["FLA_TILELANG"] = "0"
    from fla.ops.kda import chunk_kda

    output, final_state = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=float(scale),
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        state_v_first=True,
        safe_gate=True,
        lower_bound=-5.0,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )
    return output, final_state


def flashkda_forward(
    q, k, v, g, beta, A_log, dt_bias, scale, initial_state, cu_seqlens
):
    """FlashKDA's fused CUTLASS forward through the public FLA wrapper -- the
    timed speedup baseline."""
    os.environ["FLA_FLASH_KDA"] = "1"
    os.environ["FLA_TILELANG"] = "0"
    from fla.ops.kda import chunk_kda

    with torch.no_grad():
        output, final_state = chunk_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=float(scale),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            state_v_first=True,
            safe_gate=True,
            lower_bound=-5.0,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
        )
    return output, final_state


_OUTPUT_CHECK = allclose(
    ATOL,
    RTOL,
    required_matched_ratio=REQUIRED_MATCHED_RATIO,
    max_rel_l2=MAX_REL_L2,
    scale_atol_by_rms=True,
)
# Both outputs are checked independently under the same RMS-scaled + rel-L2 gate
# so failures report whether ``output`` or ``final_state`` diverged, while still
# honoring entry-level tolerance overrides (e.g. ``CORRELATED_TOLERANCE``).
VERIFIER = per_output(
    {"output": _OUTPUT_CHECK, "final_state": _OUTPUT_CHECK},
    inherit_entry_overrides=True,
)


def _all_workloads(*, fast: bool) -> list[dict]:
    return make_workloads(fast=fast) + make_stress_workloads() + make_real_workloads()


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=_TASK_DIR,
        workloads=_all_workloads,
        make_inputs=make_inputs,
        reference_fn=baseline_forward,
        timing_baseline_fn=flashkda_forward,
        diagnose_fn=diagnostic_structure,
        verifier=VERIFIER,
        warmup=DEFAULT_WARMUP,
        iters=DEFAULT_ITERS,
        trials=DEFAULT_TRIALS,
        fast_warmup=FAST_WARMUP,
        fast_iters=FAST_ITERS,
        fast_trials=FAST_TRIALS,
        atol=ATOL,
        rtol=RTOL,
        required_matched_ratio=REQUIRED_MATCHED_RATIO,
        max_rel_l2=MAX_REL_L2,
        scale_atol_by_rms=True,
        group_axis="num_heads",
        holdout_fn=load_holdout_fn(
            _TASK_DIR,
            baseline_forward,
            atol=ATOL,
            rtol=RTOL,
            required_matched_ratio=REQUIRED_MATCHED_RATIO,
            max_rel_l2=MAX_REL_L2,
            scale_atol_by_rms=True,
            repeated_keys_tolerance=CORRELATED_TOLERANCE,
        ),
        candidate_module_name="ako_kda_forward",
        smoke_ids=("h64-fixed",),
        argv=argv,
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
