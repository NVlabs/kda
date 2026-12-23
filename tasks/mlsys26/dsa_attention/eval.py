# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained benchmark evaluator for MLSys26 DSA sparse attention."""

from __future__ import annotations

from pathlib import Path

import torch

from kda.harness.bench_common import (
    load_safetensor,
    load_workloads,
    make_entries,
    rand_tensor,
    seed_for_entry,
)
from kda.harness.candidate_worker import _isolate_editable_tvm_ffi
from kda.harness.pipeline import run_task
from kda.harness.size_policy import SizePolicy

TASK_DIR = Path(__file__).resolve().parent
WORKLOADS_PATH = TASK_DIR / "workloads" / "workloads.jsonl"

BENCHMARK_NAME = "dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64"
ATOL = 1e-2
RTOL = 1e-2
REQUIRED_MATCHED_RATIO = 0.999

_WORKSPACE: dict[str, torch.Tensor] = {}


def make_workloads(*, fast: bool, size_policy: SizePolicy) -> list:
    return make_entries(
        load_workloads(WORKLOADS_PATH, 0),
        include_official=True,
        include_large=True,
        fast_mix=4 if fast else 0,
        size_policy=size_policy,
        task_name=BENCHMARK_NAME,
    )


def make_inputs(entry: dict, device: torch.device) -> list:
    torch.manual_seed(seed_for_entry("dsa-attention", entry))
    axes = entry["axes"]
    num_tokens = axes["num_tokens"]
    num_pages = axes["num_pages"]
    if entry["raw"] is not None:
        spec = entry["raw"]["inputs"]["sparse_indices"]
        indices = load_safetensor(spec, torch.device("cpu")).to(torch.int32)
        max_seq_len = int((indices != -1).sum(dim=1).max())
        sparse_indices = indices.to(device)
        sm_scale = float(entry["raw"]["inputs"]["sm_scale"]["value"])
    else:
        total_tokens = num_pages * 64
        sparse_indices = torch.randint(
            0, total_tokens, (num_tokens, 2048), dtype=torch.int32, device=device
        )
        max_seq_len = sparse_indices.shape[-1]  # Synthetic rows have no padding.
        sm_scale = 0.1352337788608801

    return [
        rand_tensor((num_tokens, 16, 512), torch.bfloat16, device),
        rand_tensor((num_tokens, 16, 64), torch.bfloat16, device),
        rand_tensor((num_pages, 64, 512), torch.bfloat16, device),
        rand_tensor((num_pages, 64, 64), torch.bfloat16, device),
        sparse_indices,
        sm_scale,
        max_seq_len,
    ]


def _workspace(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _WORKSPACE:
        _WORKSPACE[key] = torch.zeros(
            128 * 1024 * 1024, dtype=torch.uint8, device=device
        )
    return _WORKSPACE[key]


def baseline_attention(
    q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale, max_seq_len
):
    import flashinfer.decode

    block_tables = sparse_indices.unsqueeze(1)
    seq_lens = (sparse_indices != -1).sum(dim=1).to(torch.int32)
    # Timed: the trtllm MLA kernel requires the query and the compressed-KV / RoPE
    # caches combined into single tensors, so a separate-cache deployment pays these
    # concats every decode. They are the baseline's cost, not free marshaling.
    query = torch.cat([q_nope, q_pe], dim=-1).unsqueeze(1)
    kv_cache = torch.cat([ckv_cache, kpe_cache], dim=-1)
    output = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=kv_cache,
        workspace_buffer=_workspace(query.device),
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
        sparse_mla_top_k=2048,
        bmm1_scale=float(sm_scale),
    )
    return (output.squeeze(1),)


def _prewarm(device: torch.device, size_policy: SizePolicy) -> None:
    with torch.no_grad():
        for entry in make_workloads(fast=False, size_policy=size_policy):
            baseline_attention(*make_inputs(entry, device))


def main(argv: list[str] | None = None) -> None:
    run_task(
        name=BENCHMARK_NAME,
        task_dir=TASK_DIR,
        workloads=make_workloads,
        make_inputs=make_inputs,
        baseline_fn=baseline_attention,
        warmup=3,
        iters=50,
        trials=3,
        atol=ATOL,
        scale_atol_by_rms=False,
        rtol=RTOL,
        required_matched_ratio=REQUIRED_MATCHED_RATIO,
        group_axis="num_tokens",
        prewarm_fn=_prewarm,
        setup_device_fn=lambda _device: _isolate_editable_tvm_ffi(),
        candidate_module_name="candidate_dsa_attention",
        smoke_ids=("0c23b10c7b7645719517828c12eaa1d2",),
        argv=argv,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
