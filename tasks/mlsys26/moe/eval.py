# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-contained benchmark evaluator for MLSys26 FP8 block-scale MoE."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import torch

from kda.harness.bench_common import (
    dataset_root,
    load_safetensor,
    load_solution_json,
    load_workloads,
    make_entries,
    rand_tensor,
    seed_for_entry,
)
from kda.harness.pipeline import run_task
from kda.harness.size_policy import SizePolicy

TASK_DIR = Path(__file__).resolve().parent
WORKLOADS_PATH = TASK_DIR / "workloads" / "workloads.jsonl"
DEFINITION_JSON = TASK_DIR / "workloads" / "definition.json"
BASELINE_SOLUTION_JSON = TASK_DIR / "workloads" / "baseline_solution.json"

DATASET_NAME = "moe-fp8-block-scale"
OFFICIAL_BENCHMARK_NAME = (
    "moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048_official"
)

# Real FP8 block-scale kernels stay below ~0.01 max absolute error.
ATOL = 0.05
RTOL = 0.15
REQUIRED_MATCHED_RATIO = 0.99

HIDDEN_SIZE = 7168
INTERMEDIATE_SIZE = 2048
NUM_EXPERTS_GLOBAL = 256
NUM_LOCAL_EXPERTS = 32
BLOCK_SIZE = 128

_REFERENCE_RUN = None
_BASELINE_RUN = None


def _entry_seed(entry: dict) -> int:
    return seed_for_entry("moe", entry)


def _positive_scale(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float32, device=device).uniform_(0.01, 0.1)


def make_workloads(*, fast: bool, size_policy: SizePolicy) -> list:
    entries = make_entries(
        load_workloads(WORKLOADS_PATH, 0),
        fast_mix=4 if fast else 0,
        size_policy=size_policy,
        task_name=OFFICIAL_BENCHMARK_NAME,
    )
    for entry in entries:
        if entry["suite"] == "large":
            entry["reference_fn"] = baseline_moe
    return entries


def _dataset_tensor_spec(spec: dict, ds_root: Path) -> dict:
    return {
        **spec,
        "path": str(ds_root / Path(spec["path"]).name),
    }


def make_inputs(entry: dict, device: torch.device, ds_root: Path) -> list:
    seq_len = entry["axes"]["seq_len"]
    torch.manual_seed(_entry_seed(entry))
    if entry["raw"] is not None:
        inputs = entry["raw"]["inputs"]
        routing_logits = load_safetensor(
            _dataset_tensor_spec(inputs["routing_logits"], ds_root), device
        )
        routing_bias = load_safetensor(
            _dataset_tensor_spec(inputs["routing_bias"], ds_root), device
        )
        local_expert_offset = int(inputs["local_expert_offset"]["value"])
        routed_scaling_factor = float(inputs["routed_scaling_factor"]["value"])
    else:
        routing_logits = rand_tensor(
            (seq_len, NUM_EXPERTS_GLOBAL), torch.float32, device
        )
        routing_bias = torch.zeros(
            (NUM_EXPERTS_GLOBAL,), dtype=torch.bfloat16, device=device
        )
        local_expert_offset = 0
        routed_scaling_factor = 2.5

    return [
        routing_logits,
        routing_bias,
        rand_tensor((seq_len, HIDDEN_SIZE), torch.float8_e4m3fn, device),
        _positive_scale((HIDDEN_SIZE // BLOCK_SIZE, seq_len), device),
        rand_tensor(
            (NUM_LOCAL_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        _positive_scale(
            (
                NUM_LOCAL_EXPERTS,
                (2 * INTERMEDIATE_SIZE) // BLOCK_SIZE,
                HIDDEN_SIZE // BLOCK_SIZE,
            ),
            device,
        ),
        rand_tensor(
            (NUM_LOCAL_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE),
            dtype=torch.float8_e4m3fn,
            device=device,
        ),
        _positive_scale(
            (
                NUM_LOCAL_EXPERTS,
                HIDDEN_SIZE // BLOCK_SIZE,
                INTERMEDIATE_SIZE // BLOCK_SIZE,
            ),
            device,
        ),
        local_expert_offset,
        routed_scaling_factor,
    ]


def reference_moe(*args):
    global _REFERENCE_RUN
    if _REFERENCE_RUN is None:
        namespace = {}
        reference_code = json.loads(DEFINITION_JSON.read_text(encoding="utf-8"))[
            "reference"
        ]
        exec(reference_code, namespace)  # noqa: S102
        _REFERENCE_RUN = namespace["run"]
    return _REFERENCE_RUN(*args)


def baseline_moe(*args):
    global _BASELINE_RUN
    if _BASELINE_RUN is None:
        _BASELINE_RUN = load_solution_json(
            BASELINE_SOLUTION_JSON, "official_moe_baseline"
        )
    return _BASELINE_RUN(*args)


def main(argv: list[str] | None = None) -> None:
    @functools.cache
    def _ds_root() -> Path:
        return dataset_root(DATASET_NAME, task_root=TASK_DIR)

    def _make_inputs(entry: dict, dev: torch.device) -> list:
        return make_inputs(entry, dev, _ds_root())

    def _prewarm(device: torch.device, size_policy: SizePolicy) -> None:
        _ds_root()
        workloads = make_workloads(fast=False, size_policy=size_policy)
        if not workloads:
            raise RuntimeError("MoE prewarm requires workloads")
        with torch.no_grad():
            for entry in workloads:
                baseline_moe(*_make_inputs(entry, device))

    run_task(
        name=OFFICIAL_BENCHMARK_NAME,
        task_dir=TASK_DIR,
        workloads=make_workloads,
        make_inputs=_make_inputs,
        reference_fn=reference_moe,
        timing_baseline_fn=baseline_moe,
        warmup=3,
        iters=30,
        trials=5,
        atol=ATOL,
        scale_atol_by_rms=False,
        rtol=RTOL,
        required_matched_ratio=REQUIRED_MATCHED_RATIO,
        group_axis="seq_len",
        prewarm_fn=_prewarm,
        setup_device_fn=lambda _device: _ds_root(),
        candidate_module_name="candidate_moe",
        smoke_ids=("e05c6c03-5603-4a1c-b34c-dcce0ecaeea4",),
        argv=argv,
        description=__doc__,
    )


if __name__ == "__main__":
    main()
