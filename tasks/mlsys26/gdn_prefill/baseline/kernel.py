# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Baseline-as-candidate wrapper for the gdn_prefill kernel.

Loads the bundled baseline solution package shipped beside this file and
re-exports its ``run``, so the benchmark exercises the real reference kernel
(candidate == baseline: correctness PASS, ~1x speedup). The package travels
with the wrapper because a candidate cannot read the task's files.

Usage:
    bash scripts/bench_kernel.sh baseline_kernels/gdn_prefill.py
"""

from __future__ import annotations

from pathlib import Path

from kda.harness.bench_common import load_solution_json

run = load_solution_json(
    Path(__file__).with_name("baseline_solution.json"),
    "baseline_gdn_prefill",
)
