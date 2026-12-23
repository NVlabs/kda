# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# GPU-metrics side session: the program a metrics-only `nsys profile --trace=nvtx --gpu-metrics-devices=all` runs, next
# to (not inside) the engine's own nsys session; putting GPU metrics in the application session hung the NCCL processes.
# Emits NVTX "GM|m=<perf_counter_ns>" ranges once a second (clock anchor: nsys ns <-> CLOCK_MONOTONIC), until <stop file> exists
# or <max seconds> pass.  gm_marker.py <stop file> <max seconds>
import os, sys, time

try:
    import nvtx
    push, pop = (lambda m: nvtx.push_range(m)), (lambda: nvtx.pop_range())
except Exception:  # no python-nvtx: torch's binding (no CUDA context needed)
    import torch.cuda.nvtx as tn
    push, pop = tn.range_push, tn.range_pop

stop, tmax = sys.argv[1], float(sys.argv[2])
t_end = time.monotonic() + tmax
print(f"[gm_marker] start mono {time.monotonic():.6f}", flush=True)
while time.monotonic() < t_end and not os.path.exists(stop):
    push(f"GM|m={time.perf_counter_ns()}")
    time.sleep(0.001)
    pop()
    time.sleep(0.999)
print("[gm_marker] done", flush=True)
