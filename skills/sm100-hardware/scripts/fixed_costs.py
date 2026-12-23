# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# fixed_costs.py: CUPTI span of a one-node CUDA graph for an empty kernel, a parameter store, straight-line code,
# a load then code, and chains of dependent cold loads. Code sizes 4-64 KB; chains of 1-4 loads; grids 1 x 32,
# 48 x 128 and (SM count) x 128. L2 dirty (2x L2 zero-fill before each replay) and warm. Successive chain lengths give
# the cost of one dependent cold load.
# Needs torch, flashinfer (bench_gpu_time_with_cupti) and nvcc. Run: python fixed_costs.py
# Recorded GB300 output: recorded/fixed_costs.out.
"""Driver for fixed_costs.cu: graph replay timed by CUPTI, with a cold (dirty) L2 and with a warm one."""
import ctypes
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", os.path.join(tempfile.gettempdir(), "fi_ws_fx"))
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
cap = torch.cuda.get_device_capability()
arch = f"{cap[0]}{cap[1]}a"  # sm_100a on B200 / GB200, sm_103a on B300 / GB300
build_dir = tempfile.TemporaryDirectory(prefix="fx_build_")  # one build per run, removed at exit
build = Path(build_dir.name)
so = build / "fx.so"
subprocess.run(["nvcc", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "-o", str(so), str(HERE / "fixed_costs.cu")], check=True)
lib = ctypes.CDLL(str(so))
fn = lib.fx_launch
fn.restype = ctypes.c_int
fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
dev = torch.device("cuda:0")


def tg(f, cold, iters=40, reps=3):
    import flashinfer.testing as ft

    for _ in range(3):
        f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    t_end = time.perf_counter() + 0.05
    while time.perf_counter() < t_end:
        g.replay()
        torch.cuda.synchronize()
    res = []
    for _ in range(reps):
        ts = ft.bench_gpu_time_with_cupti(fn=g.replay, dry_run_iters=5, repeat_iters=iters, cold_l2_cache=cold,
                                          use_cuda_graph=False)
        res.append(statistics.median(ts) * 1000)
    return statistics.median(res)


sms = torch.cuda.get_device_properties(0).multi_processor_count
grids = ((1, 32), (48, 128), (sms, 128))
inp = (torch.arange((max(g for g, _ in grids) + 1) * 4096, device=dev, dtype=torch.int64) // 4096).contiguous()
out = torch.zeros(1 << 20, dtype=torch.int64, device=dev)
names = {0: "empty", 1: "param->1 store", 2: "4KB code", 3: "16KB code", 4: "64KB code", 5: "load,store",
         6: "load,16KB code,store", 7: "chain1", 8: "chain2", 9: "chain3", 10: "chain4"}
_w = torch.empty(1 << 26, device=dev)
for _ in range(50):
    _w.mul_(1.0001)
torch.cuda.synchronize()
for grid, block in grids:
    print(f"grid {grid} x {block}")
    for w in range(11):
        def f(w=w):
            err = fn(w, grid, block, inp.data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream)
            if err:
                raise RuntimeError(f"launch failed: cudaError {err}")
        c = tg(f, True)
        h = tg(f, False)
        print(f"  {names[w]:24s} cold {c:6.3f}  warm {h:6.3f}  (cold-warm {c - h:+.3f})", flush=True)
