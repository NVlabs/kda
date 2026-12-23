# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# op_latency.py: cycles per dependent operation, timed by clock64 in thread 0 of each CTA: shfl, redux.max, shared
# load, bar.sync, ballot + popc, shared atomic, FFMA, GPU-scope atomic acq_rel and relaxed, L2-hit ld.cg, expf.
# Grids 1 x 32, 1 x 256 and (SM count) x 256; median over CTAs. Each value includes ~19 cycles of loop.
# Needs torch and nvcc. Run: python op_latency.py   (builds op_latency.cu into the temp directory)
# Recorded GB300 output: recorded/op_latency.out.
import ctypes, os, subprocess, tempfile
import torch
cap = torch.cuda.get_device_capability()
arch = f"{cap[0]}{cap[1]}a"  # sm_100a on B200 / GB200, sm_103a on B300 / GB300
here = os.path.dirname(os.path.abspath(__file__))
build = tempfile.TemporaryDirectory(prefix="lat_mb_")  # one build per run, removed at exit
so = os.path.join(build.name, "lat_mb.so")
subprocess.run(["nvcc", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
                f"-gencode=arch=compute_{arch},code=sm_{arch}", "-o", so,
                os.path.join(here, "op_latency.cu")], check=True)
lib = ctypes.CDLL(so)
names = ["shfl", "redux.max", "lds", "bar.sync(+lds)", "ballot+popc", "atoms(lane0)+shfl", "ffma", "shfl64 xor x5",
         "atom.acq_rel.gpu", "atom.relaxed.gpu", "ld.cg (L2)", "expf"]
reps = [64, 64, 64, 64, 64, 64, 64, 8, 8, 8, 8, 64]
gbuf = torch.zeros(1024, dtype=torch.int32, device="cuda")
sms = torch.cuda.get_device_properties(0).multi_processor_count
for grid, nt in ((1, 32), (1, 256), (sms, 256)):
    out = torch.zeros(grid * 16, dtype=torch.int64, device="cuda")
    for it in range(3):
        rc = lib.lat_launch(grid, nt, ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(gbuf.data_ptr()), it,
                            ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        if rc:
            raise RuntimeError(f"launch failed: cudaError {rc}")
        torch.cuda.synchronize()
    o = out.view(grid, 16).cpu().double()
    print(f"grid {grid} nt {nt}: " + " | ".join(f"{n} {float(o[:, i].median()) / r:.1f}" for i, (n, r) in enumerate(zip(names, reps))))
