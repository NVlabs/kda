# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# cluster_sync_latency.py: cycles per CTA, per mechanism, in clusters of 16, 8, 2 and 1 CTAs: until a cluster barrier
# completes (release/acquire, relaxed, fence + relaxed); until the leader's wait sees all remote mbarrier arrivals
# (leaders only); and, for GPU-scope acq_rel atomic, store + fence + atomic, red.release and store + relaxed atomic,
# a CTA's own cost of the operation (not the time until others see it).
# Reports median / max over CTAs, median of 5 launches.
# Needs torch and nvcc. Run: python cluster_sync_latency.py
# Recorded GB300 output: recorded/cluster_sync_latency.out.
import ctypes, os, subprocess, tempfile
import torch
cap = torch.cuda.get_device_capability()
arch = f"{cap[0]}{cap[1]}a"  # sm_100a on B200 / GB200, sm_103a on B300 / GB300
here = os.path.dirname(os.path.abspath(__file__))
build = tempfile.TemporaryDirectory(prefix="sync_mb_")  # one build per run, removed at exit
so = os.path.join(build.name, "sync_mb.so")
subprocess.run(["nvcc", "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
                f"-gencode=arch=compute_{arch},code=sm_{arch}", "-o", so,
                os.path.join(here, "cluster_sync_latency.cu")], check=True)
lib = ctypes.CDLL(so)
names = ["cluster bar rel/acq", "cluster bar relaxed", "fence.cluster+bar relaxed", "mbarrier remote arrive",
         "global atom acq_rel", "store+threadfence+atom", "red.release (fire)", "store+atom relaxed"]
cnt = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
gd = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
for cl, grid in ((16, 96), (8, 192), (2, 192), (1, 288)):
    line = f"CL={cl:2d} grid={grid}:"
    for mode, nm in enumerate(names):
        if cl == 1 and mode < 4:
            continue
        out = torch.zeros(grid, dtype=torch.int64, device="cuda")
        vals = []
        for it in range(5):
            cnt.zero_()
            rc = lib.sync_launch(mode, grid, cl, ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cnt.data_ptr()),
                                 ctypes.c_void_p(gd.data_ptr()), ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            if rc:
                raise RuntimeError(f"launch failed: cudaError {rc}")
            torch.cuda.synchronize()
            o = out.cpu().double()
            if mode == 3:  # only each cluster's leader waits for the arrivals
                o = o[::cl]
            vals.append((float(o.median()), float(o.max())))
        med = sorted(v[0] for v in vals)[2]
        mx = sorted(v[1] for v in vals)[2]
        line += f" | {nm} {med:.0f}/{mx:.0f}"
    print(line, flush=True)
