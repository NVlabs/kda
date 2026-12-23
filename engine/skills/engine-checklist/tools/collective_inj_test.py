#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""collective_inj_test.py: exactness harness for a custom all-reduce under single-rank delay injection.

  torchrun --nproc-per-node 8 collective_inj_test.py --impl my_ar.py:factory --sizes 262144,2097152 --paths eager,graph \
      --iters 4000 --burst 4 --out x.json

The harness does NOT inject anything itself. Injection lives in a measurement-only build of the kernel (see below); run
this harness three times: (1) shipped kernel, no injection; (2) shipped kernel + injection; (3) POSITIVE CONTROL: the old /
deliberately weakened synchronization + the same injection. (3) must fail on every call of the victim, otherwise the
harness has no power and (1) / (2) prove nothing.

Inputs are small integers in bf16: rank r, element i, call tag t -> x = ((t + i) % 7) + (r & 1). The exact sum over W ranks
is W * ((t + i) % 7) + W // 2, exact in bf16 whatever the summation order (W <= 8). Every output element of every call is
checked ON THE GPU (no host sync per call) and a wrong element is classified as
  own   = this rank's own unreduced input (the owner's shard never landed: early release),
  prev  = the previous call's correct result (stale shard),
  other = anything else,
and attributed to the shard owner (--layout: equal split of 16-byte vectors, the first n_vec % W ranks one vector more).

Why --burst: a substitution needs a fast rank to reach the NEXT call's arrival while the late rank is still delayed, i.e. a
GPU-side gap between calls shorter than the injected delay. With one call per host iteration the loop is host bound (~450 us
measured) and even the positive control passes. Issue K calls back to back, check afterwards.
Why in-kernel detection as well: an in-place buffer can be fixed up by the late store before any host-side check runs
(measured: host check 0 errors, in-kernel sentinel scan 48,000 hits). Put the sentinel scan in the kernel (below).

--impl file.py:factory -> factory(group, device) returns an object with
  all_reduce(x) -> tensor            (may be in place; must be graph-capturable for the graph path)
  capture() -> context manager       optional, entered around CUDA graph capture (e.g. registering graph buffers)
--impl nccl uses torch.distributed.all_reduce (harness sanity check: must be 0 errors).

Measurement build of the kernel (what to change, sketch):
  * params: inj_src, inj_victim, inj_cycles, inj_every (env, read once on the host; 0 = shipped path, bitwise);
  * on rank inj_src, every inj_every-th call of a block: write the reduced shard to every rank except the victim, signal
    them; write a NaN sentinel (e.g. bf16 0x7fab) into the victim's copy; spin inj_cycles clock cycles; write the real
    shard to the victim; only then signal the victim;
  * on the victim, right after the barrier that should guarantee the shard has landed: scan the source's shard for the
    sentinel, count hits in a device counter (and printf a rate-limited STALE line). This is the detector that does not
    depend on output comparison.
Also try: contention from a side-stream GEMM (--contend), different victim / source pairs, delays 20-200 us, every call and
every 4 / 16 calls, and the serving path (inject at a low rate under real traffic, count sentinel hits).
"""
import argparse
import importlib.util
import json
import random
import time

import torch
import torch.distributed as dist


class _Nccl:
    def __init__(self, group, device):
        self.group = group

    def all_reduce(self, x):
        dist.all_reduce(x, group=self.group)
        return x


def load_impl(spec, group, device):
    if spec == "nccl":
        return _Nccl(None, device)
    path, _, fac = spec.rpartition(":")
    sp = importlib.util.spec_from_file_location("inj_impl", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return getattr(mod, fac)(group, device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impl", default="nccl")
    ap.add_argument("--sizes", default="262144,2097152")
    ap.add_argument("--paths", default="eager,graph")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--burst", type=int, default=4, help="collectives issued back to back per iteration, checked afterwards")
    ap.add_argument("--contend", type=int, default=0, help="1: random-size side-stream GEMM per iteration")
    ap.add_argument("--label", default="")
    ap.add_argument("--out")
    a = ap.parse_args()

    dist.init_process_group("nccl")
    r, W = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(r % torch.cuda.device_count())
    dev = torch.device("cuda", torch.cuda.current_device())
    g = dist.new_group(backend="gloo")
    impl = load_impl(a.impl, dist.group.WORLD, dev)
    side = torch.cuda.Stream()
    jit = random.Random(1000 + r)
    MA = {n: torch.randn(n, n, device=dev, dtype=torch.bfloat16) for n in (1024, 2048, 3072)}
    res = dict(label=a.label, impl=a.impl, W=W, runs=[])

    for nbytes in [int(x) for x in a.sizes.split(",")]:
        n = nbytes // 2
        nvec = nbytes // 16
        avg, rem = nvec // W, nvec % W
        vid = torch.arange(n, device=dev) // 8
        edge = torch.tensor([q * avg + min(q, rem) for q in range(W + 1)], device=dev)
        owner = torch.bucketize(vid, edge[1:], right=True).clamp(max=W - 1)
        i_mod = torch.arange(n, device=dev) % 7
        for path in a.paths.split(","):
            bad = torch.zeros(W, device=dev, dtype=torch.int64)
            own, prev = torch.zeros_like(bad), torch.zeros_like(bad)
            bad_calls = torch.zeros((), device=dev, dtype=torch.int64)
            K = a.burst
            xs = [torch.ones(n, device=dev, dtype=torch.bfloat16) for _ in range(K)]
            graph = gouts = None
            if path == "graph":
                cap = getattr(impl, "capture", None)
                try:
                    s = torch.cuda.Stream()
                    s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s):
                        [impl.all_reduce(x) for x in xs]  # warm-up outside capture
                    torch.cuda.current_stream().wait_stream(s)
                    graph = torch.cuda.CUDAGraph()
                    with (cap() if cap else _null()):
                        with torch.cuda.graph(graph):
                            gouts = [impl.all_reduce(x) for x in xs]
                except Exception as e:  # noqa: BLE001
                    if r == 0:
                        print(f"[inj] graph capture failed at {nbytes} B: {e!r}", flush=True)
                    continue
            dist.barrier(g)
            torch.cuda.synchronize()
            t0 = time.time()
            calls = 0
            for it in range(a.iters // K):
                tags = [(it * K + j) % 1000 for j in range(K)]
                inps = [((t + i_mod) % 7 + (r & 1)).to(torch.bfloat16) for t in tags]
                for x, inp in zip(xs, inps):
                    x.copy_(inp)  # graph path: the captured buffers are re-filled before each replay
                if a.contend:
                    m = jit.choice(list(MA))
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        torch.matmul(MA[m], MA[m])
                if path == "graph":
                    graph.replay()
                    outs = gouts
                else:
                    outs = [impl.all_reduce(x) for x in xs]  # back to back, no host work in between
                for out, inp, tag in zip(outs, inps, tags):
                    o = out.float()
                    exp = W * ((tag + i_mod) % 7) + W // 2
                    expp = W * ((tag - 1 + i_mod) % 7) + W // 2
                    ne = o != exp
                    bad += torch.bincount(owner[ne], minlength=W)
                    own += torch.bincount(owner[ne & (o == inp.float())], minlength=W)
                    prev += torch.bincount(owner[ne & (o == expp)], minlength=W)
                    bad_calls += ne.any().to(torch.int64)
                    calls += 1
            torch.cuda.synchronize()
            dt = time.time() - t0
            mine = dict(rank=r, bad_calls=int(bad_calls), bad_per_owner=bad.cpu().tolist(), own_per_owner=own.cpu().tolist(),
                        prev_per_owner=prev.cpu().tolist())
            allm = [None] * W
            dist.all_gather_object(allm, mine, group=g)
            row = dict(nbytes=nbytes, path=path, calls=calls, burst=K, contend=a.contend, secs=round(dt, 2),
                       us_per_call=round(dt / max(1, calls) * 1e6, 1), per_rank=allm,
                       total_bad_calls=sum(x["bad_calls"] for x in allm))
            res["runs"].append(row)
            if r == 0:
                print(f"[inj] {a.label} {nbytes} B {path} burst {K}: {calls} calls, {row['us_per_call']} us/call; calls with a "
                      f"wrong element per rank {[x['bad_calls'] for x in allm]}; own {[x['own_per_owner'] for x in allm if sum(x['own_per_owner'])]} "
                      f"prev {[x['prev_per_owner'] for x in allm if sum(x['prev_per_owner'])]}", flush=True)
            del graph
    if r == 0 and a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    dist.barrier(g)
    dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
