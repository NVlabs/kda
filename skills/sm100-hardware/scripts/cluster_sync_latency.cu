// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cluster_sync_latency.cu: kernel for cluster_sync_latency.py (see there), one mechanism per launch (mode), in
// clusters of CL CTAs. Each CTA times its own interval, from its start (after a short spin and a CTA barrier): modes
// 0-2 until its cluster barrier completes (it has seen all arrivals); mode 3 until the leader's mbarrier wait sees
// all remote arrivals (the driver reports leaders only); modes 4-7 its own global atomic (or fence + atomic, or red)
// and a CTA barrier, not the time until other CTAs see it.
// Inline PTX pins each barrier and atomic variant measured; in CUDA C++ the release/acquire cluster barrier is
// cg::this_cluster().sync(), a remote shared-memory address comes from cluster.map_shared_rank(), and GPU-scope
// atomics use cuda::atomic_ref.
// Recorded GB300 output: recorded/cluster_sync_latency.out.
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t cl_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t r) {
  uint32_t o;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
  return o;
}

__global__ void k_sync(int mode, unsigned long long* out, int* gcnt, int* gdata) {
  __shared__ __align__(8) unsigned long long mbar;
  __shared__ int data[64];
  __shared__ int flag;
  const int tid = threadIdx.x;
  const uint32_t rank = cl_rank();
  uint32_t ncta;
  asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(ncta));
  if (tid == 0) {
    if (ncta > 1)  // mode 3's barrier: one arrival per non-leader (the count must be positive)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(&mbar)), "r"((int)ncta - 1));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    flag = 0;
  }
  // everyone initialized
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  // spin a bit so all CTAs are in the same phase
  long long t0 = clock64();
  while (clock64() - t0 < 20000) {
  }
  __syncthreads();
  unsigned long long ts = clock64();
  if (mode == 0) {
    // cluster barrier release/acquire
    if (rank != 0 && tid < 32) asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(mapa(smem_u32(&data[rank]), 0)), "r"(1) : "memory");
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if (mode == 1) {
    // cluster barrier relaxed (no ordering)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else if (mode == 2) {
    // fence.acq_rel.cluster + relaxed arrive + wait
    if (rank != 0 && tid < 32) asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(mapa(smem_u32(&data[rank]), 0)), "r"(1) : "memory");
    asm volatile("fence.acq_rel.cluster;" ::: "memory");
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else if (mode == 3) {
    // remote mbarrier arrive (release.cluster) by thread 0 of each non-leader; leader waits (acquire.cluster)
    if (rank != 0) {
      if (tid == 0) {
        asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(mapa(smem_u32(&data[rank]), 0)), "r"(1) : "memory");
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(mapa(smem_u32(&mbar), 0)) : "memory");
      }
    } else {
      uint32_t done = 0;
      while (!done) {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
            : "=r"(done)
            : "r"(smem_u32(&mbar)), "r"(0)
            : "memory");
      }
    }
  } else if (mode == 4) {
    // global: acq_rel atomic counter
    if (tid == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(gcnt + (blockIdx.x / ncta)), "r"(1) : "memory");
      flag = old;
    }
    __syncthreads();
  } else if (mode == 5) {
    // global: store data, release fence + relaxed atomic
    if (tid == 0) {
      gdata[blockIdx.x] = 1;
      __threadfence();
      flag = atomicAdd(gcnt + 4096 + (blockIdx.x / ncta), 1);
    }
    __syncthreads();
  } else if (mode == 6) {
    // global: red.release + nothing (fire and forget cost only)
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(gcnt + 8192 + (blockIdx.x / ncta)), "r"(1) : "memory");
    __syncthreads();
  } else if (mode == 7) {
    // global: plain store + atom.relaxed (no fence)
    if (tid == 0) {
      gdata[blockIdx.x] = 1;
      flag = atomicAdd(gcnt + 12288 + (blockIdx.x / ncta), 1);
    }
    __syncthreads();
  }
  unsigned long long te = clock64();
  if (tid == 0) out[blockIdx.x] = te - ts;
}

extern "C" int sync_launch(int mode, int grid, int cl, unsigned long long* out, int* gcnt, int* gdata, void* stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = cl;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaFuncSetAttribute(k_sync, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  return (int)cudaLaunchKernelEx(&cfg, k_sync, mode, out, gcnt, gdata);
}
