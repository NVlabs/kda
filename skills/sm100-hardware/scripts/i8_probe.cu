// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// i8_probe.cu: can GB300 (sm_103) run tcgen05.mma.kind::i8 at all?
// One s8 x s8 -> s32 MMA (M = 128, N = 32, K = 32) on zero operands, then commit and wait. ptxas rejects .kind::i8
// for sm_103a and sm_100f (PTX ISA: kind::i8 only on sm_100a / sm_110a); the sm_100a build assembles, and running it
// shows whether the driver loads it on an sm_103 GPU (recorded/i8_probe.out: it does not).
// Build: nvcc -O3 -gencode arch=compute_103a,code=sm_103a -o i8_probe_sm103a i8_probe.cu   (fails in ptxas)
//        nvcc -O3 -gencode arch=compute_100a,code=sm_100a -o i8_probe_sm100a i8_probe.cu   (builds)
#include "micro.cuh"

__global__ void k_i8(int* out) {
  __shared__ __align__(1024) uint8_t sm[16384 + 4096];
  __shared__ uint64_t bar;
  __shared__ uint32_t tsh;
  for (int i = threadIdx.x; i < (int)sizeof(sm); i += blockDim.x) sm[i] = 0;
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
  }
  if (threadIdx.x < 32) {
    tmem_alloc(&tsh, 32);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  if (threadIdx.x < 32) {
    const uint64_t ad = make_sdesc_sw128(smem_u32(sm)), bd = make_sdesc_sw128(smem_u32(sm) + 16384);
    // D = S32 (2), A = B = signed 8-bit (1), N = 32, M = 128
    const uint32_t idesc = (2u << 4) | (1u << 7) | (1u << 10) | ((32u >> 3) << 17) | ((128u >> 4) << 24);
    if (elect_one()) {
      asm volatile(
          "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, p;\n}" ::"r"(tbase),
          "l"(ad), "l"(bd), "r"(idesc), "r"(0u)
          : "memory");
      mma_commit(&bar);
    }
    __syncwarp();
    mbar_wait(&bar, 0);
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (threadIdx.x < 32) {
    uint32_t r[32];
    tmem_ld32(tbase, r);
    tmem_ld_wait();
    if (threadIdx.x == 0) *out = (int)r[0];
    tmem_dealloc(tbase, 32);
  }
}

int main() {
  print_env("i8_probe");
  int* d;
  CK(cudaMalloc(&d, 4));
  CK(cudaMemset(d, 0x7F, 4));
  k_i8<<<1, 128>>>(d);
  cudaError_t el = cudaGetLastError();
  cudaError_t es = cudaDeviceSynchronize();
  printf("launch: %s; sync: %s\n", cudaGetErrorName(el), cudaGetErrorName(es));
  int h = -1;
  if (el == cudaSuccess && es == cudaSuccess) {
    CK(cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost));
    printf("D[0][0] = %d (expected 0)\n", h);
  }
  return 0;
}
