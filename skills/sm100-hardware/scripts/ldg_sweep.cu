// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ldg_sweep.cu: mma.sync m16n8k16 BF16 throughput vs warps per SM, then HBM read bandwidth of a grid-stride
// __ldcs int4 loop over 1 GiB vs CTAs per SM (1-8) and threads per CTA (256-1,024).
// Timing: CUDA events around 5 back-to-back launches after one warm-up; the buffer exceeds L2.
// Per-clock columns assume the maximum SM clock (cudaDevAttrClockRate), not the clock under load (often lower): see
// reference/measured.md §2.
// Build and run: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o ldg_sweep ldg_sweep.cu && ./ldg_sweep
// Recorded GB300 output: recorded/ldg_sweep.out.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <cstdlib>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

__global__ void mma_tput(float* out, int iters) {
  uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
  float acc[8][4] = {};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }
  float s = 0;
  for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

__global__ void read_bw(const int4* __restrict__ p, size_t n, int4* out) {
  int4 acc = make_int4(0, 0, 0, 0);
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int4 v = __ldcs(p + i);
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  if (acc.x == 0x12345678) out[0] = acc;
}

int main() {
  float* out; CK(cudaMalloc(&out, 1 << 24));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  int sms, khz;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
  const double hz = khz * 1e3;
  for (int warps : {4, 8, 16}) {
    int iters = 4096;
    mma_tput<<<sms, warps * 32>>>(out, 16);
    CK(cudaEventRecord(e0));
    mma_tput<<<sms, warps * 32>>>(out, iters);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    double flops = 2.0 * 16 * 8 * 16 * 8.0 * iters * warps * sms;
    printf("mma.sync bf16 warps/SM=%d: %.3f ms, %.1f TFLOPS, %.1f FMA/clk/SM @%.2fGHz\n", warps, ms, flops / ms / 1e9,
           flops / 2 / (ms * 1e-3) / hz / sms, hz / 1e9);
  }
  size_t bytes = (size_t)1 << 30;
  int4* buf; CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes));
  int4* o4; CK(cudaMalloc(&o4, 64));
  for (int bpsm : {1, 2, 4, 8}) {
    for (int t : {256, 512, 1024}) {
      read_bw<<<sms * bpsm, t>>>(buf, bytes / 16, o4);
      CK(cudaEventRecord(e0));
      for (int r = 0; r < 5; ++r) read_bw<<<sms * bpsm, t>>>(buf, bytes / 16, o4);
      CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
      printf("read bw blocks/SM=%d threads=%d: %.1f GB/s\n", bpsm, t, 5.0 * bytes / (ms * 1e-3) / 1e9);
    }
  }
  return 0;
}
