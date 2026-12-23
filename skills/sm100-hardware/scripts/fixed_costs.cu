// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// fixed_costs.cu: kernels for fixed_costs.py (see there): what an (almost) empty kernel costs as one graph node
// timed by CUPTI, and whether code size, a cold instruction or parameter fetch, or a dependent cold load shows up.
// Recorded GB300 output: recorded/fixed_costs.out.
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void k_empty() {}

// one thread writes one parameter-derived value
__global__ void k_param(int* out, int v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = v;
}

// N straight-line dependent-free integer adds (4 independent chains), then a never-true store
template <int N>
__global__ void k_code(int* out, int v) {
  uint32_t a = threadIdx.x, b = a + 1, c = a + 2, d = a + 3;
#pragma unroll
  for (int i = 0; i < N / 4; ++i) {
    asm volatile("add.u32 %0, %0, 7;" : "+r"(a));
    asm volatile("add.u32 %0, %0, 11;" : "+r"(b));
    asm volatile("add.u32 %0, %0, 13;" : "+r"(c));
    asm volatile("add.u32 %0, %0, 17;" : "+r"(d));
  }
  if ((a ^ b ^ c ^ d) == 0x7fffffffu && v == 12345) out[0] = 1;
}

// N straight-line adds placed after the kernel's single load+store (the load is first)
template <int N>
__global__ void k_load_then_code(const int* in, int* out) {
  int x = in[blockIdx.x * 32];
  uint32_t a = threadIdx.x, b = a + 1;
#pragma unroll
  for (int i = 0; i < N / 2; ++i) {
    asm volatile("add.u32 %0, %0, 7;" : "+r"(a));
    asm volatile("add.u32 %0, %0, 11;" : "+r"(b));
  }
  if (threadIdx.x == 0) out[blockIdx.x] = x + (int)((a ^ b) == 0x7fffffffu);
}

// dependent chain of K loads (pointer chasing through in[]), one warp per CTA does it
template <int K>
__global__ void k_chain(const int64_t* in, int64_t* out) {
  int64_t i = blockIdx.x;
#pragma unroll 1
  for (int k = 0; k < K; ++k) {
    int64_t v;
    asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(v) : "l"(in + i * 4096 + k * 16 + (threadIdx.x & 0)));
    i = v;
  }
  if (threadIdx.x == 0) out[blockIdx.x] = i;
}

extern "C" int fx_launch(int which, int grid, int block, const void* in, void* out, void* stream_ptr) {
  cudaStream_t s = (cudaStream_t)stream_ptr;
  switch (which) {
    case 0: k_empty<<<grid, block, 0, s>>>(); break;
    case 1: k_param<<<grid, block, 0, s>>>((int*)out, 5); break;
    case 2: k_code<256><<<grid, block, 0, s>>>((int*)out, 5); break;      // ~4 KB of code
    case 3: k_code<1024><<<grid, block, 0, s>>>((int*)out, 5); break;     // ~16 KB
    case 4: k_code<4096><<<grid, block, 0, s>>>((int*)out, 5); break;     // ~64 KB
    case 5: k_load_then_code<16><<<grid, block, 0, s>>>((const int*)in, (int*)out); break;
    case 6: k_load_then_code<1024><<<grid, block, 0, s>>>((const int*)in, (int*)out); break;
    case 7: k_chain<1><<<grid, block, 0, s>>>((const int64_t*)in, (int64_t*)out); break;
    case 8: k_chain<2><<<grid, block, 0, s>>>((const int64_t*)in, (int64_t*)out); break;
    case 9: k_chain<3><<<grid, block, 0, s>>>((const int64_t*)in, (int64_t*)out); break;
    case 10: k_chain<4><<<grid, block, 0, s>>>((const int64_t*)in, (int64_t*)out); break;
    default: return -1;
  }
  return (int)cudaGetLastError();
}
