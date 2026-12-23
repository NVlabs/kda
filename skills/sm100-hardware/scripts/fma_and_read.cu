// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// fma_and_read.cu: FP64 and FP32 FMA throughput, FP64 exp rate, and HBM read bandwidth of a grid-stride __ldcs
// float4 loop: 8 FMA chains per thread; 1 GiB read by 1, 2, 4 or 8 CTAs of 1,024 threads per SM.
// Timing: CUDA events around one launch after one warm-up launch. Per-clock columns assume the maximum SM clock
// (cudaDevAttrClockRate), not the clock under load (often lower): see reference/measured.md §2.
// Build and run: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o fma_and_read fma_and_read.cu && ./fma_and_read
// Recorded GB300 output: recorded/fma_and_read.out.
#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cmath>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
__global__ void fp64fma(double* out, int iters, double a, double b) {
  double x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4=x0+4,x5=x0+5,x6=x0+6,x7=x0+7;
  for (int i = 0; i < iters; ++i) {
    x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
    x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3+x4+x5+x6+x7;
}
__global__ void fp32fma(float* out, int iters, float a, float b) {
  float x0 = threadIdx.x, x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4=x0+4,x5=x0+5,x6=x0+6,x7=x0+7;
  for (int i = 0; i < iters; ++i) {
    x0 = fmaf(x0, a, b); x1 = fmaf(x1, a, b); x2 = fmaf(x2, a, b); x3 = fmaf(x3, a, b);
    x4 = fmaf(x4, a, b); x5 = fmaf(x5, a, b); x6 = fmaf(x6, a, b); x7 = fmaf(x7, a, b);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = x0 + x1 + x2 + x3+x4+x5+x6+x7;
}
__global__ void fp64exp(double* out, int iters, double a) {
  double x = -(double)threadIdx.x * 1e-3, s = 0;  // cast first: -threadIdx.x wraps
  for (int i = 0; i < iters; ++i) { s += exp(x); x -= a; }
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void readbw(const float4* __restrict__ in, float* out, size_t n4) {
  float acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
    float4 v = __ldcs(in + i); acc += v.x + v.y + v.z + v.w;
  }
  if (acc == 1234.5f) out[0] = acc;
}
int main() {
  int sms, khz;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
  const double hz = khz * 1e3;
  double* d; float* f;
  CK(cudaMalloc(&d, 1 << 24)); CK(cudaMalloc(&f, 1 << 24));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float ms;
  // time(): one warm-up launch, then one launch between events; ms of the second
  auto time = [&](auto launch) {
    launch(); CK(cudaGetLastError());
    CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaGetLastError());
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms;
  };
  int iters = 4096, blocks = sms * 8, th = 256;
  double fl = 2.0 * 8 * iters * (double)blocks * th;
  ms = time([&] { fp64fma<<<blocks, th>>>(d, iters, 1.0000001, 1e-9); });
  printf("FP64 FMA: %.2f TFLOPS  (%.2f DFMA/clk/SM @%.2fGHz)\n", fl / ms / 1e9, fl / 2 / (ms * 1e-3) / sms / hz,
         hz / 1e9);
  ms = time([&] { fp32fma<<<blocks, th>>>(f, iters, 1.0000001f, 1e-9f); });
  printf("FP32 FMA: %.2f TFLOPS  (%.2f FFMA/clk/SM)\n", fl / ms / 1e9, fl / 2 / (ms * 1e-3) / sms / hz);
  int it2 = 256;
  ms = time([&] { fp64exp<<<blocks, th>>>(d, it2, 1e-4); });
  double s0;
  CK(cudaMemcpy(&s0, d + 1, sizeof(double), cudaMemcpyDeviceToHost));  // thread 1's sum: finite, not overflowed
  const double nexp = it2 * (double)blocks * th;
  if (!std::isfinite(s0)) {
    printf("FP64 exp: sample sum %g is not finite\n", s0);
    return 1;
  }
  printf("FP64 exp: %.3f Gexp/s  (%.3f exp/clk/SM; sample sum %.4g)\n", nexp / ms / 1e6,
         nexp / (ms * 1e-3) / sms / hz, s0);
  size_t bytes = 1ull << 30; float4* buf;
  CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 0, bytes));
  for (int bpsm = 1; bpsm <= 8; bpsm *= 2) {
    ms = time([&] { readbw<<<sms * bpsm, 1024>>>(buf, f, bytes / 16); });
    printf("read BW (%d x1024 thr/SM): %.2f TB/s\n", bpsm, bytes / ms / 1e9);
  }
  return 0;
}
