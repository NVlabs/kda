// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pdl_race_control.cu: positive control for PDL (programmatic dependent launch) early-consumption tests.
//
//   nvcc -arch=sm_90a -O2 -std=c++17 pdl_race_control.cu -o pdl_race_control
//   ./pdl_race_control [n_elems=4096] [delay_cycles=5000000] [replays=100]
//
// A producer kernel writes a NaN sentinel to the buffer, triggers its dependents (griddepcontrol.launch_dependents),
// spins `delay_cycles`, then writes the real values. A consumer launched with the programmatic-stream-serialization
// attribute copies the buffer out. Two consumer builds:
//   WAIT = true   executes griddepcontrol.wait before reading -> must read real values on every replay;
//   WAIT = false  the same consumer with the wait removed (deliberately broken) -> expected to read NaN; report the hit
//                 rate. CUDA only allows the dependent grid to start early, it does not guarantee it, so the rate depends
//                 on the rig (a historical Triton-consumer rig read NaN on 8 shapes x 100 replays).
// If the broken variant reads NaN on no replay, the harness cannot create early consumption (delay too short, launch not
// overlapping...) and a "0 errors" result for the real kernels proves nothing.
//
// To test a real consumer, replace consumer<> by your kernel compiled twice (with / without its wait) and keep the
// producer. Cross-rank skew for multi-GPU paths is a separate injection (SIGSTOP / SIGCONT one rank's scheduler process
// for 1-100 ms, or pin one rank to a single core).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x)                                                                                  \
  do {                                                                                         \
    cudaError_t e_ = (x);                                                                      \
    if (e_ != cudaSuccess) {                                                                   \
      std::printf("%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));           \
      std::exit(2);                                                                            \
    }                                                                                          \
  } while (0)

__global__ void producer(const float* src, float* buf, int n, unsigned long long delay) {
  asm volatile("griddepcontrol.wait;" ::: "memory");  // order after whatever ran before (previous replay's consumer)
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) buf[i] = __int_as_float(0x7fffffff);
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // dependents may start NOW, before the real data
  unsigned long long t = clock64();
  while (clock64() - t < delay) __nanosleep(100);
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) buf[i] = src[i];
}

template <bool WAIT>
__global__ void consumer(const float* buf, float* out, int n) {
  if constexpr (WAIT) asm volatile("griddepcontrol.wait;" ::: "memory");  // waits for the producer grid to complete
  for (int i = threadIdx.x + blockIdx.x * blockDim.x; i < n; i += blockDim.x * gridDim.x) out[i] = buf[i];
}

template <class K, class... Args>
static void launch_pdl(K kernel, cudaStream_t s, int grid, int block, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.stream = s;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

template <bool WAIT>
static long run(int n, unsigned long long delay, int replays, const float* d_src, float* d_buf, float* d_out) {
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaGraph_t g;
  cudaGraphExec_t ge;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  launch_pdl(producer, s, 1, 256, d_src, d_buf, n, delay);
  launch_pdl(consumer<WAIT>, s, 4, 256, (const float*)d_buf, d_out, n);
  CK(cudaStreamEndCapture(s, &g));
  CK(cudaGraphInstantiate(&ge, g, 0));
  std::vector<float> h(n);
  long nan_total = 0, wrong_total = 0;
  for (int r = 0; r < replays; ++r) {
    CK(cudaMemsetAsync(d_out, 0, n * sizeof(float), s));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
      if (std::isnan(h[i])) ++nan_total;
      else if (h[i] != float(i % 1000)) ++wrong_total;
    }
  }
  std::printf("consumer %-12s replays %d: NaN elements %ld, other wrong %ld\n", WAIT ? "with wait" : "WITHOUT wait",
              replays, nan_total, wrong_total);
  CK(cudaGraphExecDestroy(ge));
  CK(cudaGraphDestroy(g));
  CK(cudaStreamDestroy(s));
  return nan_total + wrong_total;
}

int main(int argc, char** argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : 4096;
  unsigned long long delay = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 5000000ULL;
  int replays = argc > 3 ? std::atoi(argv[3]) : 100;
  std::vector<float> h(n);
  for (int i = 0; i < n; ++i) h[i] = float(i % 1000);
  float *d_src, *d_buf, *d_out;
  CK(cudaMalloc(&d_src, n * sizeof(float)));
  CK(cudaMalloc(&d_buf, n * sizeof(float)));
  CK(cudaMalloc(&d_out, n * sizeof(float)));
  CK(cudaMemcpy(d_src, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  long good = run<true>(n, delay, replays, d_src, d_buf, d_out);
  long broken = run<false>(n, delay, replays, d_src, d_buf, d_out);
  bool ok = good == 0 && broken > 0;
  std::printf("%s: real consumer %s, broken consumer %s\n", ok ? "PASS" : "FAIL", good == 0 ? "clean" : "READ EARLY",
              broken > 0 ? "caught (harness has power)" : "NOT caught (harness has no power: raise delay)");
  CK(cudaFree(d_src));
  CK(cudaFree(d_buf));
  CK(cudaFree(d_out));
  return ok ? 0 : 1;
}
