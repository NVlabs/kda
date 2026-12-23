// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// launch_cost.cu: where does the per-launch cost under the ncu clock-lock wrapper come
// from? 200 launches of a spin kernel, eager or as one 200-node graph, timed three ways:
//   ev     : CUDA events around the 200 launches (what a harness sees)
//   ev+blk : same, but the stream first runs a ~50 ms blocker kernel, so host-side launch work can finish before
//            the GPU reaches the first event (only GPU-side cost remains)
//   gpu    : in-kernel %globaltimer, last kernel end - first kernel start (GPU-side period, no events)
// per launch = time / 200; in-kernel duration of one spin kernel reported for reference.
// Build: nvcc -O3 -gencode=arch=compute_103a,code=sm_103a -o launch_cost launch_cost.cu
// Run:   ./launch_cost  (plain), or  ./lock.sh base ./launch_cost  /  ./lock.sh boost ./launch_cost  (fixed SM clock)
// Recorded GB300 output: recorded/launch_cost.out.
#include "micro.cuh"

constexpr int L = 200;
__global__ void spin_ts(unsigned long long* ts, int* ctr, long long cycles) {
  uint64_t t0 = gtimer();
  long long c0 = clock64();
  while (clock64() - c0 < cycles) {
  }
  uint64_t t1 = gtimer();
  if (threadIdx.x == 0) {
    int s = atomicAdd(ctr, 1) % L;
    ts[2 * s] = t0;
    ts[2 * s + 1] = t1;
  }
}
__global__ void blocker(long long cycles) {
  long long c0 = clock64();
  while (clock64() - c0 < cycles) {
  }
}

int main() {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  print_env("launch_cost");
  const double mhz = measure_mhz();
  printf("clock %.0f MHz\n", mhz);
  unsigned long long* d_ts;
  int* d_ctr;
  CK(cudaMalloc(&d_ts, 2 * L * 8));
  CK(cudaMalloc(&d_ctr, 4));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  const long long blk = (long long)(50e-3 * mhz * 1e6);  // ~50 ms
  for (long long cyc : {0LL, 20000LL}) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < L; ++i) spin_ts<<<1, 32, 0, s>>>(d_ts, d_ctr, cyc);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int graph = 0; graph <= 1; ++graph)
      for (int useblk = 0; useblk <= 1; ++useblk) {
        std::vector<double> ev, gpu, dur;
        for (int r = 0; r < 7; ++r) {
          CK(cudaMemset(d_ctr, 0, 4));
          CK(cudaDeviceSynchronize());
          if (useblk) blocker<<<1, 1, 0, s>>>(blk);
          CK(cudaEventRecord(e0, s));
          if (graph) {
            CK(cudaGraphLaunch(ge, s));
          } else {
            for (int i = 0; i < L; ++i) spin_ts<<<1, 32, 0, s>>>(d_ts, d_ctr, cyc);
          }
          CK(cudaEventRecord(e1, s));
          CK(cudaEventSynchronize(e1));
          float ms;
          CK(cudaEventElapsedTime(&ms, e0, e1));
          std::vector<unsigned long long> h(2 * L);
          CK(cudaMemcpy(h.data(), d_ts, 2 * L * 8, cudaMemcpyDeviceToHost));
          unsigned long long a = ~0ull, b = 0;
          double sd = 0;
          for (int i = 0; i < L; ++i) {
            a = std::min(a, h[2 * i]);
            b = std::max(b, h[2 * i + 1]);
            sd += (double)(h[2 * i + 1] - h[2 * i]);
          }
          ev.push_back(ms * 1e3 / L);
          gpu.push_back((double)(b - a) * 1e-3 / L);
          dur.push_back(sd * 1e-3 / L);
        }
        Stat a = stat_of(ev), b = stat_of(gpu), c = stat_of(dur);
        printf("spin %5lld cyc | %-5s %-7s | per launch: events %7.2f us [%.2f-%.2f] | GPU period %7.2f us [%.2f-%.2f] | "
               "in-kernel %.2f us\n",
               cyc, graph ? "graph" : "eager", useblk ? "+blk" : "", a.med, a.lo, a.hi, b.med, b.lo, b.hi, c.med);
      }
    CK(cudaGraphExecDestroy(ge));
  }
  printf("clock %.0f MHz\nerr=%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()));
  return 0;
}
