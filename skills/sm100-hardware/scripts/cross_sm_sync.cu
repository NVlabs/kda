// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cross_sm_sync.cu: flag round trip between two SMs (relaxed vs release/acquire, clock64), a software grid barrier
// (last arrival to last release, %globaltimer), and publish-then-consume chains (flag vs tagged data); one CTA per
// SM forced by 150 KB of dynamic shared memory.
// Kernels whose CTAs wait on other CTAs are launched cooperatively (SKILL.md, contract 3). Inline PTX pins each access measured; in CUDA C++ the relaxed / acquire /
// release accesses are cuda::atomic_ref loads and stores with those orders.
// Build and run: nvcc -gencode=arch=compute_103a,code=sm_103a -O3 -std=c++20 -o cross_sm_sync cross_sm_sync.cu
//                && ./cross_sm_sync
// Recorded GB300 output: recorded/cross_sm_sync.out.
// Fixed after the recorded run: cooperative instead of plain launches (the recorded run was on an idle GPU);
// the timed code is unchanged.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned smid() { unsigned r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }
__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) { unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_relaxed(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void st_release(unsigned* p, unsigned v) { asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_relaxed(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void red_release(unsigned* p, unsigned v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

// ping-pong between block 0 and block `peer`; all other blocks idle. mode 0 relaxed, 1 release/acquire
__global__ void pingpong(unsigned* flag, int n, int peer, int mode, long long* out, unsigned* sm) {
  extern __shared__ char dummy[];
  if (threadIdx.x) return;
  if (blockIdx.x == 0) sm[0] = smid();
  if (blockIdx.x == peer) sm[1] = smid();
  if (blockIdx.x != 0 && blockIdx.x != peer) return;
  const bool me0 = blockIdx.x == 0;
  long long t0 = clock64();
  for (int i = 0; i < n; ++i) {
    const unsigned want = me0 ? 2u * i : 2u * i + 1;
    if (mode == 0) { while (ld_relaxed(flag) != want) {} st_relaxed(flag, want + 1); }
    else { while (ld_acquire(flag) != want) {} st_release(flag, want + 1); }
  }
  long long t1 = clock64();
  if (me0) out[0] = (t1 - t0) / n;
}

// grid barrier: every CTA arrives (after a staggered delay), then waits for all. Records arrive/release times.
__global__ void gbar(unsigned* cnt, int mode, unsigned long long* tarr, unsigned long long* trel, unsigned* sm) {
  extern __shared__ char dummy[];
  if (threadIdx.x) return;
  const unsigned G = gridDim.x;
  sm[blockIdx.x] = smid();
  const unsigned base = ld_relaxed(cnt);  // multiple of G at launch
  const unsigned target = (base / G + 1) * G;
  // stagger: spin for a little to spread arrivals
  unsigned long long t = gtime();
  while (gtime() - t < 2000) {}
  tarr[blockIdx.x] = gtime();
  if (mode == 0) { red_relaxed(cnt, 1); while (ld_relaxed(cnt) < target) {} }
  else { red_release(cnt, 1); while (ld_acquire(cnt) < target) {} }
  trel[blockIdx.x] = gtime();
}

// publish chain: each CTA writes `words` u32 of data then signals; every CTA then waits for all and reads all data.
// mode 0: data st.global (weak) + red.release flag; consumer ld.acquire flag polls then ld.global.cg data.
// mode 1: tagged data: each u32 = (epoch << 16 | value) via st.relaxed; consumer polls data words until tags match.
__global__ void publish(unsigned* cnt, unsigned* data, int words, int mode, unsigned epoch, unsigned long long* tw,
                        unsigned long long* tr, unsigned* sink) {
  extern __shared__ char dummy[];
  const unsigned G = gridDim.x;
  const int tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned base_s;
  if (tid == 0) base_s = ld_relaxed(cnt);
  __syncthreads();
  const unsigned base = base_s, target = (base / G + 1) * G;
  if (tid == 0) { unsigned long long t = gtime(); while (gtime() - t < 2000) {} }
  __syncthreads();
  if (tid == 0) tw[blockIdx.x] = gtime();
  unsigned* mine = data + blockIdx.x * words;
  if (mode == 0) {
    for (int i = tid; i < words; i += nt) mine[i] = blockIdx.x * 7 + i;
    __syncthreads();
    if (tid == 0) red_release(cnt, 1);
    if (tid == 0) { while (ld_acquire(cnt) < target) {} }
    __syncthreads();
    unsigned acc = 0;
    for (int i = tid; i < words * (int)G; i += nt) acc += __ldcg(data + i);
    if (acc == 0xdeadbeef) sink[0] = acc;
  } else {
    for (int i = tid; i < words; i += nt) st_relaxed(mine + i, (epoch << 16) | ((blockIdx.x * 7 + i) & 0xffff));
    unsigned acc = 0;
    for (int i = tid; i < words * (int)G; i += nt) {
      unsigned v;
      do { v = ld_relaxed(data + i); } while ((v >> 16) != epoch);
      acc += v & 0xffff;
    }
    if (acc == 0xdeadbeef) sink[0] = acc;
    __syncthreads();
    if (tid == 0) red_relaxed(cnt, 1);  // keep the counter in step
  }
  __syncthreads();
  if (tid == 0) tr[blockIdx.x] = gtime();
}

// Every CTA of these kernels may wait on another CTA, so launch cooperatively: the driver then guarantees that all
// CTAs are resident or rejects the launch, instead of hanging when other work holds SMs.
template <class... KArgs>
static void launch_coop(void (*k)(KArgs...), int grid, int block, int smem, std::type_identity_t<KArgs>... args) {
  int per_sm = 0, nsm = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, block, smem));
  CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  if (grid > per_sm * nsm) { printf("grid %d cannot be co-resident (%d per SM)\n", grid, per_sm); exit(1); }
  void* params[] = {(void*)&args...};
  CK(cudaLaunchCooperativeKernel((void*)k, dim3(grid), dim3(block), params, (size_t)smem, 0));
}

int main() {
  int nsm; CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
  const int SMEM = 150 * 1024;  // force 1 CTA per SM
  CK(cudaFuncSetAttribute(pingpong, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  CK(cudaFuncSetAttribute(gbar, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  CK(cudaFuncSetAttribute(publish, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  unsigned *flag, *sm, *cnt, *data, *sink; long long* out; unsigned long long *ta, *tr;
  CK(cudaMalloc(&flag, 4096)); CK(cudaMalloc(&sm, 4096)); CK(cudaMalloc(&cnt, 4096)); CK(cudaMalloc(&out, 64));
  CK(cudaMalloc(&ta, 8 * 1024)); CK(cudaMalloc(&tr, 8 * 1024)); CK(cudaMalloc(&sink, 64));
  CK(cudaMalloc(&data, 64 << 20)); CK(cudaMemset(data, 0, 64 << 20));
  // ---- ping-pong
  for (int mode = 0; mode < 2; ++mode) {
    for (int peer : {1, 2, 8, 40, 76, 77, 100, 151}) {
      if (peer >= nsm) continue;
      CK(cudaMemset(flag, 0, 4));
      launch_coop(pingpong, nsm, 32, SMEM, flag, 2000, peer, mode, out, sm);
      CK(cudaDeviceSynchronize());
      long long r; unsigned s[2];
      CK(cudaMemcpy(&r, out, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s, sm, 8, cudaMemcpyDeviceToHost));
      printf("pingpong %s peer blk %3d (sm %3u <-> sm %3u): %lld clk round trip\n", mode ? "rel/acq" : "relaxed", peer, s[0], s[1], r);
    }
  }
  // ---- grid barrier
  for (int G : {132, nsm}) {
    for (int mode = 0; mode < 2; ++mode) {
      CK(cudaMemset(cnt, 0, 4));
      std::vector<double> lat;
      for (int it = 0; it < 20; ++it) {
        launch_coop(gbar, G, 32, SMEM, cnt, mode, ta, tr, sm);
        CK(cudaDeviceSynchronize());
        std::vector<unsigned long long> a(G), r(G);
        CK(cudaMemcpy(a.data(), ta, 8 * G, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r.data(), tr, 8 * G, cudaMemcpyDeviceToHost));
        unsigned long long amax = *std::max_element(a.begin(), a.end());
        unsigned long long rmax = *std::max_element(r.begin(), r.end());
        unsigned long long rmin = *std::min_element(r.begin(), r.end());
        if (it >= 2) lat.push_back((double)(rmax - amax));
        if (it == 19) printf("gbar G=%d %s: last arrive -> first release %lld ns, -> last release %lld ns\n", G, mode ? "rel/acq" : "relaxed", (long long)(rmin - amax), (long long)(rmax - amax));
      }
      std::sort(lat.begin(), lat.end());
      printf("gbar G=%d %s: median last-arrive -> last-release %.0f ns (min %.0f)\n", G, mode ? "rel/acq" : "relaxed", lat[lat.size() / 2], lat[0]);
    }
  }
  // ---- publish chains
  for (int G : {132, nsm}) {
    for (int words : {64, 512, 2048}) {
      for (int mode = 0; mode < 2; ++mode) {
        CK(cudaMemset(cnt, 0, 4)); CK(cudaMemset(data, 0, 64 << 20));
        std::vector<double> lat;
        for (int it = 0; it < 20; ++it) {
          launch_coop(publish, G, 256, SMEM, cnt, data, words, mode, (unsigned)(it + 1), ta, tr, sink);
          CK(cudaDeviceSynchronize());
          std::vector<unsigned long long> a(G), r(G);
          CK(cudaMemcpy(a.data(), ta, 8 * G, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(r.data(), tr, 8 * G, cudaMemcpyDeviceToHost));
          unsigned long long amax = *std::max_element(a.begin(), a.end());
          unsigned long long rmax = *std::max_element(r.begin(), r.end());
          if (it >= 2) lat.push_back((double)(rmax - amax));
        }
        std::sort(lat.begin(), lat.end());
        printf("publish G=%d words/CTA %5d (%6.1f KB total) %s: median last-write-start -> last-done %.0f ns (min %.0f)\n", G, words,
               G * words * 4 / 1024.0, mode ? "tagged " : "flag   ", lat[lat.size() / 2], lat[0]);
      }
    }
  }
  return 0;
}
