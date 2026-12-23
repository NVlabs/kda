// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// layout_probe.cu: hardware data layouts on Blackwell. Every layout is checked against a host reference before any
// timing; a configuration whose check fails is reported and not timed. One CTA (or one 2-CTA cluster) on the GPU.
//   mma  : tcgen05.mma kind::f16 (BF16 in, F32 accumulate, M = 128, cta_group::1), A and B in shared memory in each
//          canonical layout: K-major or MN-major x {no swizzle (8-row x 16-B core matrices), 32B, 64B, 128B
//          swizzle}. Check: D = A B^T exactly (K = 64 in 4 MMAs, small integers) with each operand alone in the
//          layout (the other in the K-major 128B reference), then both; if the first assignment of the two
//          descriptor strides (LBO, SBO) fails, the swapped one is tried. Control: swapping the descriptors of K steps
//          0 and 1 of A alone must fail.
//          Time: cycles per MMA, slope from 64 to 320 queued MMAs (elect.sync issue), N = 64 / 128 / 256.
//   tmem : where the accumulator lands in tensor memory for M = 64 and 128 (cta_group::1) and M = 128 and 256
//          (cta_group::2, both CTAs; M = 128 also at N = 64 and 128): with D[m][n] = 512 m + n, every lane and column
//          of each CTA is read back; PASS when every element is found exactly once.
//   ld   : tcgen05.ld shapes 32x32b.x64, 16x64b.x64, 16x128b.x32, 16x256b.x16, 16x32bx2.x64 (64 registers each):
//          which (row, column) each thread's registers hold, checked against a formula for every thread and register
//          of all 4 warps (16-lane shapes at lane offsets 0 and 16), and cycles for 4 warps to read a 128 x 256 F32
//          accumulator (each shape: load, wait::ld, per instruction; slowest warp per repetition).
//   epi  : staging a 128 x 256 tile of 16-bit values from tcgen05.ld 32x32b registers (thread = row) into shared
//          memory with 16-B stores: row-major (512-B rows), row-major padded to 528 B, and four 128B-swizzled blocks
//          of 64 columns (16-B chunk index XOR row % 8), with st.shared.v4 (STS.128). Cycles per warp for its 1,024
//          stores; the host checks every value's place in a dump of shared memory; then a TMA store of the swizzled
//          blocks (tensor map SWIZZLE_128B, 128 B x 128-row boxes) and of the row-major tile (SWIZZLE_NONE, one
//          512 B x 128-row box), each checked in global memory.
// Usage: ./layout_probe [mma|tmem|tmem16|ld|epi|all]   (tmem16: M = 64 with the accumulator at lane 16; run alone)
// The first kernel is clocklock_trigger, for lock.sh.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -o layout_probe layout_probe.cu
// Recorded GB300 output: recorded/layout_probe.out.
#include <cuda.h>
#include <cstring>
#include <string>
#include "micro.cuh"

constexpr int kReps = 9;
static int g_fail = 0;  // any failed check: no timing printed for it, and the program exits 1
constexpr int kQ1 = 64, kQ2 = 320;
constexpr int kK = 64;  // K elements of A and B (4 MMA steps of 16)

// ---------------- shared-memory matrix descriptor (sm_100 form) ----------------
// start address / 16 (bits 0-13), LBO / 16 (16-29), SBO / 16 (32-45), version 1 (bit 46), layout type (61-63):
// 0 no swizzle, 6 32B, 4 64B, 2 128B swizzle.
static const char* kSwzName[4] = {"none", "32B", "64B", "128B"};
__host__ __device__ inline uint64_t sdesc(uint32_t saddr, uint32_t lbo, uint32_t sbo, int swz) {
  const uint64_t type = swz == 0 ? 0 : swz == 1 ? 6 : swz == 2 ? 4 : 2;
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | (1ull << 46) | (type << 61);
}

// A canonical layout of an R x K (K = 64) BF16 operand: rows are the M (or N) index r, columns the K index k.
// K-major: k is contiguous. no swizzle: 8-row x 16-B core matrices, rows 16 B apart, next K chunk at `kstride`,
// next 8-row group at `rstride`. Swizzled (width W = 32, 64, 128 B): 8 rows of W bytes form an atom, rows W apart;
// next 8-row group at 8W; K beyond W bytes continues in another region (R W bytes on).
// MN-major: r is contiguous. no swizzle: core matrices of 8 K rows x 16 B (8 r values); next r group at `rstride`,
// next 8-k group at `kstride`. Swizzled: atoms of 8 K rows x W bytes (W / 2 r values); next 8-k group at 8W
// (`kstride`), next block of W / 2 r values at `rstride`.
// The byte offset before swizzling; the swizzle XORs bits [4, 4 + s) with bits [7, 7 + s) (s = 1, 2, 3 for 32B, 64B,
// 128B), applied to offsets from a 1,024-B aligned base.
struct Lay {
  int mn;   // 0 K-major, 1 MN-major
  int swz;  // 0 none, 1 32B, 2 64B, 3 128B
  int R;    // rows (M or N extent)
  uint32_t rstride, kstride;  // see above
};
static inline uint32_t width(int swz) { return 16u << swz; }
static Lay make_lay(int mn, int swz, int R) {
  Lay L{mn, swz, R, 0, 0};
  const uint32_t W = width(swz);
  if (!mn) {
    if (!swz) { L.kstride = 128; L.rstride = (kK / 8) * 128; }
    else { L.rstride = 8 * W; L.kstride = R * W; }  // kstride: next K region
  } else {
    if (!swz) { L.kstride = 128; L.rstride = (kK / 8) * 128; }
    else { L.kstride = 8 * W; L.rstride = (kK / 8) * 8 * W; }
  }
  return L;
}
static uint32_t lay_off(const Lay& L, int r, int k) {
  const uint32_t W = width(L.swz);
  uint32_t o;
  if (!L.mn) {
    if (!L.swz) o = (r / 8) * L.rstride + (k / 8) * L.kstride + (r % 8) * 16 + (k % 8) * 2;
    else {
      const int per = W / 2;  // K elements per row of an atom
      o = (k / per) * L.kstride + (r / 8) * L.rstride + (r % 8) * W + (k % per) * 2;
    }
  } else {
    if (!L.swz) o = (r / 8) * L.rstride + (k / 8) * L.kstride + (k % 8) * 16 + (r % 8) * 2;
    else {
      const int per = W / 2;  // r values per row of an atom
      o = (r / per) * L.rstride + (k / 8) * L.kstride + (k % 8) * W + (r % per) * 2;
    }
  }
  if (L.swz) o ^= ((o >> 7) & ((1u << L.swz) - 1)) << 4;
  return o;
}
static uint32_t lay_bytes(const Lay& L) { return (uint32_t)L.R * kK * 2; }
// Descriptor for MMA step s (K elements 16 s .. 16 s + 15). `swap` exchanges which stride goes to LBO and SBO.
static uint64_t lay_desc(const Lay& L, uint32_t base, int s, bool swap) {
  const uint32_t W = width(L.swz);
  const int k0 = 16 * s;
  uint32_t start, lbo, sbo;
  if (!L.mn) {
    if (!L.swz) { start = base + (k0 / 8) * L.kstride; lbo = L.kstride; sbo = L.rstride; }
    else { const int per = W / 2; start = base + (k0 / per) * L.kstride + (k0 % per) * 2; lbo = 16; sbo = L.rstride; }
  } else {
    start = base + (k0 / 8) * L.kstride;
    if (!L.swz) { lbo = L.kstride; sbo = L.rstride; }
    else { lbo = L.rstride; sbo = L.kstride; }
  }
  if (swap) std::swap(lbo, sbo);
  return sdesc(start, lbo, sbo, L.swz);
}

struct MmaParams {
  const uint8_t* a_img;
  const uint8_t* b_img;
  uint32_t a_bytes, b_bytes;  // B image at smem offset 32 KB
  uint64_t ad[4], bd[4];      // descriptors relative to smem offset 0 (added to the real base in the kernel)
  uint32_t idesc;
  int N, mode;  // mode 0: check (D to d_out), 1: time
  float* d_out;
  long long* t_out;  // [2 * kReps]: Q1, Q2 spans
};

__global__ void __launch_bounds__(128, 1) k_mma(const __grid_constant__ MmaParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (threadIdx.x == 0 && (smem_u32(sm) & 1023)) __trap();  // swizzled layouts need a 1,024-B aligned base
  __shared__ uint64_t bar;
  __shared__ uint32_t tsh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (uint32_t i = threadIdx.x * 16; i < p.a_bytes; i += blockDim.x * 16)
    *(uint4*)(sm + i) = *(const uint4*)(p.a_img + i);
  for (uint32_t i = threadIdx.x * 16; i < p.b_bytes; i += blockDim.x * 16)
    *(uint4*)(sm + 32768 + i) = *(const uint4*)(p.b_img + i);
  fence_proxy_async_smem();  // generic writes before the tensor core reads them
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
  }
  if (warp == 0) {
    tmem_alloc(&tsh, 512);
    tmem_relinquish();
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  const uint32_t sbase = smem_u32(sm) >> 4;  // descriptors carry address / 16 in bits 0-13
  if (warp == 0) {
    uint64_t ad[4], bd[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      ad[s] = p.ad[s] + sbase;
      bd[s] = p.bd[s] + sbase;
    }
    uint32_t ph = 0;
    auto wait = [&]() {
      mbar_wait(&bar, ph);
      ph ^= 1;
    };
    auto commit = [&]() {
      if (elect_one()) mma_commit(&bar);
      __syncwarp();
    };
    if (p.mode == 0) {
      if (elect_one()) {
#pragma unroll
        for (int s = 0; s < 4; ++s) mma_ss(tbase, ad[s], bd[s], p.idesc, s > 0 ? 1u : 0u);
      }
      __syncwarp();
      commit();
      wait();
    } else {
      auto issue_q = [&](int q) {
#pragma unroll 1
        for (int i = 0; i < q; i += 4) {
          if (elect_one()) {
#pragma unroll
            for (int s = 0; s < 4; ++s) mma_ss(tbase, ad[s], bd[s], p.idesc, 1u);
          }
          __syncwarp();
        }
      };
      if (elect_one()) mma_ss(tbase, ad[0], bd[0], p.idesc, 0u);
      __syncwarp();
      issue_q(64);
      commit();
      wait();
#pragma unroll 1
      for (int r = 0; r < kReps; ++r) {
        long long t0 = clock64();
        issue_q(kQ1);
        commit();
        wait();
        long long t1 = clock64();
        issue_q(kQ2);
        commit();
        wait();
        long long t2 = clock64();
        if (lane == 0) {
          p.t_out[r] = t1 - t0;
          p.t_out[kReps + r] = t2 - t1;
        }
      }
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (p.mode == 0) {
    const int row = 32 * warp + lane;
    for (int c = 0; c < p.N; c += 32) {
      uint32_t r[32];
      tmem_ld32(tbase + ((uint32_t)(32 * warp) << 16) + c, r);
      tmem_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; ++i) p.d_out[(size_t)row * p.N + c + i] = __uint_as_float(r[i]);
    }
  }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 512);
}

static uint16_t bf16_of_int(int v) {  // small integers are exact in BF16
  float f = (float)v;
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint16_t)(u >> 16);
}

static void part_mma() {
  printf("## mma: tcgen05.mma kind::f16, M = 128, A and B in shared memory, K = 64 (4 MMAs) checked, N = 64/128/256\n");
  const int Ns[3] = {64, 128, 256};
  // operands: small integers, D exact in F32
  std::vector<int> A(128 * kK), B(256 * kK);
  uint32_t x = 12345;
  auto rnd = [&]() { x = x * 1664525u + 1013904223u; return (int)((x >> 24) % 5) - 2; };
  for (auto& v : A) v = rnd();
  for (auto& v : B) v = rnd();
  uint8_t *a_d, *b_d;
  float* d_d;
  long long* t_d;
  CK(cudaMalloc(&a_d, 65536));
  CK(cudaMalloc(&b_d, 65536));
  CK(cudaMalloc(&d_d, 128 * 256 * 4));
  CK(cudaMalloc(&t_d, 2 * kReps * 8));
  const int smem = 32768 + 65536 + 1024;
  CK(cudaFuncSetAttribute(k_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  // Each layout is checked one operand at a time: the other operand sits in the reference layout (K-major, 128B
  // swizzle, verified by mma_cost.cu), so a K-order or transpose mistake in one operand cannot cancel. A control
  // swaps the descriptors of K steps 0 and 1 of A alone; it must fail.
  auto image = [&](const Lay& L, const std::vector<int>& X, int rows) {
    std::vector<uint8_t> img(lay_bytes(L), 0);
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < kK; ++k) *(uint16_t*)&img[lay_off(L, r, k)] = bf16_of_int(X[r * kK + k]);
    return img;
  };
  auto check = [&](const Lay& La, const std::vector<uint8_t>& ai, int a_swap, const Lay& Lb,
                   const std::vector<uint8_t>& bi, int b_swap, int N, bool control) {
    MmaParams p{};
    CK(cudaMemcpy(a_d, ai.data(), ai.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b_d, bi.data(), bi.size(), cudaMemcpyHostToDevice));
    p.a_img = a_d;
    p.b_img = b_d;
    p.a_bytes = ai.size();
    p.b_bytes = bi.size();
    p.idesc = make_idesc_bf16(128, N) | ((uint32_t)La.mn << 15) | ((uint32_t)Lb.mn << 16);
    p.N = N;
    p.d_out = d_d;
    p.t_out = t_d;
    for (int s = 0; s < 4; ++s) {
      const int sa = control && s < 2 ? 1 - s : s;
      p.ad[s] = lay_desc(La, 0, sa, a_swap);
      p.bd[s] = lay_desc(Lb, 32768, s, b_swap);
    }
    p.mode = 0;
    CK(cudaMemset(d_d, 0, 128 * 256 * 4));
    k_mma<<<1, 128, smem>>>(p);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> D(128 * N);
    CK(cudaMemcpy(D.data(), d_d, D.size() * 4, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (int m = 0; m < 128; ++m)
      for (int n = 0; n < N; ++n) {
        int ref = 0;
        for (int k = 0; k < kK; ++k) ref += A[m * kK + k] * B[n * kK + k];
        bad += D[m * N + n] != (float)ref;
      }
    return std::make_pair(bad, p);
  };
  for (int mn = 0; mn < 2; ++mn)
    for (int swz = 0; swz < 4; ++swz)
      for (int N : Ns) {
        const Lay La = make_lay(mn, swz, 128), Lb = make_lay(mn, swz, N);
        const Lay Ra = make_lay(0, 3, 128), Rb = make_lay(0, 3, N);
        const auto ai = image(La, A, 128), bi = image(Lb, B, N), ar = image(Ra, A, 128), br = image(Rb, B, N);
        int a_swap = -1, b_swap = -1;
        for (int sw = 0; sw < 2 && a_swap < 0; ++sw)
          if (check(La, ai, sw, Rb, br, 0, N, false).first == 0) a_swap = sw;
        for (int sw = 0; sw < 2 && b_swap < 0; ++sw)
          if (check(Ra, ar, 0, Lb, bi, sw, N, false).first == 0) b_swap = sw;
        const long long ctrl = a_swap < 0 ? 0 : check(La, ai, a_swap, Rb, br, 0, N, true).first;
        const char* major = mn ? "MN" : "K";
        if (a_swap < 0 || b_swap < 0 || ctrl == 0) {
          g_fail = 1;
          printf("C layout=%s-major/%s N=%d check=FAIL (A %s, B %s, control %s)\n", major, kSwzName[swz], N,
                 a_swap < 0 ? "wrong" : "right", b_swap < 0 ? "wrong" : "right", ctrl ? "caught" : "MISSED");
          continue;
        }
        const uint64_t d0 = lay_desc(La, 0, 0, a_swap);
        const unsigned lbo = (unsigned)((d0 >> 16) & 0x3FFF) * 16, sbo = (unsigned)((d0 >> 32) & 0x3FFF) * 16;
        auto both = check(La, ai, a_swap, Lb, bi, b_swap, N, false);  // A and B in the layout, then timed
        if (both.first) {
          g_fail = 1;
          printf("C layout=%s-major/%s N=%d check=FAIL (both operands in the layout)\n", major, kSwzName[swz], N);
          continue;
        }
        MmaParams p = both.second;
        p.mode = 1;
        k_mma<<<1, 128, smem>>>(p);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        long long t[2 * kReps];
        CK(cudaMemcpy(t, t_d, sizeof(t), cudaMemcpyDeviceToHost));
        std::vector<double> q1(t, t + kReps), q2(t + kReps, t + 2 * kReps);
        const double cyc = (stat_of(q2).med - stat_of(q1).med) / (kQ2 - kQ1);
        printf("C layout=%s-major/%s N=%d check=PASS (A alone, B alone, both; K-step control caught %lld) LBO=%u "
               "SBO=%u cycles_per_mma=%.2f\n",
               major, kSwzName[swz], N, ctrl, lbo, sbo, cyc);
        fflush(stdout);
      }
}

// ---------------- tensor-memory accumulator layout (tmem) and tcgen05.ld shapes (ld) ----------------
// D[m][n] = 512 m + n from one K = 16 MMA: A[m][k] = bit k of m (k < 8), 1 (k = 8);
// B[n][k] = 2^(k + 9) (k < 8), n (k = 8).
// tcgen05.ld wrappers, 64 registers each (16x32bx2: second half 64 columns on).
#define LD64_OUT(i) "=r"(r[i]), "=r"(r[i + 1]), "=r"(r[i + 2]), "=r"(r[i + 3])
DEVI void ld_32x32b_x64(uint32_t taddr, uint32_t (&r)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, [%64];"
               : LD64_OUT(0), LD64_OUT(4), LD64_OUT(8), LD64_OUT(12), LD64_OUT(16), LD64_OUT(20),
                 LD64_OUT(24), LD64_OUT(28), LD64_OUT(32), LD64_OUT(36), LD64_OUT(40), LD64_OUT(44),
                 LD64_OUT(48), LD64_OUT(52), LD64_OUT(56), LD64_OUT(60)
               : "r"(taddr)
               : "memory");
}
DEVI void ld_16x64b_x64(uint32_t taddr, uint32_t (&r)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.16x64b.x64.b32 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, [%64];"
               : LD64_OUT(0), LD64_OUT(4), LD64_OUT(8), LD64_OUT(12), LD64_OUT(16), LD64_OUT(20),
                 LD64_OUT(24), LD64_OUT(28), LD64_OUT(32), LD64_OUT(36), LD64_OUT(40), LD64_OUT(44),
                 LD64_OUT(48), LD64_OUT(52), LD64_OUT(56), LD64_OUT(60)
               : "r"(taddr)
               : "memory");
}
DEVI void ld_16x128b_x32(uint32_t taddr, uint32_t (&r)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.16x128b.x32.b32 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, [%64];"
               : LD64_OUT(0), LD64_OUT(4), LD64_OUT(8), LD64_OUT(12), LD64_OUT(16), LD64_OUT(20),
                 LD64_OUT(24), LD64_OUT(28), LD64_OUT(32), LD64_OUT(36), LD64_OUT(40), LD64_OUT(44),
                 LD64_OUT(48), LD64_OUT(52), LD64_OUT(56), LD64_OUT(60)
               : "r"(taddr)
               : "memory");
}
DEVI void ld_16x256b_x16(uint32_t taddr, uint32_t (&r)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x16.b32 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, [%64];"
               : LD64_OUT(0), LD64_OUT(4), LD64_OUT(8), LD64_OUT(12), LD64_OUT(16), LD64_OUT(20),
                 LD64_OUT(24), LD64_OUT(28), LD64_OUT(32), LD64_OUT(36), LD64_OUT(40), LD64_OUT(44),
                 LD64_OUT(48), LD64_OUT(52), LD64_OUT(56), LD64_OUT(60)
               : "r"(taddr)
               : "memory");
}
DEVI void ld_16x32bx2_x64(uint32_t taddr, uint32_t (&r)[64]) {
  asm volatile("tcgen05.ld.sync.aligned.16x32bx2.x64.b32 {"
               "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
               "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
               "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
               "}, [%64], 64;"
               : LD64_OUT(0), LD64_OUT(4), LD64_OUT(8), LD64_OUT(12), LD64_OUT(16), LD64_OUT(20),
                 LD64_OUT(24), LD64_OUT(28), LD64_OUT(32), LD64_OUT(36), LD64_OUT(40), LD64_OUT(44),
                 LD64_OUT(48), LD64_OUT(52), LD64_OUT(56), LD64_OUT(60)
               : "r"(taddr)
               : "memory");
}
#undef LD64_OUT

DEVI void tmem_st32x8(uint32_t taddr, uint32_t v) {
  uint32_t r[8] = {v, v, v, v, v, v, v, v};
  tmem_st8(taddr, r);
}

struct TmParams {
  const uint8_t* a_img;  // per CTA: [rank][bytes]
  const uint8_t* b_img;
  uint32_t a_bytes, b_bytes;
  uint64_t ad, bd;  // relative descriptors (A at 0, B at 32 KB)
  uint32_t idesc;
  int N, mode;  // mode 0: dump every lane x column; 1: ld-shape map; 2: ld-shape timing
  uint32_t d_lane;  // the accumulator's first lane (0, or 16 for M = 64)
  uint32_t* out;
  long long* t_out;
};

template <bool CG2>
__global__ void __launch_bounds__(128, 1) k_tmem(const __grid_constant__ TmParams p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (threadIdx.x == 0 && (smem_u32(sm) & 1023)) __trap();  // swizzled layouts need a 1,024-B aligned base
  __shared__ uint64_t bar;
  __shared__ uint32_t tsh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t rank = CG2 ? cluster_ctarank() : 0;
  for (uint32_t i = threadIdx.x * 16; i < p.a_bytes; i += blockDim.x * 16)
    *(uint4*)(sm + i) = *(const uint4*)(p.a_img + rank * p.a_bytes + i);
  for (uint32_t i = threadIdx.x * 16; i < p.b_bytes; i += blockDim.x * 16)
    *(uint4*)(sm + 32768 + i) = *(const uint4*)(p.b_img + rank * p.b_bytes + i);
  fence_proxy_async_smem();
  if (threadIdx.x == 0) {
    mbar_init(&bar, 1);
    fence_barrier_init();
  }
  if (warp == 0) {
    if (CG2) { tmem_alloc_2cta(&tsh, 512); tmem_relinquish_2cta(); }
    else { tmem_alloc(&tsh, 512); tmem_relinquish(); }
  }
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh;
  const uint32_t lanes = (uint32_t)(32 * warp) << 16;
  for (int c = 0; c < p.N; c += 8) tmem_st32x8(tbase + lanes + c, 0xFFFFFFFFu);  // sentinel
  tmem_st_wait();
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();
  const uint32_t sbase = smem_u32(sm) >> 4;
  if (warp == 0 && rank == 0) {
    if (elect_one()) {
      const uint32_t d = tbase + (p.d_lane << 16);
      if (CG2) mma_ss_2cta(d, p.ad + sbase, p.bd + sbase, p.idesc, 0u);
      else mma_ss(d, p.ad + sbase, p.bd + sbase, p.idesc, 0u);
      if (CG2) mma_commit_2cta(&bar, 3);
      else mma_commit(&bar);
    }
    __syncwarp();
  }
  if (warp == 0) mbar_wait(&bar, 0);
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();
  if (p.mode == 0) {  // every lane, every column
    const int row = 32 * warp + lane;
    for (int c = 0; c < p.N; c += 32) {
      uint32_t r[32];
      tmem_ld32(tbase + lanes + c, r);
      tmem_ld_wait();
#pragma unroll
      for (int i = 0; i < 32; ++i) p.out[((size_t)rank * 128 + row) * p.N + c + i] = r[i];
    }
  } else if (p.mode == 1) {  // each shape once at this warp's first lane, column 0: 64 registers per thread
    uint32_t r[64];
    uint32_t* o = p.out + ((size_t)warp * 32 + lane) * 64;
    const size_t stride = 128 * 64;
    ld_32x32b_x64(tbase + lanes, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[i] = r[i];
    ld_16x64b_x64(tbase + lanes, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[stride + i] = r[i];
    ld_16x128b_x32(tbase + lanes, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[2 * stride + i] = r[i];
    ld_16x256b_x16(tbase + lanes, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[3 * stride + i] = r[i];
    ld_16x32bx2_x64(tbase + lanes, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[4 * stride + i] = r[i];
    const uint32_t l16 = lanes + (16u << 16);  // the 16-lane shapes at lane offset 16
    ld_16x64b_x64(tbase + l16, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[5 * stride + i] = r[i];
    ld_16x128b_x32(tbase + l16, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[6 * stride + i] = r[i];
    ld_16x256b_x16(tbase + l16, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[7 * stride + i] = r[i];
    ld_16x32bx2_x64(tbase + l16, r); tmem_ld_wait();
    for (int i = 0; i < 64; ++i) o[8 * stride + i] = r[i];
  } else {  // each shape reads this warp's 32 lanes x 256 columns, 4 instructions, each waited for
    uint32_t acc = 0, r[64];
    for (int shape = 0; shape < 5; ++shape)
      for (int rep = 0; rep < kReps; ++rep) {
        __syncthreads();
        long long t0 = clock64();
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
          if (shape == 0) ld_32x32b_x64(tbase + lanes + 64 * j, r);
          else {
            const uint32_t a = tbase + lanes + ((uint32_t)(16 * (j & 1)) << 16) + 128 * (j >> 1);
            if (shape == 1) ld_16x64b_x64(a, r);
            else if (shape == 2) ld_16x128b_x32(a, r);
            else if (shape == 3) ld_16x256b_x16(a, r);
            else ld_16x32bx2_x64(a, r);
          }
          tmem_ld_wait();
          acc ^= r[0] ^ r[63];  // keeps the loads' results; the loads themselves are volatile
        }
        long long t1 = clock64();
        __syncthreads();
        if (lane == 0) p.t_out[(shape * kReps + rep) * 4 + warp] = t1 - t0;
      }
    if (acc == 0x9e3779b9u) p.out[0] = acc;
  }
  tc_fence_before();
  if (CG2) cluster_sync(); else __syncthreads();
  tc_fence_after();
  if (warp == 0) {
    if (CG2) tmem_dealloc_2cta(tbase, 512);
    else tmem_dealloc(tbase, 512);
  }
}

// Images of the encoded operands for one MMA (K = 16): K-major, 128B swizzle, `rows` rows per CTA.
static void encoded_images(int M, int N, bool cg2, std::vector<uint8_t>& ai, std::vector<uint8_t>& bi,
                           uint32_t& ab, uint32_t& bb) {
  const int ncta = cg2 ? 2 : 1, ma = M / ncta, nb = N / ncta;
  Lay La = make_lay(0, 3, ma), Lb = make_lay(0, 3, nb);
  ab = lay_bytes(La);
  bb = lay_bytes(Lb);
  ai.assign((size_t)ab * ncta, 0);
  bi.assign((size_t)bb * ncta, 0);
  for (int c = 0; c < ncta; ++c) {
    for (int r = 0; r < ma; ++r) {
      const int m = c * ma + r;
      for (int k = 0; k < 9; ++k)
        *(uint16_t*)&ai[(size_t)c * ab + lay_off(La, r, k)] = bf16_of_int(k < 8 ? (m >> k) & 1 : 1);
    }
    for (int r = 0; r < nb; ++r) {
      const int n = c * nb + r;
      for (int k = 0; k < 9; ++k)
        *(uint16_t*)&bi[(size_t)c * bb + lay_off(Lb, r, k)] = bf16_of_int(k < 8 ? (1 << (k + 9)) : n);
    }
  }
}

template <bool CG2>
static void launch_tmem(const TmParams& p) {
  auto kern = k_tmem<CG2>;
  const int smem = 32768 + 65536 + 1024;
  CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3(CG2 ? 2 : 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = smem;
  if (CG2) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
  }
  CK(cudaLaunchKernelEx(&cfg, kern, p));
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}

static bool decode(uint32_t v, int& m, int& n) {
  if (v == 0xFFFFFFFFu) return false;
  float f;
  memcpy(&f, &v, 4);
  if (!(f >= 0.f && f < 16777216.f)) return false;  // NaN and out-of-range values first: the cast is undefined
  const int x = (int)f;
  if ((float)x != f || x < 0) return false;
  m = x >> 9;
  n = x & 511;
  return true;
}

static void part_tmem(bool lane16) {
  printf("## tmem: accumulator placement, D[m][n] = 512 m + n; per CTA, runs of lanes with their rows and columns\n");
  struct Cfg { int M, N; bool cg2; uint32_t d_lane; };
  std::vector<Cfg> cfgs = {{64, 256, false, 0}, {128, 256, false, 0}, {128, 64, true, 0}, {128, 128, true, 0},
                           {128, 256, true, 0}, {256, 256, true, 0}};
  if (lane16) cfgs = {{64, 256, false, 16}};
  uint8_t *a_d, *b_d;
  uint32_t* o_d;
  CK(cudaMalloc(&a_d, 65536));
  CK(cudaMalloc(&b_d, 131072));
  CK(cudaMalloc(&o_d, 2 * 128 * 256 * 4));
  for (const Cfg& c : cfgs) {
    std::vector<uint8_t> ai, bi;
    TmParams p{};
    encoded_images(c.M, c.N, c.cg2, ai, bi, p.a_bytes, p.b_bytes);
    CK(cudaMemcpy(a_d, ai.data(), ai.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b_d, bi.data(), bi.size(), cudaMemcpyHostToDevice));
    p.a_img = a_d;
    p.b_img = b_d;
    p.ad = sdesc(0, 16, 1024, 3);
    p.bd = sdesc(32768, 16, 1024, 3);
    p.idesc = make_idesc_bf16(c.M, c.N);
    p.N = c.N;
    p.mode = 0;
    p.d_lane = c.d_lane;
    p.out = o_d;
    CK(cudaMemset(o_d, 0, 2 * 128 * 256 * 4));
    if (c.cg2) launch_tmem<true>(p); else launch_tmem<false>(p);
    const int ncta = c.cg2 ? 2 : 1;
    std::vector<uint32_t> h((size_t)ncta * 128 * c.N);
    CK(cudaMemcpy(h.data(), o_d, h.size() * 4, cudaMemcpyDeviceToHost));
    printf("T M=%d N=%d cta_group::%d, accumulator at lane %u\n", c.M, c.N, c.cg2 ? 2 : 1, c.d_lane);
    std::vector<int> seen((size_t)c.M * c.N, 0);
    long long junk = 0;
    for (int cta = 0; cta < ncta; ++cta) {
      // per lane: row held (all columns of a lane hold one row?), first n, columns holding data, n = col + n0?
      int run_l0 = -1, run_m0 = 0, run_nc = 0, run_n0 = 0, run_lin = 1;
      auto flush = [&](int l_end) {
        if (run_l0 < 0) return;
        printf("T   cta %d lanes %3d-%3d: rows %3d-%3d, %3d columns each, column c holds n = %s%d\n", cta, run_l0,
               l_end, run_m0, run_m0 + (l_end - run_l0), run_nc, run_lin ? "c + " : "(irregular) first ", run_n0);
        run_l0 = -1;
      };
      for (int l = 0; l < 128; ++l) {
        int m0 = -1, nc = 0, n0 = 0, lin = 1, mrow = 1;
        for (int col = 0; col < c.N; ++col) {
          int m, n;
          const uint32_t v = h[((size_t)cta * 128 + l) * c.N + col];
          if (!decode(v, m, n)) { if (v != 0xFFFFFFFFu) ++junk; continue; }
          if (m >= c.M || n >= c.N) { ++junk; continue; }
          ++seen[(size_t)m * c.N + n];
          if (m0 < 0) { m0 = m; n0 = n - col; }
          else { mrow &= (m == m0); lin &= (n - col == n0); }
          ++nc;
        }
        if (m0 < 0 || !mrow) {
          flush(l - 1);
          if (m0 >= 0) printf("T   cta %d lane %d holds several rows\n", cta, l);
          continue;
        }
        if (run_l0 >= 0 && m0 == run_m0 + (l - run_l0) && nc == run_nc && n0 == run_n0 && lin == run_lin) continue;
        flush(l - 1);
        run_l0 = l; run_m0 = m0; run_nc = nc; run_n0 = n0; run_lin = lin;
      }
      flush(127);
    }
    long long once = 0, more = 0;
    for (int v : seen) { once += v == 1; more += v > 1; }
    const bool ok = once == (long long)c.M * c.N && more == 0 && junk == 0;
    if (!ok) g_fail = 1;
    printf("T   elements found once %lld of %d, more than once %lld, undecodable words %lld: check=%s\n", once,
           c.M * c.N, more, junk, ok ? "PASS" : "FAIL");
  }
}

static void part_ld() {
  printf("## ld: tcgen05.ld shapes on M = 128, N = 256 (D[m][n] = 512 m + n), 4 warps, column 0\n");
  const char* names[5] = {"32x32b.x64", "16x64b.x64", "16x128b.x32", "16x256b.x16", "16x32bx2.x64 (split-off 64)"};
  uint8_t *a_d, *b_d;
  uint32_t* o_d;
  long long* t_d;
  CK(cudaMalloc(&a_d, 65536));
  CK(cudaMalloc(&b_d, 131072));
  CK(cudaMalloc(&o_d, 9 * 128 * 64 * 4));
  CK(cudaMalloc(&t_d, 5 * kReps * 4 * 8));
  std::vector<uint8_t> ai, bi;
  TmParams p{};
  encoded_images(128, 256, false, ai, bi, p.a_bytes, p.b_bytes);
  CK(cudaMemcpy(a_d, ai.data(), ai.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(b_d, bi.data(), bi.size(), cudaMemcpyHostToDevice));
  p.a_img = a_d;
  p.b_img = b_d;
  p.ad = sdesc(0, 16, 1024, 3);
  p.bd = sdesc(32768, 16, 1024, 3);
  p.idesc = make_idesc_bf16(128, 256);
  p.N = 256;
  p.out = o_d;
  p.t_out = t_d;
  p.mode = 1;
  launch_tmem<false>(p);
  std::vector<uint32_t> h(9 * 128 * 64);
  CK(cudaMemcpy(h.data(), o_d, h.size() * 4, cudaMemcpyDeviceToHost));
  // the maps, for thread t, register i, at lane offset L of the warp's 32-lane group (row = 32 w + L + ...)
  auto expect = [](int shape, int t, int i, int& row, int& col) {
    switch (shape) {
      case 0: row = t; col = i; break;                                                       // 32x32b
      case 1: row = t / 4 + 8 * (t % 2); col = 2 * i + (t / 2) % 2; break;                  // 16x64b
      case 2: row = t / 4 + 8 * (i % 2); col = t % 4 + 4 * (i / 2); break;                  // 16x128b
      case 3: row = t / 4 + 8 * ((i / 2) % 2); col = 2 * (t % 4) + i % 2 + 8 * (i / 4); break;  // 16x256b
      default: row = t % 16; col = i + 64 * (t / 16); break;                                 // 16x32bx2
    }
  };
  const char* maps[5] = {"row t, column i", "row t/4 + 8 (t%2), column 2i + (t/2)%2",
                         "row t/4 + 8 (i%2), column t%4 + 4 (i/2)",
                         "row t/4 + 8 ((i/2)%2), column 2 (t%4) + i%2 + 8 (i/4)", "row t%16, column i + 64 (t/16)"};
  for (int set = 0; set < 9; ++set) {
    const int shape = set < 5 ? set : set - 4, loff = set < 5 ? 0 : 16;
    long long bad = 0;
    for (int w = 0; w < 4; ++w)
      for (int t = 0; t < 32; ++t)
        for (int i = 0; i < 64; ++i) {
          int m, n, er, ec;
          expect(shape, t, i, er, ec);
          if (!decode(h[((size_t)set * 128 + w * 32 + t) * 64 + i], m, n) || m != 32 * w + loff + er || n != ec) ++bad;
        }
    if (bad) g_fail = 1;
    printf("L map %-28s lane offset %2d: %s, %lld of 8192 registers wrong: check=%s\n", names[shape], loff,
           maps[shape], bad, bad ? "FAIL" : "PASS");
  }
  for (int s = 0; s < 5; ++s) {
    printf("L %s: thread t register i -> (row, column), threads 0-7 and 31, registers 0-7\n", names[s]);
    for (int t : {0, 1, 2, 3, 4, 5, 6, 7, 31}) {
      printf("L   t%-2d", t);
      for (int i = 0; i < 8; ++i) {
        int m, n;
        const uint32_t v = h[((size_t)s * 128 + t) * 64 + i];
        if (decode(v, m, n)) printf(" (%d,%d)", m, n); else printf(" (-)");
      }
      printf("\n");
    }
    // the set of rows and columns this warp's 64 registers x 32 threads cover
    int rmin = 1 << 30, rmax = -1, cmin = 1 << 30, cmax = -1, cnt = 0;
    for (int t = 0; t < 32; ++t)
      for (int i = 0; i < 64; ++i) {
        int m, n;
        if (!decode(h[((size_t)s * 128 + t) * 64 + i], m, n)) continue;
        rmin = std::min(rmin, m); rmax = std::max(rmax, m); cmin = std::min(cmin, n); cmax = std::max(cmax, n); ++cnt;
      }
    printf("L   warp 0 covers rows %d-%d, columns %d-%d, %d words\n", rmin, rmax, cmin, cmax, cnt);
  }
  if (g_fail) return;  // a wrong map: no timing
  p.mode = 2;
  launch_tmem<false>(p);
  std::vector<long long> t(5 * kReps * 4);
  CK(cudaMemcpy(t.data(), t_d, t.size() * 8, cudaMemcpyDeviceToHost));
  for (int s = 0; s < 5; ++s) {
    std::vector<double> v;
    for (int r = 0; r < kReps; ++r) {
      long long mx = 0;
      for (int w = 0; w < 4; ++w) mx = std::max(mx, t[(s * kReps + r) * 4 + w]);
      v.push_back((double)mx);
    }
    const Stat st = stat_of(v);
    printf("L time %-28s 4 warps x 32 lanes x 256 columns: %.0f cycles [%.0f-%.0f], %.0f B per clock\n", names[s],
           st.med, st.lo, st.hi, 131072.0 / st.med);
  }
}

// ---------------- epilogue staging (epi) ----------------
// Tensor memory holds tags w(r, c) = 256 r + c (r < 128 lanes, c < 256 columns). Each thread (row r) loads its row
// with 32x32b and packs the low 16 bits of columns 2j, 2j + 1 into one word: 16-B chunk q holds columns 8q..8q+7.
// pattern 0: row-major, rows 512 B apart; 1: rows 528 B apart; 2: four 128B-swizzled blocks of 64 columns (16 KB each):
// block q / 8, row r at 128 r, chunk (q % 8) ^ (r % 8).
__host__ __device__ inline uint32_t epi_off(int pat, int r, int q) {
  if (pat == 0) return r * 512 + q * 16;
  if (pat == 1) return r * 528 + q * 16;
  return (q / 8) * 16384 + r * 128 + (((q % 8) ^ (r % 8)) * 16);
}
DEVI void tma_store_2d(const CUtensorMap* map, int x, int y, const void* src) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(
                   reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(src))
               : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int PAT>
__global__ void __launch_bounds__(128, 1)
    k_epi(const __grid_constant__ CUtensorMap map, uint8_t* raw, long long* t_out, int do_tma) {
  extern __shared__ __align__(1024) uint8_t sm[];
  if (threadIdx.x == 0 && (smem_u32(sm) & 1023)) __trap();  // swizzled layouts need a 1,024-B aligned base
  __shared__ uint32_t tsh;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = 32 * warp + lane;
  if (warp == 0) { tmem_alloc(&tsh, 256); tmem_relinquish(); }
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tbase = tsh, lanes = (uint32_t)(32 * warp) << 16;
  for (int c = 0; c < 256; c += 8) {
    uint32_t r[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = 256u * row + c + i;
    tmem_st8(tbase + lanes + c, r);
  }
  tmem_st_wait();
  uint32_t pk[128];  // this row, packed: word j = columns 2j, 2j + 1
#pragma unroll
  for (int c0 = 0; c0 < 256; c0 += 64) {
    uint32_t r[64];
    ld_32x32b_x64(tbase + lanes + c0, r);
    tmem_ld_wait();
#pragma unroll
    for (int j = 0; j < 32; ++j) pk[c0 / 2 + j] = (r[2 * j] & 0xFFFF) | (r[2 * j + 1] << 16);
  }
  uint32_t acc = 0;
  for (int rep = 0; rep < kReps; ++rep) {
    __syncthreads();
    long long t0 = clock64();
#pragma unroll
    for (int q = 0; q < 32; ++q)
      *(uint4*)(sm + epi_off(PAT, row, q)) = make_uint4(pk[4 * q], pk[4 * q + 1], pk[4 * q + 2], pk[4 * q + 3]);
    long long ts = clock64();  // the 32 stores issued
    __syncwarp();
    acc += *(volatile uint32_t*)(sm + epi_off(PAT, row ^ 31, 31));  // a store of another thread: all landed
    long long t1 = clock64();
    if (lane == 0) {
      t_out[rep * 4 + warp] = t1 - t0;
      t_out[(kReps + rep) * 4 + warp] = ts - t0;
    }
  }
  __syncthreads();
  // the raw bytes, for the host to find every value where the layout puts it
  for (uint32_t i = threadIdx.x * 16; i < 128 * 528; i += blockDim.x * 16) *(uint4*)(raw + i) = *(const uint4*)(sm + i);
  if (do_tma) {
    fence_proxy_async_smem();  // the generic writes above, before the async proxy reads them
    __syncthreads();
    if (threadIdx.x == 0) {
      if (PAT == 2)
        for (int b = 0; b < 4; ++b) tma_store_2d(&map, 64 * b, 0, sm + 16384 * b);
      else
        tma_store_2d(&map, 0, 0, sm);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }
  if (acc == 0x9e3779b9u) t_out[0] = acc;
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 0) tmem_dealloc(tbase, 256);
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiled encode_tiled = nullptr;

static CUtensorMap map_16bit(void* base, uint32_t box_cols, CUtensorMapSwizzle swz) {
  CUtensorMap m;
  memset(&m, 0, sizeof(m));
  cuuint64_t dims[2] = {256, 128};
  cuuint64_t strides[1] = {512};
  cuuint32_t box[2] = {box_cols, 128};
  cuuint32_t es[2] = {1, 1};
  CUresult r = encode_tiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, base, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, swz, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    printf("cuTensorMapEncodeTiled failed: %d\n", (int)r);
    exit(1);
  }
  return m;
}

// The host's own statement of the three layouts (the device has epi_off): byte offset of 16-B chunk q of row r.
static uint32_t host_off(int pat, int r, int q) {
  if (pat == 0) return 512 * r + 16 * q;
  if (pat == 1) return 528 * r + 16 * q;
  return 16384 * (q / 8) + 128 * r + 16 * ((q % 8) ^ (r % 8));
}

template <int PAT>
static void run_epi(const char* name, uint16_t* g_d, uint8_t* s_d, long long* t_d) {
  auto kern = k_epi<PAT>;
  const int smem = 128 * 528 + 1024;
  CK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  const bool tma = PAT != 1;
  CUtensorMap m =
      map_16bit(g_d, PAT == 2 ? 64 : 256, PAT == 2 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE);
  CK(cudaMemset(g_d, 0xFF, 128 * 256 * 2));  // poison: nothing left from the previous pattern
  CK(cudaMemset(s_d, 0xEE, 128 * 528));
  kern<<<1, 128, smem>>>(m, s_d, t_d, tma ? 1 : 0);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> sc(128 * 528);
  std::vector<uint16_t> gc(128 * 256);
  CK(cudaMemcpy(sc.data(), s_d, sc.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(gc.data(), g_d, gc.size() * 2, cudaMemcpyDeviceToHost));
  long long sbad = 0, gbad = 0;
  for (int r = 0; r < 128; ++r)
    for (int c = 0; c < 256; ++c) {
      const uint16_t want = (uint16_t)(256 * r + c);
      uint16_t got;
      memcpy(&got, &sc[host_off(PAT, r, c / 8) + (c % 8) * 2], 2);
      sbad += got != want;
      gbad += gc[r * 256 + c] != want;
    }
  long long t[2 * kReps * 4];
  CK(cudaMemcpy(t, t_d, sizeof(t), cudaMemcpyDeviceToHost));
  std::vector<double> v, vs;
  for (int r = 0; r < kReps; ++r) {
    long long mx = 0, ms = 0;
    for (int w = 0; w < 4; ++w) {
      mx = std::max(mx, t[r * 4 + w]);
      ms = std::max(ms, t[(kReps + r) * 4 + w]);
    }
    v.push_back((double)mx);
    vs.push_back((double)ms);
  }
  const Stat st = stat_of(v), ss = stat_of(vs);
  const bool fail = sbad || (tma && gbad);
  if (fail) g_fail = 1;
  printf("E pattern=%-30s placement check=%s%s%s", name, sbad ? "FAIL" : "PASS", tma ? ", TMA store check=" : "",
         tma ? (gbad ? "FAIL" : "PASS") : "");
  if (!fail)
    printf(", 4 warps x 32 x 32 16-B stores: issued in %.0f cycles [%.0f-%.0f] (%.1f per store per warp), %.0f "
           "[%.0f-%.0f] with a read that waits for them (%.1f)",
           ss.med, ss.lo, ss.hi, ss.med / 32.0, st.med, st.lo, st.hi, st.med / 32.0);
  printf("\n");
  fflush(stdout);
}

static void part_epi() {
  printf("## epi: staging a 128 x 256 16-bit tile from tcgen05.ld 32x32b registers (thread = row) into shared "
         "memory\n");
  uint16_t* g_d;
  uint8_t* s_d;
  long long* t_d;
  CK(cudaMalloc(&g_d, 128 * 256 * 2));
  CK(cudaMalloc(&s_d, 128 * 528));
  CK(cudaMalloc(&t_d, 2 * kReps * 4 * 8));
  run_epi<0>("row-major, 512-B rows", g_d, s_d, t_d);
  run_epi<1>("row-major, 528-B rows", g_d, s_d, t_d);
  run_epi<2>("128B-swizzled 64-column blocks", g_d, s_d, t_d);
}

int main(int argc, char** argv) {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  const std::string part = argc > 1 ? argv[1] : "all";
  print_env("layout_probe");
  printf("clock %.0f MHz\n", measure_mhz());
  cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  if (part != "mma" && part != "tmem" && part != "tmem16" && part != "ld" && part != "epi" && part != "all") {
    printf("unknown part %s: mma | tmem | tmem16 | ld | epi | all\n", part.c_str());
    return 2;
  }
  if (part == "mma" || part == "all") part_mma();
  if (part == "tmem" || part == "all") part_tmem(false);
  if (part == "tmem16") part_tmem(true);  // M = 64 at lane 16: its own process (an illegal address aborts it)
  if (part == "ld" || part == "all") part_ld();
  if (part == "epi" || part == "all") part_epi();
  printf("clock %.0f MHz\nerr=%s\n%s\n", measure_mhz(), cudaGetErrorString(cudaGetLastError()),
         g_fail ? "FAILED: see check=FAIL above" : "all checks passed");
  return g_fail ? 1 : 0;
}
