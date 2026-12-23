// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// tma_sweep.cu: HBM read bandwidth of TMA loads into a shared-memory ring, by bytes per copy, bytes in flight per SM,
// copy form and consumer. Persistent CTAs (default one per SM), one issuing warp per CTA, one mbarrier phase per copy.
//   form   bulk:   1-D bulk copy (cp.async.bulk, no tensor map) of `copy` contiguous bytes.
//          tensor: 2-D tensor-map tile (cp.async.bulk.tensor.2d, 128B swizzle, L2 promotion 256B) of 128 B x copy/128
//                  rows from a row-major byte matrix with 8,192-B rows (a K-major operand tile).
//                  The swizzle part also varies the box width (32-128 B) and the swizzle (none, 32B, 64B, 128B).
//   cons   none:   the issuing thread reloads a slot as soon as its copy lands (the TMA engine alone).
//          read:   four consumer warps read the whole slot (16-B shared loads), fence, then release it.
//   order  ilv:    tile i goes to CTA i % grid (all CTAs read neighbouring tiles at once); blk: one contiguous run of
//                  tiles per CTA.
//   issue  elect:  the producer warp runs the loop and one lane chosen by elect.sync issues; lane0: only lane 0 runs it
//                  (ptxas then wraps each copy in a loop over lanes). cps: CTAs per SM sharing the bytes in flight.
// Timing (K): in-kernel %globaltimer span, first CTA start to last CTA end, after reading a separate 512 MiB buffer
// (L2 clean, no dirty lines); best and median of 7 runs after one warm-up. MHz = clock64 over %globaltimer in CTA 0.
// Check: before the timed runs, one untimed run of the same configuration with consumers compares every word of every
// tile with the value expected at its position (swizzle included). Two negative controls (one tile loaded from the
// wrong place, two tiles swapped) must fail the check, as must a run that skips one tile (the host counts the tiles
// itself), or the program stops. The check runs with consumers and elect.sync issue: the timed variants without
// consumers or with lane-0 issue share its tile addressing, not its issue path.
// Usage: ./tma_sweep [grid|issue|length|order|swizzle|all]   (the first kernel is clocklock_trigger, for lock.sh)
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -o tma_sweep tma_sweep.cu
// Recorded GB300 output: recorded/tma_sweep.out (plain), recorded/tma_sweep_base.out (./lock.sh base).
#include <cuda.h>
#include <cstring>
#include <string>
#include "micro.cuh"

DEVI void tensor_g2s(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
      ::"r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
      : "memory");
}

constexpr int kRowBytes = 8192;                // tensor form: bytes per matrix row

// The source holds word i = fmix32(i): position-dependent and non-linear.
__host__ __device__ __forceinline__ uint32_t fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

struct Ring {
  const char* src;
  uint32_t copy_bytes;
  int stages;
  uint32_t ntiles;
  int contig;
  int bug;  // checking runs only: 1 = CTA 0's tile 2 loaded from tile 3; 2 = CTA 0's tiles 0 and 1 swapped;
            // 3 = CTA 0 skips its last tile
  int swz;         // tensor form: 0 none, 1 32B, 2 64B, 3 128B swizzle
  uint32_t inner;  // tensor form: box width in bytes (rows of the tile)
  uint32_t* errs;
  unsigned long long* tm;
};

// Global word index of the 32-bit word at byte offset o of tile t's slot. A tensor tile is copy / inner rows of
// `inner` bytes; a swizzle of s = 1, 2, 3 (32B, 64B, 128B) XORs offset bits [4, 4 + s) with bits [7, 7 + s).
DEVI uint32_t word_at(bool tensor, uint32_t t, uint32_t copy_bytes, uint32_t o, int swz, uint32_t inner) {
  if (!tensor) return (uint32_t)(((uint64_t)t * copy_bytes + o) / 4);
  const uint32_t rows = copy_bytes / inner, tpr = kRowBytes / inner;
  const uint32_t x = (t % tpr) * inner, y = (t / tpr) * rows;
  const uint32_t l = swz ? o ^ (((o >> 7) & ((1u << swz) - 1)) << 4) : o;
  return (uint32_t)(((uint64_t)(y + l / inner) * kRowBytes + x + l % inner) / 4);
}

template <bool TENSOR, bool READ, bool ELECT, bool CHECK>
__global__ void __launch_bounds__(160, 1) tma_ring(const __grid_constant__ CUtensorMap tmap, Ring g) {
  extern __shared__ __align__(1024) char smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + (size_t)g.stages * g.copy_bytes);
  uint64_t* empty = full + g.stages;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint64_t t0 = 0;
  long long c0 = 0;
  if (threadIdx.x == 0) {
    t0 = gtimer();
    c0 = clock64();
    for (int s = 0; s < g.stages; ++s) {
      mbar_init(&full[s], 1);
      mbar_init(&empty[s], 4);
    }
    fence_barrier_init();
  }
  __syncthreads();
  const uint32_t G = gridDim.x;
  uint32_t first, step, my;
  if (g.contig) {
    const uint32_t per = (g.ntiles + G - 1) / G;
    first = blockIdx.x * per;
    step = 1;
    my = first < g.ntiles ? min(g.ntiles - first, per) : 0;
  } else {
    first = blockIdx.x;
    step = G;
    my = (g.ntiles - first + G - 1) / G;
  }
  if (CHECK && g.bug == 3 && blockIdx.x == 0 && my) --my;
  const uint32_t box_rows = g.copy_bytes / g.inner, tpr = kRowBytes / g.inner;
  // Slot and phase advance by increment (no division in the loops).
  uint32_t acc = 0, bad = 0;
  if (warp == (READ ? 4 : 0)) {
    if (ELECT || lane == 0) {  // ELECT: the whole warp runs the loop, one elected lane issues
      uint32_t s = 0, ph = 0, t = first;
      const char* src = g.src + (size_t)first * g.copy_bytes;  // advanced by increment: off the handoff's path
      const size_t gstep = (size_t)step * g.copy_bytes;
      // tensor tile coordinates, also advanced by increment (a division per copy slows the issue loop)
      uint32_t tx = first % tpr, ty = first / tpr;
      const uint32_t sx = step % tpr, sy = step / tpr;
      for (uint32_t j = 0; j < my; ++j) {
        if (j >= (uint32_t)g.stages) mbar_wait(READ ? &empty[s] : &full[s], ph ^ 1);
        uint32_t ts = t;  // the tile actually loaded
        const char* sp = src;
        if (CHECK && blockIdx.x == 0 && g.bug) {
          if (g.bug == 1 && j == 2) ts = t + step;
          if (g.bug == 2 && j < 2) ts = j == 0 ? t + step : t - step;
          sp = g.src + (size_t)ts * g.copy_bytes;
        }
        if (!ELECT || elect_one()) {
          mbar_arrive_expect_tx(&full[s], g.copy_bytes);
          char* dst = smem + s * g.copy_bytes;
          if (TENSOR)
            tensor_g2s(dst, &tmap, (int)(((CHECK && ts != t) ? ts % tpr : tx) * g.inner),
                       (int)(((CHECK && ts != t) ? ts / tpr : ty) * box_rows), &full[s]);
          else
            bulk_g2s(dst, sp, g.copy_bytes, &full[s]);
        }
        if (ELECT) __syncwarp();
        t += step;
        src += gstep;
        tx += sx;
        ty += sy;
        if (tx >= tpr) {
          tx -= tpr;
          ++ty;
        }
        if (++s == (uint32_t)g.stages) {
          s = 0;
          ph ^= 1;
        }
      }
      if (!READ)  // drain: no copy may still be writing when the CTA exits
        for (uint32_t j = my > (uint32_t)g.stages ? my - g.stages : 0; j < my; ++j)
          mbar_wait(&full[j % g.stages], (j / g.stages) & 1);
    }
  } else if (READ) {  // warps 0-3
    uint32_t s = 0, ph = 0, t = first;
    const uint32_t n16 = g.copy_bytes / 16;
    for (uint32_t j = 0; j < my; ++j) {
      mbar_wait(&full[s], ph);
      const uint4* p = reinterpret_cast<const uint4*>(smem + s * g.copy_bytes);
      for (uint32_t i = threadIdx.x; i < n16; i += 128) {
        const uint4 v = p[i];
        if (CHECK) {
          const uint32_t w = word_at(TENSOR, t, g.copy_bytes, i * 16, g.swz, g.inner);  // 16-B chunks stay whole
          bad += (v.x != fmix32(w)) + (v.y != fmix32(w + 1)) + (v.z != fmix32(w + 2)) + (v.w != fmix32(w + 3));
        } else {
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
      fence_proxy_async_smem();  // before the slot is refilled by the async proxy
      __syncwarp();
      if (lane == 0) mbar_arrive(&empty[s]);
      t += step;
      if (++s == (uint32_t)g.stages) {
        s = 0;
        ph ^= 1;
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t t1 = gtimer();
    const long long c1 = clock64();
    atomicMin(&g.tm[0], (unsigned long long)t0);  // after this CTA's end time (others may still be running)
    atomicMax(&g.tm[1], (unsigned long long)t1);
    if (blockIdx.x == 0) {
      g.tm[2] = (unsigned long long)(c1 - c0);
      g.tm[3] = t1 - t0;
    }
    if (CHECK) atomicAdd(&g.errs[2], my);  // tiles this CTA checked: the host compares the sum with its own count
  }
  // after the end time: the check's count, or a store that keeps the timed reads alive
  if (CHECK && bad) atomicAdd(g.errs, bad);
  if (!CHECK && acc == 0x9e3779b9u) g.errs[1] = acc;
}

__global__ void fill(uint32_t* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = fmix32((uint32_t)i);
}
__global__ void flush_read(const uint4* p, size_t n, uint32_t* out) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    acc ^= p[i].x;
  if (acc == 0x12345678u) out[1] = acc;
}
__global__ void reset(unsigned long long* tm, uint32_t* errs) {
  tm[0] = ~0ull;
  tm[1] = 0;
  errs[0] = 0;
  errs[2] = 0;
}

typedef CUresult (*EncodeTiled)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncodeTiled encode_tiled = nullptr;

static CUtensorMap make_map(char* base, size_t bytes, uint32_t copy_bytes, int swz = 3, uint32_t inner = 128) {
  CUtensorMap m;
  memset(&m, 0, sizeof(m));
  cuuint64_t dims[2] = {(cuuint64_t)kRowBytes, (cuuint64_t)(bytes / kRowBytes)};
  cuuint64_t strides[1] = {(cuuint64_t)kRowBytes};
  cuuint32_t box[2] = {inner, copy_bytes / inner};
  const CUtensorMapSwizzle sw[4] = {CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_SWIZZLE_64B,
                                    CU_TENSOR_MAP_SWIZZLE_128B};
  cuuint32_t es[2] = {1, 1};
  CUresult r = encode_tiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw[swz],
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    printf("cuTensorMapEncodeTiled failed: %d (copy %u)\n", (int)r, copy_bytes);
    exit(1);
  }
  return m;
}

typedef void (*RingKernel)(const CUtensorMap, Ring);
// [tensor][read][elect][check]; the lane-0 variants are timed only without consumers
static RingKernel pick(bool tensor, bool read, bool elect, bool check) {
  if (tensor) {
    if (check) return tma_ring<true, true, true, true>;
    if (read) return tma_ring<true, true, true, false>;
    return elect ? tma_ring<true, false, true, false> : tma_ring<true, false, false, false>;
  }
  if (check) return tma_ring<false, true, true, true>;
  if (read) return tma_ring<false, true, true, false>;
  return elect ? tma_ring<false, false, true, false> : tma_ring<false, false, false, false>;
}

struct Ctx {
  int nsm;
  char* src;
  size_t src_bytes;
  uint4* flush;
  size_t flush_bytes;
  uint32_t* errs;
  unsigned long long* tm;
  uint32_t* scratch;
};

// One launch after an L2 flush; returns the TB/s of the in-kernel span. errs[0]: mismatched words; errs[2]: tiles
// checked (checking runs).
static double launch(Ctx& c, RingKernel k, const CUtensorMap& m, Ring g, int grid, bool read, size_t smem,
                     size_t bytes, double* mhz, uint32_t* errs) {
  CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  flush_read<<<c.nsm * 4, 512>>>(c.flush, c.flush_bytes / 16, c.scratch);
  reset<<<1, 1>>>(c.tm, c.errs);
  k<<<grid, read ? 160 : 32, smem>>>(m, g);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
  unsigned long long tm[4];
  CK(cudaMemcpy(tm, c.tm, sizeof(tm), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(errs, c.errs, 12, cudaMemcpyDeviceToHost));
  *mhz = tm[2] / (double)tm[3] * 1e3;
  return bytes / (double)(tm[1] - tm[0]) / 1e3;  // bytes per ns / 1e3 = TB/s
}

// inflight: bytes in flight per SM, split over cps CTAs per SM.
static void run(Ctx& c, const char* form, const char* cons, const char* order, const char* issue, int cps,
                uint32_t copy, uint32_t inflight, size_t bytes, int swz = 3, uint32_t inner = 128) {
  const int stages = inflight / cps / copy;
  const bool tensor = !strcmp(form, "tensor"), rd = !strcmp(cons, "read"), el = !strcmp(issue, "elect");
  const size_t smem = (size_t)stages * copy + 2 * stages * sizeof(uint64_t);
  const int grid = c.nsm * cps;
  CUtensorMap m;
  memset(&m, 0, sizeof(m));
  if (tensor) m = make_map(c.src, bytes, copy, swz, inner);
  Ring g{c.src, copy, stages, (uint32_t)(bytes / copy), !strcmp(order, "blk"), 0, swz, inner, c.errs, c.tm};
  double mhz = 0, x;
  uint32_t errs[3] = {0, 0, 0};
  launch(c, pick(tensor, true, true, true), m, g, grid, true, smem, bytes, &x, errs);  // untimed check
  const uint32_t want_tiles = (uint32_t)(bytes / copy);  // the host's own count
  const bool bad = errs[0] != 0 || errs[2] != want_tiles;
  std::vector<double> tbs;
  for (int rep = 0; rep < 8; ++rep) {
    uint32_t e[3];
    const double tb = launch(c, pick(tensor, rd, el, false), m, g, grid, rd, smem, bytes, &x, e);
    if (rep == 0) continue;  // warm-up
    tbs.push_back(tb);
    mhz += x / 7;
  }
  std::sort(tbs.begin(), tbs.end());
  const double med = tbs[tbs.size() / 2];
  printf("form=%-6s cons=%-4s order=%-3s issue=%-5s cps=%d copy=%6u stages=%3d inflight=%6u bytes=%11zu "
         "best=%.2f med=%.2f TB/s mhz=%.0f copies_per_us_per_sm=%.1f check=%s",
         form, cons, order, issue, cps, copy, stages, inflight, bytes, tbs.back(), med, mhz,
         med * 1e6 / copy / c.nsm, bad ? "FAIL" : "PASS");
  static const char* swn[4] = {"none", "32B", "64B", "128B"};
  if (tensor) printf(" box_bytes=%u swizzle=%s", inner, swn[swz]);
  printf("\n");
  fflush(stdout);
  if (bad) exit(2);
}

// The check must catch a tile loaded from the wrong place, two swapped tiles and an omitted tile.
static void controls(Ctx& c) {
  const size_t bytes = 256ull << 20;
  for (const char* form : {"bulk", "tensor"})
    for (int bug : {1, 2, 3}) {
      const bool tensor = !strcmp(form, "tensor");
      const uint32_t copy = 16384;
      const int stages = 8;
      CUtensorMap m;
      memset(&m, 0, sizeof(m));
      if (tensor) m = make_map(c.src, bytes, copy);
      Ring g{c.src, copy, stages, (uint32_t)(bytes / copy), 0, bug, 3, 128, c.errs, c.tm};
      double x;
      uint32_t errs[3] = {0, 0, 0};
      launch(c, pick(tensor, true, true, true), m, g, c.nsm, true, (size_t)stages * copy + 16 * stages, bytes, &x,
             errs);
      const uint32_t want = (uint32_t)(bytes / copy);
      const bool caught = errs[0] != 0 || errs[2] != want;
      printf("control form=%s %s: %u mismatched words, %u of %u tiles checked -> %s\n", form,
             bug == 1 ? "wrong tile" : bug == 2 ? "swapped tiles" : "omitted tile", errs[0], errs[2], want,
             caught ? "caught" : "MISSED");
      if (!caught) exit(3);
    }
}

int main(int argc, char** argv) {
  clocklock_trigger<<<1, 1>>>();
  CK(cudaDeviceSynchronize());
  const std::string part = argc > 1 ? argv[1] : "all";
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  Ctx c;
  c.nsm = p.multiProcessorCount;
  printf("# tma_sweep | %s sm_%d%d, %d SMs, L2 %d B\n", p.name, p.major, p.minor, c.nsm, p.l2CacheSize);
  cudaDriverEntryPointQueryResult q;
  CK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode_tiled, 12000, cudaEnableDefault, &q));
  if (!encode_tiled) {
    printf("no cuTensorMapEncodeTiled\n");
    return 1;
  }
  c.src_bytes = 8ull << 30;
  c.flush_bytes = 512ull << 20;
  CK(cudaMalloc(&c.src, c.src_bytes));
  CK(cudaMalloc(&c.flush, c.flush_bytes));
  CK(cudaMalloc(&c.errs, 64));
  CK(cudaMalloc(&c.tm, 64));
  CK(cudaMalloc(&c.scratch, 64));
  fill<<<c.nsm * 8, 512>>>((uint32_t*)c.src, c.src_bytes / 4);
  CK(cudaMemset(c.flush, 1, c.flush_bytes));
  CK(cudaDeviceSynchronize());
  controls(c);
  const size_t G2 = 2ull << 30;
  const uint32_t KB = 1024;
  if (part == "grid" || part == "all") {
    printf("## grid: 2 GiB, order ilv, elect issue, 1 CTA per SM, every copy size x bytes in flight per SM\n");
    for (const char* form : {"bulk", "tensor"})
      for (const char* cons : {"none", "read"})
        for (uint32_t copy : {1 * KB, 2 * KB, 4 * KB, 8 * KB, 16 * KB, 32 * KB})
          for (uint32_t f : {16 * KB, 32 * KB, 64 * KB, 96 * KB, 128 * KB, 192 * KB})
            if (f / copy >= 2) run(c, form, cons, "ilv", "elect", 1, copy, f, G2);
  }
  if (part == "issue" || part == "all") {
    printf("## issue: 2 GiB, order ilv, cons none, 128 KB in flight per SM: lane-0 vs elect issue, CTAs per SM\n");
    for (const char* form : {"bulk", "tensor"})
      for (uint32_t copy : {1 * KB, 2 * KB, 4 * KB, 8 * KB, 16 * KB}) {
        run(c, form, "none", "ilv", "lane0", 1, copy, 128 * KB, G2);
        for (int cps : {1, 2, 4}) run(c, form, "none", "ilv", "elect", cps, copy, 128 * KB, G2);
        for (int cps : {2, 4}) run(c, form, "read", "ilv", "elect", cps, copy, 128 * KB, G2);
      }
  }
  if (part == "length" || part == "all") {
    printf("## length: copy 16 KB, 128 KB in flight, order ilv, cons read\n");
    for (const char* form : {"bulk", "tensor"})
      for (size_t mb : {32, 128, 512, 2048, 8192})
        run(c, form, "read", "ilv", "elect", 1, 16 * KB, 128 * KB, mb << 20);
  }
  if (part == "order" || part == "all") {
    printf("## order: 2 GiB, 128 KB in flight, cons read\n");
    for (const char* form : {"bulk", "tensor"})
      for (uint32_t copy : {4 * KB, 16 * KB})
        for (const char* order : {"ilv", "blk"}) run(c, form, "read", order, "elect", 1, copy, 128 * KB, G2);
  }
  if (part == "swizzle" || part == "all") {
    printf("## swizzle: tensor form, 8 KB tiles, 128 KB in flight per SM, 2 GiB: box width x swizzle x order\n");
    const struct { int swz; uint32_t inner; } v[] = {{0, 128}, {0, 64}, {0, 32}, {1, 32}, {2, 64}, {3, 128}};
    for (const char* cons : {"none", "read"})
      for (const char* order : {"ilv", "blk"})
        for (const auto& x : v) run(c, "tensor", cons, order, "elect", 1, 8 * KB, 128 * KB, G2, x.swz, x.inner);
  }
  printf("done\n");
  return 0;
}
