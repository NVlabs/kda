// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Measurement-only CUPTI injection library (never ship it). Loaded via CUDA_INJECTION64_PATH in every CUDA process.
// Build (inside the serving image, same CUDA as the engine):
//   gcc -O2 -shared -fPIC -I$CUDA/include jitprobe.c -L$CUDA/lib64 -lcupti -lpthread -Wl,-rpath,$CUDA/lib64 -o libjitprobe.so
// Logs to $JITPROBE_DIR/cupti.<pid>.log (default dir /tmp), one tab-separated line per event, CLOCK_REALTIME ns
// (same clock as Python time.time_ns(), which sitecustomize.py uses):
//   <t_ns> <pid> <tid> <kind> <api/name> <dur_ns> <extra>
// kinds: MODLOAD (resource cb, cubin size + first kernel names in it), API (module/library load, graph capture/instantiate,
//   device/host memory allocation, IPC/import), FIRST (first launch of a (symbol, function) pair in this process, launch API
//   duration = lazy-load cost), SLOW (any later launch whose API call took > JITPROBE_SLOW_NS, default 2 ms; with a long
//   prefill queued this is mostly launch-queue back-pressure, not loading), ATTR (cuFuncSetAttribute /
//   cuKernelSetAttribute / occupancy calls: first 200 per API, then only those > 50 us; a slow cuKernelSetAttribute is
//   how cuBLASLt's lazy kernel load shows up: it waits for the GPU to drain), SYNC (only when JITPROBE_SYNC is set, to any value,
//   even 0: sync / memcpy / stream-wait calls > 1 ms), CTX (context created: one per TP rank process).
#define _GNU_SOURCE
#include <cupti.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static FILE *g_f;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_slow_ns = 2000000;
#define CAP (1u << 18)
static uint64_t g_seen[CAP];
static unsigned char g_kind[2][1024];  // [driver/runtime][cbid] : 0 ignore, 1 api-log, 2 launch, 3 attr (first 200 or slow)
static unsigned g_cnt[2][1024];

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void emit(uint64_t t, const char *kind, const char *name, uint64_t dur, const char *extra) {
  pthread_mutex_lock(&g_mu);
  if (!g_f) {
    const char *d = getenv("JITPROBE_DIR");
    char p[512];
    snprintf(p, sizeof p, "%s/cupti.%d.log", d ? d : "/tmp", (int)getpid());
    g_f = fopen(p, "a");
  }
  if (g_f) {
    fprintf(g_f, "%llu\t%d\t%ld\t%s\t%s\t%llu\t%s\n", (unsigned long long)t, (int)getpid(), (long)syscall(SYS_gettid), kind,
            name ? name : "?", (unsigned long long)dur, extra ? extra : "");
    fflush(g_f);
  }
  pthread_mutex_unlock(&g_mu);
}

static uint64_t fnv(const char *s, uint64_t h) {
  if (!s) return h;
  for (; *s; ++s) h = (h ^ (unsigned char)*s) * 1099511628211ull;
  return h;
}

// returns 1 if the key was newly inserted
static int seen_insert(uint64_t k) {
  if (!k) k = 1;
  int fresh = 0;
  pthread_mutex_lock(&g_mu);
  for (uint32_t i = (uint32_t)(k ^ (k >> 29)) & (CAP - 1), n = 0; n < CAP; i = (i + 1) & (CAP - 1), ++n) {
    if (g_seen[i] == k) break;
    if (!g_seen[i]) { g_seen[i] = k; fresh = 1; break; }
  }
  pthread_mutex_unlock(&g_mu);
  return fresh;
}

static int starts(const char *s, const char *p) { return s && strncmp(s, p, strlen(p)) == 0; }

static int classify(const char *n) {
  if (!n) return 0;
  if (starts(n, "cuLaunchKernel") || starts(n, "cuLaunchCooperativeKernel") || starts(n, "cudaLaunchKernel") ||
      starts(n, "cudaLaunchCooperativeKernel") || strcmp(n, "cuLaunch") == 0 || starts(n, "cudaLaunch_"))
    return 2;
  if (starts(n, "cuFuncSetAttribute") || starts(n, "cuKernelSetAttribute") || starts(n, "cuOccupancy") ||
      starts(n, "cudaFuncSetAttribute") || starts(n, "cudaOccupancy") || starts(n, "cuFuncSetCacheConfig") || starts(n, "cudaFuncSetCacheConfig"))
    return 3;
  if (starts(n, "cuStreamSynchronize") || starts(n, "cuEventSynchronize") || starts(n, "cuCtxSynchronize") ||
      starts(n, "cudaStreamSynchronize") || starts(n, "cudaEventSynchronize") || starts(n, "cudaDeviceSynchronize") ||
      starts(n, "cuMemcpy") || starts(n, "cudaMemcpy") || starts(n, "cuStreamWaitEvent") || starts(n, "cudaStreamWaitEvent"))
    return getenv("JITPROBE_SYNC") ? 4 : 0;
  static const char *api[] = {"cuModuleLoad", "cuModuleUnload", "cuLibraryLoad", "cuLibraryUnload", "cuLinkComplete",
                              "cuModuleGetFunction", "cuLibraryGetKernel", "cuKernelGetFunction", "cudaLibraryLoad",
                              "cuStreamBeginCapture", "cuStreamEndCapture", "cuGraphInstantiate", "cuGraphExecUpdate",
                              "cudaStreamBeginCapture", "cudaStreamEndCapture", "cudaGraphInstantiate", "cudaGraphExecUpdate",
                              "cuMemAlloc", "cuMemHostAlloc", "cuMemHostRegister", "cuMemCreate", "cuMemAddressReserve",
                              "cuMemImportFromShareableHandle", "cuIpcOpenMemHandle", "cudaMalloc", "cudaHostAlloc",
                              "cudaHostRegister", "cudaIpcOpenMemHandle", "cuMemPoolCreate", "cudaMemPoolCreate", 0};
  for (int i = 0; api[i]; ++i)
    if (starts(n, api[i])) return 1;
  if (strcmp(n, "cuMemMap") == 0 || starts(n, "cuMemMap_")) return 1;
  return 0;
}

static size_t alloc_size(CUpti_CallbackDomain dom, CUpti_CallbackId cbid, const void *p) {
  if (dom == CUPTI_CB_DOMAIN_DRIVER_API) {
    switch (cbid) {
      case CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2: return ((const cuMemAlloc_v2_params *)p)->bytesize;
      case CUPTI_DRIVER_TRACE_CBID_cuMemCreate: return ((const cuMemCreate_params *)p)->size;
      case CUPTI_DRIVER_TRACE_CBID_cuMemAllocAsync: return ((const cuMemAllocAsync_params *)p)->bytesize;
      default: return 0;
    }
  }
  switch (cbid) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020: return ((const cudaMalloc_v3020_params *)p)->size;
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020: return ((const cudaMallocAsync_v11020_params *)p)->size;
    case CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020: return ((const cudaHostAlloc_v3020_params *)p)->size;
    case CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020: return ((const cudaMallocHost_v3020_params *)p)->size;
    default: return 0;
  }
}

static const void *launch_func(CUpti_CallbackDomain dom, CUpti_CallbackId cbid, const void *p) {
  if (dom == CUPTI_CB_DOMAIN_DRIVER_API) {
    switch (cbid) {
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: return ((const cuLaunchKernel_params *)p)->f;
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
      case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: return ((const cuLaunchKernelEx_params *)p)->f;
      default: return 0;
    }
  }
  switch (cbid) {
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000: return ((const cudaLaunchKernel_v7000_params *)p)->func;
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
    case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
      return ((const cudaLaunchKernelExC_v11060_params *)p)->func;
    default: return 0;
  }
}

// first few ".text.<kernel>" names from a cubin's section-name table (bounded scan)
static void cubin_names(const char *b, size_t n, char *out, size_t cap) {
  size_t o = 0;
  int k = 0;
  out[0] = 0;
  if (!b) return;
  for (size_t i = 0; i + 6 < n && k < 4; ++i) {
    if (b[i] == '.' && memcmp(b + i, ".text.", 6) == 0) {
      const char *s = b + i + 6;
      size_t L = strnlen(s, n - i - 6);
      if (L == 0 || L > 4096) continue;
      int w = snprintf(out + o, cap - o, "%s%.*s", k ? " | " : "", (int)(L > 160 ? 160 : L), s);
      if (w < 0 || (size_t)w >= cap - o) break;
      o += w;
      ++k;
      i += 6 + L;
    }
  }
}

static void CUPTIAPI cb(void *ud, CUpti_CallbackDomain dom, CUpti_CallbackId cbid, const void *data) {
  (void)ud;
  if (dom == CUPTI_CB_DOMAIN_RESOURCE) {
    const CUpti_ResourceData *rd = (const CUpti_ResourceData *)data;
    if (cbid == CUPTI_CBID_RESOURCE_MODULE_LOADED) {
      const CUpti_ModuleResourceData *m = (const CUpti_ModuleResourceData *)rd->resourceDescriptor;
      char names[800], ex[900];
      cubin_names(m ? m->pCubin : 0, m ? m->cubinSize : 0, names, sizeof names);
      snprintf(ex, sizeof ex, "id=%u size=%zu names=%s", m ? m->moduleId : 0, m ? m->cubinSize : 0, names);
      emit(now_ns(), "MODLOAD", "module", 0, ex);
    } else if (cbid == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) {
      emit(now_ns(), "CTX", "context_created", 0, "");
    }
    return;
  }
  int d = dom == CUPTI_CB_DOMAIN_DRIVER_API ? 0 : 1;
  if (cbid >= 1024 || !g_kind[d][cbid]) return;
  const CUpti_CallbackData *c = (const CUpti_CallbackData *)data;
  if (c->callbackSite == CUPTI_API_ENTER) {
    if (c->correlationData) *c->correlationData = now_ns();
    return;
  }
  uint64_t t1 = now_ns(), t0 = c->correlationData ? *c->correlationData : t1, dur = t1 - t0;
  if (g_kind[d][cbid] == 2) {
    const void *f = launch_func(dom, cbid, c->functionParams);
    uint64_t k = fnv(c->symbolName, 1469598103934665603ull) ^ ((uint64_t)(uintptr_t)f * 0x9E3779B97F4A7C15ull);
    char ex[64];
    snprintf(ex, sizeof ex, "f=%p", f);
    if (seen_insert(k)) {
      char nm[1200];
      snprintf(nm, sizeof nm, "%s:%.1100s", c->functionName, c->symbolName ? c->symbolName : "?");
      emit(t0, "FIRST", nm, dur, ex);
    } else if (dur > g_slow_ns) {
      char nm[1200];
      snprintf(nm, sizeof nm, "%s:%.1100s", c->functionName, c->symbolName ? c->symbolName : "?");
      emit(t0, "SLOW", nm, dur, ex);
    }
    return;
  }
  if (g_kind[d][cbid] == 4) {
    if (dur > 1000000) emit(t0, "SYNC", c->functionName, dur, "");
    return;
  }
  if (g_kind[d][cbid] == 3) {
    unsigned n = __sync_add_and_fetch(&g_cnt[d][cbid], 1);
    if (n <= 200 || dur > 50000) {
      char ex[64];
      snprintf(ex, sizeof ex, "n=%u", n);
      emit(t0, "ATTR", c->functionName, dur, ex);
    }
    return;
  }
  char ex[128];
  snprintf(ex, sizeof ex, "bytes=%zu ret=%d", alloc_size(dom, cbid, c->functionParams), 0);
  emit(t0, "API", c->functionName, dur, ex);
}

int InitializeInjection(void) {
  const char *s = getenv("JITPROBE_SLOW_NS");
  if (s) g_slow_ns = strtoull(s, 0, 10);
  CUpti_SubscriberHandle sub;
  CUptiResult r = cuptiSubscribe(&sub, (CUpti_CallbackFunc)cb, 0);
  if (r != CUPTI_SUCCESS) {
    char ex[64];
    snprintf(ex, sizeof ex, "cuptiSubscribe=%d", (int)r);
    emit(now_ns(), "ERR", "subscribe", 0, ex);
    return 1;
  }
  int nd = 0, nr = 0;
  for (uint32_t i = 1; i < 1024; ++i) {
    const char *n = 0;
    if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, i, &n) == CUPTI_SUCCESS && (g_kind[0][i] = classify(n))) {
      cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, i);
      ++nd;
    }
    n = 0;
    if (cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, i, &n) == CUPTI_SUCCESS && (g_kind[1][i] = classify(n))) {
      cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, i);
      ++nr;
    }
  }
  cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
  cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
  char ex[96];
  snprintf(ex, sizeof ex, "driver_cbids=%d runtime_cbids=%d slow_ns=%llu", nd, nr, (unsigned long long)g_slow_ns);
  emit(now_ns(), "INIT", "jitprobe", 0, ex);
  return 1;
}
