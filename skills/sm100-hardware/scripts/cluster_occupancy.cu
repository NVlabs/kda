// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cluster_occupancy.cu: device properties, then cudaOccupancyMaxActiveClusters for cluster sizes 1-16 with a CTA
// of 160 threads and 225 KB of dynamic shared memory, which fits one CTA per SM. Edit `smem` and the block size to
// query another CTA shape.
// Build and run: nvcc -O2 -gencode=arch=compute_103a,code=sm_103a -o cluster_occupancy cluster_occupancy.cu && ./cluster_occupancy
// Recorded GB300 output: recorded/cluster_occupancy.out.
#include <cuda_runtime.h>
#include <cstdio>
__global__ void dummy(int* p) { if (p) p[blockIdx.x] = 1; }
int main() {
  int dev = 0; cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
  printf("%s SMs=%d smemOptin=%zu L2=%d\n", prop.name, prop.multiProcessorCount, prop.sharedMemPerBlockOptin, prop.l2CacheSize);
  const int smem = 225 * 1024;
  cudaFuncSetAttribute(dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaFuncSetAttribute(dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  for (int S = 1; S <= 16; ++S) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S * 64); cfg.blockDim = dim3(160); cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeClusterDimension;
    a[0].val.clusterDim.x = S; a[0].val.clusterDim.y = 1; a[0].val.clusterDim.z = 1;
    cfg.attrs = a; cfg.numAttrs = 1;
    int n = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, dummy, &cfg);
    printf("S=%2d maxActiveClusters=%3d (CTAs %3d) %s\n", S, n, n * S, e == cudaSuccess ? "" : cudaGetErrorString(e));
    cudaGetLastError();
  }
  return 0;
}
