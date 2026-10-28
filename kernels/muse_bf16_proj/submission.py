# okc: problem=muse_bf16_proj
"""Dense projections. Router at m<=32: one skinny split-K kernel on hi/lo weights with a cluster (DSMEM) reduce
(CUDA via load_inline). Pooler at m<=16: a Triton streaming GEMM (swap-AB, no split-K); above, cuBLAS on [K, N]."""

import json
import os
import tempfile
import time
from typing import TypedDict

import torch
import triton
import triton.language as tl
from torch.utils import cpp_extension


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor         # bfloat16 [8192, 1024]
    pooler: torch.Tensor    # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor    # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int      # output width; the unpooler's is 1024 up to 8 tokens (this GPU's slice), else 8192
    k: int
    layer: str  # which weight: "qkv_gate", "o", "pooler", "unpooler" or "router"


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config



# Skinny split-K GEMM for streaming small weights at small m: out[m, N] = x[m, K] @ W^T, one launch.
# W is one BF16 plane, or the router's BF16 hi/lo pair (FP32 accumulation). Weights are packed in prepare()
# in mma.sync fragment order, one contiguous block per (N-tile, K-split) CTA, and all of a CTA's weight loads
# go out before any math. Split-K partials are reduced inside an 8-CTA thread-block cluster through
# distributed shared memory, then (if there are several clusters per N-tile) by the last-arriving CTA of
# each output slice, in a fixed order, so results are deterministic.
SKINNY_CONFIGS = {
    # name: N, K, N_TILE, SPLIT_K, CLUSTER, MAX_M, PLANES, OUT_BF16
    # 4 N-tiles x 32 K-splits = 128 CTAs, 16 clusters; each CTA streams 64 KB of hi/lo.
    "router": dict(n=256, k=8192, n_tile=64, split_k=32, cluster=8, max_m=32, planes=2, out_bf16=False),
    # Same, without a cluster: one last-arriving CTA per N-tile reduces all 32 partials (v4's scheme).
    # At m<=8 the reduce is short and two cluster syncs cost more than they save (c99ab6d3808b4994).
    "router_small": dict(n=256, k=8192, n_tile=64, split_k=32, cluster=1, max_m=16, planes=2, out_bf16=False),
    # Unpooler's first 1024 rows (m<=8): 16 N-tiles x 8 K-splits = 128 CTAs; one cluster per N-tile.
    "unpool_slice": dict(n=1024, k=4096, n_tile=64, split_k=8, cluster=8, max_m=16, planes=1, out_bf16=True),
    # qkv_gate (37.7 MB) on the streaming variant: 32 N-tiles of 72 x 4 K-splits = 128 CTAs, ~295 KB each,
    # one 4-CTA cluster per N-tile.
    # max_m 16 so x (66 KB) and the 4-stage weight ring (147 KB) fit in 227 KB of shared memory.
    "qkv": dict(n=2304, k=8192, n_tile=72, split_k=4, cluster=4, max_m=16, planes=1, out_bf16=True),
}
SKINNY_PREFIXES = {"router": "ROUTER", "router_small": "ROUTER_SMALL", "unpool_slice": "UNPOOL_SLICE", "qkv": "QKV"}
QKV_SKINNY_MAX_M = 16
# Router: m <= ROUTER_SMALL_MAX_M on router_small, then the cluster version up to ROUTER_SKINNY_MAX_M,
# then the [hi|lo] cuBLAS GEMM.
ROUTER_SMALL_MAX_M = 8
ROUTER_SKINNY_MAX_M = 32
# Unpooler slice (m <= 8) on the skinny kernel.
UNPOOL_SKINNY_ROUTE = True

SKINNY_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

__device__ __forceinline__ void mma_bf16_16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 16 B global->shared async copy; valid=false writes 16 zero bytes without reading global memory.
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// w: [n_tile][split][warp][load][lane] uint4. Planes=2: one k16 step per uint4 = {hi b0, hi b1, lo b0, lo b1}.
// Planes=1: two k16 steps per uint4 = {b0(s), b1(s), b0(s+1), b1(s+1)}.
// partials: fp32 [n_tiles][kSplitK / kCluster][kMaxM][kNTile]; counters: int32 [n_tiles][kCluster], zero
// between launches. Grid (kSplitK, n_tiles), clusters of kCluster CTAs along the split axis.
template <int kN, int kK, int kNTile, int kSplitK, int kCluster, int kMaxM, int kPlanes, bool kOutBF16>
__global__ void __launch_bounds__(kNTile / 8 * 32)
skinny_kernel(const uint32_t* __restrict__ x, const uint4* __restrict__ w, void* __restrict__ out,
              float* __restrict__ partials, int* __restrict__ counters, int m) {
  constexpr int kWarps = kNTile / 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunk = kK / kSplitK;      // K elements per CTA
  constexpr int kSteps = kChunk / 16;       // k16 MMA steps per CTA
  constexpr int kLoads = kSteps * kPlanes / 2;
  constexpr int kXRow = kChunk / 2;         // u32 (bf16 pairs) per x row in the chunk
  constexpr int kXStride = kXRow + 4;       // +4 u32 puts the 8 fragment rows on distinct banks
  constexpr int kMTiles = kMaxM / 16;
  constexpr int kClusters = kSplitK / kCluster;
  static_assert(kMaxM % 16 == 0 && kNTile % 8 == 0 && kN % kNTile == 0);
  static_assert(kK % (kSplitK * 16) == 0 && (kSteps * kPlanes) % 2 == 0 && kSplitK % kCluster == 0);

  cg::cluster_group cluster = cg::this_cluster();
  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int rank = static_cast<int>(cluster.block_rank());
  const int cl = split / kCluster;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m_tiles = (m + 15) / 16;

  // All weight loads go out before any math.
  const uint4* w_warp = w + ((static_cast<size_t>(n_tile) * kSplitK + split) * kWarps + warp) * kLoads * 32;
  uint4 wv[kLoads];
#pragma unroll
  for (int i = 0; i < kLoads; ++i) wv[i] = __ldg(w_warp + i * 32 + lane);

  __shared__ uint32_t xs[kMaxM * kXStride];
  __shared__ float pbuf[kMaxM * kNTile];  // this CTA's partial; its cluster peers read it through DSMEM
  __shared__ int is_last;
  const size_t x_col0 = static_cast<size_t>(split) * kXRow;
  for (int i = threadIdx.x; i < m_tiles * 16 * kXRow; i += kThreads) {
    const int r = i / kXRow;
    const int c = i - r * kXRow;
    xs[r * kXStride + c] = r < m ? x[static_cast<size_t>(r) * (kK / 2) + x_col0 + c] : 0u;
  }
  __syncthreads();

  // The m16 tiles share each weight fragment. Two planes (hi/lo) accumulate into one FP32 accumulator;
  // one plane alternates two accumulators by step parity to halve the dependent mma chain.
  constexpr int kAccs = kPlanes == 1 ? 2 : 1;
  float acc[kMTiles][kAccs][4] = {};
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    uint32_t b0, b1;
    if constexpr (kPlanes == 2) {
      b0 = wv[s].x;
      b1 = wv[s].y;
    } else {
      b0 = (s & 1) ? wv[s / 2].z : wv[s / 2].x;
      b1 = (s & 1) ? wv[s / 2].w : wv[s / 2].y;
    }
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < m_tiles) {
        const uint32_t* r0 = xs + (mt * 16 + g) * kXStride + s * 8;
        const uint32_t* r1 = r0 + 8 * kXStride;
        const uint32_t a0 = r0[t], a1 = r1[t], a2 = r0[t + 4], a3 = r1[t + 4];
        mma_bf16_16816(acc[mt][s % kAccs], a0, a1, a2, a3, b0, b1);
        if constexpr (kPlanes == 2) mma_bf16_16816(acc[mt][0], a0, a1, a2, a3, wv[s].z, wv[s].w);
      }
    }
  }

  const int col = warp * 8 + 2 * t;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    float c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) c[j] = kAccs == 2 ? acc[mt][0][j] + acc[mt][kAccs - 1][j] : acc[mt][0][j];
    const int r = mt * 16 + g;
    if (r < m) *reinterpret_cast<float2*>(pbuf + r * kNTile + col) = make_float2(c[0], c[1]);
    if (r + 8 < m) *reinterpret_cast<float2*>(pbuf + (r + 8) * kNTile + col) = make_float2(c[2], c[3]);
  }
  // Every CTA's partial is complete and visible to its cluster before anyone reads it.
  cluster.sync();

  // Each rank reduces one slice of the m x kNTile outputs over the kCluster partials, in rank order.
  const int total = m * kNTile;
  const int per_rank = (total + kCluster - 1) / kCluster;
  const int beg = rank * per_rank;
  const int end = min(total, beg + per_rank);
  float* gpart = partials + (static_cast<size_t>(n_tile) * kClusters + cl) * kMaxM * kNTile;
  for (int i = beg + threadIdx.x; i < end; i += kThreads) {
    float v[kCluster];
#pragma unroll
    for (int p = 0; p < kCluster; ++p) v[p] = cluster.map_shared_rank(pbuf, p)[i];
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < kCluster; ++p) sum += v[p];
    if constexpr (kClusters == 1) {
      const size_t o = static_cast<size_t>(i / kNTile) * kN + n_tile * kNTile + i % kNTile;
      if constexpr (kOutBF16) reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(sum);
      else reinterpret_cast<float*>(out)[o] = sum;
    } else {
      gpart[i] = sum;
    }
  }
  // Peers' shared memory must stay alive until every rank has finished reading it.
  cluster.sync();
  if constexpr (kClusters > 1) {
    // This slice's cluster partial must be visible device-wide before it is counted.
    __threadfence();
    __syncthreads();
    int* counter = counters + n_tile * kCluster + rank;
    if (threadIdx.x == 0) is_last = atomicAdd(counter, 1) == kClusters - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    // Fixed summation order keeps the result deterministic; __ldcg reads L2, never a stale L1 line.
    for (int i = beg + threadIdx.x; i < end; i += kThreads) {
      float v[kClusters];
#pragma unroll
      for (int c = 0; c < kClusters; ++c)
        v[c] = __ldcg(partials + (static_cast<size_t>(n_tile) * kClusters + c) * kMaxM * kNTile + i);
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < kClusters; ++c) sum += v[c];
      const size_t o = static_cast<size_t>(i / kNTile) * kN + n_tile * kNTile + i % kNTile;
      if constexpr (kOutBF16) reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16_rn(sum);
      else reinterpret_cast<float*>(out)[o] = sum;
    }
    // Reset only after this slice's output is written, so the next launch starts from zero.
    __syncthreads();
    if (threadIdx.x == 0) *counter = 0;
  }
}

// Streaming variant for weights too large to hold in registers (one BF16 plane, BF16 out). Each CTA's
// weights arrive in rounds of kRoundLoads uint4 per thread through a kDepth-stage cp.async ring in shared
// memory, so up to kDepth rounds are in flight whatever the compiler does with registers (register
// prefetching was sunk to the uses: 106 regs in fbf7e645654f4cf2). Each thread copies and reads only its
// own ring slots, so cp.async.wait_group alone orders them. x for the CTA's K range also sits in dynamic
// shared memory. One cluster spans the K-splits of an N-tile (kCluster == kSplitK): the DSMEM reduce
// writes the output.
template <int kN, int kK, int kNTile, int kSplitK, int kMaxM, int kRoundLoads, int kDepth>
__global__ void __launch_bounds__(kNTile / 8 * 32, 1)
skinny_stream_kernel(const uint32_t* __restrict__ x, const uint4* __restrict__ w, __nv_bfloat16* __restrict__ out,
                     int m) {
  constexpr int kWarps = kNTile / 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunk = kK / kSplitK;
  constexpr int kSteps = kChunk / 16;
  constexpr int kLoads = kSteps / 2;
  constexpr int kRounds = kLoads / kRoundLoads;
  constexpr int kXRow = kChunk / 2;
  constexpr int kXStride = kXRow + 4;
  constexpr int kMTiles = kMaxM / 16;
  static_assert(kLoads % kRoundLoads == 0 && kRounds >= kDepth && kDepth >= 2 && kMaxM % 16 == 0);

  extern __shared__ uint32_t xs[];  // [kMaxM][kXStride]
  __shared__ float pbuf[kMaxM * kNTile];
  cg::cluster_group cluster = cg::this_cluster();
  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int rank = static_cast<int>(cluster.block_rank());
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m_tiles = (m + 15) / 16;

  // x first, as async 16 B copies (zero-filled for rows >= m): a plain load->store loop serializes every
  // iteration behind the weight stream (604d485b01b94e1b). One wait before the math.
  static_assert((kXStride * 4) % 16 == 0 && kXRow % 4 == 0);
  constexpr int kXVecs = kXRow / 4;
  const size_t x_col0 = static_cast<size_t>(split) * kXRow;
  for (int i = threadIdx.x; i < m_tiles * 16 * kXVecs; i += kThreads) {
    const int r = i / kXVecs;
    const int c = (i - r * kXVecs) * 4;
    const uint32_t* src = x + static_cast<size_t>(r < m ? r : 0) * (kK / 2) + x_col0 + c;
    cp_async_16(xs + r * kXStride + c, src, r < m);
  }
  cp_async_commit();

  const uint4* w_warp = w + ((static_cast<size_t>(n_tile) * kSplitK + split) * kWarps + warp) * kLoads * 32;
  // Ring after x: [stage][load][thread] uint4, conflict-free 16 B per thread.
  uint4* ring = reinterpret_cast<uint4*>(xs + kMaxM * kXStride);
  auto issue_round = [&](int rd) {
#pragma unroll
    for (int i = 0; i < kRoundLoads; ++i)
      cp_async_16(ring + ((rd % kDepth) * kRoundLoads + i) * kThreads + threadIdx.x,
                  w_warp + (rd * kRoundLoads + i) * 32 + lane, true);
  };
#pragma unroll
  for (int rd = 0; rd < kDepth; ++rd) {
    issue_round(rd);
    cp_async_commit();
  }

  float acc[kMTiles][2][4] = {};
#pragma unroll
  for (int rd = 0; rd < kRounds; ++rd) {
    // Groups so far: x, then rounds 0..rd+kDepth-1; leaving the newest kDepth-1 pending means x and round rd
    // have landed (for this thread).
    cp_async_wait_group<kDepth - 1>();
    if (rd == 0) __syncthreads();  // x was staged by every thread
#pragma unroll
    for (int j = 0; j < 2 * kRoundLoads; ++j) {
      const int s = rd * 2 * kRoundLoads + j;
      const uint4 v = ring[((rd % kDepth) * kRoundLoads + j / 2) * kThreads + threadIdx.x];
      const uint32_t b0 = (j & 1) ? v.z : v.x;
      const uint32_t b1 = (j & 1) ? v.w : v.y;
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        if (mt < m_tiles) {
          const uint32_t* r0 = xs + (mt * 16 + g) * kXStride + s * 8;
          const uint32_t* r1 = r0 + 8 * kXStride;
          mma_bf16_16816(acc[mt][j & 1], r0[t], r1[t], r0[t + 4], r1[t + 4], b0, b1);
        }
      }
    }
    // Refill this slot with round rd+kDepth; its old contents are already in the mma operands. An empty
    // group past the last round keeps the wait_group count uniform.
    if (rd + kDepth < kRounds) issue_round(rd + kDepth);
    cp_async_commit();
  }

  const int col = warp * 8 + 2 * t;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int r = mt * 16 + g;
    if (r < m)
      *reinterpret_cast<float2*>(pbuf + r * kNTile + col) =
          make_float2(acc[mt][0][0] + acc[mt][1][0], acc[mt][0][1] + acc[mt][1][1]);
    if (r + 8 < m)
      *reinterpret_cast<float2*>(pbuf + (r + 8) * kNTile + col) =
          make_float2(acc[mt][0][2] + acc[mt][1][2], acc[mt][0][3] + acc[mt][1][3]);
  }
  cluster.sync();
  const int total = m * kNTile;
  const int per_rank = (total + kSplitK - 1) / kSplitK;
  const int beg = rank * per_rank;
  const int end = min(total, beg + per_rank);
  for (int i = beg + threadIdx.x; i < end; i += kThreads) {
    float v[kSplitK];
#pragma unroll
    for (int p = 0; p < kSplitK; ++p) v[p] = cluster.map_shared_rank(pbuf, p)[i];
    float sum = 0.f;
#pragma unroll
    for (int p = 0; p < kSplitK; ++p) sum += v[p];
    out[static_cast<size_t>(i / kNTile) * kN + n_tile * kNTile + i % kNTile] = __float2bfloat16_rn(sum);
  }
  // Peers' shared memory must stay alive until every rank has finished reading it.
  cluster.sync();
}

template <int kN, int kK, int kNTile, int kSplitK, int kCluster, int kMaxM, int kPlanes, bool kOutBF16>
static void launch_skinny(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                          cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kSplitK, kN / kNTile, 1);
  cfg.blockDim = dim3(kNTile / 8 * 32, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kCluster;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, skinny_kernel<kN, kK, kNTile, kSplitK, kCluster, kMaxM, kPlanes, kOutBF16>,
                     static_cast<const uint32_t*>(x), static_cast<const uint4*>(w), out, partials, counters, m);
}

void launch_skinny_router(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                          cudaStream_t stream) {
  launch_skinny<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_CLUSTER, ROUTER_MAX_M, 2, false>(
      x, w, out, partials, counters, m, stream);
}

void launch_skinny_router_small(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream) {
  launch_skinny<ROUTER_SMALL_N, ROUTER_SMALL_K, ROUTER_SMALL_N_TILE, ROUTER_SMALL_SPLIT_K, ROUTER_SMALL_CLUSTER,
                ROUTER_SMALL_MAX_M, 2, false>(x, w, out, partials, counters, m, stream);
}

void launch_skinny_unpool_slice(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream) {
  launch_skinny<UNPOOL_SLICE_N, UNPOOL_SLICE_K, UNPOOL_SLICE_N_TILE, UNPOOL_SLICE_SPLIT_K, UNPOOL_SLICE_CLUSTER,
                UNPOOL_SLICE_MAX_M, 1, true>(x, w, out, partials, counters, m, stream);
}

// qkv: rounds of 8 uint4 per thread, 4 register buffers (3 rounds, ~110 KB per SM, in flight).
#define QKV_STREAM_KERNEL skinny_stream_kernel<QKV_N, QKV_K, QKV_N_TILE, QKV_SPLIT_K, QKV_MAX_M, 8, 4>

// Registers, local (spill) bytes and static smem of the qkv streaming kernel, then the router kernel.
void skinny_kernel_attrs(int* out) {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, QKV_STREAM_KERNEL);
  out[0] = a.numRegs;
  out[1] = static_cast<int>(a.localSizeBytes);
  out[2] = static_cast<int>(a.sharedSizeBytes);
  cudaFuncGetAttributes(
      &a, skinny_kernel<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_CLUSTER, ROUTER_MAX_M, 2, false>);
  out[3] = a.numRegs;
  out[4] = static_cast<int>(a.localSizeBytes);
  out[5] = static_cast<int>(a.sharedSizeBytes);
}

void launch_skinny_qkv(const void* x, const void* w, void* out, int m, cudaStream_t stream) {
  auto kernel = QKV_STREAM_KERNEL;
  // x [QKV_MAX_M][K/split/2 + 4] u32, then the ring: 4 stages x 8 uint4 x threads.
  constexpr int smem = QKV_MAX_M * (QKV_K / QKV_SPLIT_K / 2 + 4) * 4 + 4 * 8 * (QKV_N_TILE / 8 * 32) * 16;
  static bool configured = false;  // a function attribute, set once before the first (eager) launch
  if (!configured) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(QKV_SPLIT_K, QKV_N / QKV_N_TILE, 1);
  cfg.blockDim = dim3(QKV_N_TILE / 8 * 32, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = QKV_SPLIT_K;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kernel, static_cast<const uint32_t*>(x), static_cast<const uint4*>(w),
                     static_cast<__nv_bfloat16*>(out), m);
}
"""

SKINNY_CPP = r"""
#include <ATen/cuda/CUDAContext.h>

void launch_skinny_router(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                          cudaStream_t stream);
void launch_skinny_router_small(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream);
void launch_skinny_unpool_slice(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream);
void launch_skinny_qkv(const void* x, const void* w, void* out, int m, cudaStream_t stream);
void skinny_kernel_attrs(int* out);

std::vector<int64_t> skinny_attrs() {
  int a[6] = {};
  skinny_kernel_attrs(a);
  return std::vector<int64_t>(a, a + 6);
}

static void check_x(const torch::Tensor& x, int64_t max_m, int64_t k) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= max_m && x.size(1) == k);
}

torch::Tensor skinny_router(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters) {
  check_x(x, ROUTER_MAX_M, ROUTER_K);
  auto out = torch::empty({x.size(0), ROUTER_N}, x.options().dtype(torch::kFloat32));
  launch_skinny_router(x.data_ptr(), w.data_ptr(), out.data_ptr(), partials.data_ptr<float>(),
                       counters.data_ptr<int>(), static_cast<int>(x.size(0)), at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor skinny_router_small(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters) {
  check_x(x, ROUTER_SMALL_MAX_M, ROUTER_SMALL_K);
  auto out = torch::empty({x.size(0), ROUTER_SMALL_N}, x.options().dtype(torch::kFloat32));
  launch_skinny_router_small(x.data_ptr(), w.data_ptr(), out.data_ptr(), partials.data_ptr<float>(),
                             counters.data_ptr<int>(), static_cast<int>(x.size(0)), at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor skinny_qkv(torch::Tensor x, torch::Tensor w) {
  check_x(x, QKV_MAX_M, QKV_K);
  auto out = torch::empty({x.size(0), QKV_N}, x.options());
  launch_skinny_qkv(x.data_ptr(), w.data_ptr(), out.data_ptr(), static_cast<int>(x.size(0)),
                    at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor skinny_unpool_slice(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters) {
  check_x(x, UNPOOL_SLICE_MAX_M, UNPOOL_SLICE_K);
  auto out = torch::empty({x.size(0), UNPOOL_SLICE_N}, x.options());
  launch_skinny_unpool_slice(x.data_ptr(), w.data_ptr(), out.data_ptr(), partials.data_ptr<float>(),
                             counters.data_ptr<int>(), static_cast<int>(x.size(0)), at::cuda::getCurrentCUDAStream());
  return out;
}
"""


def _skinny_defines() -> list:
    defines = []
    for name, prefix in SKINNY_PREFIXES.items():
        c = SKINNY_CONFIGS[name]
        defines += [f"-D{prefix}_N={c['n']}", f"-D{prefix}_K={c['k']}", f"-D{prefix}_N_TILE={c['n_tile']}",
                    f"-D{prefix}_SPLIT_K={c['split_k']}", f"-D{prefix}_CLUSTER={c['cluster']}",
                    f"-D{prefix}_MAX_M={c['max_m']}"]
    return defines


def _build_skinny_module():
    defines = _skinny_defines()
    tag = "_".join(f"{c['n_tile']}x{c['split_k']}c{c['cluster']}m{c['max_m']}" for c in SKINNY_CONFIGS.values())
    t0 = time.perf_counter()
    mod = cpp_extension.load_inline(
        name=f"muse_skinny_{tag}", cpp_sources=SKINNY_CPP, cuda_sources=SKINNY_CUDA,
        functions=["skinny_router", "skinny_router_small", "skinny_unpool_slice", "skinny_qkv", "skinny_attrs"],
        extra_cflags=["-O3", *defines],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", *defines],
        verbose=False)
    print(f"[skinny] load_inline build {time.perf_counter() - t0:.1f} s", flush=True)
    a = mod.skinny_attrs()
    print(f"[skinny] qkv stream kernel: {a[0]} regs, {a[1]} B local (spills), {a[2]} B static smem; "
          f"router kernel: {a[3]} regs, {a[4]} B local, {a[5]} B static smem", flush=True)
    return mod


def _pack_skinny(planes: list, cfg: dict) -> torch.Tensor:
    """BF16 planes [N, K] -> int32 laid out as the kernel's [n_tile][split][warp][load][lane] uint4 fragments.
    A fragment's row g is an output column n, its column t a pair of k: kpair = (split, step, b0/b1, t)."""
    n, k, n_tile, split_k = cfg["n"], cfg["k"], cfg["n_tile"], cfg["split_k"]
    n_tiles, warps, steps = n // n_tile, n_tile // 8, k // (split_k * 16)
    pairs = torch.stack(planes).contiguous().view(torch.int32)  # [P, N, K/2]
    if len(planes) == 2:  # uint4 = (plane, b0/b1) of one step
        pairs = pairs.view(2, n_tiles, warps, 8, split_k, steps, 2, 4)
        return pairs.permute(1, 4, 2, 5, 3, 7, 0, 6).contiguous().view(-1)
    # One plane: uint4 = (step parity, b0/b1) of two consecutive steps.
    pairs = pairs.view(n_tiles, warps, 8, split_k, steps // 2, 2, 2, 4)
    return pairs.permute(0, 3, 1, 4, 2, 7, 5, 6).contiguous().view(-1)


def _skinny_workspace(cfg: dict) -> tuple:
    n_tiles = cfg["n"] // cfg["n_tile"]
    partials = torch.empty(n_tiles * (cfg["split_k"] // cfg["cluster"]) * cfg["max_m"] * cfg["n_tile"], device="cuda")
    counters = torch.zeros(n_tiles * cfg["cluster"], dtype=torch.int32, device="cuda")
    return partials, counters


def _router_skinny(x: torch.Tensor, state: dict) -> torch.Tensor:
    return state["skinny_mod"].skinny_router(x, state["router_packed"], *state["router_ws"])


def _router_small_skinny(x: torch.Tensor, state: dict) -> torch.Tensor:
    return state["skinny_mod"].skinny_router_small(x, state["router_packed"], *state["router_small_ws"])


def _qkv_skinny(x: torch.Tensor, state: dict) -> torch.Tensor:
    return state["skinny_mod"].skinny_qkv(x, state["qkv_packed"])


def _unpool_slice_skinny(x: torch.Tensor, state: dict) -> torch.Tensor:
    return state["skinny_mod"].skinny_unpool_slice(x, state["unpool_slice_packed"], *state["unpool_slice_ws"])


def _validate_graph(fn, w_ref: torch.Tensor, ms: tuple, k: int, tol: float, probe_tol: float, what: str) -> None:
    """Replay fn as a CUDA graph on fresh inputs (5x per m, each with a probe row), against an FP64 reference."""
    gen = torch.Generator(device="cuda").manual_seed(4242)
    w = w_ref.double()
    for m in ms:
        x = torch.randn(m, k, generator=gen, device="cuda").to(torch.bfloat16)
        fn(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(x)
        worst = (0.0, 0.0)
        for rep in range(5):
            fresh = torch.randn(m, k, generator=gen, device="cuda")
            fresh[0].zero_()
            fresh[0, (rep * 1237) % k] = 2.0 ** (3 + rep)  # probe row: output is a weight column
            x.copy_(fresh.to(torch.bfloat16))
            graph.replay()
            ref = x.double() @ w.T
            err = float((out.double() - ref).norm() / ref.norm())
            probe = float((out[0].double() - ref[0]).norm() / ref[0].norm())
            if not err < tol or not probe < probe_tol:
                raise RuntimeError(f"{what} graph replay m={m} rep={rep}: rel err {err:.2e}, probe {probe:.2e}")
            worst = (max(worst[0], err), max(worst[1], probe))
        print(f"[{what}] m={m}: 5 graph replays, max rel err {worst[0]:.1e}, probe {worst[1]:.1e}", flush=True)


POOLER_N, POOLER_K = 4096, 8192
# Pooler at m <= POOLER_TRITON_MAX_M runs on the Triton kernel; above it cuBLAS. At m=32 the best
# swept Triton config only ties cuBLAS (x is re-read by every CTA); check ebaff27a21214977.
POOLER_TRITON_MAX_M = 16
# One fixed config per token bucket (BLOCK_T = m padded to a tl.dot-legal 16 or 32).
# BLOCK_M = weight rows per CTA; N / BLOCK_M CTAs, each streaming BLOCK_M x K of W with no split-K.
POOLER_CONFIGS = {
    16: dict(BLOCK_M=32, BLOCK_K=512, num_stages=4, num_warps=4),
}
# The o projection (N=8192, K=1024) on the same kernel at m <= O_TRITON_MAX_M: 64-row tiles, 128 CTAs.
O_TRITON_MAX_M = 32
O_CONFIGS = {
    16: dict(BLOCK_M=64, BLOCK_K=256, num_stages=4, num_warps=4),
    32: dict(BLOCK_M=64, BLOCK_K=256, num_stages=4, num_warps=4),
}
# Sweep configs in prepare(), print cuBLAS's grids and Triton's Hopper features (diagnostics only).
POOLER_PROFILE = False
# Time every scored BF16 case under several backends in prepare() (diagnostics only; nothing is kept).
BREADTH_PROFILE = False
PREPARE_DIAG_BUDGET_S = 240  # stop optional diagnostics past this, inside prepare()'s 300 s
POOLER_SWEEP = [  # (BLOCK_M, BLOCK_K, num_stages, num_warps)
    (32, 256, 4, 4),
    (32, 128, 6, 4),
    (32, 256, 6, 4),
    (32, 512, 4, 4),
    (32, 256, 8, 4),
]


@triton.jit(do_not_specialize=["m"])
def _pooler_kernel(w_ptr, x_ptr, out_ptr, m, N: tl.constexpr, K: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[m, N] = x[m, K] @ W[N, K]^T as out^T = W @ x^T: W rows are the MMA's M side, tokens its N side."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    toks = tl.arange(0, BLOCK_T)
    acc = tl.zeros((BLOCK_M, BLOCK_T), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + rows[:, None] * K + ks[None, :])
        xt = tl.load(x_ptr + toks[None, :] * K + ks[:, None], mask=toks[None, :] < m, other=0.0)
        acc = tl.dot(w, xt, acc)
    tl.store(out_ptr + toks[None, :] * N + rows[:, None], acc.to(tl.bfloat16), mask=toks[None, :] < m)


def _pooler_bucket(m: int) -> int:
    return 16 if m <= 16 else 32


def _pooler_launch(x: torch.Tensor, w: torch.Tensor, cfg: dict):
    m, (n, k) = x.shape[0], w.shape
    bucket = _pooler_bucket(m)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    compiled = _pooler_kernel[(n // cfg["BLOCK_M"],)](
        w, x, out, m, N=n, K=k, BLOCK_M=cfg["BLOCK_M"], BLOCK_T=bucket, BLOCK_K=cfg["BLOCK_K"],
        num_stages=cfg["num_stages"], num_warps=cfg["num_warps"])
    return out, compiled


def _pooler_triton(x: torch.Tensor, w: torch.Tensor, cfg: dict = None, configs: dict = None) -> torch.Tensor:
    return _pooler_launch(x, w, cfg or (configs or POOLER_CONFIGS)[_pooler_bucket(x.shape[0])])[0]


def _pooler_check(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor, what: str) -> tuple:
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    probe = float((out[0].double() - ref[0]).norm() / ref[0].norm())
    if not err < 5e-3 or not probe < 1e-3:
        raise RuntimeError(f"pooler {what}: rel err {err:.2e}, probe {probe:.2e}")
    return err, probe


def _pooler_input(m: int, gen: torch.Generator, rep: int = 0, k: int = POOLER_K) -> torch.Tensor:
    """Fresh contiguous [m, K] bf16, as generate_input makes them; row 0 is a probe (one power of two)."""
    x = torch.randn(m, k, generator=gen, device="cuda")
    x[0].zero_()
    x[0, (rep * 1237 + 11) % k] = 2.0 ** (3 + rep % 5)
    return x.to(torch.bfloat16)


def _validate_pooler(w: torch.Tensor, configs: dict = None, ms: tuple = (1, 7, 8, 16), what: str = "pooler") -> None:
    """Compile every token bucket and replay each as a CUDA graph on fresh inputs, before any capture."""
    gen = torch.Generator(device="cuda").manual_seed(5150)
    k = w.shape[1]
    for m in ms:
        x = _pooler_input(m, gen, k=k)
        _pooler_check(_pooler_triton(x, w, configs=configs), x, w, f"{what} eager m={m}")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _pooler_triton(x, w, configs=configs)
        errs = []
        for rep in range(5):
            x.copy_(_pooler_input(m, gen, rep, k=k))
            graph.replay()
            errs.append(_pooler_check(out, x, w, f"{what} graph m={m} rep={rep}"))
        print(f"[{what}] m={m}: graph replays (rel err, probe) max {max(e for e, _ in errs):.1e}, "
              f"{max(p for _, p in errs):.1e}", flush=True)


def _time_cold_us(fn, flush: torch.Tensor, reps: int = 15) -> float:
    """Median GPU time of fn() with a cold L2: a 128 MB *read* before every call, as the judge does (a write
    would leave dirty lines whose write-back competes with fn), then a GPU spin so the launch is queued
    before the start event fires."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(reps):
        flush.sum()
        torch.cuda._sleep(200_000)  # ~100 us at 1.98 GHz, longer than the Python launch path
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return sorted(times)[len(times) // 2]


def _sweep_pooler(w: torch.Tensor) -> None:
    flush = torch.zeros(32 * 2**20, dtype=torch.float32, device="cuda")  # 128 MB, > the 60 MB L2
    gen = torch.Generator(device="cuda").manual_seed(77)
    ms = (1, 8, 16, 32)
    xs = {m: _pooler_input(m, gen) for m in ms}
    print("[pooler sweep] cold-L2 (read flush) GPU us, event timing. W in flight = BLOCK_M*BLOCK_K*2*stages per CTA",
          flush=True)
    row = {m: _time_cold_us(lambda m=m: xs[m] @ w.T, flush) for m in ms}
    print("[pooler sweep] cuBLAS " + "  ".join(f"m={m}:{row[m]:6.2f}" for m in ms), flush=True)
    for bm, bk, stages, warps in POOLER_SWEEP:
        cfg = dict(BLOCK_M=bm, BLOCK_K=bk, num_stages=stages, num_warps=warps)
        cells, res = [], {}
        for m in ms:
            try:
                out, compiled = _pooler_launch(xs[m], w, cfg)
                _pooler_check(out, xs[m], w, f"sweep {cfg} m={m}")
                res[_pooler_bucket(m)] = (getattr(getattr(compiled, "metadata", None), "shared", -1024),
                                          getattr(compiled, "n_regs", -1), getattr(compiled, "n_spills", -1))
                t = _time_cold_us(lambda m=m: _pooler_launch(xs[m], w, cfg), flush)
                cells.append(f"m={m}:{t:6.2f}")
            except Exception as e:
                cells.append(f"m={m}: {type(e).__name__}")
        in_flight_kb = bm * bk * 2 * stages // 1024
        meta = "  ".join(f"T{b}: smem {s // 1024} KB regs {r} spills {sp}" for b, (s, r, sp) in sorted(res.items()))
        print(f"[pooler sweep] {bm},{bk},{stages},{warps} ({POOLER_N // bm} CTAs, W in flight {in_flight_kb} KB) "
              + "  ".join(cells) + f"  | {meta}", flush=True)
    del flush


def _report_triton_hopper_features() -> None:
    """What this Triton offers for TMA and warp specialization (feature presence only)."""
    import inspect

    feats = {"triton": triton.__version__,
             "tl.make_tensor_descriptor (device-side TMA)": hasattr(tl, "make_tensor_descriptor"),
             "tl.load_tensor_descriptor": hasattr(tl, "load_tensor_descriptor"),
             "triton.set_allocator (scratch for device descriptors)": hasattr(triton, "set_allocator")}
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor  # noqa: F401
        feats["triton.tools.tensor_descriptor.TensorDescriptor (host-side TMA)"] = True
    except Exception as e:
        feats["triton.tools.tensor_descriptor.TensorDescriptor (host-side TMA)"] = f"no ({type(e).__name__})"
    try:
        feats["tl.range params"] = list(inspect.signature(tl.range.__init__).parameters)[1:]
    except Exception as e:
        feats["tl.range params"] = f"n/a ({type(e).__name__})"
    print(f"[triton hopper] {feats}", flush=True)


def _report_cublas_pooler_grids(w: torch.Tensor) -> None:
    """cuBLAS's kernels for the pooler at every scored m, with grid/block from a torch.profiler trace."""
    from torch.profiler import ProfilerActivity, profile

    gen = torch.Generator(device="cuda").manual_seed(3)
    for m in (1, 8, 16, 32, 128, 256):
        x = torch.randn(m, POOLER_K, generator=gen, device="cuda").to(torch.bfloat16)
        x @ w.T
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            x @ w.T
            torch.cuda.synchronize()
        path = os.path.join(tempfile.mkdtemp(), "trace.json")
        prof.export_chrome_trace(path)
        for ev in json.load(open(path)).get("traceEvents", []):
            if ev.get("cat") == "kernel":
                a = ev.get("args", {})
                print(f"[cublas pooler] m={m}: {ev.get('name', '')[:58]} grid {a.get('grid')} block {a.get('block')} "
                      f"regs {a.get('registers per thread')} smem {a.get('shared memory')}", flush=True)


BREADTH_SHAPES = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
BREADTH_M = (1, 8, 16, 32, 128, 256)
BREADTH_SMALL_CFGS = [(16, 512, 4, 4), (32, 512, 4, 4), (64, 256, 4, 4)]  # BLOCK_M, BLOCK_K, stages, warps
BREADTH_LARGE_CFGS = [(64, 128, 64, 4, 4), (128, 128, 64, 4, 8), (128, 64, 128, 3, 8)]  # + BLOCK_T second


@triton.jit(do_not_specialize=["m"])
def _gemm_probe_kernel(w_ptr, x_ptr, out_ptr, m, N: tl.constexpr, K: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_K: tl.constexpr):
    """Profiling-only copy of _pooler_kernel with a token-tile grid axis, for any N, K and m."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    toks = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    acc = tl.zeros((BLOCK_M, BLOCK_T), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + rows[:, None] * K + ks[None, :])
        xt = tl.load(x_ptr + toks[None, :] * K + ks[:, None], mask=toks[None, :] < m, other=0.0)
        acc = tl.dot(w, xt, acc)
    tl.store(out_ptr + toks[None, :] * N + rows[:, None], acc.to(tl.bfloat16), mask=toks[None, :] < m)


def _probe_launch(x: torch.Tensor, w: torch.Tensor, bm: int, bt: int, bk: int, stages: int, warps: int):
    m, (n, k) = x.shape[0], w.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _gemm_probe_kernel[(n // bm, triton.cdiv(m, bt))](w, x, out, m, N=n, K=k, BLOCK_M=bm, BLOCK_T=bt, BLOCK_K=bk,
                                                      num_stages=stages, num_warps=warps)
    return out


def _profile_breadth(weights: Weights, t_prepare0: float) -> None:
    """Cold-L2 (read flush) event timing of every scored BF16 case: cuBLAS, cuBLASLt, [K, N] weight layout,
    the Triton streaming kernel's configs, and SGLang's Hopper GEMV at m=1. Prints; nothing is kept."""
    flush = torch.zeros(32 * 2**20, dtype=torch.float32, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(99)
    try:
        from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv, use_hopper_bf16_gemv
    except Exception as e:
        hopper_bf16_gemv = use_hopper_bf16_gemv = None
        print(f"[breadth] hopper_bf16_gemv unavailable: {type(e).__name__}: {e}", flush=True)
    default_blas = torch.backends.cuda.preferred_blas_library()
    print("[breadth] cold-L2 (read flush) event-timed GPU us; cfg = BLOCK_M,BLOCK_T,BLOCK_K,stages,warps", flush=True)
    for layer, (n_full, k) in BREADTH_SHAPES.items():
        w_full = weights[layer]
        wt_full = w_full.t().contiguous()
        for m in BREADTH_M:
            if time.perf_counter() - t_prepare0 > PREPARE_DIAG_BUDGET_S:
                print(f"[breadth] budget reached; skipped {layer} m>={m} and later layers", flush=True)
                del flush
                return
            n = 1024 if layer == "unpooler" and m <= 8 else n_full
            w, wt = w_full[:n], wt_full[:, :n]
            x = torch.randn(m, k, generator=gen, device="cuda").to(torch.bfloat16)
            ref = x.double() @ w.double().T
            cells = {}
            cells["cublas"] = _time_cold_us(lambda: x @ w.T, flush)
            try:
                torch.backends.cuda.preferred_blas_library("cublaslt")
                cells["cublaslt"] = _time_cold_us(lambda: x @ w.T, flush)
            finally:
                torch.backends.cuda.preferred_blas_library(default_blas)
            cells["w[K,N]"] = _time_cold_us(lambda: x @ wt, flush)
            cfgs = ([(bm, 16 if m <= 16 else 32, bk, s, nw) for bm, bk, s, nw in BREADTH_SMALL_CFGS] if m <= 32
                    else list(BREADTH_LARGE_CFGS))
            best = None
            for bm, bt, bk, s, nw in cfgs:
                if n % bm or k % bk:
                    continue
                try:
                    out = _probe_launch(x, w, bm, bt, bk, s, nw)
                    err = float((out.double() - ref).norm() / ref.norm())
                    if not err < 5e-3:
                        cells[f"triton {bm},{bt},{bk},{s},{nw}"] = f"err {err:.1e}"
                        continue
                    t = _time_cold_us(lambda: _probe_launch(x, w, bm, bt, bk, s, nw), flush)
                    cells[f"triton {bm},{bt},{bk},{s},{nw}"] = t
                    best = t if best is None or t < best else best
                except Exception as e:
                    cells[f"triton {bm},{bt},{bk},{s},{nw}"] = type(e).__name__
            if hopper_bf16_gemv is not None and use_hopper_bf16_gemv(m, n, k):
                try:
                    out = hopper_bf16_gemv(x, w)
                    err = float((out.double() - ref).norm() / ref.norm())
                    cells["sglang_gemv"] = _time_cold_us(lambda: hopper_bf16_gemv(x, w), flush) if err < 5e-3 \
                        else f"err {err:.1e}"
                except Exception as e:
                    cells["sglang_gemv"] = f"{type(e).__name__}: {str(e)[:80]}"
            text = "  ".join(f"{name}={v:.2f}" if isinstance(v, float) else f"{name}={v}" for name, v in cells.items())
            print(f"[breadth] {layer} m={m} n={n}: {text}", flush=True)
        del wt_full
    del flush


def prepare(weights: Weights) -> dict:
    """Called once, untimed, before any case. Repack the weights as you like."""
    t_prepare0 = time.perf_counter()
    state = dict(weights)
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [K, 2N] = [hi | lo] side by side: one BF16 GEMM, FP32 out, then add the halves (m > ROUTER_SKINNY_MAX_M).
    state["router_hi_lo"] = torch.cat([hi.t(), lo.t()], dim=1).contiguous()
    state["skinny_mod"] = _build_skinny_module()
    state["router_packed"] = _pack_skinny([hi, lo], SKINNY_CONFIGS["router"])
    state["router_ws"] = _skinny_workspace(SKINNY_CONFIGS["router"])
    _validate_graph(lambda x: _router_skinny(x, state), router, (1, 8, 16, 17, 32), SKINNY_CONFIGS["router"]["k"],
                    tol=5e-5, probe_tol=1e-4, what="router skinny")
    # router_small shares router's packed weights (same N-tile and split-K), with its own workspace.
    assert all(SKINNY_CONFIGS["router_small"][f] == SKINNY_CONFIGS["router"][f] for f in ("n", "k", "n_tile", "split_k"))
    state["router_small_ws"] = _skinny_workspace(SKINNY_CONFIGS["router_small"])
    _validate_graph(lambda x: _router_small_skinny(x, state), router, (1, 5, 8, 16), SKINNY_CONFIGS["router"]["k"],
                    tol=5e-5, probe_tol=1e-4, what="router small skinny")
    unpool_slice = weights["unpooler"][: SKINNY_CONFIGS["unpool_slice"]["n"]]
    state["unpool_slice_packed"] = _pack_skinny([unpool_slice], SKINNY_CONFIGS["unpool_slice"])
    state["unpool_slice_ws"] = _skinny_workspace(SKINNY_CONFIGS["unpool_slice"])
    _validate_graph(lambda x: _unpool_slice_skinny(x, state), unpool_slice, (1, 5, 8),
                    SKINNY_CONFIGS["unpool_slice"]["k"], tol=5e-3, probe_tol=1e-3, what="unpool slice skinny")
    state["qkv_packed"] = _pack_skinny([weights["qkv_gate"]], SKINNY_CONFIGS["qkv"])
    _validate_graph(lambda x: _qkv_skinny(x, state), weights["qkv_gate"], (1, 7, 8, 16),
                    SKINNY_CONFIGS["qkv"]["k"], tol=5e-3, probe_tol=1e-3, what="qkv skinny")
    # cuBLAS on a [K, N] copy is 1.0-1.7 us faster than on [N, K] for the pooler at every m (bb5939a16508415b).
    state["pooler_kn"] = weights["pooler"].t().contiguous()
    t0 = time.perf_counter()
    _validate_pooler(weights["pooler"])
    _validate_pooler(weights["o"], configs=O_CONFIGS, ms=(1, 7, 8, 16, 17, 32), what="o")
    print(f"[pooler, o] compile + validate {time.perf_counter() - t0:.1f} s", flush=True)
    if POOLER_PROFILE:
        try:
            _report_cublas_pooler_grids(weights["pooler"])
        except Exception as e:  # diagnostics only
            print(f"[cublas pooler] profiler failed: {type(e).__name__}: {e}", flush=True)
        _report_triton_hopper_features()
        _sweep_pooler(weights["pooler"])
    if BREADTH_PROFILE:
        _profile_breadth(weights, t_prepare0)
        print(f"[breadth] prepare() total {time.perf_counter() - t_prepare0:.1f} s", flush=True)
    return state


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    """Return x @ W[:n].T, where W is weights[config["layer"]]: bfloat16, or float32 for the router."""
    x, layer = data["x"], data["config"]["layer"]
    if layer == "router":
        if x.shape[0] <= ROUTER_SMALL_MAX_M:
            return _router_small_skinny(x, state)
        if x.shape[0] <= ROUTER_SKINNY_MAX_M:
            return _router_skinny(x, state)
        n = data["config"]["n"]
        acc = torch.mm(x, state["router_hi_lo"], out_dtype=torch.float32)
        return acc[:, :n] + acc[:, n:]
    if layer == "pooler":
        if x.shape[0] <= POOLER_TRITON_MAX_M:
            return _pooler_triton(x, state["pooler"])
        return x @ state["pooler_kn"]
    if layer == "qkv_gate" and x.shape[0] <= QKV_SKINNY_MAX_M:
        return _qkv_skinny(x, state)
    if layer == "o" and x.shape[0] <= O_TRITON_MAX_M:
        return _pooler_triton(x, state["o"], configs=O_CONFIGS)
    if layer == "unpooler" and UNPOOL_SKINNY_ROUTE and x.shape[0] <= SKINNY_CONFIGS["unpool_slice"]["max_m"] \
            and data["config"]["n"] == SKINNY_CONFIGS["unpool_slice"]["n"]:
        return _unpool_slice_skinny(x, state)
    return x @ state[layer][: data["config"]["n"]].T
