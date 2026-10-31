# okc: problem=muse_moe_w4a16
"""muse_moe_w4a16: routed NVFP4 experts (W4A16), SwiGLU, post-expert RMSNorm, weighted sum.

Two paths:
  * "base": SGLang's Marlin path (baseline.py), kept as the fallback.
  * custom: 3 launches. GEMM1 (persistent, grouped over the active local experts,
    NVFP4 dequant in registers + bf16 mma.sync, gate/up interleaved so SwiGLU is fused
    into the epilogue), GEMM2 (same skeleton; epilogue writes bf16 y and atomically
    accumulates each pair's sum of squares for the RMSNorm), finalize (norm + weighted
    sum per token). Weights are repacked losslessly in prepare() into an mma-fragment
    order (same NVFP4 bits, permuted) so each lane reads one 16-byte word per
    16x64 tile; scales stay FP8 E4M3.
"""

import time
import types
from typing import TypedDict

import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

from nvfp4 import dequantize

PROFILE = True  # diagnostics in prepare(); must be False in anything submitted
# custom config per bs (scored shapes); other bs use _pick_cfg. Fallback when the custom path
# is unavailable: SGLang Marlin, with block_size_m=16 at bs >= 128 (check 1 sweep).
ROUTE = {1: 111, 8: 111, 16: 111, 32: 111, 128: 111, 256: 111}
BASE_BSM = {128: 16, 256: 16}


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


N_EXPERTS = 256
TOP_K = 8
H = 4096
I = 4096
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
POST_NORM_EPS = 1e-8

# ----------------------------------------------------------------------------------------
# CUDA
# ----------------------------------------------------------------------------------------
CPP_DECL = r"""
void moe_gemm(int64_t mode, int64_t cfg, torch::Tensor B, torch::Tensor ids, torch::Tensor W,
              torch::Tensor S, torch::Tensor alpha, torch::Tensor out, torch::Tensor ss,
              torch::Tensor nw, int64_t local_start, int64_t layout);
void moe_finalize(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor tw,
                  torch::Tensor nw, torch::Tensor out, int64_t local_start);
std::vector<int64_t> moe_attrs(int64_t mode, int64_t cfg);
void moe_wg(int64_t mode, int64_t cfg, torch::Tensor B, torch::Tensor ids, torch::Tensor W, torch::Tensor alpha,
            torch::Tensor out, torch::Tensor ss, torch::Tensor nw, int64_t local_start, torch::Tensor wsp,
            torch::Tensor cnt);
void moe_xperm(torch::Tensor x, torch::Tensor y);
std::vector<int64_t> moe_wg_attrs(int64_t mode, int64_t cfg);
"""

CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

#define DEVI __device__ __forceinline__

namespace moe {
constexpr int KDIM = 4096;
constexpr int BK = 256;
constexpr int NK = KDIM / BK;
constexpr int XROW = BK * 2 + 16;   // bytes per token row in a stage (+16 pad: no bank conflicts)
constexpr int NMISC = 172;          // ints: cnt[32] start[33] fill[32] active[32] istart[33] misc[10]

struct Params {
  const uint8_t* B;            // MODE1: hidden [M, 4096] bf16; MODE2: inter [M*8, 4096] bf16
  const int* ids;              // [M*8]
  const uint4* W;              // packed weights [32][MT][64][32] uint4
  const uint8_t* S;            // packed scales  [32][MT][64][64] bytes
  const float* alpha;          // [32] global scale * 256
  __nv_bfloat16* out;          // MODE1: inter [M*8,4096]; MODE2: y [M*8,4096]
  float* ss;                   // [M*8] sum of squares of y*(1+w)
  const __nv_bfloat16* nw;     // [4096] bf16(1 + post_norm_w)
  int M;
  int local_start;
  int layout;                  // 0: tile-major [e][mt][k64][..]; 1: stage-major [e][k256][mt][..]
};

// WT warps own disjoint row tiles (MTW m16 tiles each); KS warps split each stage's 4 K-chunks
// (reduced through smem at the epilogue); ACC independent accumulators shorten the MMA chain.
template <int MODE, int WT, int MTW, int NT, int STAGES, int KS, int ACC>
struct Cfg {
  static constexpr int MT = MODE == 1 ? 512 : 256;   // m16 tiles per expert
  static constexpr int TILE_MT = WT * MTW;
  static constexpr int TPE = MT / TILE_MT;            // work items per expert
  static constexpr int NTHREADS = WT * KS * 32;
  static constexpr int W_STAGE = TILE_MT * 2048;
  static constexpr int S_STAGE = TILE_MT * 256;
  static constexpr int X_STAGE = NT * XROW;
  static constexpr int STAGE = W_STAGE + S_STAGE + X_STAGE;
  static constexpr int RED = (KS - 1) * WT * MTW * (NT / 8) * 4 * 32 * 4;
  static constexpr int SMEM_FIXED = STAGES * STAGE + RED + NMISC * 4;
};

DEVI uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void cp_async16(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVI void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct Cur { int w, k, e, c, ch, tile; };

template <int MODE, int WT, int MTW, int NT, int STAGES, int KS, int ACC>
__global__ void __launch_bounds__(WT * KS * 32) moe_gemm_kernel(const Params p) {
  using C = Cfg<MODE, WT, MTW, NT, STAGES, KS, ACC>;
  constexpr int NTH = C::NTHREADS;
  constexpr int NB = NT / 8;
  static_assert(4 % KS == 0, "KS must divide 4");
  extern __shared__ __align__(16) uint8_t smem[];
  float* s_red = reinterpret_cast<float*>(smem + STAGES * C::STAGE);
  int* s_cnt = reinterpret_cast<int*>(smem + STAGES * C::STAGE + C::RED);
  int* s_start = s_cnt + 32;
  int* s_fill = s_start + 33;
  int* s_active = s_fill + 32;
  int* s_istart = s_active + 32;
  int* s_misc = s_istart + 33;
  int* s_list = s_misc + 10;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wt = warp % WT, ks = warp / WT;
  const int npairs = p.M * 8;
  const int nw = (p.M + 31) >> 5;                                  // bitmap words per expert
  unsigned* s_bits = reinterpret_cast<unsigned*>(s_list + npairs);  // [32][nw] tokens per expert

  // ---- per-CTA sort of this GPU's (token, slot) pairs by local expert, in token order ----
  // The order must be identical in every CTA: token chunks of one expert are separate work
  // items, so every CTA has to partition an expert's pairs into the same chunks.
  if (tid < 32) { s_cnt[tid] = 0; s_fill[tid] = 0; }
  for (int i = tid; i < 32 * nw; i += NTH) s_bits[i] = 0u;
  __syncthreads();
  for (int i = tid; i < npairs; i += NTH) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < 32u) {
      const int tk = i >> 3;
      atomicAdd(&s_cnt[e], 1);
      atomicOr(&s_bits[e * nw + (tk >> 5)], 1u << (tk & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_start[lane] = incl - c;
    if (lane == 31) s_start[32] = incl;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    const int nch = (c + NT - 1) / NT;   // token chunks of this expert (0 if idle)
    int inc2 = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc2, o);
      if (lane >= o) inc2 += v;
    }
    if (c > 0) {
      const int j = __popc(m & ((1u << lane) - 1u));
      s_active[j] = lane;
      s_istart[j] = (inc2 - nch) * C::TPE;   // first work item of this expert
    }
    if (lane == 0) s_misc[0] = __popc(m);
    if (lane == 31) s_misc[1] = inc2 * C::TPE;   // total work items
  }
  __syncthreads();
  for (int i = tid; i < npairs; i += NTH) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < 32u) {
      const int tk = i >> 3;
      const unsigned* row = s_bits + e * nw;
      int rank = __popc(row[tk >> 5] & ((1u << (tk & 31)) - 1u));
      for (int w2 = 0; w2 < (tk >> 5); ++w2) rank += __popc(row[w2]);
      s_list[s_start[e] + rank] = i;
    }
  }
  __syncthreads();
  const int n_active = s_misc[0];
  if (MODE == 1 && blockIdx.x == 0) {
    for (int i = tid; i < s_start[32]; i += NTH) p.ss[s_list[i]] = 0.f;
  }
  const int total_items = s_misc[1];
  if ((int)blockIdx.x >= total_items) return;

  // work item w -> (active expert j, token chunk ch, weight tile); items of one expert are
  // ordered chunk-major so concurrent CTAs share the chunk's activations in L2.
  auto load_item = [&](Cur& cu) {
    if (cu.w < total_items) {
      int j = 0;
      while (j + 1 < n_active && s_istart[j + 1] <= cu.w) ++j;
      cu.e = s_active[j];
      cu.c = s_cnt[cu.e];
      const int r = cu.w - s_istart[j];
      cu.ch = r / C::TPE;
      cu.tile = r - cu.ch * C::TPE;
    }
  };
  auto advance = [&](Cur& cu) {
    if (++cu.k == NK) {
      cu.k = 0;
      cu.w += gridDim.x;
      load_item(cu);
    }
  };
  auto issue = [&](const Cur& cu, int slot) {
    if (cu.w >= total_items) return;
    uint8_t* st = smem + slot * C::STAGE;
    uint8_t* sst = st + C::W_STAGE;
    uint8_t* xst = sst + C::S_STAGE;
    const int mt0 = cu.tile * C::TILE_MT;
    if (p.layout == 0) {
      const size_t tbase = (size_t)cu.e * C::MT + mt0;
      for (int q = tid; q < C::TILE_MT * 128; q += NTH) {
        const int mi = q >> 7, r = q & 127;
        cp_async16(smem_u32(st + q * 16), p.W + ((tbase + mi) * 64 + cu.k * 4) * 32 + r, 16);
      }
      for (int q = tid; q < C::TILE_MT * 16; q += NTH) {
        const int mi = q >> 4, r = q & 15;
        cp_async16(smem_u32(sst + q * 16), p.S + ((tbase + mi) * 64 + cu.k * 4) * 64 + r * 16, 16);
      }
    } else {
      // stage-major: this stage's TILE_MT tiles are one contiguous run (2 KB weights, 256 B scales each)
      const size_t sbase = ((size_t)cu.e * NK + cu.k) * C::MT + mt0;
      const uint4* wsrc = p.W + sbase * 128;
      const uint8_t* ssrc = p.S + sbase * 256;
      for (int q = tid; q < C::TILE_MT * 128; q += NTH) cp_async16(smem_u32(st + q * 16), wsrc + q, 16);
      for (int q = tid; q < C::TILE_MT * 16; q += NTH) cp_async16(smem_u32(sst + q * 16), ssrc + q * 16, 16);
    }
    const int base = cu.ch * NT;
    const int valid = min(NT, cu.c - base);
    const int rows = (valid + 7) & ~7;
    const int* lst = s_list + s_start[cu.e] + base;
    for (int q = tid; q < rows * 32; q += NTH) {
      const int r = q >> 5, ci = q & 31;
      const uint8_t* src = p.B;
      int nb = 0;
      if (r < valid) {
        const int pr = lst[r];
        const int row = (MODE == 1) ? (pr >> 3) : pr;
        src = p.B + (size_t)row * (KDIM * 2) + cu.k * (BK * 2) + ci * 16;
        nb = 16;
      }
      cp_async16(smem_u32(xst + r * XROW + ci * 16), src, nb);
    }
  };

  Cur ic;
  ic.w = blockIdx.x; ic.k = 0; ic.e = 0; ic.c = 1; ic.ch = 0; ic.tile = 0;
  load_item(ic);
  Cur cc = ic;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    issue(ic, s);
    cp_commit();
    advance(ic);
  }

  float acc[ACC][MTW][NB][4];
#pragma unroll
  for (int a = 0; a < ACC; ++a)
#pragma unroll
    for (int m = 0; m < MTW; ++m)
#pragma unroll
      for (int n = 0; n < NB; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[a][m][n][j] = 0.f;

  int slot = 0;
  while (cc.w < total_items) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    {
      int ns = slot + STAGES - 1;
      if (ns >= STAGES) ns -= STAGES;
      issue(ic, ns);
      cp_commit();
      advance(ic);
    }
    const int valid = min(NT, cc.c - cc.ch * NT);
    const int nact = (valid + 7) >> 3;
    {
      const uint8_t* st = smem + slot * C::STAGE;
      const uint8_t* sst = st + C::W_STAGE;
      const uint8_t* xst = sst + C::S_STAGE;
#pragma unroll
      for (int jk = 0; jk < 4 / KS; ++jk) {
        const int kc = ks + jk * KS;
        uint32_t A[MTW][4][4];
#pragma unroll
        for (int m = 0; m < MTW; ++m) {
          const int mi = wt * MTW + m;
          const uint4 wq = *reinterpret_cast<const uint4*>(st + ((mi * 4 + kc) * 32 + lane) * 16);
          const uint32_t sb = *reinterpret_cast<const uint16_t*>(sst + (mi * 4 + kc) * 64 + lane * 2);
          const uint32_t u = __byte_perm(sb, 0u, 0x4140);
          const uint32_t v = ((u << 4) & 0x07F007F0u) + 0x77007700u;
          const uint32_t sg = __byte_perm(v, 0u, 0x1010);
          const uint32_t sg8 = __byte_perm(v, 0u, 0x3232);
          const uint32_t qs[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
          for (int kb = 0; kb < 4; ++kb) {
            const uint32_t q = qs[kb];
            A[m][kb][0] = bmul2(q & 0x81C081C0u, sg);
            A[m][kb][1] = bmul2((q << 3) & 0x81C081C0u, sg8);
            A[m][kb][2] = bmul2(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg);
            A[m][kb][3] = bmul2(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg8);
          }
        }
#pragma unroll
        for (int n = 0; n < NB; ++n) {
          if (n < nact) {
            const uint8_t* xp = xst + (n * 8 + g) * XROW + kc * 128 + t * 32;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 16);
#pragma unroll
            for (int m = 0; m < MTW; ++m) {
              mma_bf16(acc[0][m][n], A[m][0][0], A[m][0][1], A[m][0][2], A[m][0][3], x0.x, x0.y);
              mma_bf16(acc[1 % ACC][m][n], A[m][1][0], A[m][1][1], A[m][1][2], A[m][1][3], x0.z, x0.w);
              mma_bf16(acc[2 % ACC][m][n], A[m][2][0], A[m][2][1], A[m][2][2], A[m][2][3], x1.x, x1.y);
              mma_bf16(acc[3 % ACC][m][n], A[m][3][0], A[m][3][1], A[m][3][2], A[m][3][3], x1.z, x1.w);
            }
          }
        }
      }
    }
    if (cc.k == NK - 1) {
      // ---- epilogue for (item, chunk) ----
#pragma unroll
      for (int a = 1; a < ACC; ++a)
#pragma unroll
        for (int m = 0; m < MTW; ++m)
#pragma unroll
          for (int n = 0; n < NB; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[0][m][n][j] += acc[a][m][n][j];
      if (KS > 1) {
        if (ks > 0) {
#pragma unroll
          for (int m = 0; m < MTW; ++m)
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
              for (int j = 0; j < 4; ++j)
                s_red[(((((ks - 1) * WT + wt) * MTW + m) * NB + n) * 4 + j) * 32 + lane] = acc[0][m][n][j];
        }
        __syncthreads();
        if (ks == 0) {
          for (int kk = 1; kk < KS; ++kk) {
#pragma unroll
            for (int m = 0; m < MTW; ++m)
#pragma unroll
              for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                  acc[0][m][n][j] += s_red[(((((kk - 1) * WT + wt) * MTW + m) * NB + n) * 4 + j) * 32 + lane];
          }
        }
      }
      const int tile = cc.tile;
      const int* lst = s_list + s_start[cc.e] + cc.ch * NT;
      const float al = p.alpha[cc.e];
      if (ks != 0) {
        // K-split partner warps: their partial sums were handed to warp ks == 0
      } else if (MODE == 1) {
#pragma unroll
        for (int m = 0; m < MTW; ++m) {
          const int mt = tile * C::TILE_MT + wt * MTW + m;
          const int i = mt * 8 + g;
#pragma unroll
          for (int n = 0; n < NB; ++n) {
            if (n < nact) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int col = n * 8 + 2 * t + h;
                if (col < valid) {
                  const int pr = lst[col];
                  const float gt = bf16r(acc[0][m][n][h] * al);
                  const float up = bf16r(acc[0][m][n][2 + h] * al);
                  const float v = gt / (1.f + __expf(-gt)) * up;
                  p.out[(size_t)pr * KDIM + i] = __float2bfloat16_rn(v);
                }
              }
            }
          }
        }
      } else {
        float ssum[NB][2];
#pragma unroll
        for (int n = 0; n < NB; ++n) { ssum[n][0] = 0.f; ssum[n][1] = 0.f; }
#pragma unroll
        for (int m = 0; m < MTW; ++m) {
          const int mt = tile * C::TILE_MT + wt * MTW + m;
          const int o0 = mt * 16 + g, o1 = o0 + 8;
          const float w0 = __bfloat162float(p.nw[o0]);
          const float w1 = __bfloat162float(p.nw[o1]);
#pragma unroll
          for (int n = 0; n < NB; ++n) {
            if (n < nact) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int col = n * 8 + 2 * t + h;
                if (col < valid) {
                  const int pr = lst[col];
                  const __nv_bfloat16 y0 = __float2bfloat16_rn(acc[0][m][n][h] * al);
                  const __nv_bfloat16 y1 = __float2bfloat16_rn(acc[0][m][n][2 + h] * al);
                  p.out[(size_t)pr * KDIM + o0] = y0;
                  p.out[(size_t)pr * KDIM + o1] = y1;
                  const float z0 = __bfloat162float(y0) * w0;
                  const float z1 = __bfloat162float(y1) * w1;
                  ssum[n][h] += z0 * z0 + z1 * z1;
                }
              }
            }
          }
        }
#pragma unroll
        for (int n = 0; n < NB; ++n) {
          if (n < nact) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              float v = ssum[n][h];
              v += __shfl_xor_sync(0xffffffffu, v, 4);
              v += __shfl_xor_sync(0xffffffffu, v, 8);
              v += __shfl_xor_sync(0xffffffffu, v, 16);
              const int col = n * 8 + 2 * t + h;
              if (g == 0 && col < valid) atomicAdd(p.ss + lst[col], v);
            }
          }
        }
      }
#pragma unroll
      for (int a = 0; a < ACC; ++a)
#pragma unroll
        for (int m = 0; m < MTW; ++m)
#pragma unroll
          for (int n = 0; n < NB; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[a][m][n][j] = 0.f;
    }
    advance(cc);
    slot = (slot + 1 == STAGES) ? 0 : slot + 1;
  }
  cp_wait<0>();
}

__global__ void __launch_bounds__(512) moe_finalize_kernel(
    const __nv_bfloat16* __restrict__ y, const float* __restrict__ ss, const int* __restrict__ ids,
    const float* __restrict__ tw, const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out,
    int local_start) {
  const int tok = blockIdx.x;
  const int o = threadIdx.x * 8;
  float w[8], acc[8];
  {
    const uint4 nv = *reinterpret_cast<const uint4*>(nw + o);
    const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
    for (int j = 0; j < 8; ++j) { w[j] = __bfloat162float(nb[j]); acc[j] = 0.f; }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int pr = tok * 8 + s;
    const int e = ids[pr] - local_start;
    if ((unsigned)e < 32u) {
      const float r = tw[pr] * rsqrtf(ss[pr] * (1.f / 4096.f) + 1e-8f);
      const uint4 yv = *reinterpret_cast<const uint4*>(y + (size_t)pr * KDIM + o);
      const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] += r * (__bfloat162float(yb[j]) * w[j]);
    }
  }
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int j = 0; j < 8; ++j) ob[j] = __float2bfloat16_rn(acc[j]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + o) = ov;
}

template <int MODE, int WT, int MTW, int NT, int STAGES, int KS, int ACC>
void launch_t(const Params& p, cudaStream_t stream) {
  using C = Cfg<MODE, WT, MTW, NT, STAGES, KS, ACC>;
  auto kern = moe_gemm_kernel<MODE, WT, MTW, NT, STAGES, KS, ACC>;
  const size_t smem = (size_t)C::SMEM_FIXED + (size_t)p.M * 8 * 4 + (size_t)32 * ((p.M + 31) / 32) * 4;
  TORCH_CHECK(smem <= 232448, "moe_gemm: smem too large for M=", p.M);
  static size_t smem_set = 0;
  if (smem > smem_set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    smem_set = smem;
  }
  int bps = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, C::NTHREADS, smem));
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int maxitems = (std::min(32, p.M * 8) + (p.M * 8 + NT - 1) / NT) * C::TPE;
  const int grid = std::max(1, std::min(maxitems, std::max(1, bps) * nsm));
  kern<<<grid, C::NTHREADS, smem, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MODE, int WT, int MTW, int NT, int STAGES, int KS, int ACC>
std::vector<int64_t> attrs_t() {
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, moe_gemm_kernel<MODE, WT, MTW, NT, STAGES, KS, ACC>));
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.maxThreadsPerBlock};
}
}  // namespace moe

// id, WT, MTW, NT, STAGES, KS, ACC
#define MOE_CFGS(X)            \
  X(0, 4, 1, 8, 4, 1, 1)       \
  X(1, 4, 2, 16, 4, 1, 1)      \
  X(2, 4, 2, 32, 4, 1, 1)      \
  X(3, 8, 2, 64, 3, 1, 1)      \
  X(4, 4, 1, 8, 8, 1, 1)       \
  X(5, 4, 1, 8, 8, 2, 2)       \
  X(6, 4, 2, 16, 7, 1, 1)      \
  X(7, 4, 2, 16, 7, 2, 2)      \
  X(8, 4, 2, 32, 5, 1, 1)

void moe_gemm(int64_t mode, int64_t cfg, torch::Tensor B, torch::Tensor ids, torch::Tensor W,
              torch::Tensor S, torch::Tensor alpha, torch::Tensor out, torch::Tensor ss,
              torch::Tensor nw, int64_t local_start, int64_t layout) {
  moe::Params p;
  p.B = reinterpret_cast<const uint8_t*>(B.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.W = reinterpret_cast<const uint4*>(W.data_ptr());
  p.S = reinterpret_cast<const uint8_t*>(S.data_ptr());
  p.alpha = alpha.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ss = ss.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  p.M = (int)ids.size(0);
  p.local_start = (int)local_start;
  p.layout = (int)layout;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(mode == 1 || mode == 2, "moe_gemm: bad mode ", mode);
  switch ((int)cfg) {
#define MOE_LAUNCH(id, ...)                                         \
    case id:                                                        \
      if (mode == 1) moe::launch_t<1, __VA_ARGS__>(p, st);          \
      else moe::launch_t<2, __VA_ARGS__>(p, st);                    \
      break;
    MOE_CFGS(MOE_LAUNCH)
#undef MOE_LAUNCH
    default: TORCH_CHECK(false, "moe_gemm: bad cfg ", cfg);
  }
}

std::vector<int64_t> moe_attrs(int64_t mode, int64_t cfg) {
  switch ((int)cfg) {
#define MOE_ATTRS(id, ...)                                          \
    case id: return mode == 1 ? moe::attrs_t<1, __VA_ARGS__>() : moe::attrs_t<2, __VA_ARGS__>();
    MOE_CFGS(MOE_ATTRS)
#undef MOE_ATTRS
    default: TORCH_CHECK(false, "moe_attrs: bad cfg ", cfg);
  }
  return {};
}

void moe_finalize(torch::Tensor y, torch::Tensor ss, torch::Tensor ids, torch::Tensor tw,
                  torch::Tensor nw, torch::Tensor out, int64_t local_start) {
  const int M = (int)ids.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  moe::moe_finalize_kernel<<<M, 512, 0, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), ss.data_ptr<float>(), ids.data_ptr<int>(),
      tw.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)local_start);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

# id: (WT, MTW, NT, STAGES, KS, ACC) -- must match MOE_CFGS in CUDA_SRC
CFGS = {
    0: (4, 1, 8, 4, 1, 1),
    1: (4, 2, 16, 4, 1, 1),
    2: (4, 2, 32, 4, 1, 1),
    3: (8, 2, 64, 3, 1, 1),
    4: (4, 1, 8, 8, 1, 1),
    5: (4, 1, 8, 8, 2, 2),
    6: (4, 2, 16, 7, 1, 1),
    7: (4, 2, 16, 7, 2, 2),
    8: (4, 2, 32, 5, 1, 1),
}
N_CFGS = len(CFGS)
ALL_CFGS = list(CFGS) + [10 + c for c in CFGS]   # layout 0 and layout 1 (stage-major)


def _cfg_smem(c, m):
    wt, mtw, nt, stages, ks, _ = CFGS[c]
    tile = wt * mtw
    stage = tile * 2048 + tile * 256 + nt * (256 * 2 + 16)
    red = (ks - 1) * wt * mtw * (nt // 8) * 4 * 32 * 4
    return stages * stage + red + 172 * 4 + m * 8 * 4 + 32 * ((m + 31) // 32) * 4


# max M per cfg so that the per-CTA pair list fits in shared memory (cap 2048)
CFG_MAX_M = {c: max(m for m in range(1, 2049) if _cfg_smem(c, m) <= 232448) for c in CFGS}
CFG_MAX_M.update({10 + c: CFG_MAX_M[c] for c in CFGS})

# Nibble placement inside each 32-bit word (see dequant in the kernel): element i of the
# 8 a lane needs for one m16k16 fragment, i = p*4 + h*2 + e.
_MAGPOS = (6, 22, 3, 19, 0, 16, 9, 25)
_SGNPOS = (15, 31, 12, 28, 13, 29, 14, 30)


def _pack_codes(wb):
    """uint8 [N, K/2] (rows in final order) -> int32 words in [mt][kc][g][t][kb] order."""
    n, k2 = wb.shape
    k = 2 * k2
    c = torch.stack((wb & 15, wb >> 4), dim=-1).reshape(n, k)
    c = c.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(-1, 8)
    c = c.to(torch.int64)
    word = torch.zeros(c.shape[0], dtype=torch.int64, device=wb.device)
    for i in range(8):
        ci = c[:, i]
        word |= ((ci & 7) << _MAGPOS[i]) | (((ci >> 3) & 1) << _SGNPOS[i])
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word


def _pack_scales(sf):
    """fp8 [N, K/16] -> uint8 in [mt][kc][g][t][h] order."""
    n, k16 = sf.shape
    b = sf if sf.dtype == torch.uint8 else sf.view(torch.uint8)
    return b.reshape(n // 16, 2, 8, k16 // 4, 4).permute(0, 3, 2, 4, 1).contiguous().reshape(-1)


def _gateup_rows(x):
    """[8192, ...] gate rows then up rows -> per m16 tile: 8 gate rows, then the 8 matching up rows."""
    n = x.shape[0]
    return x.reshape(2, n // 16, 8, *x.shape[1:]).transpose(0, 1).reshape(x.shape)


def _custom_prepare(weights, start, count):
    dev = weights["w13"].device
    sl = slice(start, start + count)
    for key in ("w13_sf", "w2_sf"):
        b = weights[key][sl].view(torch.uint8)
        ex = (b >> 3) & 15
        if bool((ex == 0).any()) or bool(((b & 0x7F) == 0x7F).any()):
            raise RuntimeError(f"{key}: zero/subnormal/NaN block scales; custom path disabled")
        if bool(((b & 0x80) != 0).any()):
            raise RuntimeError(f"{key}: negative block scales; custom path disabled")
    w13p = torch.empty((count, 512 * 64 * 128), dtype=torch.int32, device=dev)
    s13p = torch.empty((count, 512 * 64 * 64), dtype=torch.uint8, device=dev)
    w2p = torch.empty((count, 256 * 64 * 128), dtype=torch.int32, device=dev)
    s2p = torch.empty((count, 256 * 64 * 64), dtype=torch.uint8, device=dev)
    for j in range(count):
        e = start + j
        w13p[j] = _pack_codes(_gateup_rows(weights["w13"][e]))
        s13p[j] = _pack_scales(_gateup_rows(weights["w13_sf"][e].view(torch.uint8)))
        w2p[j] = _pack_codes(weights["w2"][e])
        s2p[j] = _pack_scales(weights["w2_sf"][e].view(torch.uint8))
    # stage-major copies: [e][k256 (16)][mt][4 x 64-K chunk] so concurrent CTAs at one stage read contiguously
    w13s = w13p.view(count, 512, 16, 512).transpose(1, 2).contiguous().view(count, -1)
    s13s = s13p.view(count, 512, 16, 256).transpose(1, 2).contiguous().view(count, -1)
    w2s = w2p.view(count, 256, 16, 512).transpose(1, 2).contiguous().view(count, -1)
    s2s = s2p.view(count, 256, 16, 256).transpose(1, 2).contiguous().view(count, -1)
    a13 = (weights["w13_gs"][sl].float() * 256.0).contiguous()
    a2 = (weights["w2_gs"][sl].float() * 256.0).contiguous()
    return {
        0: {"w13": w13p, "s13": s13p, "w2": w2p, "s2": s2p, "a13": a13, "a2": a2},
        1: {"w13": w13s, "s13": s13s, "w2": w2s, "s2": s2s, "a13": a13, "a2": a2},
    }


def _custom_fn(data, state, cfg, stop=3):
    """cfg = layout * 10 + config id; ids in WG_CFGS run the v3 wg kernel."""
    if cfg in WG_CFGS or cfg in WG_DBG:
        return _wg_fn(data, state, cfg, stop)
    ext = state["ext"]
    layout, cfg = divmod(cfg, 10)
    cb = state["custom"][layout]
    x = data["hidden_states"]
    if not x.is_contiguous():
        x = x.contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    m = x.shape[0]
    ls = data["config"]["local_start"]
    inter = torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=x.device)
    ybuf = torch.empty((m * TOP_K, H), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty((m * TOP_K,), dtype=torch.float32, device=x.device)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
    nw = state["norm_w"]
    ext.moe_gemm(1, cfg, x, ids, cb["w13"], cb["s13"], cb["a13"], inter, ss, nw, ls, layout)
    if stop >= 2:
        ext.moe_gemm(2, cfg, inter, ids, cb["w2"], cb["s2"], cb["a2"], ybuf, ss, nw, ls, layout)
    if stop >= 3:
        ext.moe_finalize(ybuf, ss, ids, tw, nw, out, ls)
    return out


# ----------------------------------------------------------------------------------------
# SGLang baseline path (baseline.py), with an optional block_size_m override for sweeps
# ----------------------------------------------------------------------------------------
def _marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _base_fn(data, state, bsm=None):
    cfg = data["config"]
    bank = state["banks"][(cfg["local_start"], cfg["local_count"])]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    expert_map = bank["expert_map"]
    local_ids = data["topk_ids"].to(torch.int32)
    if expert_map is not None:
        local_ids = expert_map[local_ids]
    local_ids = local_ids.contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()
    if bsm is None:
        for block_size_m in BLOCK_SIZE_M_CANDIDATES:
            if num_tokens * TOP_K / bank["count"] / block_size_m < 0.9:
                break
    else:
        block_size_m = bsm
    sorted_ids, block_experts, n_padded = moe_align_block_size(
        local_ids, block_size_m, N_EXPERTS if expert_map is not None else bank["count"])
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=expert_map is not None,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["norm_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# ----------------------------------------------------------------------------------------
# prepare / kernel_fn
# ----------------------------------------------------------------------------------------
def prepare(weights):
    t0 = time.time()
    device = weights["w13"].device
    banks = {}
    for start, count in ((0, 32),):
        layer = _marlin_layer(weights, start, count)
        expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
        expert_map[start:start + count] = torch.arange(count, dtype=torch.int32, device=device)
        banks[(start, count)] = {
            "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "expert_map": expert_map, "count": count, "size_n": layer.intermediate_size_per_partition,
        }
    state = {
        "banks": banks,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
        "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous(),
        "custom_ok": False,
        "good": set(),
    }
    torch.cuda.synchronize()
    print(f"[prep] marlin bank {time.time() - t0:.1f}s", flush=True)
    try:
        t1 = time.time()
        from torch.utils.cpp_extension import load_inline
        state["ext"] = load_inline(
            name="moe_w4a16_v9" + ("p" if PROFILE else ""), cpp_sources=CPP_DECL + (UB_DECL if PROFILE else ""),
            cuda_sources=CUDA_SRC + WG_HEAD + _wgmma_decls(tuple(range(8, 129, 8))) + _wgmma_ss_decls(tuple(range(8, 129, 8))) + WG_BODY
            + (UB_SRC if PROFILE else ""),
            functions=["moe_gemm", "moe_finalize", "moe_attrs", "moe_wg", "moe_wg_attrs", "moe_xperm"]
            + (["moe_ub", "moe_ub_attrs"] if PROFILE else []),
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"]
            + (["-Xptxas=-v"] if PROFILE else []),
            verbose=PROFILE)
        print(f"[prep] compiled {time.time() - t1:.1f}s", flush=True)
        t1 = time.time()
        state["custom"] = _custom_prepare(weights, 0, 32)
        state["wg"] = _wg_prepare(weights, 0, 32)
        torch.cuda.synchronize()
        print(f"[prep] repacked {time.time() - t1:.1f}s", flush=True)
        state["custom_ok"] = True
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        print("[prep] CUSTOM BUILD FAILED:", msg[:6000], flush=True)
    if state["custom_ok"]:
        try:
            t1 = time.time()
            state["good"] = _validate(weights, state, cfgs=VAL_CFGS)
            state["custom_ok"] = len(state["good"]) > 0
            print(f"[prep] validated {time.time() - t1:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            state["custom_ok"] = False
            print("[prep] CUSTOM VALIDATION FAILED:", str(exc)[:4000], flush=True)
    shipped = {m: (_pick_cfg(m) if _pick_cfg(m) in state["good"] else f"base/bsm{BASE_BSM.get(m)}")
               for m in (1, 16, 32, 8, 128, 256)}
    print(f"[prep] custom_ok={state['custom_ok']} shipped={shipped}", flush=True)
    if PROFILE:
        try:
            _ub(state)
        except Exception as exc:  # noqa: BLE001
            print("[prep] ub failed:", str(exc)[:3000], flush=True)
        try:
            _sweep(weights, state)
        except Exception as exc:  # noqa: BLE001
            print("[prep] sweep failed:", str(exc)[:3000], flush=True)
    torch.cuda.synchronize()
    print(f"[prep] total {time.time() - t0:.1f}s", flush=True)
    return state


def _pick_cfg(m):
    if m in ROUTE:
        return ROUTE[m]
    return 111 if m <= CFG_MAX_M[111] else "base"


def kernel_fn(data, state):
    cfg = data["config"]
    m = data["hidden_states"].shape[0]
    if state["custom_ok"] and cfg["local_start"] == 0 and cfg["local_count"] == 32:
        r = _pick_cfg(m)
        if r != "base" and r in state["good"] and m <= CFG_MAX_M[r]:
            return _custom_fn(data, state, r)
    return _base_fn(data, state, bsm=BASE_BSM.get(m))


# ----------------------------------------------------------------------------------------
# validation + diagnostics (prepare only)
# ----------------------------------------------------------------------------------------
def _gen_input(bs, seed, dist="normal", device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, H), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((N_EXPERTS,), generator=gen, device=device)
        u = torch.rand((N_EXPERTS,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    if dist == "skewed":
        heat = torch.rand((N_EXPERTS,), generator=gen, device=device).pow(6) * 4
        scores = scores + heat
        n = max(1, int(H * 0.01))
        idx = torch.randperm(H, generator=gen, device=device)[:n]
        x = x.clone()
        x[..., idx] = (x[..., idx].float() * 30.0).to(x.dtype)
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=N_EXPERTS // 32)
    ids = (ids - 32 * pairs.argmax()) % N_EXPERTS
    return {
        "hidden_states": x,
        "topk_ids": ids.to(torch.int32),
        "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
        "config": {"bs": bs, "d_hidden": H, "d_expert": I, "n_experts": N_EXPERTS,
                   "local_start": 0, "local_count": 32, "top_k": TOP_K, "sharding": "ep8"},
    }


def _ref(data, weights):
    x = data["hidden_states"].float()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    ids = data["topk_ids"].long()
    w = weights["post_norm_w"].float()
    for e in torch.unique(ids).tolist():
        if not 0 <= e < 32:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = x[tok] @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
        y = y * (1.0 + w)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * data["topk_weights"][tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def _err(out, ref):
    o, r = out.float(), ref.float()
    if not torch.isfinite(o).all():
        return float("inf"), float("inf")
    d = o - r
    err = float(d.norm() / r.norm().clamp(min=1e-12))
    rows_d = d.norm(dim=-1)
    rows_r = r.norm(dim=-1)
    floor = (0.1 * rows_r.mean()).clamp(min=1e-12)
    worst = float((rows_d / torch.maximum(rows_r, floor)).max())
    return err, worst


def _validate(weights, state, cfgs):
    """Returns the set of custom cfgs that match the FP32 reference on every case, eager and
    replayed from a CUDA graph on fresh inputs (skewed routing included)."""
    good = set(cfgs)
    cases = [(1, "normal", 11), (4, "normal", 12), (16, "normal", 13), (33, "normal", 14),
             (128, "skewed", 15), (64, "skewed", 18), (257, "normal", 16), (256, "normal", 17)]
    for bs, dist, seed in cases:
        data = _gen_input(bs, seed, dist)
        ref = _ref(data, weights)
        ids = data["topk_ids"].long()
        loc = ids[(ids >= 0) & (ids < 32)]
        mx = int(torch.bincount(loc, minlength=32).max())
        base_e = _err(_base_fn(data, state), ref)
        line = [f"bs{bs}{dist[0]} maxc={mx} base {base_e[0]:.2e}/{base_e[1]:.2e}"]
        for c in cfgs:
            if bs > CFG_MAX_M[c]:
                continue
            out = _custom_fn(data, state, c)
            torch.cuda.synchronize()
            e = _err(out, ref)
            line.append(f"c{c} {e[0]:.2e}/{e[1]:.2e}")
            if not (e[0] < 1.0e-2 and e[1] < 5e-2):
                bad = int((~torch.isfinite(out.float())).any(-1).sum())
                line.append(f"FAIL(nonfinite rows {bad})")
                good.discard(c)
        print("[val] " + " | ".join(line), flush=True)
    for c in sorted(good):
        for bs in (1, 256):
            if bs > CFG_MAX_M[c]:
                continue
            static = _gen_input(bs, 100 + bs)
            _custom_fn(static, state, c)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = _custom_fn(static, state, c)
            for rep in range(3):
                fresh = _gen_input(bs, 200 + 7 * rep + bs, "skewed" if rep == 2 else "normal")
                for k in ("hidden_states", "topk_ids", "topk_weights"):
                    static[k].copy_(fresh[k])
                g.replay()
                torch.cuda.synchronize()
                e = _err(gout, _ref(fresh, weights))
                if not (e[0] < 1.0e-2 and e[1] < 5e-2):
                    print(f"[val] graph replay cfg {c} bs {bs} rep {rep}: FAIL {e[0]:.3e}/{e[1]:.3e}", flush=True)
                    good.discard(c)
            del g
    print(f"[val] good cfgs {sorted(good)}", flush=True)
    return good


def _time_graph(fn, data, flush, reps=25):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn(data)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        flush.sum()
        torch.cuda._sleep(200_000)
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    del g
    ts.sort()
    return ts[len(ts) // 2]


def _sweep(weights, state):
    ext = state["ext"]
    for c in list(WG_CFGS) + list(WG_DBG):
        a1, a2 = ext.moe_wg_attrs(1, c), ext.moe_wg_attrs(2, c)
        print(f"[attrs] wg{c} regs g1={a1[0]} g2={a2[0]} local={a1[1]}/{a2[1]}", flush=True)
    flush = torch.empty(32 * 1024 * 1024, dtype=torch.float32, device="cuda").normal_()
    per_expert = 3 * 4096 * 4096 * (0.5 + 1 / 16)
    print("[sweep] us, event-timed graph replay after cold-L2 read flush (judge ~ -4us fixed cost); gN = GEMM1 only", flush=True)
    for bs in (1, 16, 32, 8, 128, 256):
        data = _gen_input(bs, 1000 + bs)
        ids = data["topk_ids"].long()
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc, minlength=32)
        nd = int((cnt > 0).sum())
        res = {"base": _time_graph(lambda d: _base_fn(d, state, bsm=BASE_BSM.get(bs)), data, flush)}
        if bs <= 32:
            res["c10"] = _time_graph(lambda d: _custom_fn(d, state, 10), data, flush)
        if True:
            for c in list(WG_CFGS):
                if (c in WG_DBG or c in state["good"]) and bs <= CFG_MAX_M.get(c, 0):
                    res[f"g{c}"] = _time_graph(lambda d, c=c: _custom_fn(d, state, c, stop=1), data, flush)
        g1 = [k for k in res if k.startswith("g") and int(k[1:]) in WG_CFGS]
        for k in sorted(g1, key=lambda k: res[k])[:2]:
            c = int(k[1:])
            res[f"c{c}"] = _time_graph(lambda d: _custom_fn(d, state, c), data, flush)
        if bs in (1, 32, 256):
            for c in WG_DBG:
                dbg = state["wg"]["wsp"][6 * 1024 * 1024: 6 * 1024 * 1024 + 20].view(torch.int64)
                dbg.zero_()
                _custom_fn(data, state, c, stop=1)
                torch.cuda.synchronize()
                v = dbg.tolist()
                nb = max(v[8], 1)
                names = ("wfull", "xfull", "lds", "wgwait", "dq", "mma", "drain", "epi")
                print(f"[clk] bs={bs} wg{c} warps={v[9]} blocks/warp={v[8] / max(v[9], 1):.1f} clk/block: " +
                      " ".join(f"{n}={v[k] / nb:.0f}" for k, n in enumerate(names)), flush=True)
        txt = " ".join(f"{k}={v:.1f}" for k, v in res.items())
        print(f"[sweep] bs={bs} local={int(cnt.sum())} distinct={nd} maxcnt={int(cnt.max())} "
              f"MB={nd * per_expert / 1e6:.0f} | {txt}", flush=True)
    del flush


# ----------------------------------------------------------------------------------------
# v3 "wg" kernel for bs >= 32: warp-specialized Hopper W4A16 grouped GEMM (bulk-copy weight ring +
# cp.async activation ring, in-register NVFP4 dequant, wgmma m64nNk16 with A from registers)
# ----------------------------------------------------------------------------------------
def _pack_nat(wb, sf):
    """Natural-K NVFP4 repack for the wgmma kernel (lossless bit permutation).
    wb uint8 [N, K/2], sf uint8 [N, K/16] (rows in final order) -> uint8 [N/128, K/64, 8, 576]:
    per (128-row tile, 64-K chunk, m16 tile): 32 lanes x 4 words (one per k16 step) of codes, then 64 B scales
    ([g][row g kb0..3, row g+8 kb0..3])."""
    n, k2 = wb.shape
    k = 2 * k2
    c = torch.stack((wb & 15, wb >> 4), dim=-1).reshape(n, k)
    c = c.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(-1, 8).to(torch.int64)
    word = torch.zeros(c.shape[0], dtype=torch.int64, device=wb.device)
    for i in range(8):
        ci = c[:, i]
        word |= ((ci & 7) << _MAGPOS[i]) | (((ci >> 3) & 1) << _SGNPOS[i])
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    codes = word.view(n // 16, k // 64, 128).view(torch.uint8)
    b = sf if sf.dtype == torch.uint8 else sf.view(torch.uint8)
    scales = b.reshape(n // 16, 2, 8, k // 64, 4).permute(0, 3, 2, 1, 4).reshape(n // 16, k // 64, 64)
    blk = torch.cat((codes, scales), dim=-1)
    return blk.view(n // 128, 8, k // 64, 576).permute(0, 2, 1, 3).contiguous()


def _wgmma_ss_decls(ns):
    src = ["template <int N> DEVI void wgmma_ss(float* d, uint64_t da, uint64_t db);\n"]
    for n in ns:
        r = n // 2
        dl = ",".join("%" + str(i) for i in range(r))
        asm = ("{\\n.reg .pred p;\\nsetp.ne.b32 p, %" + str(r + 2) + ", 0;\\n"
               "wgmma.mma_async.sync.aligned.m64n" + str(n) + "k16.f32.bf16.bf16 {" + dl + "}, %" + str(r) +
               ", %" + str(r + 1) + ", p, 1, 1, 0, 0;\\n}\\n")
        outs = ", ".join('"+f"(d[' + str(i) + '])' for i in range(r))
        src.append("template <> DEVI void wgmma_ss<" + str(n) + ">(float* d, uint64_t da, uint64_t db) {\n"
                   '  asm volatile("' + asm + '" : ' + outs + ' : "l"(da), "l"(db), "r"(1));\n}\n')
    return "".join(src)


def _wgmma_decls(ns):
    src = ["template <int N> DEVI void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc, int scd);\n"]
    for n in ns:
        r = n // 2
        dl = ",".join("%" + str(i) for i in range(r))
        asm = ("{\\n.reg .pred p;\\nsetp.ne.b32 p, %" + str(r + 5) + ", 0;\\n"
               "wgmma.mma_async.sync.aligned.m64n" + str(n) + "k16.f32.bf16.bf16 {" + dl + "}, {%" + str(r) +
               ",%" + str(r + 1) + ",%" + str(r + 2) + ",%" + str(r + 3) + "}, %" + str(r + 4) +
               ", p, 1, 1, 0;\\n}\\n")
        outs = ", ".join('"+f"(d[' + str(i) + '])' for i in range(r))
        src.append("template <> DEVI void wgmma_rs<" + str(n) + ">(float* d, const uint32_t (&a)[4], uint64_t desc, int scd) {\n"
                   '  asm volatile("' + asm + '" : ' + outs +
                   ' : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));\n}\n')
    return "".join(src)


WG_HEAD = r"""
namespace wg {
constexpr int KDIM = 4096;
constexpr int WST = 18432;    // W stage: 128 rows x 256 K = 4 k64 blocks x 8 m16 tiles x 576 B (_pack_nat)
constexpr int SW = 6;         // W ring stages (110.6 KB)
constexpr int XRING = 98304;  // X ring bytes; stage = NT tokens x 128 K bf16
constexpr int NMISC = 136;    // ints: cnt[32] start[33] active[32] istart[33] misc[6]

DEVI uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEVI void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
DEVI void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI bool mbar_try(uint32_t a, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(uint32_t a, uint32_t par) { while (!mbar_try(a, par)) {} }
DEVI void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
DEVI void cpa16(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
DEVI void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
DEVI void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
  return d;
}
DEVI float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEVI uint64_t make_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
"""

WG_BODY = r"""
// natural-K dequant of one k16 step: q = packed word, s8 = {row g kb0..3, row g+8 kb0..3}
template <int KB> DEVI void dq_step(uint32_t q, uint2 s8, uint32_t (&a)[4]) {
  const uint32_t u = __byte_perm(s8.x, s8.y, KB | ((KB + 4) << 8));
  const uint32_t v = ((u << 4) & 0x07F007F0u) + 0x77007700u;
  const uint32_t sg = __byte_perm(v, 0u, 0x1010), sg8 = __byte_perm(v, 0u, 0x3232);
  a[0] = bmul2(q & 0x81C081C0u, sg);
  a[1] = bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = bmul2(((q << 6) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg);
  a[3] = bmul2(((q >> 3) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg8);
}

// one k64 block: 4 x wgmma m64nNk16, B = X in the no-swizzle K-major layout (LBO 128 B along K, SBO 1024 B per 8 tokens)
template <int N> DEVI void mma_k64(float* acc, const uint32_t (&a)[4][4], uint32_t xb) {
  wgmma_rs<N>(acc, a[0], make_desc(xb, 128, 1024), 1);
  wgmma_rs<N>(acc, a[1], make_desc(xb + 256, 128, 1024), 1);
  wgmma_rs<N>(acc, a[2], make_desc(xb + 512, 128, 1024), 1);
  wgmma_rs<N>(acc, a[3], make_desc(xb + 768, 128, 1024), 1);
}
template <int N> DEVI void mma_k64_ss(float* acc, uint32_t ab, uint32_t xb) {
#pragma unroll
  for (int s = 0; s < 4; ++s) wgmma_ss<N>(acc, make_desc(ab + s * 256, 128, 1024), make_desc(xb + s * 256, 128, 1024));
}
template <int NT, int C = 1> DEVI void mma_sw_ss(int nb8, float* acc, uint32_t ab, uint32_t xb) {
  if (nb8 == C) mma_k64_ss<C * 8>(acc, ab, xb);
  else if constexpr (C < NT / 8) mma_sw_ss<NT, C + 1>(nb8, acc, ab, xb);
}
DEVI void stsm4(uint32_t addr, const uint32_t (&r)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
}
template <int NT, int C = 1> DEVI void mma_sw(int nb8, float* acc, const uint32_t (&a)[4][4], uint32_t xb) {
  if (nb8 == C) mma_k64<C * 8>(acc, a, xb);
  else if constexpr (C < NT / 8) mma_sw<NT, C + 1>(nb8, acc, a, xb);
}

DEVI void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}

struct P {
  const uint8_t* B;          // MODE1: hidden [M, 4096] bf16 (row = token); MODE2: inter [M*8, 4096] bf16 (row = pair)
  const int* ids;            // [M*8]
  const uint8_t* W;          // _pack_nat weights [32][tiles][64][8][576]
  const float* alpha;        // [32] global scale * 256
  __nv_bfloat16* out;        // MODE1: inter; MODE2: y
  float* ss;                 // [M*8] sum of squares of y*(1+w)
  const __nv_bfloat16* nw;   // [4096] bf16(1 + post_norm_w)
  float* wsp;                // stream-K partials [nsm][2][CW][128 thr][NT/2]
  int* cnt;                  // stream-K arrival counters [items][CW], self-resetting (zero between launches)
  long long nwsp, ncnt;
  int M;
  int local_start;
};

template <int NT, int CW, int AM, int RING> struct WCfg {
  static constexpr int XKB = AM == 2 ? 1 : 2;            // k64 blocks per X stage
  static constexpr int XST = NT * 128 * XKB;
  // RING: 0 = 6 W stages + 96 KB X ring; 1 = 10 W stages + 24 KB X; 2 = 9 W stages + 32 KB X
  static constexpr int XR = AM == 1 ? 49152 : (RING == 1 ? 24576 : RING == 2 ? 32768 : XRING);   // X ring bytes
  static constexpr int SX = XR / XST;
  static constexpr int SWN = AM == 1 ? 5 : (RING == 1 ? 10 : RING == 2 ? 9 : SW);              // W ring stages
  static constexpr int AB = AM == 1 ? CW * 2 * 8192 : 0;      // SS: per-WG double-buffered bf16 A tile (64 x 64)
  static constexpr int FIXED = SWN * WST + XR + AB + (2 * SWN + 2 * SX) * 8 + NMISC * 4;
};

DEVI void wg_bar(int id) { asm volatile("bar.sync %0, 128;\n" :: "r"(id) : "memory"); }

// K permutation inside a 64-chunk (PK): MMA position L <-> physical k P (lane t's 16 K = one scale group)
DEVI int pk_phys(int L) { return 16 * ((L >> 1) & 3) + 4 * (L >> 4) + 2 * ((L >> 3) & 1) + (L & 1); }
DEVI int pk_pos(int P) { return 16 * ((P >> 2) & 3) + 8 * ((P >> 1) & 1) + 2 * ((P >> 4) & 3) + (P & 1); }

// x_perm[tok][c*64 + L] = x[tok][c*64 + pk_phys(L)]  (4-byte pairs)
__global__ void __launch_bounds__(256) xperm_kernel(const uint32_t* __restrict__ x, uint32_t* __restrict__ y) {
  const size_t row = (size_t)blockIdx.x * 2048;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int lp = threadIdx.x + i * 256;          // logical pair
    const int L = (lp & 31) * 2, c = lp >> 5;
    y[row + lp] = x[row + c * 32 + (pk_phys(L) >> 1)];
  }
}

// 128 + CW*128 threads: warp 0 = weight producer (bulk copies), warps 1-3 = activation producers (cp.async
// gathers), then CW consumer warpgroups of 64 weight rows each. Work item = (expert, token chunk, CW*64-row tile);
// stream-K: the items' W stages (units) are split evenly over the grid; split items are summed by their last segment.
// PK: K-permuted packing (one scale pair per lane per k64). DBG (timing only): 3 = no HBM weight traffic.
template <int MODE, int NT, int CW, int PK, int DBG, int AM, int MW, int SPLIT, int RING, int CT>
__global__ void __launch_bounds__(128 + CW * 128, 1) wg_kernel(const P p) {
  constexpr int NTH = 128 + CW * 128;
  constexpr int ROWS = CW * 64 * MW;          // MW m16 tiles per consumer warp (MW > 1 only for mma.sync)
  constexpr int NSUB = ROWS / 128;            // 128-row subtiles per item
  constexpr int TPE = (MODE == 1 ? 8192 : 4096) / ROWS;
  constexpr int KBS = 4 / NSUB;               // k64 blocks per W stage (18 KB)
  constexpr int NWS = 64 / KBS;               // W stages (units) per item
  constexpr int SUBB = KBS * 4608;            // bytes per 128-row subtile per stage
  using WC = WCfg<NT, CW, AM, RING>;
  constexpr int XST = WC::XST;
  constexpr int SX = WC::SX;
  constexpr int SW = WC::SWN;
  constexpr int NCW = CW * 4;                 // consumer warps
  constexpr int NA = NT / 2;
  constexpr int XKB = WC::XKB;
  static_assert(!CT || AM == 2, "CT layout only wired for the mma.sync path");
  static_assert(KBS >= 1 && KBS % XKB == 0 && (AM == 2 || MW == 1) && (AM != 2 || PK), "bad wg config");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sx = smem + SW * WST;
  uint8_t* sa = sx + WC::XR;
  uint64_t* wfull = reinterpret_cast<uint64_t*>(sa + WC::AB);
  uint64_t* wempty = wfull + SW;
  uint64_t* xfull = wempty + SW;
  uint64_t* xempty = xfull + SX;
  int* s_cnt = reinterpret_cast<int*>(xempty + SX);
  int* s_start = s_cnt + 32;
  int* s_active = s_start + 33;
  int* s_istart = s_active + 32;
  int* s_misc = s_istart + 33;
  int* s_list = s_misc + 6;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int npairs = p.M * 8;
  const int nw = (p.M + 31) >> 5;
  unsigned* s_bits = reinterpret_cast<unsigned*>(s_list + npairs);

  if (tid == 0) {
    for (int s = 0; s < SW; ++s) { mbar_init(su32(wfull + s), 1); mbar_init(su32(wempty + s), NCW); }
    for (int s = 0; s < SX; ++s) { mbar_init(su32(xfull + s), 96); mbar_init(su32(xempty + s), NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // ---- per-CTA deterministic sort of local (token, slot) pairs by expert, token order (as v2) ----
  if (tid < 32) s_cnt[tid] = 0;
  for (int i = tid; i < 32 * nw; i += NTH) s_bits[i] = 0u;
  __syncthreads();
  for (int i = tid; i < npairs; i += NTH) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < 32u) {
      const int tk = i >> 3;
      atomicAdd(&s_cnt[e], 1);
      atomicOr(&s_bits[e * nw + (tk >> 5)], 1u << (tk & 31));
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_cnt[lane];
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_start[lane] = incl - c;
    if (lane == 31) s_start[32] = incl;
    const unsigned m = __ballot_sync(0xffffffffu, c > 0);
    const int nch = (c + NT - 1) / NT;
    int inc2 = nch;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc2, o);
      if (lane >= o) inc2 += v;
    }
    if (c > 0) {
      const int j = __popc(m & ((1u << lane) - 1u));
      s_active[j] = lane;
      s_istart[j] = (inc2 - nch) * TPE;
    }
    if (lane == 0) s_misc[0] = __popc(m);
    if (lane == 31) s_misc[1] = inc2 * TPE;
  }
  __syncthreads();
  for (int i = tid; i < npairs; i += NTH) {
    const int e = p.ids[i] - p.local_start;
    if ((unsigned)e < 32u) {
      const int tk = i >> 3;
      const unsigned* row = s_bits + e * nw;
      int rank = __popc(row[tk >> 5] & ((1u << (tk & 31)) - 1u));
      for (int w2 = 0; w2 < (tk >> 5); ++w2) rank += __popc(row[w2]);
      s_list[s_start[e] + rank] = i;
    }
  }
  __syncthreads();
  const int n_active = s_misc[0];
  const int total = s_misc[1];
  if (MODE == 1 && blockIdx.x == 0) {
    for (int i = tid; i < s_start[32]; i += NTH) p.ss[s_list[i]] = 0.f;
  }
  // stream-K range of this CTA
  const long long U = (long long)total * NWS;
  const int G = gridDim.x;
  const int u0 = (int)((long long)blockIdx.x * U / G);
  const int u1 = (int)((long long)(blockIdx.x + 1) * U / G);
  if (u0 >= u1) return;

  auto decode = [&](int w, int& e, int& ch, int& tile) {
    int j = 0;
    while (j + 1 < n_active && s_istart[j + 1] <= w) ++j;
    e = s_active[j];
    const int r = w - s_istart[j];
    ch = r / TPE;
    tile = r - ch * TPE;
  };

  if (warp == 0) {
    // ---------------- weight producer ----------------
    if (lane == 0) {
      uint64_t pol;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      int slot = 0;
      uint32_t ph = 0;
      for (int u = u0; u < u1;) {
        const int item = u / NWS, s0 = u - item * NWS, s1 = min(NWS, s0 + (u1 - u));
        int e, ch, tile;
        decode(item, e, ch, tile);
        const uint8_t* src = p.W + ((size_t)e * (MODE == 1 ? 64 : 32) + (size_t)tile * NSUB) * (64 * 4608);
        for (int s = s0; s < s1; ++s) {
          mbar_wait(su32(wempty + slot), ph ^ 1);
          if (DBG == 3) {
            mbar_arrive(su32(wfull + slot));
          } else {
            mbar_expect_tx(su32(wfull + slot), WST);
            if (CT) {   // CT: ROWS-row tile packed contiguously per k64 -> one WST-byte copy per stage
              bulk_g2s_ef(su32(sw + slot * WST), src + (size_t)s * WST, WST, su32(wfull + slot), pol);
            } else {
#pragma unroll
              for (int b = 0; b < NSUB; ++b)
                bulk_g2s_ef(su32(sw + slot * WST + b * SUBB), src + (size_t)b * (64 * 4608) + s * SUBB, SUBB,
                            su32(wfull + slot), pol);
            }
          }
          if (++slot == SW) { slot = 0; ph ^= 1; }
        }
        u += s1 - s0;
      }
    }
  } else if (warp < 4) {
    // ---------------- activation producers: gather token rows, 128 K per stage ----------------
    const int xt = tid - 32;
    int slot = 0;
    uint32_t ph = 0;
    for (int u = u0; u < u1;) {
      const int item = u / NWS, s0 = u - item * NWS, s1 = min(NWS, s0 + (u1 - u));
      int e, ch, tile;
      decode(item, e, ch, tile);
      const int valid = min(NT, s_cnt[e] - ch * NT);
      const int nrow = (valid + 7) & ~7;
      const int* lst = s_list + s_start[e] + ch * NT;
      for (int s = s0 * (KBS / XKB); s < s1 * (KBS / XKB); ++s) {
        mbar_wait(su32(xempty + slot), ph ^ 1);
        const uint32_t base = su32(sx + slot * XST);
        for (int q = xt; q < nrow * 8 * XKB; q += 96) {
          const int r = ((q / (64 * XKB)) << 3) | (q & 7);
          const int j = (q >> 3) & (8 * XKB - 1);
          const uint32_t dst = base + (j >> 3) * (NT * 128) + (r >> 3) * 1024 + (j & 7) * 128 + (r & 7) * 16;
          if (r < valid) {
            const int row = MODE == 1 ? (lst[r] >> 3) : lst[r];
            cpa16(dst, p.B + (size_t)row * (KDIM * 2) + s * (128 * XKB) + j * 16, 16);
          } else {
            cpa16(dst, p.B, 0);
          }
        }
        cpa_arrive(su32(xfull + slot));
        if (++slot == SX) { slot = 0; ph ^= 1; }
      }
      u += s1 - s0;
    }
  } else {
    // ---------------- consumers ----------------
    const int cw = (warp >> 2) - 1;
    const int wq = warp - 4;                  // consumer warp index
    const int wtid = tid & 127;
    float acc[MW][NA];
    uint32_t A[2][4][4];
    unsigned long long tb[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // DBG4: clock64 buckets
    long long tl = 0, nblk = 0;
    auto ts = [&](int k) {
      if constexpr (DBG == 4) { const long long tn = clock64(); tb[k] += tn - tl; tl = tn; }
    };
    int wslot = 0, xslot = 0;
    uint32_t wph = 0, xph = 0;
    for (int u = u0; u < u1;) {
      const int item = u / NWS, s0 = u - item * NWS, s1 = min(NWS, s0 + (u1 - u));
      int e, ch, tile;
      decode(item, e, ch, tile);
      const int valid = min(NT, s_cnt[e] - ch * NT);
      const int nb8 = (valid + 7) >> 3;
      const int* lst = s_list + s_start[e] + ch * NT;
#pragma unroll
      for (int m = 0; m < MW; ++m)
#pragma unroll
        for (int i = 0; i < NA; ++i) acc[m][i] = 0.f;
      if (DBG == 4) tl = clock64();
      if constexpr (AM == 2) {
        // ---- mma.sync m16n8k16, MW m16 tiles per warp (B fragments shared), SPLIT accumulators over k16 steps.
        //      Software-pipelined: the next k64 block's packed codes/scales are loaded before this block's math. ----
        constexpr int SPL = SPLIT;
        float acc2[MW][SPL == 2 ? NA : 1];
#pragma unroll
        for (int m = 0; m < MW; ++m)
#pragma unroll
          for (int i = 0; i < (SPL == 2 ? NA : 1); ++i) acc2[m][i] = 0.f;
        const int nblk_seg = (s1 - s0) * KBS;
        uint4 qn[MW];
        uint32_t sn[MW];
        auto load_codes = [&](int kk) {
#pragma unroll
          for (int m = 0; m < MW; ++m) {
            const int mi = wq * MW + m;
            const uint8_t* blk = CT ? sw + wslot * WST + kk * (NSUB * 4608) + mi * 576
                                    : sw + wslot * WST + (mi >> 3) * SUBB + kk * 4608 + (mi & 7) * 576;
            qn[m] = *reinterpret_cast<const uint4*>(blk + lane * 16);
            sn[m] = *reinterpret_cast<const uint16_t*>(blk + 512 + lane * 2);
          }
        };
        mbar_wait(su32(wfull + wslot), wph);
        load_codes(0);
        int kk = 0;
        for (int bi = 0; bi < nblk_seg; ++bi) {
          uint4 q[MW];
          uint32_t s2[MW];
#pragma unroll
          for (int m = 0; m < MW; ++m) { q[m] = qn[m]; s2[m] = sn[m]; }
          int kn = kk + 1;
          if (kn == KBS) {
            kn = 0;
            __syncwarp();
            if (lane == 0) mbar_arrive(su32(wempty + wslot));
            if (++wslot == SW) { wslot = 0; wph ^= 1; }
          }
          if (bi + 1 < nblk_seg) {
            if (kn == 0) mbar_wait(su32(wfull + wslot), wph);
            load_codes(kn);
          }
          ts(0);
          mbar_wait(su32(xfull + xslot), xph);
          const uint32_t xb = su32(sx + xslot * XST);
          ts(1);
          uint32_t a[MW][4][4];
#pragma unroll
          for (int m = 0; m < MW; ++m) {
            const uint32_t v = ((__byte_perm(s2[m], 0u, 0x0100) << 4) & 0x07F007F0u) + 0x77007700u;
            const uint32_t sg = __byte_perm(v, 0u, 0x1010), sg8 = __byte_perm(v, 0u, 0x3232);
            const uint32_t w4[4] = {q[m].x, q[m].y, q[m].z, q[m].w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const uint32_t w = w4[i];
              a[m][i][0] = bmul2(w & 0x81C081C0u, sg);
              a[m][i][1] = bmul2((w << 3) & 0x81C081C0u, sg8);
              a[m][i][2] = bmul2(((w << 6) & 0x01C001C0u) | ((w << 2) & 0x80008000u), sg);
              a[m][i][3] = bmul2(((w >> 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u), sg8);
            }
          }
          ts(4);
          const uint32_t xa = xb + (lane >> 3) * 128 + (lane & 7) * 16;
#pragma unroll
          for (int n = 0; n < NT / 8; ++n) {
            if (n < nb8) {
              uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
              ldsm4(xa + n * 1024, r0, r1, r2, r3);
              ldsm4(xa + n * 1024 + 512, r4, r5, r6, r7);
#pragma unroll
              for (int m = 0; m < MW; ++m) {
                float* c1 = acc[m];
                float* c2 = SPL == 2 ? acc2[m] : acc[m];
                mma16816(c1 + n * 4, a[m][0], r0, r1);
                mma16816(c2 + n * 4, a[m][1], r2, r3);
                mma16816(c1 + n * 4, a[m][2], r4, r5);
                mma16816(c2 + n * 4, a[m][3], r6, r7);
              }
            }
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(su32(xempty + xslot));
          if (++xslot == SX) { xslot = 0; xph ^= 1; }
          ts(5);
          ++nblk;
          kk = kn;
        }
        if (SPL == 2) {
#pragma unroll
          for (int m = 0; m < MW; ++m)
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[m][i] += acc2[m][(SPL == 2) ? i : 0];
        }
      } else {
        // ---- wgmma (RS: A from registers; SS: A staged to smem by stmatrix) ----
        const int boff = (wq >> 3) * SUBB + (wq & 7) * 576;   // this warp's m16 tile in a stage
        int xcur = 0, xprev = 0;
        uint32_t xb = 0;
        for (int ws = s0; ws < s1; ++ws) {
          mbar_wait(su32(wfull + wslot), wph);
          ts(0);
#pragma unroll
          for (int kk = 0; kk < KBS; ++kk) {
            const int b = (ws - s0) * KBS + kk;     // k64 block within the segment; kk parity == b parity
            if ((kk & 1) == 0) {
              mbar_wait(su32(xfull + xslot), xph);
              fence_async();
              xb = su32(sx + xslot * XST);
              xprev = xcur;
              xcur = xslot;
              if (++xslot == SX) { xslot = 0; xph ^= 1; }
              ts(1);
            }
            const uint8_t* blk = sw + wslot * WST + kk * 4608 + boff;
            const uint4 q = *reinterpret_cast<const uint4*>(blk + lane * 16);
            uint2 s8 = make_uint2(0u, 0u);
            uint32_t sg = 0, sg8 = 0;
            if (PK) {
              const uint32_t s2 = *reinterpret_cast<const uint16_t*>(blk + 512 + lane * 2);
              const uint32_t v = ((__byte_perm(s2, 0u, 0x0100) << 4) & 0x07F007F0u) + 0x77007700u;
              sg = __byte_perm(v, 0u, 0x1010);
              sg8 = __byte_perm(v, 0u, 0x3232);
            } else {
              s8 = *reinterpret_cast<const uint2*>(blk + 512 + g * 8);
            }
            ts(2);
            if (kk == KBS - 1) {
              __syncwarp();
              if (lane == 0) mbar_arrive(su32(wempty + wslot));
              if (++wslot == SW) { wslot = 0; wph ^= 1; }
            }
            wg_wait<1>();
            if ((kk & 1) == 1 && b >= 3 && lane == 0) mbar_arrive(su32(xempty + xprev));
            ts(3);
            uint32_t (&a)[4][4] = A[kk & 1];
            if (PK) {
              const uint32_t w4[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const uint32_t w = w4[i];
                a[i][0] = bmul2(w & 0x81C081C0u, sg);
                a[i][1] = bmul2((w << 3) & 0x81C081C0u, sg8);
                a[i][2] = bmul2(((w << 6) & 0x01C001C0u) | ((w << 2) & 0x80008000u), sg);
                a[i][3] = bmul2(((w >> 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u), sg8);
              }
            } else {
              dq_step<0>(q.x, s8, a[0]);
              dq_step<1>(q.y, s8, a[1]);
              dq_step<2>(q.z, s8, a[2]);
              dq_step<3>(q.w, s8, a[3]);
            }
            ts(4);
            if (AM == 1) {
              const uint32_t ab = su32(sa + (cw * 2 + (kk & 1)) * 8192);
              const int mi = lane >> 3;
              const uint32_t aw = ab + (2 * (warp & 3) + (mi & 1)) * 1024 + (mi >> 1) * 128 + (lane & 7) * 16;
#pragma unroll
              for (int st = 0; st < 4; ++st) stsm4(aw + st * 256, a[st]);
              fence_async();
              wg_bar(1 + cw);
              wg_fence();
              mma_sw_ss<NT>(nb8, acc[0], ab, xb + (kk & 1) * (NT * 128));
              wg_commit();
            } else {
              wg_fence();
              mma_sw<NT>(nb8, acc[0], a, xb + (kk & 1) * (NT * 128));
              wg_commit();
            }
            ts(5);
            ++nblk;
          }
        }
        wg_wait<0>();
        if (lane == 0) mbar_arrive(su32(xempty + xcur));
      }
      ts(6);
      bool fin = true;
      if (s0 != 0 || s1 != NWS) {
        // ---- stream-K fixup: publish raw partial; the last segment to arrive sums all (in CTA order) ----
        const long long ist = (long long)item * NWS, iend = ist + NWS;
        const int bf = (int)(((ist + 1) * G - 1) / U), bl = (int)((iend * G - 1) / U);
        auto slot_ptr = [&](int bb) {
          const int sl = ((long long)bb * U / G) >= ist ? 0 : 1;
          return p.wsp + ((size_t)(bb * 2 + sl) * CW + cw) * (128 * NA * MW) + (size_t)wtid * 4;
        };
        {
          float* my = slot_ptr(blockIdx.x);
#pragma unroll
          for (int m = 0; m < MW; ++m)
#pragma unroll
            for (int i = 0; i < NA; i += 4)
              *reinterpret_cast<float4*>(my + (m * NA + i) * 128) =
                  make_float4(acc[m][i], acc[m][i + 1], acc[m][i + 2], acc[m][i + 3]);
        }
        __threadfence();
        wg_bar(1 + cw);
        if (wtid == 0) s_misc[2 + cw] = atomicAdd(p.cnt + item * CW + cw, 1);
        wg_bar(1 + cw);
        const int old = s_misc[2 + cw];
        wg_bar(1 + cw);
        fin = old == bl - bf;
        if (fin) {
          __threadfence();
#pragma unroll
          for (int m = 0; m < MW; ++m)
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[m][i] = 0.f;
          for (int bb = bf; bb <= bl; ++bb) {
            const float* src = slot_ptr(bb);
#pragma unroll
            for (int m = 0; m < MW; ++m)
#pragma unroll
              for (int i = 0; i < NA; i += 4) {
                const float4 v = __ldcg(reinterpret_cast<const float4*>(src + (m * NA + i) * 128));
                acc[m][i] += v.x; acc[m][i + 1] += v.y; acc[m][i + 2] += v.z; acc[m][i + 3] += v.w;
              }
          }
          if (wtid == 0) p.cnt[item * CW + cw] = 0;
        }
      }
      if (fin) {
        // ---------------- epilogue ----------------
        const float al = p.alpha[e];
#pragma unroll
        for (int m = 0; m < MW; ++m) {
          const int mt = tile * (ROWS / 16) + wq * MW + m;
          if (MODE == 1) {
            const int i0 = mt * 8 + g;
            const int i = PK ? ((i0 & ~63) | pk_pos(i0 & 63)) : i0;
#pragma unroll
            for (int n = 0; n < NT / 8; ++n) {
              if (n < nb8) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int col = n * 8 + 2 * t + h;
                  if (col < valid) {
                    const float gt = bf16r(acc[m][n * 4 + h] * al);
                    const float up = bf16r(acc[m][n * 4 + 2 + h] * al);
                    p.out[(size_t)lst[col] * KDIM + i] = __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
                  }
                }
              }
            }
          } else {
            const int o0 = mt * 16 + g, o1 = o0 + 8;
            const float w0 = __bfloat162float(p.nw[o0]);
            const float w1 = __bfloat162float(p.nw[o1]);
#pragma unroll
            for (int n = 0; n < NT / 8; ++n) {
              if (n < nb8) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int col = n * 8 + 2 * t + h;
                  float v = 0.f;
                  if (col < valid) {
                    const int pr = lst[col];
                    const __nv_bfloat16 y0 = __float2bfloat16_rn(acc[m][n * 4 + h] * al);
                    const __nv_bfloat16 y1 = __float2bfloat16_rn(acc[m][n * 4 + 2 + h] * al);
                    p.out[(size_t)pr * KDIM + o0] = y0;
                    p.out[(size_t)pr * KDIM + o1] = y1;
                    const float z0 = __bfloat162float(y0) * w0, z1 = __bfloat162float(y1) * w1;
                    v = z0 * z0 + z1 * z1;
                  }
                  v += __shfl_xor_sync(0xffffffffu, v, 4);
                  v += __shfl_xor_sync(0xffffffffu, v, 8);
                  v += __shfl_xor_sync(0xffffffffu, v, 16);
                  if (g == 0 && col < valid) atomicAdd(p.ss + lst[col], v);
                }
              }
            }
          }
        }
      }
      ts(7);
      u += s1 - s0;
    }
    if (DBG == 4 && lane == 0) {
      unsigned long long* dbg = reinterpret_cast<unsigned long long*>(p.wsp + 6 * 1024 * 1024);
      for (int k = 0; k < 8; ++k) atomicAdd(dbg + k, tb[k]);
      atomicAdd(dbg + 8, (unsigned long long)nblk);
      atomicAdd(dbg + 9, 1ull);
    }
  }
}

template <int MODE, int NT, int CW, int PK, int DBG, int AM, int MW, int SPLIT, int RING, int CT>
void wg_launch(const P& p, cudaStream_t st) {
  auto kern = wg_kernel<MODE, NT, CW, PK, DBG, AM, MW, SPLIT, RING, CT>;
  const size_t smem = (size_t)WCfg<NT, CW, AM, RING>::FIXED + (size_t)p.M * 8 * 4 + (size_t)32 * ((p.M + 31) / 32) * 4;
  TORCH_CHECK(smem <= 232448, "moe_wg: smem too large for M=", p.M);
  constexpr int TPE = (MODE == 1 ? 8192 : 4096) / (CW * 64 * MW);
  TORCH_CHECK((long long)(32 + (p.M * 8 + NT - 1) / NT) * TPE * CW <= p.ncnt, "moe_wg: counter buffer too small");
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK((long long)nsm * 2 * CW * 128 * (NT / 2) * MW <= p.nwsp, "moe_wg: workspace too small");
  static bool set = false;
  if (!set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
    set = true;
  }
  kern<<<nsm, 128 + CW * 128, smem, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int MODE, int NT, int CW, int PK, int DBG, int AM, int MW, int SPLIT, int RING, int CT>
std::vector<int64_t> wg_attrs_t() {
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, wg_kernel<MODE, NT, CW, PK, DBG, AM, MW, SPLIT, RING, CT>));
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes};
}
}  // namespace wg

// id, NT, CW, PK, DBG, AM (0 RS wgmma, 1 SS wgmma, 2 mma.sync), MW (m16 tiles/warp, mma.sync), SPLIT (accumulators), RING,
// CT (1: weights packed in contiguous CW*64*MW-row tiles, one bulk copy per stage)
#define WG_CFGS(X)                      \
  X(111, 16, 4, 1, 0, 2, 2, 1, 0, 1)

void moe_wg(int64_t mode, int64_t cfg, torch::Tensor B, torch::Tensor ids, torch::Tensor W, torch::Tensor alpha,
            torch::Tensor out, torch::Tensor ss, torch::Tensor nw, int64_t local_start, torch::Tensor wsp,
            torch::Tensor cnt) {
  wg::P p;
  p.B = reinterpret_cast<const uint8_t*>(B.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.W = reinterpret_cast<const uint8_t*>(W.data_ptr());
  p.alpha = alpha.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ss = ss.data_ptr<float>();
  p.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  p.wsp = wsp.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.nwsp = wsp.numel();
  p.ncnt = cnt.numel();
  p.M = (int)ids.size(0);
  p.local_start = (int)local_start;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(mode == 1 || mode == 2, "moe_wg: bad mode");
  switch ((int)cfg) {
#define WG_LAUNCH(id, ...)                                   \
    case id:                                                 \
      if (mode == 1) wg::wg_launch<1, __VA_ARGS__>(p, st);   \
      else wg::wg_launch<2, __VA_ARGS__>(p, st);             \
      return;
    WG_CFGS(WG_LAUNCH)
#undef WG_LAUNCH
    default: TORCH_CHECK(false, "moe_wg: bad cfg ", cfg);
  }
}

void moe_xperm(torch::Tensor x, torch::Tensor y) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  wg::xperm_kernel<<<(int)x.size(0), 256, 0, st>>>(reinterpret_cast<const uint32_t*>(x.data_ptr()),
                                                   reinterpret_cast<uint32_t*>(y.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> moe_wg_attrs(int64_t mode, int64_t cfg) {
  switch ((int)cfg) {
#define WG_ATTRS(id, ...)                                    \
    case id: return mode == 1 ? wg::wg_attrs_t<1, __VA_ARGS__>() : wg::wg_attrs_t<2, __VA_ARGS__>();
    WG_CFGS(WG_ATTRS)
#undef WG_ATTRS
    default: TORCH_CHECK(false, "moe_wg_attrs: bad cfg ", cfg);
  }
  return {};
}
"""

WG_DECL = r"""
void moe_wg(int64_t mode, int64_t cfg, torch::Tensor B, torch::Tensor ids, torch::Tensor W, torch::Tensor alpha,
            torch::Tensor out, torch::Tensor ss, torch::Tensor nw, int64_t local_start, torch::Tensor wsp,
            torch::Tensor cnt);
void moe_xperm(torch::Tensor x, torch::Tensor y);
std::vector<int64_t> moe_wg_attrs(int64_t mode, int64_t cfg);
"""

WG_CFGS = {111: (16, 1, 4, 2, 0)}   # id -> (NT, PK, CW, AM, RING)
WG_CT = {111: 512}   # cfg -> contiguous tile rows (packing variant)   # cfg id -> (NT, PK); match C++ WG_CFGS
WG_DBG = {}   # timing-only variants (wrong output by design), never validated or routed


def _wg_max_m(nt, cw, am, ring=0):
    xr, swn = (49152, 5) if am == 1 else {0: (98304, 6), 1: (24576, 10), 2: (32768, 9)}[ring]
    xst = nt * 128 * (1 if am == 2 else 2)
    fixed = swn * 18432 + xr + (cw * 2 * 8192 if am == 1 else 0) + (2 * swn + 2 * (xr // xst)) * 8 + 136 * 4
    return max(m for m in range(1, 2049) if fixed + m * 32 + 128 * ((m + 31) // 32) <= 232448)


def _pack_pk(wb, sf, tile=128):
    """K-permuted NVFP4 repack (v2 _pack_codes/_pack_scales bit layout, lossless) in the bulk-copy block order
    [N/128][K/64][8 m16][512 B codes + 64 B scales]: lane (g,t) holds one 16-K scale group per 64-K chunk."""
    n, k2 = wb.shape
    k = 2 * k2
    codes = _pack_codes(wb).view(torch.uint8).view(n // 16, k // 64, 512)
    scales = _pack_scales(sf).view(n // 16, k // 64, 64)
    blk = torch.cat((codes, scales), dim=-1)
    return blk.view(n // tile, tile // 16, k // 64, 576).permute(0, 2, 1, 3).contiguous()


def _wg_prepare(weights, start, count):
    dev = weights["w13"].device
    out = {}
    packers = [(("ct", t), lambda a, b, t=t: _pack_pk(a, b, t)) for t in sorted(set(WG_CT.values()))]
    for pk, fn in packers:
        w13 = torch.empty((count, 8192 * 2048 * 9 // 8), dtype=torch.uint8, device=dev)
        w2 = torch.empty((count, 4096 * 2048 * 9 // 8), dtype=torch.uint8, device=dev)
        for j in range(count):
            e = start + j
            w13[j] = fn(_gateup_rows(weights["w13"][e]), _gateup_rows(weights["w13_sf"][e].view(torch.uint8))).view(-1)
            w2[j] = fn(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8)).view(-1)
        out[pk] = {"w13": w13, "w2": w2}
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    out["wsp"] = torch.empty((nsm * 2 * 4 * 128 * 64,), dtype=torch.float32, device=dev)
    out["cnt"] = torch.zeros((1 << 17,), dtype=torch.int32, device=dev)
    return out


def _wg_fn(data, state, cfg, stop=3):
    ext = state["ext"]
    cb = state["custom"][0]
    pk = (WG_CFGS.get(cfg) or WG_DBG[cfg])[1]
    wb = state["wg"][("ct", WG_CT[cfg]) if cfg in WG_CT else pk]
    wsp, cnt = state["wg"]["wsp"], state["wg"]["cnt"]
    x = data["hidden_states"]
    if not x.is_contiguous():
        x = x.contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    m = x.shape[0]
    ls = data["config"]["local_start"]
    inter = torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=x.device)
    ybuf = torch.empty((m * TOP_K, H), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty((m * TOP_K,), dtype=torch.float32, device=x.device)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
    nw = state["norm_w"]
    if pk:
        xp = torch.empty_like(x)
        ext.moe_xperm(x, xp)
        x = xp
    ext.moe_wg(1, cfg, x, ids, wb["w13"], cb["a13"], inter, ss, nw, ls, wsp, cnt)
    if stop >= 2:
        ext.moe_wg(2, cfg, inter, ids, wb["w2"], cb["a2"], ybuf, ss, nw, ls, wsp, cnt)
    if stop >= 3:
        ext.moe_finalize(ybuf, ss, ids, tw, nw, out, ls)
    return out


for _c, (_nt, _pk, _cw, _am, _ring) in list(WG_CFGS.items()) + list(WG_DBG.items()):
    CFG_MAX_M[_c] = _wg_max_m(_nt, _cw, _am, _ring)
VAL_CFGS = [10] + list(WG_CFGS)


# ----------------------------------------------------------------------------------------
# v9 PROFILE-only microbenchmark: the v5 consumer loop alone (W + X resident in smem, 16 consumer warps x MW2, DQ on,
# HS1), barrier mechanism variants selected by flag bits F. clk/unit = median CTA span / units (1 CTA per SM).
# ----------------------------------------------------------------------------------------
UB_DECL = r"""
std::vector<double> moe_ub(int64_t id, torch::Tensor src, torch::Tensor X, torch::Tensor out, torch::Tensor clk, int64_t nit, int64_t nb8);
std::vector<int64_t> moe_ub_attrs(int64_t id);
"""

UB_SRC = r"""
namespace ub {
using namespace wg;
constexpr int USW = 6, USX = 48, UXST = 2048, USMEM = USW * WST + USX * UXST;
constexpr int NW = 16, MW = 2, NA = 8, NTH = 128 + NW * 32;
// WG/XG: W/X ring gating (re-armed by lane 0 of warp 0 / warp 1). NB: same barrier code but waits always succeed at
// once (parity 1 on a fresh barrier), no re-armers. HC/HP: try_wait with suspendTimeHint (consumers / re-armers).
// ALL: every lane arrives on "empty" (count NW*32), no __syncwarp. NAMED: W "empty" via named barriers 2..7.
// XE: release X right after the LDSMs (before MMAs). CONS: all arrives + waits at one point per unit.
// POLL: no gating; 2 lanes spin on try_wait until the consumers finish.
enum { WG_ = 1, XG_ = 2, NB_ = 4, HC_ = 8, HP_ = 16, ALL_ = 32, NAMED_ = 64, XE_ = 128, CONS_ = 256, POLL_ = 512, NOSW_ = 1024, NOWAIT_ = 2048, EARLY_ = 4096, TW_ = 8192, DQF_ = 16384 };
DEVI unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEVI bool mbar_try_h(uint32_t a, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(par), "r"(10000000u) : "memory");
  return ok != 0;
}
template <bool H> DEVI void waitp(uint32_t a, uint32_t par) {
  if (H) { while (!mbar_try_h(a, par)) {} } else { while (!mbar_try(a, par)) {} }
}
DEVI bool mbar_test(uint32_t a, uint32_t par) {   // non-blocking probe
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
DEVI void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

template <int F>
__global__ void __launch_bounds__(NTH, 1) ub9_kernel(const uint8_t* __restrict__ src, float* __restrict__ out,
                                                     long long* __restrict__ clk, int nit, int nb8) {
  constexpr bool WG = F & WG_, XG = F & XG_, NB = F & NB_, HC = F & HC_, HP = F & HP_, ALL = F & ALL_,
                 NAMED = F & NAMED_, XE = F & XE_, CONS = F & CONS_, POLL = F & POLL_,
                 NOSW = F & NOSW_, NOWAIT = F & NOWAIT_, EARLY = F & EARLY_, TW = F & TW_, DQF = F & DQF_;
  constexpr bool IW = WG || NB, IX = XG || NB;   // barrier instructions present in the consumer loop
  constexpr uint32_t ECNT = ALL ? NW * 32 : NW;
  static_assert(!NOWAIT || NB, "NOWAIT only without gating");
  static_assert(!EARLY || (!CONS && !XE && !NAMED && !NOWAIT), "EARLY wired alone");
  constexpr int NNB = (NW + 1) * 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sx = smem + USW * WST;
  uint64_t* wfull = reinterpret_cast<uint64_t*>(smem + USMEM);
  uint64_t* wempty = wfull + USW;
  uint64_t* xfull = wempty + USW;
  uint64_t* xempty = xfull + USX;
  uint64_t* done = xempty + USX;
  unsigned long long* s_t = reinterpret_cast<unsigned long long*>(done + 1);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < USMEM / 16; i += NTH) reinterpret_cast<uint4*>(smem)[i] = reinterpret_cast<const uint4*>(src)[i];
  if (tid == 0) {
    for (int s = 0; s < USW; ++s) { mbar_init(su32(wfull + s), 1); mbar_init(su32(wempty + s), ECNT); }
    for (int s = 0; s < USX; ++s) { mbar_init(su32(xfull + s), 1); mbar_init(su32(xempty + s), ECNT); }
    mbar_init(su32(done), NW);
    s_t[0] = ~0ull; s_t[1] = 0; s_t[2] = ~0ull; s_t[3] = 0; s_t[4] = 0;
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {
    if (POLL) {
      if (lane == 0 && warp < 2) { while (!mbar_try(su32(done), 0)) {} }
      return;
    }
    if (WG && warp == 0) {
      if (NAMED) {   // whole warp: blocks in bar.sync until all consumers released the slot (no polling)
        for (int b = 0; b < nit + USW; ++b) {
          __syncwarp();
          if (b >= USW) nbar_sync(2 + b % USW, NNB);
          if (b < nit && lane == 0) mbar_arrive(su32(wfull + b % USW));
        }
      } else if (lane == 0) {
        int slot = 0;
        uint32_t ph = 0;
        for (int b = 0; b < nit; ++b) {
          waitp<HP>(su32(wempty + slot), ph ^ 1);
          mbar_arrive(su32(wfull + slot));
          if (++slot == USW) { slot = 0; ph ^= 1; }
        }
      }
    }
    if (XG && warp == 1 && lane == 0) {
      int slot = 0;
      uint32_t ph = 0;
      for (int b = 0; b < nit; ++b) {
        waitp<HP>(su32(xempty + slot), ph ^ 1);
        mbar_arrive(su32(xfull + slot));
        if (++slot == USX) { slot = 0; ph ^= 1; }
      }
    }
    return;
  }
  const int wq = warp - 4;
  float acc[MW][NA];
#pragma unroll
  for (int m = 0; m < MW; ++m)
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[m][i] = 0.f;
  uint4 qn[MW];
  uint32_t sn[MW];
  int lslot = 0, rslot = 0, xslot = 0, xprev = -1;
  uint32_t lph = 0, xph = 0;
  auto cwait = [&](uint64_t* b, uint32_t par) { if (NOWAIT) {} else if (NB) waitp<false>(su32(b), 1u); else waitp<HC>(su32(b), par); };
  auto rel = [&](uint64_t* b) { if (ALL || lane == 0) mbar_arrive(su32(b)); };   // caller does __syncwarp when !ALL
  auto load = [&](bool dw) {
    if (IW && dw) cwait(wfull + lslot, lph);
#pragma unroll
    for (int m = 0; m < MW; ++m) {
      const uint8_t* blk = sw + lslot * WST + (wq * MW + m) * 576;
      qn[m] = *reinterpret_cast<const uint4*>(blk + lane * 16);
      sn[m] = *reinterpret_cast<const uint16_t*>(blk + 512 + lane * 2);
    }
    if (++lslot == USW) { lslot = 0; lph ^= 1; }
  };
  auto wrel = [&]() {   // W slot just copied to registers
    if (NAMED) nbar_arrive(2 + rslot, NNB);
    else rel(wempty + rslot);
    if (++rslot == USW) rslot = 0;
  };
  __syncwarp();
  const unsigned long long t0 = clock64(), g0 = gtimer();
  load(true);
  for (int it = 0; it < nit; ++it) {
    uint4 q[MW];
    uint32_t s2[MW];
#pragma unroll
    for (int m = 0; m < MW; ++m) { q[m] = qn[m]; s2[m] = sn[m]; }
    uint32_t a[MW][4][4];
    auto dq = [&]() {
#pragma unroll
    for (int m = 0; m < MW; ++m) {
      const uint32_t v = ((__byte_perm(s2[m], 0u, 0x0100) << 4) & 0x07F007F0u) + 0x77007700u;
      const uint32_t sg = __byte_perm(v, 0u, 0x1010), sg8 = __byte_perm(v, 0u, 0x3232);
      const uint32_t w4[4] = {q[m].x, q[m].y, q[m].z, q[m].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t w = w4[i];
        a[m][i][0] = bmul2(w & 0x81C081C0u, sg);
        a[m][i][1] = bmul2((w << 3) & 0x81C081C0u, sg8);
        a[m][i][2] = bmul2(((w << 6) & 0x01C001C0u) | ((w << 2) & 0x80008000u), sg);
        a[m][i][3] = bmul2(((w >> 3) & 0x01C001C0u) | ((w << 1) & 0x80008000u), sg8);
      }
    }
    };
    if (EARLY) {   // split-phase: probe now, dequant (independent of both barriers), wait only if the probe failed
      if (IW) {
        if (!ALL && !NOSW) __syncwarp();
        wrel();
      }
      const bool more = it + 1 < nit;
      bool wok = !DQF, xok = !DQF;   // DQF: no probe, dequant then blocking waits (reorder-only ablation)
      if (IW && more && !DQF) wok = TW ? mbar_try(su32(wfull + lslot), NB ? 1u : lph) : mbar_test(su32(wfull + lslot), NB ? 1u : lph);
      if (IX && !DQF) xok = TW ? mbar_try(su32(xfull + xslot), NB ? 1u : xph) : mbar_test(su32(xfull + xslot), NB ? 1u : xph);
      dq();
      if (more) {
        if (IW && !wok) cwait(wfull + lslot, lph);
        load(false);
      }
      if (IX && !xok) cwait(xfull + xslot, xph);
    } else if (CONS) {
      if (IW || IX) {
        if (!ALL && !NOSW && !(NAMED && xprev < 0)) __syncwarp();
        if (IW) wrel();
        if (IX && xprev >= 0) rel(xempty + xprev);
      }
      if (it + 1 < nit) load(true);
      if (IX) cwait(xfull + xslot, xph);
    } else {
      if (IW) {
        if (!ALL && !NOSW && !NAMED) __syncwarp();
        wrel();
      }
      if (it + 1 < nit) load(true);
      if (IX) cwait(xfull + xslot, xph);
    }
    const uint32_t xb = su32(sx + xslot * UXST);
    const int xcur = xslot;
    if (++xslot == USX) { xslot = 0; xph ^= 1; }
    if (!EARLY) dq();
    const uint32_t xa = xb + (lane >> 3) * 128 + (lane & 7) * 16;
    if (XE) {   // all LDSMs first, release the X stage, then the MMAs
      uint32_t r[2][8];
#pragma unroll
      for (int n = 0; n < 2; ++n)
        if (n < nb8) {
          ldsm4(xa + n * 1024, r[n][0], r[n][1], r[n][2], r[n][3]);
          ldsm4(xa + n * 1024 + 512, r[n][4], r[n][5], r[n][6], r[n][7]);
        }
      if (IX) {
        if (!ALL && !NOSW) __syncwarp();
        rel(xempty + xcur);
      }
#pragma unroll
      for (int n = 0; n < 2; ++n)
        if (n < nb8) {
#pragma unroll
          for (int m = 0; m < MW; ++m) {
            float* c = acc[m] + n * 4;
            mma16816(c, a[m][0], r[n][0], r[n][1]);
            mma16816(c, a[m][1], r[n][2], r[n][3]);
            mma16816(c, a[m][2], r[n][4], r[n][5]);
            mma16816(c, a[m][3], r[n][6], r[n][7]);
          }
        }
    } else {
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        if (n < nb8) {
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
          ldsm4(xa + n * 1024, r0, r1, r2, r3);
          ldsm4(xa + n * 1024 + 512, r4, r5, r6, r7);
#pragma unroll
          for (int m = 0; m < MW; ++m) {
            float* c = acc[m] + n * 4;
            mma16816(c, a[m][0], r0, r1);
            mma16816(c, a[m][1], r2, r3);
            mma16816(c, a[m][2], r4, r5);
            mma16816(c, a[m][3], r6, r7);
          }
        }
      }
      if (CONS) xprev = xcur;
      else if (IX) {
        if (!ALL && !NOSW) __syncwarp();
        rel(xempty + xcur);
      }
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int m = 0; m < MW; ++m)
#pragma unroll
    for (int i = 0; i < NA; ++i) sum += acc[m][i];
  const unsigned long long t1 = clock64(), g1 = gtimer();
  out[(size_t)blockIdx.x * NTH + tid] = sum;
  if (lane == 0) {
    if (POLL) mbar_arrive(su32(done));
    atomicMin(&s_t[0], t0); atomicMax(&s_t[1], t1); atomicMin(&s_t[2], g0); atomicMax(&s_t[3], g1);
    atomicAdd(&s_t[4], t1 - t0);
  }
  asm volatile("bar.sync 1, %0;\n" :: "n"(NW * 32) : "memory");
  if (wq == 0 && lane == 0) {
    clk[blockIdx.x * 4 + 0] = (long long)(s_t[1] - s_t[0]);
    clk[blockIdx.x * 4 + 1] = (long long)(s_t[3] - s_t[2]);
    clk[blockIdx.x * 4 + 2] = (long long)(s_t[4] / NW);
    clk[blockIdx.x * 4 + 3] = 0;
  }
}

template <int F>
void ub_launch(const uint8_t* src, float* out, long long* clk, int nit, int nb8, cudaStream_t st) {
  auto kern = ub9_kernel<F>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
  const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  kern<<<nsm, NTH, USMEM + 1024, st>>>(src, out, clk, nit, nb8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int F>
std::vector<int64_t> ub_attrs_t() {
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, ub9_kernel<F>));
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes};
}
}  // namespace ub

// id, flags
#define UB_CFGS(X)                                      \
  X(1, ub::WG_ | ub::XG_)                               \
  X(2, 0)                                               \
  X(9, ub::WG_ | ub::XG_ | ub::ALL_)                    \
  X(23, ub::NB_ | ub::ALL_ | ub::NOWAIT_)               \
  X(24, ub::WG_ | ub::XG_ | ub::EARLY_)                 \
  X(25, ub::WG_ | ub::XG_ | ub::EARLY_ | ub::ALL_)      \
  X(26, ub::WG_ | ub::XG_ | ub::EARLY_ | ub::ALL_ | ub::TW_) \
  X(27, ub::NB_ | ub::EARLY_ | ub::ALL_)                \
  X(28, ub::WG_ | ub::EARLY_ | ub::ALL_)                \
  X(29, ub::WG_ | ub::XG_ | ub::EARLY_ | ub::ALL_ | ub::DQF_)

std::vector<double> moe_ub(int64_t id, torch::Tensor src, torch::Tensor X, torch::Tensor out, torch::Tensor clk, int64_t nit, int64_t nb8) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint8_t* s = reinterpret_cast<const uint8_t*>(src.data_ptr());
  float* o = out.data_ptr<float>();
  long long* c = reinterpret_cast<long long*>(clk.data_ptr());
  switch ((int)id) {
#define UB_LAUNCH(i, f) case i: ub::ub_launch<(f)>(s, o, c, (int)nit, (int)nb8, st); return {};
    UB_CFGS(UB_LAUNCH)
#undef UB_LAUNCH
    default: TORCH_CHECK(false, "moe_ub: bad id ", id);
  }
  return {};
}
std::vector<int64_t> moe_ub_attrs(int64_t id) {
  switch ((int)id) {
#define UB_ATTRS(i, f) case i: return ub::ub_attrs_t<(f)>();
    UB_CFGS(UB_ATTRS)
#undef UB_ATTRS
    default: TORCH_CHECK(false, "moe_ub_attrs: bad id ", id);
  }
  return {};
}
"""
UB_IDS = {1: "gated W+X (v5 ref)", 2: "ungated", 9: "gated, all lanes arrive", 23: "NB all-lanes, no waits",
          24: "split-phase wait", 25: "split-phase + all-lanes", 26: "split-phase(try_wait) + all-lanes",
          27: "NB + split-phase + all-lanes", 28: "W-only split-phase + all-lanes",
          29: "dequant-before-waits + all-lanes"}


def _ub(state):
    """PROFILE only: consumer-loop barrier-mechanism microbenchmark (smem-resident data, 1 CTA/SM on every SM)."""
    ext = state["ext"]
    g = torch.Generator(device="cuda").manual_seed(9)
    nw = 6 * 18432
    src = torch.randint(0, 256, (nw + 48 * 2048,), dtype=torch.uint8, device="cuda", generator=g)
    w = src[:nw].view(-1, 576)
    w[:, 512:] = torch.randint(0x30, 0x40, (w.shape[0], 64), dtype=torch.uint8, device="cuda", generator=g)
    xs = (torch.randn(48 * 1024, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
    src[nw:] = xs.view(torch.uint8)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    out = torch.zeros(nsm * 640, dtype=torch.float32, device="cuda")
    clk = torch.zeros(nsm * 4, dtype=torch.int64, device="cuda")
    nit = 252
    print(f"[ub] v9 nit={nit} units/CTA, {nsm} CTAs; clk/unit = SM clk per 18 KB unit", flush=True)
    for i in UB_IDS:
        regs, loc = ext.moe_ub_attrs(i)
        print(f"[ub] attrs {i:2d} {UB_IDS[i]:32s} regs={regs} local={loc}", flush=True)
    for pas in ("A", "B"):
        order = list(UB_IDS) if pas == "A" else list(reversed(list(UB_IDS)))
        res = {}
        for i in order:
            row = []
            for nb8 in (1, 2):
                ext.moe_ub(i, src, src, out, clk, nit, nb8)
                torch.cuda.synchronize()
                r = []
                for _ in range(3):
                    ext.moe_ub(i, src, src, out, clk, nit, nb8)
                    torch.cuda.synchronize()
                    c = clk.view(nsm, 4).double()
                    r.append((c[:, 0].median().item(), c[:, 1].median().item(), c[:, 0].max().item()))
                r.sort()
                span, ns, smax = r[1]
                row.append((span / nit, smax / nit, span / max(ns, 1)))
            res[i] = (row, bool(torch.isfinite(out).all().item()))
        ref = res[1][0]
        for i in UB_IDS:
            row, ok = res[i]
            print(f"[ub] {pas} {i:2d} {UB_IDS[i]:32s} finite={ok} | "
                  + " | ".join(f"nb8={k + 1}: {row[k][0]:.0f} ({row[k][0] / ref[k][0]:.3f}x, max {row[k][1]:.0f}, "
                               f"{row[k][2]:.2f} GHz)" for k in range(2)), flush=True)
