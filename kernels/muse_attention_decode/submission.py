# okc: problem=muse_attention_decode
"""Gated attention decode over a paged FP8 cache.

Routes (chosen per shape/config, never on input values):
  "base"    SGLang's path (FusedQKNorm -> store_cache -> q fp8 -> FA3 -> rms_norm_gate).
  "fa3pre"  one fused CUDA pre kernel (QK-norm, RoPE, FP8 cache store, FP8 q) -> FA3 -> CUDA norm-gate.
  "cluster" one launch: 8-CTA thread-block cluster per (request, kv-head pair); each CTA attends a
            1/8 slice of the keys with FP8 mma.sync (QK) + FP16 mma.sync (PV), the new tokens from
            smem, then a DSMEM combine + rmsnorm * sigmoid(gate) epilogue.
"""

import time
from typing import TypedDict

import torch


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


PROFILE = False         # import-time sweep (diagnostics only; off in anything submitted)
TUNE_DIAG = False       # print per-route timings at import (diagnostic only; never affects routing)
SELFTEST = True         # validate custom paths at import on synthetic inputs
RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634

# ----------------------------------------------------------------------------------------------
# SGLang baseline path (identical to baseline.py)
# ----------------------------------------------------------------------------------------------
from sgl_kernel.flash_attn import flash_attn_with_kvcache  # noqa: E402
from sglang.kernels.ops.kvcache.kvcache import store_cache  # noqa: E402
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm  # noqa: E402
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate  # noqa: E402

_NORMS = {}
_ROPE = {}
ROPE_POSITIONS = 1 << 21


def _qk_norm(hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _NORMS:
        _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    return _NORMS[key]


def _cos_sin(theta, d, device):
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _baseline(data):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    if cfg["rope_theta"]:
        q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        **descale)
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)


# ----------------------------------------------------------------------------------------------
# CUDA kernels
# ----------------------------------------------------------------------------------------------
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;

#define DEVI __device__ __forceinline__

constexpr int HD = 64;
constexpr int TK = 64;            // keys per pipeline stage
constexpr int NST = 6;            // pipeline stages
constexpr int NTH = 256;          // threads per CTA
constexpr int CL = 8;             // CTAs per cluster (key splits)
constexpr int ROWB = 128;         // bytes per key for one kv-head pair (2 x 64 fp8)
constexpr int STAGE_BYTES = 2 * TK * ROWB;
constexpr int PSTRIDE = 68;       // floats per partial row: m, l, pad, pad, O[64]

struct AttnParams {
  const __nv_bfloat16* qkv; long long qkv_stride;
  const int* seq_lens;
  const int64_t* cache_loc;
  const int* page_table; long long pt_stride; int page;
  uint8_t* kc; uint8_t* vc;
  const float* k_scale; const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  int hq, hkv, window, rope;
  float sc;   // qk_scale_factor * sm_scale * log2(e) * kv_scale
  int nsp; float* gpart;   // split-KV: number of splits, global partials [B][pairs][nsp][R][PSTRIDE]
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n));
}
DEVI void cp_async4(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(n));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

DEVI void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEVI void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t fp8x2_h2(uint32_t x) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x & 0xFFFF), __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
DEVI uint32_t pack_h2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI uint8_t to_fp8(float x) { return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
DEVI int swz(int key, int chunk) { return key * ROWB + ((chunk ^ (key & 7)) << 4); }

// rmsnorm (+ interleaved RoPE) of one 64-wide head held as 2 values per lane (pair index = lane).
DEVI void norm_rope(float& x0, float& x1, int lane, bool rope, float pos, const float* inv_freq) {
  float ss = x0 * x0 + x1 * x1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  x0 *= inv; x1 *= inv;
  if (rope) {
    const float ang = pos * inv_freq[lane];
    float s, c;
    sincosf(ang, &s, &c);
    const float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
    x0 = y0; x1 = y1;
  }
}

struct WarpState {
  float m[2], l[2];
  float o[4][2][4];
};

// One warp: its m-tile (16 rows of one kv head) against its 16-key sub-blocks of a key tile.
template <int NSB, int KG>
DEVI void tile_compute(WarpState& st, uint32_t kbase, uint32_t vbase, int nsub, int nvalid, int pos0,
                       uint32_t (*qa)[4], int h, int kg, int lane,
                       int lo0, int hi0, int lo1, int hi1, float sc) {
  const int tq = lane & 3;
  float S[NSB][2][4];
  bool act[NSB];
  float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
  for (int s = 0; s < NSB; s++) {
    const int sb = kg + KG * s;
    act[s] = (sb < nsub) && (sb * 16 < nvalid);
    if (act[s]) {
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const int key0 = sb * 16 + nt * 8;
        const int key = key0 + (lane & 7);
        uint32_t b0, b1, b2, b3;
        ldsm4(kbase + swz(key, h * 4 + (lane >> 3)), b0, b1, b2, b3);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        mma_fp8(acc, qa[0], b0, b1);
        mma_fp8(acc, qa[1], b2, b3);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const int col = key0 + 2 * tq + (e & 1);
          const int pos = pos0 + col;
          const bool r1 = (e >> 1) != 0;
          const int lo = r1 ? lo1 : lo0, hi = r1 ? hi1 : hi0;
          const bool ok = (col < nvalid) && (pos >= lo) && (pos <= hi);
          const float v = ok ? acc[e] * sc : -INFINITY;
          S[s][nt][e] = v;
          if (r1) mx1 = fmaxf(mx1, v); else mx0 = fmaxf(mx0, v);
        }
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) S[s][nt][e] = -INFINITY;
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(st.m[0], mx0), mn1 = fmaxf(st.m[1], mx1);
  const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
  const float al0 = exp2f(st.m[0] - mu0), al1 = exp2f(st.m[1] - mu1);
  st.m[0] = mn0; st.m[1] = mn1;
  st.l[0] *= al0; st.l[1] *= al1;
#pragma unroll
  for (int c = 0; c < 4; c++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      st.o[c][e][0] *= al0; st.o[c][e][1] *= al0;
      st.o[c][e][2] *= al1; st.o[c][e][3] *= al1;
    }
#pragma unroll
  for (int s = 0; s < NSB; s++) {
    if (!act[s]) continue;
    const int sb = kg + KG * s;
    float P[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      P[nt][0] = exp2f(S[s][nt][0] - mu0); P[nt][1] = exp2f(S[s][nt][1] - mu0);
      P[nt][2] = exp2f(S[s][nt][2] - mu1); P[nt][3] = exp2f(S[s][nt][3] - mu1);
      st.l[0] += P[nt][0] + P[nt][1];
      st.l[1] += P[nt][2] + P[nt][3];
    }
    const uint32_t a0 = pack_h2(P[0][0], P[0][1]), a1 = pack_h2(P[0][2], P[0][3]);
    const uint32_t a2 = pack_h2(P[1][0], P[1][1]), a3 = pack_h2(P[1][2], P[1][3]);
    const int mi = lane >> 3;
    const int key = sb * 16 + (mi & 1) * 8 + (lane & 7);
#pragma unroll
    for (int cp = 0; cp < 4; cp += 2) {
      uint32_t r0, r1, r2, r3;
      ldsm4t(vbase + swz(key, h * 4 + cp + (mi >> 1)), r0, r1, r2, r3);
      // chunk cp: r0 (keys 0-7), r1 (keys 8-15); chunk cp+1: r2, r3. Even/odd dims via byte permutes.
      mma_f16(st.o[cp][0], a0, a1, a2, a3, fp8x2_h2(__byte_perm(r0, 0, 0x0020)), fp8x2_h2(__byte_perm(r1, 0, 0x0020)));
      mma_f16(st.o[cp][1], a0, a1, a2, a3, fp8x2_h2(__byte_perm(r0, 0, 0x0031)), fp8x2_h2(__byte_perm(r1, 0, 0x0031)));
      mma_f16(st.o[cp + 1][0], a0, a1, a2, a3, fp8x2_h2(__byte_perm(r2, 0, 0x0020)), fp8x2_h2(__byte_perm(r3, 0, 0x0020)));
      mma_f16(st.o[cp + 1][1], a0, a1, a2, a3, fp8x2_h2(__byte_perm(r2, 0, 0x0031)), fp8x2_h2(__byte_perm(r3, 0, 0x0031)));
    }
  }
}

// L: query tokens per request; RG: row groups (CTAs splitting the L tokens); NS: pipeline stages.
template <int L, int RG, int NS, bool SPLIT>
DEVI void attn_body(const AttnParams& p) {
  constexpr int LT = L / RG;              // tokens handled by this CTA
  constexpr int NST = NS;
  constexpr int MTH = (8 * LT + 15) / 16;  // m-tiles per kv head
  constexpr int NMT = 2 * MTH;
  constexpr int KG = 8 / NMT;             // key groups (warps sharing an m-tile)
  constexpr int NSB = 4 / KG;             // 16-key sub-blocks per warp per tile
  constexpr int R = 16 * LT;              // real rows (token j, local q head) per CTA
  constexpr int QROWS = MTH * 16;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* q_s = smem + NST * STAGE_BYTES;          // [2][QROWS][64]
  uint8_t* newk = q_s + 2 * QROWS * HD;             // [16 keys][128] swizzled
  uint8_t* newv = newk + 16 * ROWB;
  int* ent = reinterpret_cast<int*>(newv + 16 * ROWB);  // [2*NST][64] page entries
  float* part = reinterpret_cast<float*>(smem);    // aliases the stages after the key loop

  const int ncl = SPLIT ? p.nsp : CL;
  const int rank = SPLIT ? (int)blockIdx.x : (int)cg::this_cluster().block_rank();
  const int pair = blockIdx.y / RG, rg = blockIdx.y % RG, jbase = rg * LT, b = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int seq = p.seq_lens[b];
  const int lo = p.window ? max(0, seq - (p.window - 1)) : 0;
  const int nold = seq - lo;
  const int chunk = ((nold + ncl * 16 - 1) / (ncl * 16)) * 16;
  const int s0 = min(seq, lo + rank * chunk);
  const int s1 = min(seq, s0 + chunk);
  const int ntiles = (s1 - s0 + TK - 1) / TK;
  const long long rowbytes = (long long)p.hkv * HD;
  const int* pt = p.page_table + (long long)b * p.pt_stride;
  const int lkey = tid >> 2, lpart = tid & 3;

  auto load_ent = [&](int t) {
    if (t < ntiles && tid < TK) {
      const int pos = s0 + t * TK + tid;
      const bool v = pos < s1;
      cp_async4(smem_u32(ent + (t % (2 * NST)) * TK + tid), pt + (v ? pos / p.page : 0), v ? 4 : 0);
    }
  };
  auto issue = [&](int t) {
    if (t >= ntiles) return;
    const int pos = s0 + t * TK + lkey;
    const bool v = pos < s1;
    long long row = 0;
    if (v) row = (long long)ent[(t % (2 * NST)) * TK + lkey] * p.page + pos % p.page;
    const uint8_t* ks = p.kc + row * rowbytes + pair * ROWB;
    const uint8_t* vs = p.vc + row * rowbytes + pair * ROWB;
    uint8_t* st = stages + (t % NST) * STAGE_BYTES;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int c = lpart + 4 * i;
      cp_async16(smem_u32(st + swz(lkey, c)), ks + c * 16, v ? 16 : 0);
      cp_async16(smem_u32(st + TK * ROWB + swz(lkey, c)), vs + c * 16, v ? 16 : 0);
    }
  };

  // page entries for the first NST-1 tiles
  for (int t = 0; t < NST - 1; t++) load_ent(t);
  cp_commit();

  const bool do_new = (rank == ncl - 1);
  for (int i = tid; i < 2 * QROWS * HD / 16; i += NTH) reinterpret_cast<uint4*>(q_s)[i] = make_uint4(0, 0, 0, 0);
  if (do_new)
    for (int i = tid; i < 2 * 16 * ROWB / 16; i += NTH) reinterpret_cast<uint4*>(newk)[i] = make_uint4(0, 0, 0, 0);
  cp_wait<0>();
  __syncthreads();
  // start the K/V gather first; the query prep below overlaps its latency
  for (int t = 0; t < NST - 1; t++) { issue(t); load_ent(t + NST - 1); cp_commit(); }

  // ---- queries (and, on the last rank, the new keys/values): rmsnorm (+RoPE), FP8 ----
  // all global loads of a warp's rows are issued together (one latency instead of one per row)
  {
    constexpr int NIT = (R + 4 * L + NTH / 32 - 1) / (NTH / 32);
    const float kinv = 1.f / p.k_scale[0], vinv = 1.f / p.v_scale[0];
    const float ifq = p.inv_freq[lane];
    const int nrows = R + (do_new ? 4 * L : 0);
    __nv_bfloat162 xin[NIT];
    long long cl[NIT];
#pragma unroll
    for (int i = 0; i < NIT; i++) {
      const int r = warp + i * (NTH / 32);
      cl[i] = 0;
      if (r < nrows) {
        int j, kind, hl;
        if (r < R) { j = jbase + r / 16; hl = r % 16; kind = 0; }
        else { const int rr = r - R; j = rr / 4; hl = (rr % 4) & 1; kind = 1 + ((rr % 4) >> 1); }
        const long long t = (long long)b * L + j;
        int col;
        if (kind == 0) col = (pair * 16 + hl) * HD;
        else if (kind == 1) col = (p.hq + pair * 2 + hl) * HD;
        else col = (p.hq + p.hkv + pair * 2 + hl) * HD;
        xin[i] = __ldg(reinterpret_cast<const __nv_bfloat162*>(p.qkv + t * p.qkv_stride + col + 2 * lane));
        if (kind > 0 && rg == 0) cl[i] = (long long)p.cache_loc[t];
      }
    }
#pragma unroll
    for (int i = 0; i < NIT; i++) {
      const int r = warp + i * (NTH / 32);
      if (r >= nrows) continue;
      int j, kind, hl;
      if (r < R) { j = jbase + r / 16; hl = r % 16; kind = 0; }
      else { const int rr = r - R; j = rr / 4; hl = (rr % 4) & 1; kind = 1 + ((rr % 4) >> 1); }
      float x0 = __bfloat162float(xin[i].x), x1 = __bfloat162float(xin[i].y);
      if (kind < 2) {
        float ss = x0 * x0 + x1 * x1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        x0 *= inv; x1 *= inv;
        if (p.rope) {
          float sn, cs;
          sincosf((float)(seq + j) * ifq, &sn, &cs);
          const float y0 = x0 * cs - x1 * sn, y1 = x0 * sn + x1 * cs;
          x0 = y0; x1 = y1;
        }
      }
      if (kind == 0) {
        const int kvh = hl >> 3, idx = (j - jbase) * 8 + (hl & 7);
        uint8_t* d = q_s + (kvh * QROWS + idx) * HD + 2 * lane;
        d[0] = to_fp8(x0); d[1] = to_fp8(x1);
      } else {
        const float sinv = (kind == 1) ? kinv : vinv;
        const uint8_t e0 = to_fp8(x0 * sinv), e1 = to_fp8(x1 * sinv);
        const int byte = hl * HD + 2 * lane;
        uint8_t* d = (kind == 1 ? newk : newv) + swz(j, byte >> 4) + (byte & 15);
        d[0] = e0; d[1] = e1;
        if (rg == 0) {
          uint8_t* cache = (kind == 1 ? p.kc : p.vc) + cl[i] * rowbytes + (pair * 2 + hl) * HD + 2 * lane;
          *reinterpret_cast<uint16_t*>(cache) = (uint16_t)e0 | ((uint16_t)e1 << 8);
        }
      }
    }
  }
  __syncthreads();

  // per-warp setup
  const int mt = warp % NMT, kg = warp / NMT;
  const int h = mt / MTH, mi = mt % MTH;
  const int g = lane >> 2, tq = lane & 3;
  uint32_t qa[2][4];
  {
    const uint8_t* qb = q_s + (h * QROWS + mi * 16) * HD;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(qb + g * HD + ks * 32 + 4 * tq);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(qb + (g + 8) * HD + ks * 32 + 4 * tq);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(qb + g * HD + ks * 32 + 16 + 4 * tq);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(qb + (g + 8) * HD + ks * 32 + 16 + 4 * tq);
    }
  }
  int jr[2];
#pragma unroll
  for (int rr = 0; rr < 2; rr++) {
    const int idx = mi * 16 + g + rr * 8;
    jr[rr] = jbase + ((idx < 8 * LT) ? (idx >> 3) : 0);
  }
  const int big = 0x7fffffff;
  const int lo0 = p.window ? seq + jr[0] - (p.window - 1) : -big;
  const int lo1 = p.window ? seq + jr[1] - (p.window - 1) : -big;
  const int hi0 = seq + jr[0], hi1 = seq + jr[1];

  WarpState st;
  st.m[0] = st.m[1] = -INFINITY; st.l[0] = st.l[1] = 0.f;
#pragma unroll
  for (int c = 0; c < 4; c++)
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
      for (int i = 0; i < 4; i++) st.o[c][e][i] = 0.f;

  for (int t = 0; t < ntiles; t++) {
    cp_wait<NST - 2>();
    __syncthreads();
    issue(t + NST - 1);
    load_ent(t + 2 * NST - 2);
    cp_commit();
    const uint8_t* stg = stages + (t % NST) * STAGE_BYTES;
    const int tp0 = s0 + t * TK;
    tile_compute<NSB, KG>(st, smem_u32(stg), smem_u32(stg + TK * ROWB), 4, min(TK, s1 - tp0), tp0,
                          qa, h, kg, lane, lo0, hi0, lo1, hi1, p.sc);
  }
  if (do_new)
    tile_compute<NSB, KG>(st, smem_u32(newk), smem_u32(newv), 1, L, seq, qa, h, kg, lane, lo0, hi0, lo1, hi1, p.sc);

  cp_wait<0>();
  __syncthreads();
  // ---- per-warp partials to smem ----
  {
    float l0 = st.l[0], l1 = st.l[1];
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
      const int idx = mi * 16 + g + rr * 8;
      if (idx < 8 * LT) {
        const int r = (idx >> 3) * 16 + h * 8 + (idx & 7);
        float* pr = part + (kg * R + r) * PSTRIDE;
        if (tq == 0) { pr[0] = st.m[rr]; pr[1] = rr ? l1 : l0; }
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const float4 v = make_float4(st.o[c][0][2 * rr], st.o[c][1][2 * rr], st.o[c][0][2 * rr + 1], st.o[c][1][2 * rr + 1]);
          *reinterpret_cast<float4*>(pr + 4 + c * 16 + 4 * tq) = v;
        }
      }
    }
  }
  if constexpr (SPLIT) {
    // ---- split-KV: merge this CTA's KG key-group partials (fixed order) and write one (m, l, O[64]) per row ----
    __syncthreads();
    const int pairs = p.hkv / 2;
    float* gp = p.gpart + ((((long long)b * pairs + pair) * p.nsp + rank) * R) * PSTRIDE;
    const int dl = tid & 15;
    for (int r = tid >> 4; r < R; r += NTH / 16) {
      float mv[KG], lv[KG];
      float4 ov[KG];
#pragma unroll
      for (int src = 0; src < KG; src++) {
        const float* rp = part + (src * R + r) * PSTRIDE;
        const float2 ml = *reinterpret_cast<const float2*>(rp);
        mv[src] = ml.x; lv[src] = ml.y;
        ov[src] = *reinterpret_cast<const float4*>(rp + 4 + dl * 4);
      }
      float M = -INFINITY;
#pragma unroll
      for (int src = 0; src < KG; src++) M = fmaxf(M, mv[src]);
      const float Mu = (M == -INFINITY) ? 0.f : M;
      float lsum = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int src = 0; src < KG; src++) {
        const float w = exp2f(mv[src] - Mu);
        lsum += w * lv[src];
        o.x += w * ov[src].x; o.y += w * ov[src].y; o.z += w * ov[src].z; o.w += w * ov[src].w;
      }
      float* rp = gp + r * PSTRIDE;
      if (dl == 0) *reinterpret_cast<float2*>(rp) = make_float2(M, lsum);
      *reinterpret_cast<float4*>(rp + 4 + dl * 4) = o;
    }
    return;
  } else {
  // gate prefetch (independent of the partials) before the cluster barrier
  constexpr int RPR = R / CL;
  const int rl = tid >> 4, dl = tid & 15;
  const int r_c = rank * RPR + rl;
  const int j_c = jbase + r_c / 16, head_c = pair * 16 + r_c % 16;
  const long long t_c = (long long)b * L + j_c;
  uint2 graw = make_uint2(0, 0);
  if (rl < RPR)
    graw = __ldg(reinterpret_cast<const uint2*>(p.qkv + t_c * p.qkv_stride + (long long)(p.hq + 2 * p.hkv) * HD + head_c * HD + dl * 4));
  const float vsc = p.v_scale[0];
  cg::cluster_group cluster = cg::this_cluster();
  cluster.sync();
  // ---- cluster combine (DSMEM) + rmsnorm * sigmoid(gate) ----
  if (rl < RPR) {
    constexpr int NSRC = CL * KG;
    float mv[NSRC], lv[NSRC];
    float4 ov[NSRC];
#pragma unroll
    for (int src = 0; src < NSRC; src++) {
      const float* rp = cluster.map_shared_rank(part, src / KG) + ((src % KG) * R + r_c) * PSTRIDE;
      const float2 ml = *reinterpret_cast<const float2*>(rp);
      mv[src] = ml.x; lv[src] = ml.y;
      ov[src] = *reinterpret_cast<const float4*>(rp + 4 + dl * 4);
    }
    float M = -INFINITY;
#pragma unroll
    for (int src = 0; src < NSRC; src++) M = fmaxf(M, mv[src]);
    float lsum = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int src = 0; src < NSRC; src++) {
      const float w = exp2f(mv[src] - M);
      lsum += w * lv[src];
      o.x += w * ov[src].x; o.y += w * ov[src].y; o.z += w * ov[src].z; o.w += w * ov[src].w;
    }
    const float il = vsc / lsum;
    o.x *= il; o.y *= il; o.z *= il; o.w *= il;
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
    const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
    const float y0 = o.x * inv / (1.f + __expf(-__bfloat162float(g01.x)));
    const float y1 = o.y * inv / (1.f + __expf(-__bfloat162float(g01.y)));
    const float y2 = o.z * inv / (1.f + __expf(-__bfloat162float(g23.x)));
    const float y3 = o.w * inv / (1.f + __expf(-__bfloat162float(g23.y)));
    __nv_bfloat162 w01 = __floats2bfloat162_rn(y0, y1), w23 = __floats2bfloat162_rn(y2, y3);
    uint2 wr;
    wr.x = *reinterpret_cast<uint32_t*>(&w01); wr.y = *reinterpret_cast<uint32_t*>(&w23);
    *reinterpret_cast<uint2*>(p.out + t_c * (long long)p.hq * HD + head_c * HD + dl * 4) = wr;
  }
  cluster.sync();
  }
}

template <int L, int RG, int NS, int MINB>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(NTH, MINB) attn_cluster_kernel(AttnParams p) {
  attn_body<L, RG, NS, false>(p);
}
template <int L, int NS, int MINB>
__global__ void __launch_bounds__(NTH, MINB) attn_split_kernel(AttnParams p) {
  attn_body<L, 1, NS, true>(p);
}

// one warp per (request, token, q head): merge the nsp split partials in fixed order, rmsnorm * sigmoid(gate)
__global__ void split_combine_kernel(const float* gpart, const __nv_bfloat16* qkv, long long stride,
                                     const float* v_scale, __nv_bfloat16* out, int B, int L, int hq, int hkv, int nsp) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= B * L * hq) return;
  const int head = row % hq, t = row / hq, b = t / L, j = t % L;
  const int pairs = hkv / 2, pair = head / 16, R = 16 * L;
  const int r = j * 16 + head % 16;
  const float* base = gpart + (((long long)b * pairs + pair) * nsp) * R * PSTRIDE + (long long)r * PSTRIDE;
  const long long sstep = (long long)R * PSTRIDE;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  if (lane < nsp) { const float2 ml = *reinterpret_cast<const float2*>(base + lane * sstep); m0 = ml.x; l0 = ml.y; }
  if (lane + 32 < nsp) { const float2 ml = *reinterpret_cast<const float2*>(base + (lane + 32) * sstep); m1 = ml.x; l1 = ml.y; }
  float M = fmaxf(m0, m1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  const float w0 = exp2f(m0 - M), w1 = exp2f(m1 - M);
  float lsum = 0.f, ox = 0.f, oy = 0.f;
  for (int s = 0; s < nsp; s++) {
    const float w = __shfl_sync(0xffffffffu, s < 32 ? w0 : w1, s & 31);
    const float l = __shfl_sync(0xffffffffu, s < 32 ? l0 : l1, s & 31);
    const float2 ov = *reinterpret_cast<const float2*>(base + s * sstep + 4 + 2 * lane);
    lsum += w * l; ox += w * ov.x; oy += w * ov.y;
  }
  const float il = v_scale[0] / lsum;
  ox *= il; oy *= il;
  float ss = ox * ox + oy * oy;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162 g = *reinterpret_cast<const __nv_bfloat162*>(qkv + (long long)t * stride + (long long)(hq + 2 * hkv) * HD + head * HD + 2 * lane);
  const float y0 = ox * inv / (1.f + __expf(-__bfloat162float(g.x)));
  const float y1 = oy * inv / (1.f + __expf(-__bfloat162float(g.y)));
  *reinterpret_cast<__nv_bfloat162*>(out + (long long)t * hq * HD + head * HD + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

template <int L, int RG, int NS, int MINB>
static void launch_v(const AttnParams& p, int B, int hkv, int pad, cudaStream_t stream) {
  constexpr int LT = L / RG;
  constexpr int MTH = (8 * LT + 15) / 16;
  int smem = NS * STAGE_BYTES + 2 * MTH * 16 * HD + 2 * 16 * ROWB + 2 * NS * TK * 4;
  if (pad && smem < 120 * 1024) smem = 120 * 1024;   // force one CTA per SM
  static int set = 0;
  if (smem > set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_cluster_kernel<L, RG, NS, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = smem;
  }
  dim3 grid(CL, (unsigned)(hkv / 2 * RG), (unsigned)B);
  attn_cluster_kernel<L, RG, NS, MINB><<<grid, NTH, smem, stream>>>(p);
}

// variant: 0 = NS6/2 per SM, 1 = NS6 padded to 1 per SM, 2 = NS12 1 per SM, 3 = rows split in 2, 4 = rows split in 4
void attn_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, int64_t pt_stride,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t hq, int64_t hkv, int64_t page,
                  int64_t window, int64_t rope, double sc, int64_t variant) {
  AttnParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.size(-1);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int>();
  TORCH_CHECK(page_table.dim() == 2 && page_table.scalar_type() == torch::kInt32 && page_table.stride(1) == 1 &&
              pt_stride == page_table.stride(0), "page_table layout");
  p.pt_stride = pt_stride;
  p.page = (int)page;
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.hq = (int)hq; p.hkv = (int)hkv; p.window = (int)window; p.rope = (int)rope; p.sc = (float)sc;
  const int B = (int)seq_lens.size(0), H = (int)hkv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(L == 1 || L == 8, "L must be 1 or 8");
  if (L == 1) {
    if (variant == 1) launch_v<1, 1, 6, 1>(p, B, H, 1, stream);
    else if (variant == 2) launch_v<1, 1, 12, 1>(p, B, H, 0, stream);
    else launch_v<1, 1, 6, 2>(p, B, H, 0, stream);
  } else {
    if (variant == 1) launch_v<8, 1, 6, 1>(p, B, H, 1, stream);
    else if (variant == 2) launch_v<8, 1, 12, 1>(p, B, H, 0, stream);
    else if (variant == 3) launch_v<8, 2, 6, 2>(p, B, H, 0, stream);
    else if (variant == 4) launch_v<8, 4, 6, 2>(p, B, H, 0, stream);
    else launch_v<8, 1, 6, 2>(p, B, H, 0, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int L, int NS, int MINB>
static void launch_split(const AttnParams& p, int B, int hkv, cudaStream_t stream) {
  constexpr int MTH = (8 * L + 15) / 16;
  const int smem = NS * STAGE_BYTES + 2 * MTH * 16 * HD + 2 * 16 * ROWB + 2 * NS * TK * 4;
  static int set = 0;
  if (smem > set) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attn_split_kernel<L, NS, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    set = smem;
  }
  dim3 grid((unsigned)p.nsp, (unsigned)(hkv / 2), (unsigned)B);
  attn_split_kernel<L, NS, MINB><<<grid, NTH, smem, stream>>>(p);
}

// variant: 0 = 3 stages / 4 blocks per SM, 1 = 4 stages / 3 blocks, 2 = 3 stages / 3 blocks
void attn_split(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, int64_t pt_stride,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor gpart, int64_t L, int64_t hq, int64_t hkv,
                int64_t page, int64_t window, int64_t rope, double sc, int64_t nsp, int64_t variant) {
  AttnParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.size(-1);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int>();
  TORCH_CHECK(page_table.dim() == 2 && page_table.scalar_type() == torch::kInt32 && page_table.stride(1) == 1 &&
              pt_stride == page_table.stride(0), "page_table layout");
  p.pt_stride = pt_stride;
  p.page = (int)page;
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.hq = (int)hq; p.hkv = (int)hkv; p.window = (int)window; p.rope = (int)rope; p.sc = (float)sc;
  p.nsp = (int)nsp; p.gpart = gpart.data_ptr<float>();
  const int B = (int)seq_lens.size(0), H = (int)hkv;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(L == 1 || L == 8, "L must be 1 or 8");
  TORCH_CHECK(nsp >= 1 && nsp <= 64, "nsp in [1,64]");
  if (L == 1) {
    if (variant == 1) launch_split<1, 4, 3>(p, B, H, stream);
    else if (variant == 2) launch_split<1, 3, 3>(p, B, H, stream);
    else launch_split<1, 3, 4>(p, B, H, stream);
  } else {
    if (variant == 1) launch_split<8, 4, 3>(p, B, H, stream);
    else if (variant == 2) launch_split<8, 3, 3>(p, B, H, stream);
    else launch_split<8, 3, 4>(p, B, H, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int rows = B * (int)L * (int)hq;
  split_combine_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(p.gpart, p.qkv, p.qkv_stride, p.v_scale, p.out, B, (int)L,
                                                          (int)hq, (int)hkv, (int)nsp);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- FA3 path helpers ----
__global__ void pre_kernel(const __nv_bfloat16* qkv, long long stride, const int* seq_lens, int L,
                           const int64_t* cache_loc, uint8_t* kc, uint8_t* vc, const float* k_scale,
                           const float* v_scale, const float* inv_freq, uint8_t* q_out, int hq, int hkv, int rope) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= hq + 2 * hkv) return;
  const int t = blockIdx.y, b = t / L, j = t % L;
  const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(qkv + (long long)t * stride + row * HD + 2 * lane);
  float x0 = __bfloat162float(xv.x), x1 = __bfloat162float(xv.y);
  if (row < hq + hkv) norm_rope(x0, x1, lane, rope != 0, (float)(seq_lens[b] + j), inv_freq);
  uint8_t e0, e1;
  uint8_t* dst;
  if (row < hq) {
    e0 = to_fp8(x0); e1 = to_fp8(x1);
    dst = q_out + ((long long)t * hq + row) * HD + 2 * lane;
  } else if (row < hq + hkv) {
    const float s = 1.f / k_scale[0];
    e0 = to_fp8(x0 * s); e1 = to_fp8(x1 * s);
    dst = kc + cache_loc[t] * (long long)hkv * HD + (row - hq) * HD + 2 * lane;
  } else {
    const float s = 1.f / v_scale[0];
    e0 = to_fp8(x0 * s); e1 = to_fp8(x1 * s);
    dst = vc + cache_loc[t] * (long long)hkv * HD + (row - hq - hkv) * HD + 2 * lane;
  }
  *reinterpret_cast<uint16_t*>(dst) = (uint16_t)e0 | ((uint16_t)e1 << 8);
}

__global__ void post_kernel(const __nv_bfloat16* o, const __nv_bfloat16* qkv, long long stride, int goff,
                            __nv_bfloat16* out, int hq) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int head = blockIdx.x * 8 + warp;
  if (head >= hq) return;
  const long long t = blockIdx.y;
  const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(o + (t * hq + head) * HD + 2 * lane);
  const float x0 = __bfloat162float(xv.x), x1 = __bfloat162float(xv.y);
  float ss = x0 * x0 + x1 * x1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162 gv = *reinterpret_cast<const __nv_bfloat162*>(qkv + t * stride + goff + head * HD + 2 * lane);
  const float g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
  *reinterpret_cast<__nv_bfloat162*>(out + (t * hq + head) * HD + 2 * lane) = __floats2bfloat162_rn(x0 * inv * g0, x1 * inv * g1);
}

void fa3_pre(torch::Tensor qkv, torch::Tensor seq_lens, int64_t L, torch::Tensor cache_loc, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
             torch::Tensor q_out, int64_t hq, int64_t hkv, int64_t rope) {
  const int T = (int)q_out.size(0);
  dim3 grid((unsigned)((hq + 2 * hkv + 7) / 8), (unsigned)T);
  pre_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.size(-1), seq_lens.data_ptr<int>(), (int)L,
      cache_loc.data_ptr<int64_t>(), reinterpret_cast<uint8_t*>(kc.data_ptr()), reinterpret_cast<uint8_t*>(vc.data_ptr()),
      k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(q_out.data_ptr()), (int)hq, (int)hkv, (int)rope);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fa3_post(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv) {
  const int T = (int)(out.numel() / (hq * HD));
  dim3 grid((unsigned)((hq + 7) / 8), (unsigned)T);
  post_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      qkv.size(-1), (int)((hq + 2 * hkv) * HD), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)hq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
void attn_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, int64_t pt_stride,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t hq, int64_t hkv, int64_t page,
                  int64_t window, int64_t rope, double sc, int64_t variant);
void attn_split(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table, int64_t pt_stride,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor gpart, int64_t L, int64_t hq, int64_t hkv,
                int64_t page, int64_t window, int64_t rope, double sc, int64_t nsp, int64_t variant);
void fa3_pre(torch::Tensor qkv, torch::Tensor seq_lens, int64_t L, torch::Tensor cache_loc, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
             torch::Tensor q_out, int64_t hq, int64_t hkv, int64_t rope);
void fa3_post(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv);
"""

_MOD = None
_T0 = time.perf_counter()


def _build():
    global _MOD
    try:
        from torch.utils.cpp_extension import load_inline
        t0 = time.perf_counter()
        _MOD = load_inline(
            name="attn_decode_v4s", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
            functions=["attn_cluster", "attn_split", "fa3_pre", "fa3_post"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                               "--expt-relaxed-constexpr"],
            verbose=False)
        print(f"[build] ok in {time.perf_counter() - t0:.1f}s", flush=True)
    except Exception as e:  # noqa: BLE001
        print("[build] FAILED:", repr(e)[-6000:], flush=True)


_INV_FREQ = {}


def _inv_freq(theta, device):
    """RoPE inverse frequencies exactly as the reference computes them (FP32 pow), per theta."""
    key = (float(theta), str(device))
    t = _INV_FREQ.get(key)
    if t is None:
        if theta:
            t = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
        else:
            t = torch.zeros(32, dtype=torch.float32, device=device)
        _INV_FREQ[key] = t
    return t


def _cluster(data, variant=0):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    sc = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E * cfg["kv_scale"]
    _MOD.attn_cluster(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["page_table"].stride(0), data["k_cache"],
                      data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device),
                      out, L, hq, hkv, cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, sc,
                      variant)
    return out


def _fa3pre(data):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    T = B * L
    qkv = data["qkv"]
    dev = qkv.device
    q8 = torch.empty((T, hq, 64), dtype=FP8, device=dev)
    _MOD.fa3_pre(qkv, data["seq_lens"], L, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
                 data["v_scale"], _inv_freq(cfg["rope_theta"], dev), q8, hq, hkv, 1 if cfg["rope_theta"] else 0)
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(B, hkv))
    o = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=L,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        **descale)
    if isinstance(o, tuple):
        o = o[0]
    if o.dtype != torch.bfloat16:
        o = o.to(torch.bfloat16)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
    _MOD.fa3_post(o.contiguous(), qkv, out, hq, hkv)
    return out


def _split_cfg(cfg):
    """Fixed by shape/config only: (kernel variant, number of KV splits). ~3.5 resident CTAs per SM => about one
    wave of 132*3.5 CTAs over batch x kv-pairs x splits."""
    B, pairs = cfg["batch"], cfg["num_kv_heads"] // 2
    key = (cfg["q_len"], 1 if B < 8 else (16 if B < 24 else 32))
    if key in _SPLIT_TABLE:
        return _SPLIT_TABLE[key]
    return 0, max(1, min(64, round(462 / (B * pairs))))


def _split(data, variant=None, nsp=None):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    if variant is None:
        variant, nsp = _split_cfg(cfg)
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    gpart = torch.empty((B * (hkv // 2) * nsp * 16 * L * 68,), dtype=torch.float32, device=qkv.device)
    sc = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E * cfg["kv_scale"]
    _MOD.attn_split(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["page_table"].stride(0), data["k_cache"],
                    data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device),
                    out, gpart, L, hq, hkv, cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, sc,
                    nsp, variant)
    return out


_SPLIT_TABLE = {(1, 16): (2, 56), (1, 32): (2, 28)}   # from [tune] of check 11 (08f6d450732e435f)
CL_VARIANTS = {"cluster": 0, "clpad": 1, "cldeep": 2, "clrg2": 3, "clrg4": 4}
ROUTES = {"base": _baseline, "fa3pre": _fa3pre, "split": _split}
for _n, _v in CL_VARIANTS.items():
    ROUTES[_n] = (lambda v: (lambda data: _cluster(data, v)))(_v)
CUSTOM = [r for r in ROUTES if r != "base"]
ROUTES["auto"] = lambda data: kernel_fn(data)   # guarded dispatcher (self-test only)
# (route, layer class) -> validated by the import-time self-test on synthetic inputs
_OK = {(r, c): False for r in CUSTOM for c in ("s", "f")}
# (layer class, q_len, batch bucket) -> route. FIXED table, taken from the [tune] log of scored run
# 4feea348bd134ad4 (v1). No timing at load time; a route is used only if the self-test validated it.
_BEST = {
    ("s", 1, 1): "clpad", ("f", 1, 1): "fa3pre",
    ("s", 1, 16): "cluster", ("f", 1, 16): "split",
    ("s", 1, 32): "cluster", ("f", 1, 32): "split",
    ("s", 8, 1): "clrg4", ("f", 8, 1): "fa3pre",
    ("s", 8, 16): "fa3pre", ("f", 8, 16): "fa3pre",
    ("s", 8, 32): "fa3pre", ("f", 8, 32): "fa3pre",
}
_TUNED = {}  # PROFILE-only diagnostics; never read by _route


def _route(cfg):
    """Shape/config-only routing, with SGLang's path as the fallback for anything not validated."""
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    if cfg["head_dim"] != 64 or hq != 8 * hkv or hkv % 2 or cfg["q_len"] not in (1, 8):
        return "base"
    cls = "s" if cfg["window"] else "f"
    B = cfg["batch"]
    nb = 1 if B < 8 else (16 if B < 24 else 32)
    r = _BEST.get((cls, cfg["q_len"], nb))
    if r is not None and (r == "base" or _OK[(r, cls)]):
        return r
    if cls == "s":
        if _OK[("cluster", "s")]:
            return "cluster"
        return "fa3pre" if _OK[("fa3pre", "s")] else "base"
    if B * hkv // 2 >= 16 and _OK[("cluster", "f")]:
        return "cluster"
    return "fa3pre" if _OK[("fa3pre", "f")] else "base"


_GUARD_LOGGED = set()


def _layout_reason(d):
    """Host-side, metadata-only (dtype/stride/device/shape; never values, graph safe). None => the custom kernels
    support these tensors; otherwise a short reason string and the caller uses the stock SGLang path."""
    pt = d["page_table"]
    if not (pt.is_cuda and d["qkv"].is_cuda and d["k_cache"].is_cuda and d["v_cache"].is_cuda):
        return "non-cuda tensor"
    if pt.dtype != torch.int32:
        return "page_table dtype != int32"
    if pt.dim() != 2:
        return "page_table not 2-D"
    if pt.stride(1) != 1:
        return "page_table column stride != 1"
    if pt.stride(0) < pt.size(1):
        return "page_table row stride < row length"
    if d["seq_lens"].dtype != torch.int32 or not d["seq_lens"].is_contiguous():
        return "seq_lens not contiguous int32"
    if d["cache_loc"].dtype != torch.int64 or not d["cache_loc"].is_contiguous():
        return "cache_loc not contiguous int64"
    if not d["qkv"].is_contiguous():
        return "qkv not contiguous"
    if not (d["k_cache"].is_contiguous() and d["v_cache"].is_contiguous()):
        return "kv cache not contiguous"
    if d["k_scale"].dtype != torch.float32 or d["v_scale"].dtype != torch.float32:
        return "kv scale not float32"
    return None


def kernel_fn(data):
    cfg = data["config"]
    r = _route(cfg)
    if r != "base":
        why = _layout_reason(data)
        if why is not None:
            key = ("s" if cfg["window"] else "f", why)
            if key not in _GUARD_LOGGED:
                _GUARD_LOGGED.add(key)
                print(f"[guard] layer={key[0]} unsupported layout ({why}); using stock SGLang path", flush=True)
            r = "base"
    return ROUTES[r](data)


# ----------------------------------------------------------------------------------------------
# Self-test / profiling helpers (import time; synthetic inputs built here, never the harness's)
# ----------------------------------------------------------------------------------------------
HEADS = {"tp8": (16, 2), "dp": (128, 16)}


def _rope_t(x, pos, theta):
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    ang = pos.float()[..., None] * inv
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    ev, od = x[..., 0::2], x[..., 1::2]
    return torch.stack([ev * cos - od * sin, ev * sin + od * cos], -1).flatten(-2)


def _make(batch, ctx, heads="tp8", layer="sliding", L=1, page=1, spread="agentic", kv_scale=1.0, seed=0,
          edges=False):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    hq, hkv = HEADS[heads]
    if spread == "fixed":
        seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        longest = ctx
    elif spread == "agentic":
        u = torch.rand((batch,), generator=g, device=dev)
        longest = int(-(-ctx * 1.075 // 1))
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    else:
        z = torch.randn((batch,), generator=g, device=dev)
        seq = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()
        longest = 4 * ctx
    pages_per = (seq + L + page - 1) // page
    max_pages = (longest + L + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
    pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    offs = (torch.cumsum(pages_per, 0) - pages_per).tolist()
    pp = pages_per.tolist()
    for b in range(batch):
        pt[b, :pp[b]] = perm[offs[b]:offs[b] + pp[b]]
    shape = (total, page, hkv, 64)
    kc = (torch.randn(shape, generator=g, device=dev) * 0.8 / kv_scale).to(FP8)
    vc = (torch.randn(shape, generator=g, device=dev) / kv_scale).to(FP8)
    q = (2 * torch.randn((batch, L, hq, 64), generator=g, device=dev)).to(torch.bfloat16)
    kn = (2 * torch.randn((batch, L, hkv, 64), generator=g, device=dev)).to(torch.bfloat16)
    vn = torch.randn((batch, L, hkv, 64), generator=g, device=dev).to(torch.bfloat16)
    gate = torch.randn((batch, L, hq * 64), generator=g, device=dev).to(torch.bfloat16)
    qkv = torch.cat([q.flatten(2), kn.flatten(2), vn.flatten(2), gate], -1).contiguous()
    window = 2048 if layer == "sliding" else 0
    theta = 500000.0 if layer == "sliding" else 0.0
    if edges:  # plant keys aligned with the first query head at the window edges
        qn = q[:, 0].float()
        qn = qn * torch.rsqrt(qn.pow(2).mean(-1, keepdim=True) + RMS_EPS)
        if theta:
            qn = _rope_t(qn, seq, theta)
        planted = (qn[:, ::hq // hkv] / kv_scale).to(FP8)
        kf = kc.view(-1, hkv, 64)
        for b in range(batch):
            p_ = int(seq[b])
            for t in ([p_ - 2047, p_ - 2048] if layer == "sliding" else [0]):
                if 0 <= t < p_:
                    kf[int(pt[b, t // page]) * page + t % page] = planted[b]
    positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
    pos = positions.view(batch, L)
    cache_loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq + L).to(torch.int32)
    cu = torch.arange(0, batch * L + 1, L, dtype=torch.int32, device=dev)
    sched = None
    if layer == "full" and L == 1:
        try:
            from sgl_kernel.flash_attn import get_scheduler_metadata
            sched = get_scheduler_metadata(
                batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=hq,
                num_heads_k=hkv, headdim=64, cache_seqlens=cache_seqlens, qkv_dtype=FP8, cu_seqlens_q=cu,
                page_size=page, causal=True, num_splits=0)
        except Exception as e:  # noqa: BLE001
            print("[make] sched meta failed", repr(e)[:200])
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu, "scheduler_metadata": sched, "k_cache": kc, "v_cache": vc,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "page_table": pt, "seq_lens": seq.to(torch.int32),
        "config": {"batch": batch, "q_len": L, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64,
                   "page_size": page, "window": window, "rope_theta": theta, "qk_scale_factor": 5.4730064863875,
                   "sm_scale": 0.125, "kv_scale": kv_scale},
    }


def _clone(d):
    o = dict(d)
    o["k_cache"] = d["k_cache"].clone()
    o["v_cache"] = d["v_cache"].clone()
    return o


def _ref(data, fp8_q, new_kv=None):
    """Own FP32 implementation of the task's math, attending new_kv (FP8 [B,L,Hkv,64]) if given."""
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"].float()
    q_in, k_in, v_in, gate = qkv.split([hq * 64, hkv * 64, hkv * 64, hq * 64], -1)
    q_in, k_in, v_in = q_in.reshape(B, L, hq, 64), k_in.reshape(B, L, hkv, 64), v_in.reshape(B, L, hkv, 64)
    pos = data["seq_lens"].long()[:, None] + torch.arange(L, device=qkv.device)
    rms = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)  # noqa: E731
    q = rms(q_in) * cfg["qk_scale_factor"]
    k = rms(k_in)
    if cfg["rope_theta"]:
        q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
    if fp8_q:
        q = (q / cfg["qk_scale_factor"]).to(FP8).float() * cfg["qk_scale_factor"]
    else:
        q = q.to(torch.bfloat16).float()
    ks, vs = data["k_scale"], data["v_scale"]
    k_new, v_new = (k / ks).to(FP8), (v_in / vs).to(FP8)
    if new_kv is not None:
        k_new, v_new = new_kv
    kf = data["k_cache"].view(-1, hkv, 64)
    vf = data["v_cache"].view(-1, hkv, 64)
    page = cfg["page_size"]
    out = torch.empty((B, L, hq, 64), device=qkv.device)
    for b in range(B):
        seq = int(data["seq_lens"][b])
        first = max(0, seq - cfg["window"] + 1) if cfg["window"] else 0
        past = torch.arange(first, seq, device=qkv.device)
        rows = data["page_table"][b].long()[past // page] * page + past % page
        keys = torch.cat([kf[rows].float() * ks, k_new[b].float() * ks])
        vals = torch.cat([vf[rows].float() * vs, v_new[b].float() * vs])
        for j in range(L):
            p_ = seq + j
            start = max(0, p_ - cfg["window"] + 1) if cfg["window"] else 0
            kb, vb = keys[start - first:p_ + 1 - first], vals[start - first:p_ + 1 - first]
            att = torch.einsum("kgd,tkd->kgt", q[b, j].view(hkv, hq // hkv, 64), kb) * cfg["sm_scale"]
            out[b, j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vb).reshape(hq, 64)
    out = rms(out) * torch.sigmoid(gate).view(B, L, hq, 64)
    return out.reshape(B, L, hq * 64), k_new, v_new


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _check(route, data, graph=False):
    """Run route on a clone (optionally via CUDA-graph capture + replay); judge-style bounds."""
    d = _clone(data)
    if graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ROUTES[route](_clone(data))
        torch.cuda.current_stream().wait_stream(s)
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            out = ROUTES[route](d)
        gph.replay()
    else:
        out = ROUTES[route](d)
    torch.cuda.synchronize()
    cfg = d["config"]
    hkv = cfg["num_kv_heads"]
    pos = d["seq_lens"].long()[:, None] + torch.arange(cfg["q_len"], device="cuda")
    page = cfg["page_size"]
    slots = torch.gather(d["page_table"].long(), 1, pos // page) * page + pos % page
    k = d["k_cache"].view(-1, hkv, 64)[slots]
    v = d["v_cache"].view(-1, hkv, 64)[slots]
    _, rk, rv = _ref(data, False)
    ek = _rel(k.float() * data["k_scale"], rk.float() * data["k_scale"])
    ev = _rel(v.float() * data["v_scale"], rv.float() * data["v_scale"])
    ref = _ref(data, False, (k, v))[0].to(torch.bfloat16)
    e4 = _rel(_ref(data, True, (k, v))[0].to(torch.bfloat16), ref)
    tol = min(0.15, max(0.03, 2.5 * e4 + 0.015))
    err = _rel(out, ref)
    diff = (out.float() - ref.float()).reshape(-1, 64)
    rn = ref.float().reshape(-1, 64).norm(dim=-1)
    rowe = float((diff.norm(dim=-1) / torch.maximum(rn, 0.1 * rn.mean())).max())
    fin = bool(torch.isfinite(out.float()).all())
    ok = fin and err <= tol and rowe <= 5 * tol and ek <= 0.08 and ev <= 0.08
    return ok, f"err {err:.4f} (tol {tol:.3f}, fp8q {e4:.4f}) row {rowe:.3f} k {ek:.4f} v {ev:.4f}"


TEST_CASES = [
    ("s b1 ctx10 p64", dict(batch=1, ctx=10, layer="sliding", page=64, spread="fixed")),
    ("s b3 ctx2047 p64", dict(batch=3, ctx=2047, layer="sliding", page=64, spread="fixed")),
    ("s b5 ctx5000 L8 mixed", dict(batch=5, ctx=5000, layer="sliding", L=8, spread="mixed")),
    ("s b4 ctx6000 edges", dict(batch=4, ctx=6000, layer="sliding", spread="fixed", edges=True)),
    ("s b3 ctx4000 L8 kvs", dict(batch=3, ctx=4000, layer="sliding", L=8, spread="fixed", kv_scale=1 / 64)),
    ("s b4 ctx6000 L8", dict(batch=4, ctx=6000, layer="sliding", L=8, spread="fixed")),
    ("f b4 ctx3000 p64", dict(batch=4, ctx=3000, layer="full", page=64, spread="fixed")),
    ("f b8 ctx8192 dp mixed p64", dict(batch=8, ctx=8192, heads="dp", layer="full", page=64, spread="mixed")),
    ("f b2 ctx100000 L8", dict(batch=2, ctx=100000, layer="full", L=8, spread="fixed")),
    ("f b4 ctx6000 L8 edges p64", dict(batch=4, ctx=6000, layer="full", L=8, page=64, spread="fixed", edges=True)),
    ("f b1 ctx1M L8 p64", dict(batch=1, ctx=1048576, layer="full", L=8, page=64, spread="fixed")),
    ("f b2 ctx9000 kvs p64", dict(batch=2, ctx=9000, layer="full", page=64, spread="fixed", kv_scale=1 / 64)),
    ("f b2 ctx20000 dp L8", dict(batch=2, ctx=20000, heads="dp", layer="full", L=8, page=64, spread="fixed")),
]

SCORED = [(B, L, layer) for L in (1, 8) for B in (1, 16, 32) for layer in ("sliding", "full")]


def _selftest():
    for route in CUSTOM:
        ok_cls = {"s": True, "f": True}
        cases = [(name, kw, False) for name, kw in TEST_CASES]
        cases += [(f"scored {layer[0]} B{B} L{L} graph", dict(batch=B, ctx=80000, layer=layer, L=L), True)
                  for B, L, layer in SCORED]
        for i, (name, kw, graph) in enumerate(cases):
            cls = kw["layer"][0]
            try:
                d = _make(seed=1000 + i, **kw)
                ok, msg = _check(route, d, graph=graph)
            except Exception as e:  # noqa: BLE001
                ok, msg = False, "EXC " + repr(e)[:400]
            ok_cls[cls] &= ok
            print(f"[selftest] {route:7s} {name:28s} {'PASS' if ok else 'FAIL'} {msg}", flush=True)
            d = None
        for cls, ok in ok_cls.items():
            _OK[(route, cls)] = ok
        torch.cuda.empty_cache()
    print("[selftest] summary", _OK, f"t={time.perf_counter() - _T0:.0f}s", flush=True)


def _layout_selftest():
    """Page-table layout robustness: sliced / row-strided views must run the custom kernels correctly (incl. CUDA-graph
    replay); non-unit column stride and non-int32 tables must hit the guard and use the stock path."""
    def view_of(pt, kind):
        B, n = pt.shape
        if kind == "wide":        # [:B, :n] of a (B+5, n+57) buffer: row stride n+57 (SGLang max_bs x max_pages)
            buf = torch.full((B + 5, n + 57), 7, dtype=torch.int32, device=pt.device)
            buf[:B, :n] = pt
            return buf[:B, :n]
        if kind == "rows":        # [:B] of a (B+5, n) buffer: contiguous rows, like SGLang's [:bs, :]
            buf = torch.full((B + 5, n), 7, dtype=torch.int32, device=pt.device)
            buf[:B] = pt
            return buf[:B]
        if kind == "step2":       # [:, ::2] view: column stride 2
            buf = torch.full((B, 2 * n), 7, dtype=torch.int32, device=pt.device)
            buf[:, ::2] = pt
            return buf[:, ::2]
        return pt.long()          # "int64"
    cases = [("s B3 L1", dict(batch=3, ctx=5000, layer="sliding", L=1)),
             ("s B4 L8", dict(batch=4, ctx=5000, layer="sliding", L=8)),
             ("f B4 L1", dict(batch=4, ctx=5000, layer="full", L=1)),
             ("f B4 L8", dict(batch=4, ctx=5000, layer="full", L=8))]
    ok_all = True
    for i, (name, kw) in enumerate(cases):
        base = _make(seed=3000 + i, spread="fixed", **kw)
        cls = kw["layer"][0]
        for kind in ("wide", "rows"):
            d = dict(base)
            d["page_table"] = view_of(base["page_table"], kind)
            st = tuple(d["page_table"].stride())
            for route in CUSTOM:
                if not _OK[(route, cls)]:
                    continue
                if (kind == "rows" and name != "s B3 L1" and name != "f B4 L8"):
                    continue
                try:
                    ok, msg = _check(route, d, graph=True)
                except Exception as e:  # noqa: BLE001
                    ok, msg = False, "EXC " + repr(e)[:300]
                ok_all &= ok
                print(f"[selftest] layout {kind:5s} stride{st} {route:7s} {name:8s} graph {'PASS' if ok else 'FAIL'} {msg}",
                      flush=True)
            why = _layout_reason(d)
            print(f"[selftest] layout {kind:5s} guard reason={why} (expect None)", flush=True)
            ok_all &= why is None
        for kind in ("step2", "int64"):
            d = dict(base)
            d["page_table"] = view_of(base["page_table"], kind)
            why = _layout_reason(d)
            hit = why is not None
            try:
                ok, msg = _check("auto", d, graph=False)
            except Exception as e:  # noqa: BLE001
                ok, msg = None, "stock path raised on this layout: " + repr(e)[:160]
            ok_all &= hit and ok is not False
            print(f"[selftest] layout {kind:5s} stride{tuple(d['page_table'].stride())} {name:8s} guard={'HIT' if hit else 'MISS'}"
                  f" ({why}) fallback {'PASS' if ok else ('n/a' if ok is None else 'FAIL')} {msg}", flush=True)
    print("[selftest] layout summary", "PASS" if ok_all else "FAIL", flush=True)


def _autotune():
    """PROFILE-only diagnostic: time every validated route on each scored shape. Does NOT affect routing."""
    t0 = time.perf_counter()
    for B, L, layer in SCORED:
        cls = layer[0]
        cands = ["base"] + [r for r in CUSTOM if _OK[(r, cls)]
                            and not (L == 1 and r in ("clrg2", "clrg4"))
                            and not (cls == "f" and B == 1 and r in CL_VARIANTS)]
        res = {}
        try:
            d = _make(seed=7, batch=B, ctx=80000, layer=layer, L=L)
            for r in cands:
                try:
                    res[r] = _time_graph(lambda: ROUTES[r](d))
                except Exception as e:  # noqa: BLE001
                    print("[tune] EXC", r, repr(e)[:200], flush=True)
        except Exception as e:  # noqa: BLE001
            print("[tune] EXC make", repr(e)[:200], flush=True)
        d = None
        torch.cuda.empty_cache()
        if res:
            best = min(res, key=res.get)
            if best != "base" and res[best] > res.get("base", 1e9) - 0.3:
                best = "base"   # within noise of SGLang: keep the reference path
            _TUNED[(cls, L, B)] = best
        print(f"[tune] {cls} B{B} L{L} -> {_TUNED.get((cls, L, B))} (table {_BEST.get((cls, L, B))}) " +
              " ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)
    print(f"[tune] done in {time.perf_counter() - t0:.1f}s", flush=True)


def _split_diag():
    """TUNE_DIAG-only: time split-KV (variant, nsp) candidates on the scored full shapes. Never affects routing."""
    for B, L in ((16, 1), (32, 1), (16, 8), (32, 8)):
        d = _make(seed=7, batch=B, ctx=80000, layer="full", L=L)
        res = {"base": _time_graph(lambda: _baseline(d)), "fa3pre": _time_graph(lambda: _fa3pre(d))}
        for v in (0, 1, 2):
            for nsp in ((14, 28, 56) if B == 32 else (28, 56)) if L == 1 else ((14, 28) if B == 32 else (28, 56)):
                try:
                    res[f"v{v}n{nsp}"] = _time_graph(lambda: _split(d, v, nsp))
                except Exception as e:  # noqa: BLE001
                    print("[tune] EXC", v, nsp, repr(e)[:200], flush=True)
        print(f"[tune] f B{B} L{L} " + " ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)
        d = None
        torch.cuda.empty_cache()


_FLUSH = None


def _time_graph(fn, reps=15):
    """CUDA-graph replay time (us) of fn after a cold-L2 read flush; median of reps."""
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.ones(32 * 1024 * 1024, dtype=torch.float32, device="cuda")  # 128 MB
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        _FLUSH.sum()
        torch.cuda._sleep(200_000)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    del g
    ts.sort()
    return ts[len(ts) // 2]


def _fa3_only(d, num_splits=0, pack_gqa=None, use_meta=True):
    cfg = d["config"]
    B, L, hq = cfg["batch"], cfg["q_len"], cfg["num_q_heads"]
    q8 = torch.randn((B * L, hq, 64), device="cuda").to(FP8)
    w = cfg["window"]

    def fn():
        return flash_attn_with_kvcache(
            q=q8, k_cache=d["k_cache"], v_cache=d["v_cache"], page_table=d["page_table"],
            cache_seqlens=d["cache_seqlens"], cu_seqlens_q=d["cu_seqlens_q"], max_seqlen_q=L,
            softmax_scale=0.684, causal=True, window_size=(w - 1, 0) if w else (-1, -1),
            scheduler_metadata=d["scheduler_metadata"] if use_meta else None, num_splits=num_splits,
            pack_gqa=pack_gqa)
    return fn


def _baseline_parts(d):
    """Each SGLang launch group alone, on precomputed intermediates."""
    cfg = d["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    T = B * L
    qkv = d["qkv"].view(T, -1)
    if cfg["rope_theta"]:
        def qn():
            return _qk_norm(hq, hkv, 64)(qkv, d["positions"], _cos_sin(cfg["rope_theta"], 64, "cuda"))
    else:
        def qn():
            return _qk_norm(hq, hkv, 64)(qkv)
    q, k = qn()
    v = qkv[:, (hq + hkv) * 64:(hq + 2 * hkv) * 64]
    kk = k.reshape(T, hkv * 64)

    def store():
        store_cache(kk.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                    d["k_cache"].view(-1, hkv * 64).view(torch.uint8),
                    d["v_cache"].view(-1, hkv * 64).view(torch.uint8), d["cache_loc"], reserved_skip_index=-1)

    def qcast():
        return q.view(T, hq, 64).to(FP8)
    o = torch.randn((T, hq * 64), device="cuda").to(torch.bfloat16)
    gate = qkv[:, (hq + 2 * hkv) * 64:]

    def ng():
        return rms_norm_gate(o, gate, None, head_dim=64, eps=RMS_EPS, has_norm=True)
    return [("qknorm", qn), ("kvcast+store", store), ("qcast", qcast), ("fa3", _fa3_only(d)), ("normgate", ng)]


def _flashinfer_fn(d):
    import flashinfer
    cfg = d["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    seq = (d["seq_lens"] + L).tolist()
    w = cfg["window"]
    idx, indptr = [], [0]
    for b in range(B):
        lo = max(0, seq[b] - w - L + 1) if w else 0
        idx.append(d["page_table"][b, lo:seq[b]])
        indptr.append(indptr[-1] + seq[b] - lo)
    idx = torch.cat(idx).int()
    indptr = torch.tensor(indptr, dtype=torch.int32, device="cuda")
    last = torch.ones(B, dtype=torch.int32, device="cuda")
    ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    kv = (d["k_cache"], d["v_cache"])
    if L == 1:
        wr = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
        wr.plan(indptr, idx, last, hq, hkv, 64, 1, pos_encoding_mode="NONE", window_left=(w - 1) if w else -1,
                q_data_type=torch.bfloat16, kv_data_type=FP8, sm_scale=0.684)
        q = torch.randn((B, hq, 64), device="cuda").to(torch.bfloat16)
    else:
        wr = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
        qo = torch.arange(0, B * L + 1, L, dtype=torch.int32, device="cuda")
        wr.plan(qo, indptr, idx, last, hq, hkv, 64, 1, causal=True, window_left=(w - 1) if w else -1,
                q_data_type=torch.bfloat16, kv_data_type=FP8, sm_scale=0.684)
        q = torch.randn((B * L, hq, 64), device="cuda").to(torch.bfloat16)
    return lambda: wr.run(q, kv)


def _sweep():
    t_start = time.perf_counter()
    print(f"[sweep] empty graph replay {_time_graph(lambda: None):.2f} us", flush=True)
    fi_ok = True
    for B, L, layer in SCORED:
        d = _make(B, 80000, layer=layer, L=L, seed=7 + B + L)
        tag = f"{layer[0]} B{B:<2d} L{L}"
        res = {}
        try:
            res["base"] = _time_graph(lambda: _baseline(d))
            for name, fn in _baseline_parts(d):
                res["p:" + name] = _time_graph(fn)
            for ns in ((1, 2, 4, 8, 16, 32, 64) if layer == "full" else (1, 2, 4, 8, 16)):
                res[f"fa3ns{ns}"] = _time_graph(_fa3_only(d, num_splits=ns, use_meta=False))
            res["fa3auto-nometa"] = _time_graph(_fa3_only(d, use_meta=False))
            res["fa3pgF"] = _time_graph(_fa3_only(d, pack_gqa=False, use_meta=False))
            res["fa3pgT"] = _time_graph(_fa3_only(d, pack_gqa=True, use_meta=False))
        except Exception as e:  # noqa: BLE001
            print("[sweep] base/fa3 EXC", tag, repr(e)[:300], flush=True)
        if _MOD is not None:
            for route in CUSTOM:
                if route in CL_VARIANTS and layer == "full" and B == 1:
                    continue
                try:
                    res[route] = _time_graph(lambda: ROUTES[route](d))
                except Exception as e:  # noqa: BLE001
                    print("[sweep]", route, "EXC", tag, repr(e)[:300], flush=True)
        if fi_ok and time.perf_counter() - _T0 < 360:
            try:
                res["flashinfer"] = _time_graph(_flashinfer_fn(d))
            except Exception as e:  # noqa: BLE001
                fi_ok = False
                print("[sweep] flashinfer EXC", repr(e)[:400], flush=True)
        print(f"[sweep] {tag} " + " ".join(f"{k}={v:.2f}" for k, v in res.items()), flush=True)
        d = None
        torch.cuda.empty_cache()
    print(f"[sweep] done in {time.perf_counter() - t_start:.1f}s", flush=True)


if torch.cuda.is_available():
    try:
        _build()
        if _MOD is not None and SELFTEST:
            _selftest()
            print("[route] fixed table:", {k: (v if v == "base" or _OK[(v, k[0])] else "fallback")
                                           for k, v in _BEST.items()}, flush=True)
        if _MOD is not None and SELFTEST:
            _layout_selftest()
        if _MOD is not None and SELFTEST and TUNE_DIAG:
            _split_diag()
        if _MOD is not None and SELFTEST and PROFILE:
            _autotune()
        if PROFILE:
            _sweep()
    except Exception as _e:  # noqa: BLE001
        print("[import] EXC", repr(_e)[:1000], flush=True)
    print(f"[import] total {time.perf_counter() - _T0:.1f}s", flush=True)
