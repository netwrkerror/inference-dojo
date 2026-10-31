# okc: problem=muse_decode_layer
"""muse_decode_layer: SGLang's decoder layer (baseline.py) with per-op swaps from our other problems.

  o projection        T <= 32: Triton swap-AB streaming GEMM (bf16_proj v8)
  pooler              T <= 16: same Triton kernel; above, cuBLAS on a [K, N] copy (bf16_proj v8)
  router              T <= 8: skinny split-K hi/lo CUDA kernel; T <= 32: cluster (DSMEM) variant;
                      above: one cuBLAS GEMM on [hi | lo] (bf16_proj v8). FP32 weights as BF16 hi + lo,
                      FP32 accumulation (allowed by the rules; SGLang does the same above 8 tokens).
  unpooler slice      T <= 8: skinny split-K CUDA kernel (bf16_proj v8)
  experts             T <= 16: custom NVFP4 grouped GEMM x2 + finalize (moe_w4a16 v2);
                      T >= 128: Marlin with block_size_m 16; else SGLang's Marlin path.
Everything else is SGLang's path. Each swap is validated in prepare() against the SGLang path
under CUDA-graph capture and replay; a swap that fails is switched off."""

import time
from typing import TypedDict

import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule on full-attention decode steps
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
# MuseSpark1xRouter switches to the split BF16 GEMMs above this many tokens.
ROUTER_FP32_MAX_TOKENS = 8
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
# MuseSpark1xFp4Experts' candidates, smallest first.
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


def _marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _base_prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _marlin_bank(weights),
        "side_stream": torch.cuda.Stream(device),
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    torch.cuda.synchronize()
    return state


def _experts(x, topk_weights, topk_ids, state, bsm=None):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    if bsm is not None:
        block_size_m = bsm
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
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
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# ========================================================================================
# bf16_proj v8 kernels (copied)
# ========================================================================================
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from torch.utils import cpp_extension  # noqa: E402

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
}
SKINNY_PREFIXES = {"router": "ROUTER", "router_small": "ROUTER_SMALL", "unpool_slice": "UNPOOL_SLICE"}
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
"""

SKINNY_CPP = r"""
#include <ATen/cuda/CUDAContext.h>

void launch_skinny_router(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                          cudaStream_t stream);
void launch_skinny_router_small(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream);
void launch_skinny_unpool_slice(const void* x, const void* w, void* out, float* partials, int* counters, int m,
                                cudaStream_t stream);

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
        functions=["skinny_router", "skinny_router_small", "skinny_unpool_slice"], extra_cflags=["-O3", *defines],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", *defines],
        verbose=False)
    print(f"[skinny] load_inline build {time.perf_counter() - t0:.1f} s", flush=True)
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


# ========================================================================================
# moe_w4a16 v2 kernels (copied)
# ========================================================================================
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



# ========================================================================================
# moe_w4a16 v4 "wg95" kernel (copied from dojo-moe kernels/muse_moe_w4a16/submission_v4.py, commit 753f7bb, scored 1.430x)
# Persistent warp-specialized NVFP4 GEMMs, stream-K with a deterministic last-arriver fixup (no inter-CTA waits),
# fused SwiGLU, K-permuted lossless repack. Built into the same module as the v2 kernels (moe_finalize is shared).
# ========================================================================================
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
// moe v9 (commit 56bd2e8): non-blocking probe (acquire on success)
DEVI bool mbar_test(uint32_t a, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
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
    // moe v9 (56bd2e8): mma.sync consumers release with every lane arriving (no __syncwarp), so "empty" counts threads
    constexpr uint32_t ECNT = AM == 2 ? NCW * 32 : NCW;
    for (int s = 0; s < SW; ++s) { mbar_init(su32(wfull + s), 1); mbar_init(su32(wempty + s), ECNT); }
    for (int s = 0; s < SX; ++s) { mbar_init(su32(xfull + s), 96); mbar_init(su32(xempty + s), ECNT); }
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
          if (kn == KBS) {   // W stage fully copied to registers: every lane releases its own reads
            kn = 0;
            mbar_arrive(su32(wempty + wslot));
            if (++wslot == SW) { wslot = 0; wph ^= 1; }
          }
          // moe v9 (56bd2e8) split-phase wait: probe next W stage and this X stage, dequantize, block only if a probe failed.
          const bool more = bi + 1 < nblk_seg;
          const bool wok = !(more && kn == 0) || mbar_test(su32(wfull + wslot), wph);
          const bool xok = mbar_test(su32(xfull + xslot), xph);
          ts(0);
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
          if (more) {
            if (!wok) mbar_wait(su32(wfull + wslot), wph);
            load_codes(kn);
          }
          if (!xok) mbar_wait(su32(xfull + xslot), xph);
          const uint32_t xb = su32(sx + xslot * XST);
          ts(1);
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
          mbar_arrive(su32(xempty + xslot));   // every lane, after its own LDSMs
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
    """Only the K-permuted (pk=1) layout that wg95 uses (moe v4 also packed the natural layout; unused here)."""
    dev = weights["w13"].device
    w13 = torch.empty((count, 8192 * 2048 * 9 // 8), dtype=torch.uint8, device=dev)
    w2 = torch.empty((count, 4096 * 2048 * 9 // 8), dtype=torch.uint8, device=dev)
    for j in range(count):
        e = start + j
        w13[j] = _pack_pk(_gateup_rows(weights["w13"][e]), _gateup_rows(weights["w13_sf"][e].view(torch.uint8)), WG_CT[WG_CFG]).view(-1)
        w2[j] = _pack_pk(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8), WG_CT[WG_CFG]).view(-1)
    sl = slice(start, start + count)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    return {"w13": w13, "w2": w2,
            "a13": (weights["w13_gs"][sl].float() * 256.0).contiguous(),
            "a2": (weights["w2_gs"][sl].float() * 256.0).contiguous(),
            "wsp": torch.empty((nsm * 2 * 4 * 128 * 64,), dtype=torch.float32, device=dev),
            "cnt": torch.zeros((1 << 17,), dtype=torch.int32, device=dev)}


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dq_nvfp4(packed, sf, gs):
    """NVFP4 -> float32 [..., K] (E2M1 codes, low nibble first; E4M3 block scales per 16; FP32 tensor scale)."""
    p = packed.view(torch.uint8)
    codes = torch.stack((p & 15, (p >> 4) & 15), dim=-1).flatten(-2)
    grid = torch.tensor(_E2M1, dtype=torch.float32, device=p.device)
    mag = grid[(codes & 7).long()]
    vals = torch.where((codes & 8) != 0, -mag, mag)
    k = vals.shape[-1]
    return (vals.view(*vals.shape[:-1], k // 16, 16) * (sf.float() * gs.float()).unsqueeze(-1)).view_as(vals)


def _ref_experts(x, ids, tw, weights):
    xf = x.float()
    out = torch.zeros(xf.shape, dtype=torch.float32, device=x.device)
    w = weights["post_expert_norm"].float()
    for e in torch.unique(ids.long()).tolist():
        if not 0 <= e < 32:
            continue
        tok, slot = (ids.long() == e).nonzero(as_tuple=True)
        h = xf[tok] @ _dq_nvfp4(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = F.silu(h[:, :I]) * h[:, I:]
        y = inter @ _dq_nvfp4(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T
        y = y * (1.0 + w)
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def _gen_moe_input(t, seed, dist="normal"):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((t, H), generator=gen, device="cuda").to(torch.bfloat16)
    scores = torch.rand((t, N_EXPERTS), generator=gen, device="cuda")
    if dist == "normal":
        z = torch.randn((N_EXPERTS,), generator=gen, device="cuda")
        u = torch.rand((N_EXPERTS,), generator=gen, device="cuda").clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    elif dist == "skewed":  # a few hot experts, heavy-tailed activations
        scores = scores + torch.rand((N_EXPERTS,), generator=gen, device="cuda").pow(6) * 4
        idx = torch.randperm(H, generator=gen, device="cuda")[: max(1, H // 100)]
        x = x.clone()
        x[..., idx] = (x[..., idx].float() * 30.0).to(x.dtype)
    elif dist == "same":  # every token picks the same 8 local experts (worst-case count per expert)
        scores = torch.zeros((t, N_EXPERTS), device="cuda")
        scores[:, torch.randperm(32, generator=gen, device="cuda")[:TOP_K]] = 1.0
        scores += 1e-3 * torch.rand((t, N_EXPERTS), generator=gen, device="cuda")
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    if dist != "same":
        pairs = torch.bincount((ids // 32).flatten(), minlength=N_EXPERTS // 32)
        ids = (ids - 32 * pairs.argmax()) % N_EXPERTS
    return x, ids.to(torch.int32), (routed.values / routed.values.sum(-1, keepdim=True)).float()


def _err2(out, ref):
    o, r = out.float(), ref.float()
    if not torch.isfinite(o).all():
        return float("inf"), float("inf")
    d = o - r
    rows_r = r.norm(dim=-1)
    floor = (0.1 * rows_r.mean()).clamp(min=1e-12)
    return float(d.norm() / r.norm().clamp(min=1e-12)), float((d.norm(dim=-1) / torch.maximum(rows_r, floor)).max())


def _validate_wg(weights, state):
    """wg95 vs an FP32 reference (eager, every scored T incl. skewed routing), then CUDA-graph replays on fresh inputs."""
    ok = True
    cases = [(1, "normal", 11), (8, "normal", 12), (16, "same", 13), (32, "normal", 14), (32, "skewed", 15),
             (128, "skewed", 16), (128, "same", 17), (256, "normal", 18), (256, "skewed", 19)]
    for t, dist, seed in cases:
        x, ids, tw = _gen_moe_input(t, seed, dist)
        ref = _ref_experts(x, ids, tw, weights)
        out = _experts_wg(x, tw, ids, state)
        torch.cuda.synchronize()
        e = _err2(out, ref)
        good = e[0] < 1e-2 and e[1] < 5e-2
        print(f"[wgval] T={t} {dist}: {e[0]:.2e}/{e[1]:.2e} {'ok' if good else 'FAIL'}", flush=True)
        ok &= good
    for t in (1, 8, 16, 32, 128, 256):
        sx, sids, stw = _gen_moe_input(t, 100 + t)
        _experts_wg(sx, stw, sids, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = _experts_wg(sx, stw, sids, state)
        for rep, dist in enumerate(("normal", "normal", "skewed")):
            x, ids, tw = _gen_moe_input(t, 200 + 7 * rep + t, dist)
            sx.copy_(x), sids.copy_(ids), stw.copy_(tw)
            g.replay()
            torch.cuda.synchronize()
            e = _err2(gout, _ref_experts(x, ids, tw, weights))
            good = e[0] < 1e-2 and e[1] < 5e-2
            if not good:
                print(f"[wgval] graph T={t} rep {rep} {dist}: FAIL {e[0]:.2e}/{e[1]:.2e}", flush=True)
            ok &= good
        del g
    print(f"[wgval] wg95 {'ok' if ok else 'FAILED'}", flush=True)
    return ok


# ========================================================================================
# attention_decode v4 kernels (copied from dojo-attn kernels/muse_attention_decode/submission_v4.py, commit fa30c95, 1.315x)
# Adds the non-cluster split-KV full-attention kernel (attn_split + deterministic combine).
# ========================================================================================
LOG2E = 1.4426950408889634
ATTN_CUDA_SRC = r"""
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
  const int* page_table; int maxp; int page;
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
  const int* pt = p.page_table + (long long)b * p.maxp;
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
void attn_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t hq, int64_t hkv, int64_t page,
                  int64_t window, int64_t rope, double sc, int64_t variant) {
  AttnParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.size(-1);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int>();
  p.maxp = (int)page_table.size(1);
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
void attn_split(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor gpart, int64_t L, int64_t hq, int64_t hkv,
                int64_t page, int64_t window, int64_t rope, double sc, int64_t nsp, int64_t variant) {
  AttnParams p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkv_stride = qkv.size(-1);
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.page_table = page_table.data_ptr<int>();
  p.maxp = (int)page_table.size(1);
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

ATTN_CPP_SRC = r"""
#include <torch/extension.h>
void attn_cluster(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                  torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor inv_freq, torch::Tensor out, int64_t L, int64_t hq, int64_t hkv, int64_t page,
                  int64_t window, int64_t rope, double sc, int64_t variant);
void attn_split(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor page_table,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale,
                torch::Tensor inv_freq, torch::Tensor out, torch::Tensor gpart, int64_t L, int64_t hq, int64_t hkv,
                int64_t page, int64_t window, int64_t rope, double sc, int64_t nsp, int64_t variant);
void fa3_pre(torch::Tensor qkv, torch::Tensor seq_lens, int64_t L, torch::Tensor cache_loc, torch::Tensor kc,
             torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq,
             torch::Tensor q_out, int64_t hq, int64_t hkv, int64_t rope);
void fa3_post(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv);
"""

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
    _MOD.attn_cluster(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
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



# attention_decode v4 split-KV route (full-attention decode, B>=8): FIXED (variant, nsplit) table from attn's [tune] log
# of check 11 (08f6d450732e435f); keyed by q_len and batch bucket. No timing at load time.
_SPLIT_TABLE = {(1, 16): (2, 56), (1, 32): (2, 28)}


def _split(data):
    cfg = data["config"]
    B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    variant, nsp = _SPLIT_TABLE[(L, 16 if B < 24 else 32)]
    out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    gpart = torch.empty((B * (hkv // 2) * nsp * 16 * L * 68,), dtype=torch.float32, device=qkv.device)
    sc = cfg["qk_scale_factor"] * cfg["sm_scale"] * LOG2E * cfg["kv_scale"]
    _MOD.attn_split(qkv, data["seq_lens"], data["cache_loc"], data["page_table"], data["k_cache"],
                    data["v_cache"], data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], qkv.device),
                    out, gpart, L, hq, hkv, cfg["page_size"], cfg["window"], 1 if cfg["rope_theta"] else 0, sc,
                    nsp, variant)
    return out


def _attn_custom(d2, route):
    if route == "fa3pre":
        return _fa3pre(d2)
    if route == "split":
        return _split(d2)
    return _cluster(d2, route)


_MOD = None


# ========================================================================================
# decode layer: glue
# ========================================================================================
import math  # noqa: E402

import torch.nn.functional as F  # noqa: E402,F811

# ----------------------------------------------------------------------------------------
# bf16_proj v12 stream kernel (cluster stream GEMM: TMA weight ring + mma.sync + DSMEM split-K reduce).
# Source: inference-dojo commit 8bb4858, kernels/muse_bf16_proj/submission_v12.py (scored 1.210x, submit b271db635aa34ae0).
# Used for qkv_gate T<=16, pooler T<=32, unpooler slice T<=8 (where v12 beat v8 on scored us). Fixed route by T.
# ----------------------------------------------------------------------------------------
STREAM_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace cg = cooperative_groups;

namespace cstream {
constexpr int CL = 8;
#define SDEVI __device__ __forceinline__

SDEVI uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
SDEVI void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
SDEVI void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
SDEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
SDEVI bool mbar_try(uint32_t a, uint32_t par) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(par) : "memory");
  return ok != 0;
}
SDEVI void mbar_wait(uint32_t a, uint32_t par) { while (!mbar_try(a, par)) {} }
SDEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mbar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mbar), "l"(pol) : "memory");
}
SDEVI void cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
SDEVI void cpa_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
SDEVI void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
SDEVI void ldsm2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr) : "memory");
}
SDEVI void mma16816(float (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
SDEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <int N, int K, int MAXM, int S, int KC, int NCW, int MT, int NCL>
struct Cfg {
  static constexpr int R = N / NCL, KS = K / CL, NS = KS / KC, SB = R * KC * 2, NT = MAXM / 8, XP = KC * 2 + 16;
  static constexpr int XSB = MAXM * XP;  // x bytes per stage (rows padded for conflict-free ldmatrix)
  static constexpr int KSTEPS = KC / 16, NTH = 32 * (NCW + 1);
  static constexpr size_t SMEM = static_cast<size_t>(S) * (SB + XSB) + 2 * S * 8;
  static_assert(N % NCL == 0 && R == NCW * MT * 16 && KS % KC == 0 && KC % 16 == 0 && MAXM % 8 == 0);
  static_assert(R * MAXM * 4 <= S * (SB + XSB), "partials must fit in the ring");
  static_assert((R * MAXM / 4) % CL == 0);
};

// dbg != nullptr records a per-CTA timeline (globaltimer ns): start, x ready, first W, last W, partial parked,
// reduce done, producer done.
template <int N, int K, int MAXM, int S, int KC, int NCW, int MT, int NCL>
__global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(32 * (NCW + 1), 2)
cstream_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, __nv_bfloat16* __restrict__ out,
               int m, long long* __restrict__ dbg) {
  using C = Cfg<N, K, MAXM, S, KC, NCW, MT, NCL>;
  constexpr int R = C::R, KS = C::KS, NS = C::NS, SB = C::SB, NT = C::NT, XP = C::XP, XSB = C::XSB, KSTEPS = C::KSTEPS;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sw = smem;
  uint8_t* sx = smem + S * SB;
  uint64_t* full = reinterpret_cast<uint64_t*>(sx + S * XSB);
  uint64_t* empty = full + S;
  cg::cluster_group cluster = cg::this_cluster();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r = blockIdx.x % CL, cl = blockIdx.x / CL;
  if (tid == 0) {
    // full: 1 expect_tx arrive (W bulk copy) + 32 cp.async noinc arrives (x rows); empty: one per consumer warp.
    for (int s = 0; s < S; ++s) { mbar_init(su32(full + s), 33); mbar_init(su32(empty + s), NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  long long* tl = dbg ? dbg + blockIdx.x * 8 : nullptr;
  if (tl && tid == 0) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    tl[0] = gtime();
    tl[7] = smid;
  }

  if (warp == 0) {
    // ---------------- producer: per stage, lane 0 bulk-copies the W stage, all lanes cp.async the x slice ----------------
    constexpr int XCH = KC / 8;  // 16 B chunks per x row per stage
    const __nv_bfloat16* xs = x + r * KS;
    uint64_t pol = 0;
    if (lane == 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    const uint8_t* wb = w + static_cast<size_t>(blockIdx.x) * NS * SB;
    int slot = 0;
    uint32_t ph = 0;
    for (int s = 0; s < NS; ++s) {
      if (lane == 0) {
        mbar_wait(su32(empty + slot), ph ^ 1);
        mbar_expect_tx(su32(full + slot), SB);
        bulk_g2s(su32(sw + slot * SB), wb + static_cast<size_t>(s) * SB, SB, su32(full + slot), pol);
      }
      __syncwarp();
      for (int i = lane; i < m * XCH; i += 32) {
        const int row = i / XCH, ch = i - row * XCH;
        cpa16(su32(sx + slot * XSB + row * XP + ch * 16), xs + static_cast<size_t>(row) * K + s * KC + ch * 8);
      }
      cpa_arrive(su32(full + slot));
      if (++slot == S) { slot = 0; ph ^= 1; }
    }
    if (tl && lane == 0) tl[6] = gtime();
    __syncwarp();
  } else {
    // ---------------- consumers ----------------
    const int cw = warp - 1;
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    // ldmatrix row addresses: x4 = two n8 token groups x two k8 halves; x2 = one group.
    const uint32_t xoff = NT >= 2 ? (((lane >> 4) * 8 + (lane & 7)) * XP + ((lane >> 3) & 1) * 16)
                                  : ((lane & 7) * XP + ((lane >> 3) & 1) * 16);
    const uint32_t sx0 = su32(sx) + xoff;
    const uint8_t* swl = sw + cw * MT * KSTEPS * 512 + lane * 16;
    int slot = 0;
    uint32_t ph = 0;
    for (int s = 0; s < NS; ++s) {
      mbar_wait(su32(full + slot), ph);
      if (tl && cw == 0 && lane == 0) { if (s == 0) tl[2] = gtime(); if (s == NS - 1) tl[3] = gtime(); }
      const uint8_t* st = swl + slot * SB;
      const uint32_t xst = sx0 + slot * XSB;
#pragma unroll
      for (int ks = 0; ks < KSTEPS; ++ks) {
        uint4 a[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) a[mt] = *reinterpret_cast<const uint4*>(st + (mt * KSTEPS + ks) * 512);
        const uint32_t xb = xst + ks * 32;
        if constexpr (NT == 1) {
          uint32_t b0, b1;
          ldsm2(xb, b0, b1);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][0], a[mt], b0, b1);
        } else {
#pragma unroll
          for (int jg = 0; jg < NT / 2; ++jg) {
            uint32_t r0, r1, r2, r3;
            ldsm4(xb + jg * 16 * XP, r0, r1, r2, r3);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              mma16816(acc[mt][2 * jg], a[mt], r0, r1);
              mma16816(acc[mt][2 * jg + 1], a[mt], r2, r3);
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(su32(empty + slot));
      if (++slot == S) { slot = 0; ph ^= 1; }
    }
    // Every stage has landed and been read: park the partial in the ring, in fragment order.
    asm volatile("bar.sync 1, %0;\n" :: "n"(NCW * 32) : "memory");
    float4* red = reinterpret_cast<float4*>(smem);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        red[((cw * MT + mt) * NT + nt) * 32 + lane] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
    if (tl && tid == 32) tl[4] = gtime();
  }
  cluster.sync();
  // CTA r reduces float4 slots [r*PER, (r+1)*PER) over ranks 0..7 in order. Slot idx = (tile*NT + nt)*32 + lane.
  constexpr int PER = R * MAXM / 4 / CL;
  for (int i = tid; i < PER; i += C::NTH) {
    const int idx = r * PER + i;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < CL; ++q) {
      const float4 v = cluster.map_shared_rank(reinterpret_cast<float4*>(smem), q)[idx];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    const int ln = idx & 31, nt = (idx >> 5) % NT, tile = idx / (32 * NT);
    const int row = cl * R + tile * 16 + (ln >> 2), tok = nt * 8 + 2 * (ln & 3);
    if (tok < m) {
      out[static_cast<size_t>(tok) * N + row] = __float2bfloat16(sum.x);
      out[static_cast<size_t>(tok) * N + row + 8] = __float2bfloat16(sum.z);
    }
    if (tok + 1 < m) {
      out[static_cast<size_t>(tok + 1) * N + row] = __float2bfloat16(sum.y);
      out[static_cast<size_t>(tok + 1) * N + row + 8] = __float2bfloat16(sum.w);
    }
  }
  if (tl && tid == 0) tl[5] = gtime();
  cluster.sync();  // keep this CTA's shared memory alive until every rank has read it
}

template <int N, int K, int MAXM, int S, int KC, int NCW, int MT, int NCL>
void launch_t(const void* x, const void* w, void* out, int m, long long* dbg, cudaStream_t st) {
  using C = Cfg<N, K, MAXM, S, KC, NCW, MT, NCL>;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(cstream_kernel<N, K, MAXM, S, KC, NCW, MT, NCL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(C::SMEM));
    init = true;
  }
  cstream_kernel<N, K, MAXM, S, KC, NCW, MT, NCL><<<NCL * CL, C::NTH, C::SMEM, st>>>(static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(w),
                                          static_cast<__nv_bfloat16*>(out), m, dbg);
}

template <int N, int K, int MAXM, int S, int KC, int NCW, int MT, int NCL>
void attrs_t(int* regs, int* local) {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, cstream_kernel<N, K, MAXM, S, KC, NCW, MT, NCL>);
  *regs = a.numRegs;
  *local = static_cast<int>(a.localSizeBytes);
}
}  // namespace cstream

__global__ void probe_kernel(int* p) { if (p) p[0] = 0; }

int cluster_capacity_impl(int cluster, int threads, int smem) {
  cudaFuncSetAttribute(probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(cluster * 64, 1, 1);
  cfg.blockDim = dim3(threads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = cluster;
  attr.val.clusterDim.y = 1;
  attr.val.clusterDim.z = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  int n = -1;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&n, probe_kernel, &cfg);
  return e == cudaSuccess ? n : -100 - static_cast<int>(e);
}

bool launch_stream(int inst, const void* x, const void* w, void* out, int m, long long* dbg, cudaStream_t st) {
  switch (inst) {
    STREAM_CASES(launch_t, x, w, out, m, dbg, st)
    default: return false;
  }
  return true;
}

bool stream_attrs_impl(int inst, int* regs, int* local) {
  switch (inst) {
    STREAM_CASES(attrs_t, regs, local)
    default: return false;
  }
  return true;
}
"""

STREAM_CPP = r"""
#include <ATen/cuda/CUDAContext.h>

bool launch_stream(int inst, const void* x, const void* w, void* out, int m, long long* dbg, cudaStream_t st);
bool stream_attrs_impl(int inst, int* regs, int* local);
int cluster_capacity_impl(int cluster, int threads, int smem);

int64_t cluster_capacity(int64_t cluster, int64_t threads, int64_t smem) {
  return cluster_capacity_impl(static_cast<int>(cluster), static_cast<int>(threads), static_cast<int>(smem));
}

// inst = index into the Python instance table (N, K, MAXM, S, ...); dbg = optional int64 [128, 8] timeline.
torch::Tensor stream_gemm(torch::Tensor x, torch::Tensor w, int64_t n, int64_t maxm, int64_t inst, torch::Tensor dbg) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= maxm);
  auto out = torch::empty({x.size(0), n}, x.options());
  long long* d = dbg.numel() ? static_cast<long long*>(dbg.data_ptr()) : nullptr;
  const bool ok = launch_stream(static_cast<int>(inst), x.data_ptr(), w.data_ptr(), out.data_ptr(),
                                static_cast<int>(x.size(0)), d, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "stream_gemm: unknown instance");
  return out;
}

std::vector<int64_t> stream_attrs(int64_t inst) {
  int regs = -1, local = -1;
  stream_attrs_impl(static_cast<int>(inst), &regs, &local);
  return {regs, local};
}
"""

# STREAM_CPP above is followed by the Python side, copied from bf16_proj submission_v12.py (commit 8bb4858), minus its
# STREAM_PROFILE diagnostics. Own load_inline module (not merged): the kernel is self-contained, nvcc time is per
# translation unit so merging would not save build time, and a failed build then only switches these ops off.
STREAM_MAX_STAGES = 8
STREAM_SMEM_LIMIT = 232448  # 227 KB opt-in per block (1 CTA/SM)
STREAM_SMEM_2PER_SM = 115_000  # <= 113 KB per CTA lets two CTAs share an SM (all 16 eight-CTA clusters co-resident)
STREAM_K = {"qkv_gate": 8192, "pooler": 8192, "unpooler": 4096}
# Fixed route table: (layer, N) -> (largest m routed, (KC, NCW, MT, NCL, smem budget)). Token count T = m.
STREAM_ROUTES = {
    ("qkv_gate", 2304): (16, (64, 9, 1, 16, STREAM_SMEM_2PER_SM)),
    ("pooler", 4096): (32, (32, 8, 4, 8, STREAM_SMEM_LIMIT)),
    ("unpooler", 1024): (8, (64, 4, 1, 16, STREAM_SMEM_2PER_SM)),
}
STREAM_OP = {"qkv_gate": "sq", "pooler": "sp", "unpooler": "su"}  # layer -> opt flag


def _stream_stages(n, k, maxm, kc, ncl, budget):
    sb, ns, xsb = (n // ncl) * kc * 2, k // 8 // kc, maxm * (kc * 2 + 16)
    return min(ns, STREAM_MAX_STAGES, (budget - 256) // (sb + xsb))


def _stream_maxm(m):
    return 8 if m <= 8 else (16 if m <= 16 else 32)


def _stream_instances():
    """(N, K, MAXM, S, KC, NCW, MT, NCL) for every routed (layer, N, m bucket)."""
    out = []
    for (layer, n), (max_m, (kc, ncw, mt, ncl, budget)) in STREAM_ROUTES.items():
        k = STREAM_K[layer]
        for mm in (8, 16, 32):
            if mm <= _stream_maxm(max_m):
                out.append((n, k, mm, _stream_stages(n, k, mm, kc, ncl, budget), kc, ncw, mt, ncl))
    return out


def _build_stream_module():
    cases = " ".join(f"case {i}: cstream::FN<{', '.join(map(str, t))}>(__VA_ARGS__); break;"
                     for i, t in enumerate(_stream_instances()))
    t0 = time.perf_counter()
    mod = cpp_extension.load_inline(
        name="muse_stream_v13s_dl", cpp_sources=STREAM_CPP,
        cuda_sources=f"#define STREAM_CASES(FN, ...) {cases}\n" + STREAM_CUDA,
        functions=["stream_gemm", "stream_attrs", "cluster_capacity"], extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    print(f"[prep] stream compiled {time.perf_counter() - t0:.1f}s", flush=True)
    return mod


def _pack_stream(w, kc, ncw, mt, ncl):
    """BF16 W [N, K] -> bytes in [cluster][rank][stage][warp][mt][k16 step][lane][8 bf16] order (mma.sync A
    fragments, lossless reorder)."""
    n, k = w.shape
    v = w.contiguous().view(ncl, ncw, mt, 2, 8, 8, k // 8 // kc, kc // 16, 2, 4, 2)
    return v.permute(0, 5, 6, 1, 2, 7, 4, 9, 8, 3, 10).contiguous().view(-1).view(torch.uint8)


def _stream_key(inst):
    return "stream_w" + "_".join(map(str, inst[:2] + inst[4:]))


def _stream(x, state, n):
    if not x.is_contiguous() or x.data_ptr() % 16:  # layout/alignment metadata, not values
        x = x.contiguous().clone() if x.data_ptr() % 16 else x.contiguous()
    maxm = _stream_maxm(x.shape[0])
    inst = state["stream_inst"][(n, x.shape[1], maxm)]
    return state["stream_mod"].stream_gemm(x, state[_stream_key(state["stream_insts"][inst])], n, maxm, inst,
                                           state["stream_nodbg"])


def _stream_routed(layer, m):
    n = {"qkv_gate": 2304, "pooler": 4096, "unpooler": 1024}[layer]
    return m <= STREAM_ROUTES[(layer, n)][0]


def _prepare_stream(weights, state, opt):
    """Build, pack and validate (FP64 reference, CUDA-graph replays on fresh inputs). A failing layer's op is
    switched off (falls back to the v5 path): correctness only."""
    for op in STREAM_OP.values():
        opt[op] = False
    t0 = time.perf_counter()
    mod = _build_stream_module()
    insts = _stream_instances()
    state.update(stream_mod=mod, stream_insts=insts, stream_inst={},
                 stream_nodbg=torch.empty(0, dtype=torch.int64, device="cuda"))
    names = {(STREAM_K[layer], n): layer for layer, n in STREAM_ROUTES}
    for i, t in enumerate(insts):
        state["stream_inst"].setdefault(t[:3], i)
        regs, local = mod.stream_attrs(i)
        print(f"[prep] stream inst {i} {t}: {regs} regs, {local} B local", flush=True)
        if _stream_key(t) not in state:
            state[_stream_key(t)] = _pack_stream(weights[names[(t[1], t[0])]][: t[0]], *t[4:])
    bucket_ms = {8: (1, 5, 8), 16: (9, 16), 32: (17, 32)}
    for (layer, n), (max_m, _) in STREAM_ROUTES.items():
        try:
            w = weights[layer][:n]
            assert w.shape == (n, STREAM_K[layer]) and w.dtype == torch.bfloat16, (layer, tuple(w.shape))
            ms = tuple(m for mm in (8, 16, 32) for m in bucket_ms[mm] if m <= max_m)
            _validate_graph(lambda x, n=n: _stream(x, state, n), w, ms, STREAM_K[layer], tol=5e-3,
                            probe_tol=1e-3, what=f"stream {layer} n={n}")
            opt[STREAM_OP[layer]] = True
        except Exception as exc:  # noqa: BLE001
            print(f"[prep] STREAM {layer} FAILED:", str(exc)[:2000], flush=True)
    print(f"[prep] stream build + pack + validate {time.perf_counter() - t0:.1f}s ops "
          f"{ {l: opt[o] for l, o in STREAM_OP.items()} }", flush=True)


PROFILE = False  # timing diagnostics in prepare(); must be False in anything submitted
# Per-op swaps. Each is validated in prepare(); failures are switched off there.
OPS = ("o", "pooler", "router", "unpool", "experts", "attn", "prenorm", "wg", "sq", "sp", "su")


def _attn_route(cfg):
    """attention_decode v1's per-shape picks (its import-time autotune on the scored shapes):
    sliding decode B<24 -> cluster kernel; sliding verify B<=2 -> clrg4; everything else fa3pre."""
    if cfg["head_dim"] != 64 or cfg["num_q_heads"] != 8 * cfg["num_kv_heads"] or cfg["num_kv_heads"] % 2 \
            or cfg["q_len"] not in (1, 8):
        return None
    if cfg["window"]:
        if cfg["q_len"] == 1:
            return 0  # cluster for B1/B16/B32 (attn v4 _BEST, fa30c95: ("s",1,32) -> cluster; was fa3pre at B32 here)
        if cfg["q_len"] == 8 and cfg["batch"] <= 2:
            return 4
    elif cfg["q_len"] == 1 and cfg["batch"] >= 16:
        return "split"  # v4 split-KV, full attention decode B16/B32 (table keyed by batch bucket)
    return "fa3pre"


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, eps, N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    tl.store(out_ptr + row * N + offs, (x * r * w).to(tl.bfloat16))


def _rmsnorm(x, w):
    out = torch.empty_like(x)
    _rmsnorm_kernel[(x.shape[0],)](x, w, out, RMS_EPS, N=x.shape[1], num_warps=8)
    return out
EXPERTS_CUSTOM_MAX_T = 16
WG_CFG = 111  # moe v9 (56bd2e8 = v5 80de471 + split-phase wait/per-thread release) ROUTE: cfg 111 = wg95 + contiguous 512-row CT weight packing, every T
EXPERTS_BSM16_MIN_T = 128
CUSTOM_MOE_CFG = 10  # stage-major layout, cfg 0 (moe v2 bs 1/8/16)


def _router_new(x, state):
    t = x.shape[0]
    if t <= ROUTER_SMALL_MAX_M:
        return _router_small_skinny(x, state)
    if t <= ROUTER_SKINNY_MAX_M:
        return _router_skinny(x, state)
    acc = torch.mm(x, state["router_hi_lo"], out_dtype=torch.float32)
    return acc[:, :N_EXPERTS] + acc[:, N_EXPERTS:]


def _experts_wg(x, topk_weights, local_ids, state):
    """moe v4 wg95 (K-permuted weights): x-permute, GEMM1 (+SwiGLU), GEMM2, shared finalize (post-expert norm)."""
    ext, wb = state["moe_ext"], state["wg"]
    m = x.shape[0]
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    inter = torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=x.device)
    ybuf = torch.empty((m * TOP_K, H), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty((m * TOP_K,), dtype=torch.float32, device=x.device)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
    nw = state["moe_norm_w"]
    xp = torch.empty_like(x)
    ext.moe_xperm(x.contiguous(), xp)
    ext.moe_wg(1, WG_CFG, xp, ids, wb["w13"], wb["a13"], inter, ss, nw, 0, wb["wsp"], wb["cnt"])
    ext.moe_wg(2, WG_CFG, inter, ids, wb["w2"], wb["a2"], ybuf, ss, nw, 0, wb["wsp"], wb["cnt"])
    ext.moe_finalize(ybuf, ss, ids, tw, nw, out, 0)
    return out


def _experts_custom(x, topk_weights, local_ids, state):
    ext, cb = state["moe_ext"], state["moe_custom"][1]
    m = x.shape[0]
    ids = local_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    inter = torch.empty((m * TOP_K, I), dtype=torch.bfloat16, device=x.device)
    ybuf = torch.empty((m * TOP_K, H), dtype=torch.bfloat16, device=x.device)
    ss = torch.empty((m * TOP_K,), dtype=torch.float32, device=x.device)
    out = torch.empty((m, H), dtype=torch.bfloat16, device=x.device)
    nw = state["moe_norm_w"]
    cfg = CUSTOM_MOE_CFG % 10
    ext.moe_gemm(1, cfg, x.contiguous(), ids, cb["w13"], cb["s13"], cb["a13"], inter, ss, nw, 0, 1)
    ext.moe_gemm(2, cfg, inter, ids, cb["w2"], cb["s2"], cb["a2"], ybuf, ss, nw, 0, 1)
    ext.moe_finalize(ybuf, ss, ids, tw, nw, out, 0)
    return out


def _attn_sglang(data, qkv, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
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
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    return o


def _layer(data, state, opt):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    if opt["sq"] and _stream_routed("qkv_gate", tokens):
        qkv = _stream(data["attn_input"], state, 2304)
    else:
        qkv = _gemm(data["attn_input"], dense["qkv_gate"])
    route = _attn_route(cfg) if opt["attn"] else None
    if route is not None:
        d2 = dict(data)
        d2["qkv"] = qkv
        o = _attn_custom(d2, route).view(tokens, hq * d)
    else:
        o = _attn_sglang(data, qkv, state)
    if opt["o"] and tokens <= O_TRITON_MAX_M:
        attn_output = _pooler_triton(o, dense["o"], configs=O_CONFIGS)
    else:
        attn_output = _gemm(o, dense["o"])

    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    fp32_router = not (split_router or opt["router"])
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16,
        router_dtype=torch.float32 if fp32_router else None)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    if opt["sp"] and _stream_routed("pooler", tokens):
        expert_input = _stream(ffn_input, state, 4096)
    elif opt["pooler"]:
        if tokens <= POOLER_TRITON_MAX_M:
            expert_input = _pooler_triton(ffn_input, dense["pooler"])
        else:
            expert_input = ffn_input @ state["pooler_kn"]
    else:
        expert_input = _gemm(ffn_input, dense["pooler"])
    with torch.cuda.stream(side_stream):
        if opt["router"]:
            logits = _router_new(ffn_input, state)
        elif split_router:
            logits = torch.mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
            logits += torch.mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        else:
            logits = F.linear(router_input, state["router"])
        topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
        if state.get("cap") is not None:  # validation only (prepare): keep this run's router logits
            state["cap"]["logits"] = logits.detach().clone()
    local_ids = (topk_ids - data["local_start"]) % N_EXPERTS
    if opt["prenorm"]:
        x = _rmsnorm(expert_input, state["pre_expert_w"])
    else:
        x = state["pre_expert_norm"](expert_input)
    if opt["wg"] and tokens <= state["wg_max_m"]:
        expert_output = _experts_wg(x, topk_weights, local_ids, state)
    elif opt["experts"] and tokens <= EXPERTS_CUSTOM_MAX_T:
        expert_output = _experts_custom(x, topk_weights, local_ids, state)
    elif opt["experts"] and tokens >= EXPERTS_BSM16_MIN_T:
        expert_output = _experts(x, topk_weights, local_ids, state, bsm=16)
    else:
        expert_output = _experts(x, topk_weights, local_ids, state)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        if opt["su"] and _stream_routed("unpooler", tokens):
            unpooled = _stream(expert_output, state, 1024)
        elif opt["unpool"]:
            unpooled = _unpool_slice_skinny(expert_output.contiguous(), state)
        else:
            unpooled = _gemm(expert_output, dense["unpooler"][:UNPOOL_SLICE])
        ffn_output = F.pad(unpooled, (0, HIDDEN - UNPOOL_SLICE))
    else:
        ffn_output = _gemm(expert_output, dense["unpooler"])
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


OFF = {op: False for op in OPS}


def kernel_fn(data, state):
    return _layer(data, state, state["opt"])


# ----------------------------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------------------------
def prepare(weights):
    t0 = time.perf_counter()
    state = _base_prepare(weights)
    opt = {op: True for op in OPS}
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_lo"] = torch.cat([hi.t(), lo.t()], dim=1).contiguous()
    state["pooler_kn"] = weights["pooler"].t().contiguous()
    try:
        state["skinny_mod"] = _build_skinny_module()
        state["router_packed"] = _pack_skinny([hi, lo], SKINNY_CONFIGS["router"])
        state["router_ws"] = _skinny_workspace(SKINNY_CONFIGS["router"])
        state["router_small_ws"] = _skinny_workspace(SKINNY_CONFIGS["router_small"])
        unpool_slice = weights["unpooler"][: SKINNY_CONFIGS["unpool_slice"]["n"]]
        state["unpool_slice_packed"] = _pack_skinny([unpool_slice], SKINNY_CONFIGS["unpool_slice"])
        state["unpool_slice_ws"] = _skinny_workspace(SKINNY_CONFIGS["unpool_slice"])
        _validate_graph(lambda x: _router_skinny(x, state), router, (16, 17, 32), SKINNY_CONFIGS["router"]["k"],
                        tol=5e-5, probe_tol=1e-4, what="router skinny")
        _validate_graph(lambda x: _router_small_skinny(x, state), router, (1, 5, 8), SKINNY_CONFIGS["router"]["k"],
                        tol=5e-5, probe_tol=1e-4, what="router small skinny")
        _validate_graph(lambda x: _unpool_slice_skinny(x, state), unpool_slice, (1, 5, 8),
                        SKINNY_CONFIGS["unpool_slice"]["k"], tol=5e-3, probe_tol=1e-3, what="unpool slice skinny")
    except Exception as exc:  # noqa: BLE001
        print("[prep] SKINNY FAILED:", str(exc)[:4000], flush=True)
        opt["router"] = opt["unpool"] = False
    try:
        _validate_pooler(weights["pooler"], ms=(1, 2, 7, 8, 9, 16))
        _validate_pooler(weights["o"], configs=O_CONFIGS, ms=(1, 2, 7, 8, 9, 16, 17, 24, 32), what="o")
    except Exception as exc:  # noqa: BLE001
        print("[prep] TRITON FAILED:", str(exc)[:4000], flush=True)
        opt["o"] = opt["pooler"] = False
    try:
        t1 = time.perf_counter()
        from torch.utils.cpp_extension import load_inline
        state["moe_ext"] = load_inline(
            name="moe_w4a16_dl3", cpp_sources=CPP_DECL + WG_DECL,
            cuda_sources=CUDA_SRC + WG_HEAD + _wgmma_decls(tuple(range(8, 129, 8)))
            + _wgmma_ss_decls(tuple(range(8, 129, 8))) + WG_BODY,
            functions=["moe_gemm", "moe_finalize", "moe_attrs", "moe_wg", "moe_wg_attrs", "moe_xperm"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
            verbose=False)
        print(f"[prep] moe compiled {time.perf_counter() - t1:.1f}s", flush=True)
        state["moe_custom"] = _custom_prepare(weights, 0, 32)
        state["moe_norm_w"] = (weights["post_expert_norm"].float() + 1.0).to(torch.bfloat16).contiguous()
    except Exception as exc:  # noqa: BLE001
        print("[prep] MOE FAILED:", str(exc)[:4000], flush=True)
        opt["experts"] = False
    try:
        t1 = time.perf_counter()
        state["wg"] = _wg_prepare(weights, 0, 32)
        torch.cuda.synchronize()
        state["wg_max_m"] = _wg_max_m(*[WG_CFGS[WG_CFG][i] for i in (0, 2, 3, 4)])
        print(f"[prep] wg repacked {time.perf_counter() - t1:.1f}s max_m {state['wg_max_m']}", flush=True)
        opt["wg"] = _validate_wg(weights, state)
    except Exception as exc:  # noqa: BLE001
        print("[prep] WG FAILED:", str(exc)[:4000], flush=True)
        opt["wg"] = False
        state["wg_max_m"] = 0
    global _MOD
    try:
        t1 = time.perf_counter()
        from torch.utils.cpp_extension import load_inline
        _MOD = load_inline(
            name="attn_decode_dl2", cpp_sources=ATTN_CPP_SRC, cuda_sources=ATTN_CUDA_SRC,
            functions=["attn_cluster", "attn_split", "fa3_pre", "fa3_post"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                               "--expt-relaxed-constexpr"],
            verbose=False)
        print(f"[prep] attn compiled {time.perf_counter() - t1:.1f}s", flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[prep] ATTN FAILED:", str(exc)[-4000:], flush=True)
        opt["attn"] = False
    try:
        _prepare_stream(weights, state, opt)
    except Exception as exc:  # noqa: BLE001
        print("[prep] STREAM BUILD FAILED:", str(exc)[-3000:], flush=True)
        for op in STREAM_OP.values():
            opt[op] = False
    state["pre_expert_w"] = state["pre_expert_norm"]._get_effective_weight().detach().to(torch.bfloat16).contiguous()
    print(f"[prep] builds done {time.perf_counter() - t0:.1f}s opt={opt}", flush=True)
    state["coef"] = _coefs(weights)
    state["router_bias64"] = weights["router_bias"].double().contiguous()
    state["cap"] = None
    try:
        if not _selfcheck_ids(state):
            print("[prep] ids self-check FAILED: router swap switched off", flush=True)
            opt["router"] = False
    except Exception as exc:  # noqa: BLE001
        print("[prep] ids self-check crashed:", str(exc)[:1000], flush=True)
        opt["router"] = False
    try:
        _op_diffs(state, opt)
    except Exception as exc:  # noqa: BLE001
        print("[prep] op diffs failed:", str(exc)[:2000], flush=True)
    try:
        _validate_layer(state, opt)
    except Exception as exc:  # noqa: BLE001
        print("[prep] LAYER VALIDATION CRASHED:", str(exc)[:4000], flush=True)
        opt = dict(OFF)
    state["opt"] = opt
    print(f"[prep] validated {time.perf_counter() - t0:.1f}s shipped opt={opt}", flush=True)
    if PROFILE:
        try:
            _profile(state, t0)
        except Exception as exc:  # noqa: BLE001
            print("[prep] profile failed:", str(exc)[:3000], flush=True)
    torch.cuda.synchronize()
    print(f"[prep] total {time.perf_counter() - t0:.1f}s", flush=True)
    return state


def _selfcheck_ids(state):
    """The tie-aware ids check must (1) pass a router that differs from the reference only by tiny noise, (2) FAIL a
    deliberately wrong router (permuted / rolled expert scores, agreement ~3%). Synthetic logits, eager, untimed."""
    gen = torch.Generator(device="cuda").manual_seed(4242)
    ok = True
    for t in (1, 16, 128):
        logits = torch.randn(t, N_EXPERTS, generator=gen, device="cuda") * 4.0
        ref = state["routing"](None, logits, TOP_K, True)[1]
        sel = _sel_scores(logits, state)
        perm = torch.randperm(N_EXPERTS, generator=gen, device="cuda")
        wrong = state["routing"](None, logits[:, perm].contiguous(), TOP_K, True)[1]
        rolled = state["routing"](None, logits.roll(1, dims=-1).contiguous(), TOP_K, True)[1]
        near = state["routing"](None, (logits + 1e-4 * torch.randn_like(logits)).contiguous(), TOP_K, True)[1]
        a_w, a_r = _ids_agree(wrong, ref, sel=sel), _ids_agree(rolled, ref, sel=sel)
        a_n = _ids_agree(near, ref, sel=sel)
        good = a_w < VAL_TOL[2] and a_r < VAL_TOL[2] and a_n >= VAL_TOL[2]
        print(f"[ids selfcheck] T={t}: permuted {a_w:.3f} rolled {a_r:.3f} (must be < {VAL_TOL[2]}), "
              f"1e-4 noise {a_n:.3f} (must be >= {VAL_TOL[2]}) {'ok' if good else 'FAIL'}", flush=True)
        ok &= good
    return ok


def _op_diffs(state, opt):
    """Eager per-op rel L2 of each swap vs SGLang's call (diagnostic: is each swap really in use?)."""
    dense = state["dense"]
    gen = torch.Generator(device="cuda").manual_seed(77)
    for t in (1, 8, 16):
        x8k = torch.randn(t, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        x1k = torch.randn(t, 1024, generator=gen, device="cuda").to(torch.bfloat16)
        x4k = torch.randn(t, D_EXPERT, generator=gen, device="cuda").to(torch.bfloat16)
        ids = torch.stack([torch.randperm(32, generator=gen, device="cuda")[:TOP_K] for _ in range(t)]).to(torch.int32)
        tw = torch.rand(t, TOP_K, generator=gen, device="cuda")
        tw = tw / tw.sum(-1, keepdim=True)
        pairs = {"o": (_gemm(x1k, dense["o"]), _pooler_triton(x1k, dense["o"], configs=O_CONFIGS)),
                 "pooler": (_gemm(x8k, dense["pooler"]), _pooler_triton(x8k, dense["pooler"])),
                 "router": (F.linear(x8k.float(), state["router"]), _router_new(x8k, state))}
        if opt["experts"]:
            pairs["experts"] = (_experts(x4k, tw, ids, state), _experts_custom(x4k, tw, ids, state))
        if t <= 8 and opt["unpool"]:
            pairs["unpool"] = (_gemm(x4k, dense["unpooler"][:UNPOOL_SLICE]), _unpool_slice_skinny(x4k, state))
        msg = ", ".join(f"{k} {float((b.float() - a.float()).norm() / a.float().norm()):.1e}"
                        for k, (a, b) in pairs.items())
        print(f"[opdiff] T={t}: {msg}", flush=True)


def _coefs(weights):
    out = []
    for name in ("attn_residual_gate", "ffn_residual_gate"):
        w = weights[name].float() / 0.3
        beta = torch.sigmoid(w)
        out.append(torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)))
    return out[0] * out[1]


# ----------------------------------------------------------------------------------------
# inputs for validation / diagnostics (shapes as the judge's generate_input; values random)
# ----------------------------------------------------------------------------------------
def _gen_input(batch, ctx, layer, seed, q_len=1, spread="fixed", page=1, kv_scale=1.0, local_start=0):
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    tokens = batch * q_len
    if spread == "fixed":
        seq_lens = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        longest = ctx
    elif spread == "agentic":
        u = torch.rand((batch,), generator=gen, device=dev)
        longest = math.ceil(ctx * 1.075)
        seq_lens = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    else:
        z = torch.randn((batch,), generator=gen, device=dev)
        seq_lens = (ctx * torch.exp(z - 0.5)).clamp(16, 4 * ctx).long()
        longest = 4 * ctx
    pages_per = (seq_lens + q_len + page - 1) // page
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    offsets = torch.cumsum(pages_per, 0) - pages_per
    for b in range(batch):
        n, o = int(pages_per[b]), int(offsets[b])
        page_table[b, :n] = perm[o:o + n]
    positions = (seq_lens[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    shape = (total, page, 2, 64)
    k_cache = torch.empty(shape, dtype=FP8, device=dev)
    v_cache = torch.empty(shape, dtype=FP8, device=dev)
    rows = total * page
    for cache in (k_cache, v_cache):
        flat = cache.view(rows, 128)
        for r0 in range(0, rows, 1 << 20):
            r1 = min(rows, r0 + (1 << 20))
            flat[r0:r1] = (torch.randn((r1 - r0, 128), generator=gen, device=dev) / kv_scale).to(FP8)
    stream = 0.7 * torch.randn((1, HIDDEN), generator=gen, device=dev) + torch.randn(
        (tokens, HIDDEN), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + RMS_EPS)).to(torch.bfloat16)
    cache_seqlens = (seq_lens + q_len).to(torch.int32)
    cu_seqlens_q = torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=dev)
    sched = None
    if layer == "full" and q_len == 1:
        from sgl_kernel.flash_attn import get_scheduler_metadata
        sched = get_scheduler_metadata(
            batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()), num_heads=16, num_heads_k=2,
            headdim=64, cache_seqlens=cache_seqlens, qkv_dtype=FP8, cu_seqlens_q=cu_seqlens_q, page_size=page,
            causal=True, num_splits=0)
    return {
        "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": cache_seqlens, "cu_seqlens_q": cu_seqlens_q, "scheduler_metadata": sched,
        "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=dev),
        "page_table": page_table, "seq_lens": seq_lens.to(torch.int32),
        "local_start": torch.tensor([local_start], dtype=torch.int32, device=dev),
        "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": HIDDEN, "num_q_heads": 16,
                   "num_kv_heads": 2, "head_dim": 64, "page_size": page,
                   "window": 2048 if layer == "sliding" else 0,
                   "rope_theta": ROPE_THETA if layer == "sliding" else 0.0,
                   "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": kv_scale,
                   "n_experts": N_EXPERTS, "top_k": TOP_K, "local_experts": LOCAL_EXPERTS},
    }


def _clone(data):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in data.items()}


def _cmp(a, b, coef, s_in, sel=None):
    """(hidden rel err, residual-update rel err, ids match fraction) of output a against b."""
    h = float((a[0].float() - b[0].float()).norm() / b[0].float().norm())
    ua, ub = a[1] - coef * s_in, b[1] - coef * s_in
    r = float((ua - ub).norm() / ub.norm())
    return h, r, _ids_agree(a[2], b[2], sel=sel)


TIE_TOL = 2e-3  # absolute, on the selection score sigmoid(0.17678 * logit) + bias (see _ids_agree)


def _sel_scores(logits, state):
    """FP64 selection score the routing op ranks experts by: sigmoid(router_output_multiplier * logit) + bias."""
    return torch.sigmoid(0.1767766952966369 * logits.double()) + state["router_bias64"]


def _ids_agree(ia, ib, logits=None, sel=None):
    """Fraction of the T*8 top-k ids on which a and b agree, as SETS per row. With reference selection scores
    (sel [T,256] FP64, from the reference router's logits), a disagreement is forgiven when the experts swapped
    in/out have reference scores within TIE_TOL: such a swap is a near-tie flipped by bf16-vs-fp32 router input
    rounding (rank 8 vs 9), not a router bug. Swapped experts are paired by descending reference score."""
    A, B = ia.cpu().tolist(), ib.cpu().tolist()
    S = sel.cpu().tolist() if sel is not None else None
    bad = 0
    for r in range(len(A)):
        xa, xb = set(A[r]), set(B[r])
        da, db = sorted(xa - xb), sorted(xb - xa)
        if S is None:
            bad += len(da)
            continue
        da.sort(key=lambda e: -S[r][e])
        db.sort(key=lambda e: -S[r][e])
        bad += sum(1 for ea, eb in zip(da, db) if abs(S[r][ea] - S[r][eb]) > TIE_TOL)
    return 1.0 - bad / (8 * len(A))


VAL_CASES = [  # batch, ctx, layer, q_len, spread, page, kv_scale, local_start
    (1, 3000, "full", 1, "fixed", 1, 1.0, 0),
    (1, 5000, "sliding", 1, "fixed", 1, 1.0, 32),
    (1, 4000, "full", 8, "fixed", 1, 1.0, 0),
    (8, 2047, "sliding", 1, "fixed", 64, 1.0, 0),
    (9, 5000, "sliding", 1, "mixed", 1, 1.0, 64),
    (16, 6000, "full", 1, "agentic", 1, 1.0, 0),
    (2, 6000, "full", 8, "fixed", 1, 1.0, 0),
    (4, 7000, "sliding", 8, "fixed", 1, 0.015625, 96),
    (32, 3000, "sliding", 1, "agentic", 1, 1.0, 0),
    (33, 3000, "full", 1, "mixed", 1, 1.0, 0),
    (16, 3000, "sliding", 8, "agentic", 1, 1.0, 0),
    (32, 2000, "full", 8, "agentic", 1, 1.0, 224),
]
VAL_TOL = (2e-2, 3e-2, 0.9)  # hidden, residual update, ids (set agreement, near-tie swaps forgiven: _ids_agree)


def _run_val(state, opt, case, seed):
    b, ctx, layer, ql, spread, page, kvs, ls = case
    data = _gen_input(b, ctx, layer, seed, ql, spread, page, kvs, ls)
    state["cap"] = {}
    ref = _layer(_clone(data), state, OFF)
    sel = _sel_scores(state["cap"]["logits"], state)
    state["cap"] = None
    got = _layer(_clone(data), state, opt)
    # graph capture + 2 replays on fresh inputs
    d0 = _clone(data)
    _layer(d0, state, opt)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = _layer(d0, state, opt)
    worst = _cmp(got, ref, state["coef"], data["stream"], sel)
    for rep in range(2):
        fresh = _gen_input(b, ctx, layer, seed + 100 + rep, ql, spread, page, kvs, ls)
        for k, v in fresh.items():
            if isinstance(v, torch.Tensor) and k in d0 and d0[k] is not None and d0[k].shape == v.shape:
                d0[k].copy_(v)
        state["cap"] = {}
        ref2 = _layer(_clone(fresh), state, OFF)
        sel2 = _sel_scores(state["cap"]["logits"], state)
        state["cap"] = None
        graph.replay()
        c = _cmp(gout, ref2, state["coef"], fresh["stream"], sel2)
        worst = (max(worst[0], c[0]), max(worst[1], c[1]), min(worst[2], c[2]))
    del graph
    return worst


def _ok(c):
    return c[0] < VAL_TOL[0] and c[1] < VAL_TOL[1] and c[2] >= VAL_TOL[2]


def _rms32(x, eps=RMS_EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _rope32(x, pos, theta):
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[:, None, None] * inv_freq
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * ang.cos() - odd * ang.sin(), even * ang.sin() + odd * ang.cos()], -1).flatten(-2)


def _ref_attn(data, qkv):
    """FP32 attention + output norm x sigmoid(gate) (queries unrounded), as the starter computes it.
    Writes the new FP8 cache rows like the kernels do."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    q, k, v, g = qkv.float().split([hq * d, hkv * d, hkv * d, hq * d], dim=-1)
    pos = data["positions"]
    q, k = _rms32(q.reshape(-1, hq, d)), _rms32(k.reshape(-1, hkv, d))
    if cfg["rope_theta"]:
        q, k = _rope32(q, pos, cfg["rope_theta"]), _rope32(k, pos, cfg["rope_theta"])
    q = q * cfg["qk_scale_factor"]
    table, slots = data["page_table"].long(), data["cache_loc"]
    kc, vc = data["k_cache"].view(-1, hkv, d), data["v_cache"].view(-1, hkv, d)
    ks, vs = data["k_scale"], data["v_scale"]
    kc[slots] = (k / ks).to(FP8)
    vc[slots] = (v.reshape(-1, hkv, d) / vs).to(FP8)
    t = torch.arange(table.shape[1] * page, device=qkv.device)
    pos = pos.view(batch, length)
    q = q.view(batch, length, hkv, hq // hkv, d)
    out = torch.empty((batch, length, hq, d), device=qkv.device)
    for b in range(batch):
        n = int(data["cache_seqlens"][b])
        tb = t[:n]
        rows = table[b].clamp(min=0)[tb // page] * page + tb % page
        keys, vals = kc[rows].float() * ks, vc[rows].float() * vs
        visible = tb[None, :] <= pos[b][:, None]
        if cfg["window"]:
            visible &= tb[None, :] > pos[b][:, None] - cfg["window"]
        att = torch.einsum("lkgd,skd->lkgs", q[b], keys) * cfg["sm_scale"]
        att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
        out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
    return (_rms32(out).reshape(-1, hq * d) * torch.sigmoid(g))


def _attn_ours(data, qkv):
    route = _attn_route(data["config"])
    d2 = dict(data)
    d2["qkv"] = qkv
    o = _attn_custom(d2, route)
    return o.reshape(qkv.shape[0], -1), route


def _validate_attn(state):
    """Attention swap vs an FP32 reference, against SGLang's own error (as the judge bounds it), plus the new cache
    rows; then the whole layer with the swap under graph capture vs eager. Returns True if every case passes."""
    ok = True
    for i, case in enumerate(VAL_CASES):
        b, ctx, layer, ql, spread, page, kvs, ls = case
        data = _gen_input(b, ctx, layer, 9100 + i, ql, spread, page, kvs, ls)
        qkv = _gemm(data["attn_input"], state["dense"]["qkv_gate"])
        if _attn_route(data["config"]) is None:
            continue
        ds, do, dr = _clone(data), _clone(data), _clone(data)
        o_s = _attn_sglang(ds, qkv, state).float()
        o_o, route = _attn_ours(do, qkv)
        o_r = _ref_attn(dr, qkv)
        e_s = float((o_s - o_r).norm() / o_r.norm())
        e_o = float((o_o.float() - o_r).norm() / o_r.norm())
        row_o = float(((o_o.float() - o_r).norm(dim=-1) / o_r.norm(dim=-1).clamp(min=1e-6)).max())
        loc = data["cache_loc"]
        hkv = data["config"]["num_kv_heads"]
        kc_err = max(float((x[c].view(-1, hkv * 64)[loc].float() - y[c].view(-1, hkv * 64)[loc].float()).norm()
                           / y[c].view(-1, hkv * 64)[loc].float().norm()) for x, y in ((do, ds),) for c in ("k_cache", "v_cache"))
        good = e_o <= 1.5 * e_s + 2e-3 and row_o < 0.3 and kc_err < 0.04
        print(f"[attn] {case} {route}: ours {e_o:.2e} sglang {e_s:.2e} worst row {row_o:.2e} cache {kc_err:.2e} "
              f"{'ok' if good else 'FAIL'}", flush=True)
        ok &= good
    if not ok:
        return False
    full = {op: True for op in OPS}
    for i, case in enumerate(VAL_CASES[:6]):
        b, ctx, layer, ql, spread, page, kvs, ls = case
        data = _gen_input(b, ctx, layer, 9200 + i, ql, spread, page, kvs, ls)
        eager = _layer(_clone(data), state, full)
        d0 = _clone(data)
        _layer(_clone(data), state, full)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gout = _layer(d0, state, full)
        for k, v in data.items():
            if isinstance(v, torch.Tensor):
                d0[k].copy_(v)
        graph.replay()
        c = _cmp(gout, eager, state["coef"], data["stream"])
        print(f"[attn graph] {case}: hidden {c[0]:.2e} resid {c[1]:.2e} ids {c[2]:.3f}", flush=True)
        if not (c[0] < 1e-3 and c[2] == 1.0):
            ok = False
        del graph
    return ok


def _validate_layer(state, opt):
    """Whole-layer path with the swaps vs the SGLang path, eager + graph replays; switch off failing swaps.
    The attention swap is checked on its own (_validate_attn): it rounds queries to FP8 differently from SGLang."""
    if opt["attn"]:
        opt["attn"] = _validate_attn(state)
    attn, opt["attn"] = opt["attn"], False
    try:
        _validate_layer_rest(state, opt)
    finally:
        opt["attn"] = attn


def _validate_layer_rest(state, opt):
    bad = []
    for i, case in enumerate(VAL_CASES):
        c = _run_val(state, opt, case, 7000 + i)
        print(f"[val] {case}: hidden {c[0]:.2e} resid {c[1]:.2e} ids {c[2]:.3f} {'ok' if _ok(c) else 'FAIL'}",
              flush=True)
        if not _ok(c):
            bad.append((i, case))
    for i, case in bad:  # find the op(s) at fault: each enabled op alone
        for op in OPS:
            if not opt[op]:
                continue
            solo = dict(OFF)
            solo[op] = True
            c = _run_val(state, solo, case, 7000 + i)
            if not _ok(c):
                print(f"[val] {op} alone fails on {case}: {c}; switched off", flush=True)
                opt[op] = False


# ----------------------------------------------------------------------------------------
# diagnostics (PROFILE only)
# ----------------------------------------------------------------------------------------
SCORED = [  # name, batch, layer, q_len, spread
    ("d1s", 1, "sliding", 1, "fixed"), ("d1f", 1, "full", 1, "fixed"),
    ("d16s", 16, "sliding", 1, "agentic"), ("d16f", 16, "full", 1, "agentic"),
    ("d32s", 32, "sliding", 1, "agentic"), ("d32f", 32, "full", 1, "agentic"),
    ("v1s", 1, "sliding", 8, "fixed"), ("v1f", 1, "full", 8, "fixed"),
    ("v16s", 16, "sliding", 8, "agentic"), ("v16f", 16, "full", 8, "agentic"),
    ("v32s", 32, "sliding", 8, "agentic"), ("v32f", 32, "full", 8, "agentic"),
]


def _graph_of(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _time_graphs(graphs, flush, reps=21):
    """Interleaved cold-L2 replays; median us per graph."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = [[] for _ in graphs]
    for _ in range(reps):
        for i, g in enumerate(graphs):
            flush.sum()
            torch.cuda._sleep(200_000)
            start.record()
            g.replay()
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end) * 1e3)
    return [sorted(t)[len(t) // 2] for t in times]


def _op_bench(state, flush):
    """Each swapped op alone, SGLang's call vs ours, per T (graph replays, cold L2, event us)."""
    dense = state["dense"]
    gen = torch.Generator(device="cuda").manual_seed(99)
    for t in (1, 8, 16, 32, 128, 256):
        x8k = torch.randn(t, HIDDEN, generator=gen, device="cuda").to(torch.bfloat16)
        x1k = torch.randn(t, 1024, generator=gen, device="cuda").to(torch.bfloat16)
        x4k = torch.randn(t, D_EXPERT, generator=gen, device="cuda").to(torch.bfloat16)
        xf = x8k.float()
        pairs = {
            "o": (lambda: _gemm(x1k, dense["o"]),
                  (lambda: _pooler_triton(x1k, dense["o"], configs=O_CONFIGS)) if t <= O_TRITON_MAX_M else None),
            "pooler": (lambda: _gemm(x8k, dense["pooler"]),
                       (lambda: _pooler_triton(x8k, dense["pooler"])) if t <= POOLER_TRITON_MAX_M
                       else (lambda: x8k @ state["pooler_kn"])),
            "router": ((lambda: F.linear(xf, state["router"])) if t <= 8 else
                       (lambda: torch.mm(x8k, state["router_hi_t"], out_dtype=torch.float32).add_(
                           torch.mm(x8k, state["router_lo_t"], out_dtype=torch.float32))),
                       lambda: _router_new(x8k, state)),
        }
        if t <= 8:
            pairs["unpool"] = (lambda: _gemm(x4k, dense["unpooler"][:UNPOOL_SLICE]),
                               lambda: _unpool_slice_skinny(x4k, state))
        else:
            pairs["unpool"] = (lambda: _gemm(x4k, dense["unpooler"]), None)
        logits = torch.randn(t, N_EXPERTS, generator=gen, device="cuda")
        tw, tid = state["routing"](None, logits, TOP_K, True)
        lid = tid % N_EXPERTS
        new_e = None
        if t <= EXPERTS_CUSTOM_MAX_T:
            new_e = lambda: _experts_custom(x4k, tw, lid, state)  # noqa: E731
        elif t >= EXPERTS_BSM16_MIN_T:
            new_e = lambda: _experts(x4k, tw, lid, state, bsm=16)  # noqa: E731
        pairs["experts"] = (lambda: _experts(x4k, tw, lid, state), new_e)
        line = []
        for name, (fa, fb) in pairs.items():
            ga = _graph_of(fa)
            if fb is None:
                ta = _time_graphs([ga], flush)[0]
                line.append(f"{name} {ta:.1f}")
            else:
                gb = _graph_of(fb)
                ta, tb = _time_graphs([ga, gb], flush)
                line.append(f"{name} {ta:.1f}->{tb:.1f}")
        print(f"[ops] T={t}: " + ", ".join(line), flush=True)


def _profile(state, t0):
    flush = torch.empty(32 << 20, dtype=torch.float32, device="cuda")
    _op_bench(state, flush)
    print(f"[prof] ops done {time.perf_counter() - t0:.1f}s", flush=True)
    for name, b, layer, ql, spread in SCORED:
        if time.perf_counter() - t0 > 240:
            print("[prof] time budget hit", flush=True)
            break
        data = _gen_input(b, 80000, layer, 1234, ql, spread, 1, 1.0, 0)
        ga = _graph_of(lambda: _layer(data, state, OFF))
        gb = _graph_of(lambda: _layer(data, state, state["opt"]))
        ta, tb = _time_graphs([ga, gb], flush)
        print(f"[prof] {name}: sglang {ta:.1f} ours {tb:.1f} us ({ta / tb:.3f}x)", flush=True)
        del ga, gb, data
        torch.cuda.empty_cache()
