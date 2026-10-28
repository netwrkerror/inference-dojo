# okc: problem=muse_bf16_proj
"""Dense projections. Router at m<=16: one fused hi/lo split-K kernel (CUDA via load_inline).
Pooler at m<=32: a Triton streaming GEMM (swap-AB, no split-K)."""

import importlib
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


ROUTER_N, ROUTER_K = 256, 8192
# Fused router tiling. Each warp owns 8 output columns (one n8 MMA tile), so N_TILE / 8 warps per CTA.
# 4 N-tiles x 32 K-splits = 128 CTAs, one wave on 132 SMs; each CTA streams 64 KB of hi/lo.
ROUTER_N_TILE = 64
ROUTER_SPLIT_K = 32
# The kernel holds two m16 MMA tiles of x (m<=32), but routing uses it only up to 16:
# at m=32 its last-CTA reduce loses to the [hi|lo] cuBLAS GEMM (check 0087a0f41cba4cb5).
ROUTER_FUSED_MAX_M = 32
ROUTER_KERNEL_ROUTE_MAX_M = 16
# Timing build: per-CTA stamps at start, loads issued, x staged, loads landed, math done,
# partial + fence + atomic done, reduce done (last CTA per N-tile only).
ROUTER_STAMPS = 7
# Compile and run the timing build in prepare() (diagnostics only; nothing it computes is kept).
# Also makes the build verbose, so ptxas -v register/spill counts reach the run log.
ROUTER_PROFILE = False
SM_CLOCK_MHZ = 1980  # judge H200, stable before and after runs (probe 7f19c7c2fdbb4d25)

ROUTER_CUDA = r"""
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ void mma_bf16_16816(float& c0, float& c1, float& c2, float& c3,
                                               uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                               uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned long long global_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// out[m, kN] fp32 = x[m, kK] bf16 @ (hi + lo)^T, m <= kMaxM.
// w: packed by prepare() as [n_tile][split][warp][k16 step][lane] uint4 = {hi b0, hi b1, lo b0, lo b1}.
// partials: fp32 [kSplitK, kMaxM, kN]; counters: int32 [kN / kNTile], zero between launches.
// timing (kTiming only): per CTA, kStamps %globaltimer values then kStamps clock64 values.
template <int kN, int kK, int kNTile, int kSplitK, int kMaxM, int kStamps, bool kTiming>
__global__ void __launch_bounds__(kNTile / 8 * 32)
router_fused_kernel(const uint32_t* __restrict__ x, const uint4* __restrict__ w, float* __restrict__ out,
                    float* __restrict__ partials, int* __restrict__ counters, int m,
                    unsigned long long* __restrict__ timing) {
  constexpr int kWarps = kNTile / 8;
  constexpr int kThreads = kWarps * 32;
  constexpr int kChunk = kK / kSplitK;      // K elements per CTA
  constexpr int kSteps = kChunk / 16;       // k16 MMA steps per CTA
  constexpr int kXRow = kChunk / 2;         // u32 (bf16 pairs) per x row in the chunk
  constexpr int kXStride = kXRow + 4;       // +4 u32 puts the 8 fragment rows on distinct banks
  constexpr int kMTiles = kMaxM / 16;
  static_assert(kMaxM % 16 == 0, "whole m16 MMA tiles");
  static_assert(kK % (kSplitK * 16) == 0 && kN % kNTile == 0 && kNTile % 8 == 0);

  unsigned long long gt[kStamps] = {}, ck[kStamps] = {};
  auto stamp = [&](int i) {
    if constexpr (kTiming) {
      if (threadIdx.x == 0) {
        gt[i] = global_ns();
        ck[i] = clock64();
      }
    }
  };
  auto write_stamps = [&]() {
    if constexpr (kTiming) {
      if (threadIdx.x == 0) {
        unsigned long long* dst = timing + (static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 2 * kStamps;
        for (int i = 0; i < kStamps; ++i) {
          dst[i] = gt[i];
          dst[kStamps + i] = ck[i];
        }
      }
    }
  };

  const int split = blockIdx.x;
  const int n_tile = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m_tiles = (m + 15) / 16;

  stamp(0);
  // All weight loads go out before any math: 16 B per k16 step, kSteps in flight per thread.
  const uint4* w_warp = w + ((static_cast<size_t>(n_tile) * kSplitK + split) * kWarps + warp) * kSteps * 32;
  uint4 wv[kSteps];
#pragma unroll
  for (int s = 0; s < kSteps; ++s) wv[s] = __ldg(w_warp + s * 32 + lane);
  stamp(1);

  __shared__ uint32_t xs[kMaxM * kXStride];
  __shared__ int is_last;
  const size_t x_col0 = static_cast<size_t>(split) * kXRow;
  for (int i = threadIdx.x; i < m_tiles * 16 * kXRow; i += kThreads) {
    const int r = i / kXRow;
    const int c = i - r * kXRow;
    xs[r * kXStride + c] = r < m ? x[static_cast<size_t>(r) * (kK / 2) + x_col0 + c] : 0u;
  }
  __syncthreads();
  stamp(2);
  if constexpr (kTiming) {
    // Wait for every weight register so "loads landed" is a real boundary (timing build only).
#pragma unroll
    for (int s = 0; s < kSteps; ++s) asm volatile("" ::"r"(wv[s].x), "r"(wv[s].y), "r"(wv[s].z), "r"(wv[s].w));
    __syncthreads();
  }
  stamp(3);

  // The m16 tiles share each weight fragment: B is loaded once for every tile.
  float acc[kMTiles][4] = {};
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < m_tiles) {
        const uint32_t* r0 = xs + (mt * 16 + g) * kXStride + s * 8;
        const uint32_t* r1 = r0 + 8 * kXStride;
        const uint32_t a0 = r0[t], a1 = r1[t], a2 = r0[t + 4], a3 = r1[t + 4];
        mma_bf16_16816(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, wv[s].x, wv[s].y);  // hi
        mma_bf16_16816(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3], a0, a1, a2, a3, wv[s].z, wv[s].w);  // lo
      }
    }
  }
  stamp(4);

  const int n = n_tile * kNTile + warp * 8 + 2 * t;
  float* part = partials + static_cast<size_t>(split) * kMaxM * kN;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int r = mt * 16 + g;
    if (r < m) *reinterpret_cast<float2*>(part + r * kN + n) = make_float2(acc[mt][0], acc[mt][1]);
    if (r + 8 < m) *reinterpret_cast<float2*>(part + (r + 8) * kN + n) = make_float2(acc[mt][2], acc[mt][3]);
  }

  // Partials must be visible device-wide before this CTA is counted.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) is_last = atomicAdd(counters + n_tile, 1) == kSplitK - 1;
  __syncthreads();
  stamp(5);
  if (!is_last) {
    write_stamps();
    return;
  }
  __threadfence();

  // Each output's kSplitK partial loads are all in flight at once (one L2 round trip), then summed in
  // a fixed order so the result is deterministic. __ldcg reads L2, never a stale L1 line.
  for (int i = threadIdx.x; i < m * kNTile; i += kThreads) {
    const int r = i / kNTile;
    const int col = n_tile * kNTile + (i - r * kNTile);
    float v[kSplitK];
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp) v[sp] = __ldcg(partials + (static_cast<size_t>(sp) * kMaxM + r) * kN + col);
    float sum = 0.f;
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp) sum += v[sp];
    out[static_cast<size_t>(r) * kN + col] = sum;
  }
  // Reset only after this tile's output is written, so the next launch starts from zero.
  __syncthreads();
  if (threadIdx.x == 0) counters[n_tile] = 0;
  stamp(6);
  write_stamps();
}

void launch_router_fused(const void* x, const void* w, float* out, float* partials, int* counters, int m,
                         unsigned long long* timing, cudaStream_t stream) {
  const dim3 grid(ROUTER_SPLIT_K, ROUTER_N / ROUTER_N_TILE);
  constexpr int threads = ROUTER_N_TILE / 8 * 32;
  const auto* xp = static_cast<const uint32_t*>(x);
  const auto* wp = static_cast<const uint4*>(w);
#if ROUTER_PROFILE
  if (timing != nullptr) {
    router_fused_kernel<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_MAX_M, ROUTER_STAMPS, true>
        <<<grid, threads, 0, stream>>>(xp, wp, out, partials, counters, m, timing);
    return;
  }
#endif
  router_fused_kernel<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_MAX_M, ROUTER_STAMPS, false>
      <<<grid, threads, 0, stream>>>(xp, wp, out, partials, counters, m, nullptr);
}
"""

ROUTER_CPP = r"""
#include <ATen/cuda/CUDAContext.h>

void launch_router_fused(const void* x, const void* w, float* out, float* partials, int* counters, int m,
                         unsigned long long* timing, cudaStream_t stream);

static torch::Tensor run_router_fused(torch::Tensor x, torch::Tensor w, torch::Tensor partials,
                                      torch::Tensor counters, unsigned long long* timing) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= ROUTER_MAX_M && x.size(1) == ROUTER_K);
  auto out = torch::empty({x.size(0), ROUTER_N}, x.options().dtype(torch::kFloat32));
  launch_router_fused(x.data_ptr(), w.data_ptr(), out.data_ptr<float>(), partials.data_ptr<float>(),
                      counters.data_ptr<int>(), static_cast<int>(x.size(0)), timing,
                      at::cuda::getCurrentCUDAStream());
  return out;
}

torch::Tensor router_fused(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters) {
  return run_router_fused(x, w, partials, counters, nullptr);
}

#if ROUTER_PROFILE
torch::Tensor router_fused_timed(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters,
                                 torch::Tensor timing) {
  const int64_t ctas = static_cast<int64_t>(ROUTER_SPLIT_K) * (ROUTER_N / ROUTER_N_TILE);
  TORCH_CHECK(timing.scalar_type() == torch::kInt64 && timing.is_cuda() && timing.numel() >= ctas * 2 * ROUTER_STAMPS);
  return run_router_fused(x, w, partials, counters, reinterpret_cast<unsigned long long*>(timing.data_ptr<int64_t>()));
}
#endif
"""


def _build_router_module():
    defines = [f"-DROUTER_N={ROUTER_N}", f"-DROUTER_K={ROUTER_K}", f"-DROUTER_N_TILE={ROUTER_N_TILE}",
               f"-DROUTER_SPLIT_K={ROUTER_SPLIT_K}", f"-DROUTER_MAX_M={ROUTER_FUSED_MAX_M}",
               f"-DROUTER_STAMPS={ROUTER_STAMPS}", f"-DROUTER_PROFILE={int(ROUTER_PROFILE)}"]
    name = f"muse_router_fused_n{ROUTER_N_TILE}_s{ROUTER_SPLIT_K}_m{ROUTER_FUSED_MAX_M}_p{int(ROUTER_PROFILE)}"
    functions = ["router_fused", "router_fused_timed"] if ROUTER_PROFILE else ["router_fused"]
    t0 = time.perf_counter()
    # -Xptxas -v reports registers and spills per kernel; load_inline only shows it when verbose.
    mod = cpp_extension.load_inline(
        name=name, cpp_sources=ROUTER_CPP, cuda_sources=ROUTER_CUDA, functions=functions,
        extra_cflags=["-O3", *defines],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v", *defines],
        verbose=ROUTER_PROFILE)
    build_s = time.perf_counter() - t0
    cu_path = os.path.join(cpp_extension.get_default_build_root(), name, "cuda.cu")
    cu_head = open(cu_path).read().splitlines()[:4] if os.path.exists(cu_path) else None
    print(f"[router] load_inline build {build_s:.1f} s; generated cuda.cu starts with {cu_head}", flush=True)
    return mod


def _pack_router(router: torch.Tensor) -> torch.Tensor:
    """[N, K] fp32 -> int32 laid out as the kernel's [n_tile][split][warp][step][lane] uint4 fragments."""
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    n_tiles, warps = ROUTER_N // ROUTER_N_TILE, ROUTER_N_TILE // 8
    steps = ROUTER_K // (ROUTER_SPLIT_K * 16)
    # bf16 pairs along K: n = (n_tile, warp, g), kpair = (split, step, b0/b1, t). Fragment row g, column t.
    pairs = torch.stack([hi, lo]).contiguous().view(torch.int32)
    pairs = pairs.view(2, n_tiles, warps, 8, ROUTER_SPLIT_K, steps, 2, 4)
    return pairs.permute(1, 4, 2, 5, 3, 7, 0, 6).contiguous().view(-1)


def _router_fused(x: torch.Tensor, state: dict) -> torch.Tensor:
    return state["router_mod"].router_fused(x, state["router_packed"], state["router_partials"],
                                            state["router_counters"])


def _validate_router_graph(state: dict, router: torch.Tensor) -> None:
    """Replay the fused kernel as a CUDA graph on fresh inputs, through the same workspace kernel_fn uses."""
    gen = torch.Generator(device="cuda").manual_seed(4242)
    w = router.double()
    for m in (1, 8, 16, 17, ROUTER_FUSED_MAX_M):
        x = torch.randn(m, ROUTER_K, generator=gen, device="cuda").to(torch.bfloat16)
        _router_fused(x, state)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _router_fused(x, state)
        errs = []
        for rep in range(5):
            fresh = torch.randn(m, ROUTER_K, generator=gen, device="cuda")
            fresh[0].zero_()
            fresh[0, (rep * 1237) % ROUTER_K] = 2.0 ** (3 + rep)  # probe row: output is a weight column
            x.copy_(fresh.to(torch.bfloat16))
            graph.replay()
            ref = x.double() @ w.T
            err = float((out.double() - ref).norm() / ref.norm())
            probe = float((out[0].double() - ref[0]).norm() / ref[0].norm())
            errs.append((err, probe))
            if not err < 5e-5 or not probe < 1e-4:
                raise RuntimeError(f"router fused graph replay m={m} rep={rep}: rel err {err:.2e}, probe {probe:.2e}")
        print(f"[router] graph replays m={m}: (rel err, probe err) {[(f'{e:.1e}', f'{p:.1e}') for e, p in errs]}",
              flush=True)


def _report_router_phases(state: dict) -> None:
    """Timing build only: per-phase stamps at m = 1/8/16/32 with a cold L2. Prints; nothing is kept."""
    ctas = ROUTER_SPLIT_K * (ROUTER_N // ROUTER_N_TILE)
    timing = torch.zeros(ctas * 2 * ROUTER_STAMPS, dtype=torch.int64, device="cuda")
    flush = torch.empty(256 * 2**20, dtype=torch.uint8, device="cuda")  # > the 60 MB L2
    gen = torch.Generator(device="cuda").manual_seed(7)
    names = ("loads issued", "x staged", "loads landed", "math done", "partial+fence+atomic", "reduce done")
    min_tick = None
    for m in (1, 8, 16, 32):
        x = torch.randn(m, ROUTER_K, generator=gen, device="cuda").to(torch.bfloat16)
        ends, per_cta, skews = [], [], []
        for run in range(6):
            flush.zero_()
            timing.zero_()
            state["router_mod"].router_fused_timed(x, state["router_packed"], state["router_partials"],
                                                   state["router_counters"], timing)
            torch.cuda.synchronize()
            if run == 0:  # warms the instruction cache
                continue
            t = timing.view(ctas, 2, ROUTER_STAMPS).cpu().double()
            gt, ck = t[:, 0], t[:, 1]
            t0 = gt[:, 0].min()
            last = gt[:, 6] > 0
            # Wall-clock end of each phase across the grid (latest CTA), from the earliest CTA start.
            ends.append([float((gt[:, i] - t0).max()) / 1e3 for i in range(1, 6)]
                        + [float((gt[last, 6] - t0).max()) / 1e3])
            # Median per-CTA duration of each phase, from that CTA's own clock64.
            durs = [float(((ck[:, i] - ck[:, i - 1]) / SM_CLOCK_MHZ).median()) for i in range(1, 6)]
            durs.append(float(((ck[last, 6] - ck[last, 5]) / SM_CLOCK_MHZ).median()))
            per_cta.append(durs)
            skews.append(float((gt[:, 0] - t0).max()) / 1e3)
            diffs = torch.diff(torch.unique(gt[gt > 0]))
            tick = float(diffs[diffs > 0].min()) if diffs.numel() else None
            min_tick = tick if min_tick is None or (tick is not None and tick < min_tick) else min_tick
        med = lambda rows: [sorted(col)[len(col) // 2] for col in zip(*rows)]  # noqa: E731
        e, d = med(ends), med(per_cta)
        print(f"[phases] m={m}: CTA start skew {sorted(skews)[len(skews) // 2]:.2f} us", flush=True)
        for name, end_us, dur_us in zip(names, e, d):
            print(f"[phases] m={m}:   {name:22s} grid end {end_us:6.2f} us   per-CTA {dur_us:6.2f} us", flush=True)
    print(f"[phases] smallest %globaltimer step seen: {min_tick} ns", flush=True)
    del timing, flush


def _report_optional_imports() -> None:
    found = {}
    for name in ("cupy", "cuda", "cuda.bindings", "cuda.core", "cuda.core.experimental"):
        try:
            mod = importlib.import_module(name)
            found[name] = getattr(mod, "__version__", "importable")
        except Exception as e:
            found[name] = f"no ({type(e).__name__})"
    print(f"[imports] {found}", flush=True)


POOLER_N, POOLER_K = 4096, 8192
# Pooler at m <= POOLER_TRITON_MAX_M runs on the Triton kernel; above it cuBLAS. At m=32 the best
# swept Triton config only ties cuBLAS (x is re-read by every CTA); check ebaff27a21214977.
POOLER_TRITON_MAX_M = 16
# One fixed config per token bucket (BLOCK_T = m padded to a tl.dot-legal 16 or 32).
# BLOCK_M = weight rows per CTA; N / BLOCK_M CTAs, each streaming BLOCK_M x K of W with no split-K.
POOLER_CONFIGS = {
    16: dict(BLOCK_M=32, BLOCK_K=256, num_stages=4, num_warps=4),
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
    m = x.shape[0]
    bucket = _pooler_bucket(m)
    out = torch.empty((m, POOLER_N), dtype=torch.bfloat16, device=x.device)
    compiled = _pooler_kernel[(POOLER_N // cfg["BLOCK_M"],)](
        w, x, out, m, N=POOLER_N, K=POOLER_K, BLOCK_M=cfg["BLOCK_M"], BLOCK_T=bucket, BLOCK_K=cfg["BLOCK_K"],
        num_stages=cfg["num_stages"], num_warps=cfg["num_warps"])
    return out, compiled


def _pooler_triton(x: torch.Tensor, w: torch.Tensor, cfg: dict = None) -> torch.Tensor:
    return _pooler_launch(x, w, cfg or POOLER_CONFIGS[_pooler_bucket(x.shape[0])])[0]


def _pooler_check(out: torch.Tensor, x: torch.Tensor, w: torch.Tensor, what: str) -> tuple:
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    probe = float((out[0].double() - ref[0]).norm() / ref[0].norm())
    if not err < 5e-3 or not probe < 1e-3:
        raise RuntimeError(f"pooler {what}: rel err {err:.2e}, probe {probe:.2e}")
    return err, probe


def _pooler_input(m: int, gen: torch.Generator, rep: int = 0) -> torch.Tensor:
    """Fresh contiguous [m, K] bf16, as generate_input makes them; row 0 is a probe (one power of two)."""
    x = torch.randn(m, POOLER_K, generator=gen, device="cuda")
    x[0].zero_()
    x[0, (rep * 1237 + 11) % POOLER_K] = 2.0 ** (3 + rep % 5)
    return x.to(torch.bfloat16)


def _validate_pooler(w: torch.Tensor) -> None:
    """Compile every token bucket and replay each as a CUDA graph on fresh inputs, before any capture."""
    gen = torch.Generator(device="cuda").manual_seed(5150)
    for m in (1, 7, 8, 16):
        x = _pooler_input(m, gen)
        _pooler_check(_pooler_triton(x, w), x, w, f"eager m={m}")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _pooler_triton(x, w)
        errs = []
        for rep in range(5):
            x.copy_(_pooler_input(m, gen, rep))
            graph.replay()
            errs.append(_pooler_check(out, x, w, f"graph m={m} rep={rep}"))
        print(f"[pooler] m={m}: graph replays (rel err, probe) max {max(e for e, _ in errs):.1e}, "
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
    # [K, 2N] = [hi | lo] side by side: one BF16 GEMM, FP32 out, then add the halves (m > ROUTER_FUSED_MAX_M).
    state["router_hi_lo"] = torch.cat([hi.t(), lo.t()], dim=1).contiguous()
    state["router_mod"] = _build_router_module()
    state["router_packed"] = _pack_router(router)
    state["router_partials"] = torch.empty(ROUTER_SPLIT_K * ROUTER_FUSED_MAX_M * ROUTER_N, device="cuda")
    state["router_counters"] = torch.zeros(ROUTER_N // ROUTER_N_TILE, dtype=torch.int32, device="cuda")
    _validate_router_graph(state, router)
    if ROUTER_PROFILE:
        _report_router_phases(state)
    t0 = time.perf_counter()
    _validate_pooler(weights["pooler"])
    print(f"[pooler] compile + validate {time.perf_counter() - t0:.1f} s", flush=True)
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
        if x.shape[0] <= ROUTER_KERNEL_ROUTE_MAX_M:
            return _router_fused(x, state)
        n = data["config"]["n"]
        acc = torch.mm(x, state["router_hi_lo"], out_dtype=torch.float32)
        return acc[:, :n] + acc[:, n:]
    if layer == "pooler" and x.shape[0] <= POOLER_TRITON_MAX_M:
        return _pooler_triton(x, state["pooler"])
    return x @ state[layer][: data["config"]["n"]].T
