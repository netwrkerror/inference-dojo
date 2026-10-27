# okc: problem=muse_bf16_proj
"""Dense projections; the router at m<=32 runs as one fused hi/lo split-K kernel (CUDA via load_inline)."""

import importlib
import os
import time
from typing import TypedDict

import torch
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
  if (timing == nullptr) {
    router_fused_kernel<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_MAX_M, ROUTER_STAMPS, false>
        <<<grid, threads, 0, stream>>>(xp, wp, out, partials, counters, m, nullptr);
  } else {
    router_fused_kernel<ROUTER_N, ROUTER_K, ROUTER_N_TILE, ROUTER_SPLIT_K, ROUTER_MAX_M, ROUTER_STAMPS, true>
        <<<grid, threads, 0, stream>>>(xp, wp, out, partials, counters, m, timing);
  }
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

torch::Tensor router_fused_timed(torch::Tensor x, torch::Tensor w, torch::Tensor partials, torch::Tensor counters,
                                 torch::Tensor timing) {
  const int64_t ctas = static_cast<int64_t>(ROUTER_SPLIT_K) * (ROUTER_N / ROUTER_N_TILE);
  TORCH_CHECK(timing.scalar_type() == torch::kInt64 && timing.is_cuda() && timing.numel() >= ctas * 2 * ROUTER_STAMPS);
  return run_router_fused(x, w, partials, counters, reinterpret_cast<unsigned long long*>(timing.data_ptr<int64_t>()));
}
"""


def _build_router_module():
    defines = [f"-DROUTER_N={ROUTER_N}", f"-DROUTER_K={ROUTER_K}", f"-DROUTER_N_TILE={ROUTER_N_TILE}",
               f"-DROUTER_SPLIT_K={ROUTER_SPLIT_K}", f"-DROUTER_MAX_M={ROUTER_FUSED_MAX_M}",
               f"-DROUTER_STAMPS={ROUTER_STAMPS}"]
    name = f"muse_router_fused_n{ROUTER_N_TILE}_s{ROUTER_SPLIT_K}_m{ROUTER_FUSED_MAX_M}"
    t0 = time.perf_counter()
    mod = cpp_extension.load_inline(
        name=name, cpp_sources=ROUTER_CPP, cuda_sources=ROUTER_CUDA, functions=["router_fused", "router_fused_timed"],
        extra_cflags=["-O3", *defines],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", *defines], verbose=False)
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


def prepare(weights: Weights) -> dict:
    """Called once, untimed, before any case. Repack the weights as you like."""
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
    _report_router_phases(state)
    _report_optional_imports()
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
    return x @ state[layer][: data["config"]["n"]].T
