# H1: moe v9 NVFP4 W4A16 experts inside SGLang (ours only)

Patch: `patch.diff` = `git -C ref/sglang-h1 diff a55ab7d5ae -- python/sglang` (5 files, 95.6 KB, validator OK, applies
cleanly to a55ab7d5). Hypothesis and predictions: STATUS.md (worktree root) and PLAN 6b/7b.

## What it does
Every MoE layer's routed experts run on our Hopper kernel (moe v9, cfg 111, scored 1.504x on the kernel track) instead of
Marlin, for decode/verify **and** prefill/extend. One expert copy only, in our layout. The weights are repacked
losslessly; activations stay BF16 at Marlin's rounding points; accumulation is FP32.

Per forward call (M tokens), the plan depends only on M: if M <= 612 it is one launch sequence (xperm, GEMM1 + SwiGLU,
GEMM2 + post-norm sum of squares, finalize). Above that it splits into balanced chunks of <= 612. Captured decode/verify
M is <= 256, so it is graph-safe.

## Files and hook points (line numbers in the patched tree)
| file | change |
|---|---|
| `srt/layers/muse_spark_h1_kernels.py` (new) | v9's CUDA source and repack helpers, byte-identical to 56bd2e8 |
| `srt/layers/muse_spark_h1_moe.py` (new) | pack, scale scan, forward, self-tests (core); `setup_model`, `experts_forward` (glue) |
| `srt/models/muse_spark.py:1717` | end of `post_load_weights`: `h1_setup_model(self)` (nvfp4, not int4, CUDA) |
| `srt/layers/muse_spark_fp4_moe.py:31,698` | `forward`: if `h1_moe.owns(self)` -> `experts_forward` (before the Marlin branch) |
| `srt/layers/quantization/muse_spark_nvfp4_moe.py:145` | `process_weights_after_loading`: return early for layers H1 owns |

`model_loader/` is untouched. `post_load_weights` runs inside `load_weights`, before the loader's
`process_weights_after_loading` and long before the KV pool is sized, so every checkpoint tensor still exists. The DFlash
drafter is a different model class (`models/dflash.py`) and never reaches the hook.

## Startup gate and fallback order (`setup_model`)
Each step is agreed across the TP group (element-wise MIN on the gloo CPU group) **before anything is freed**:
1. **Static eligibility:** Marlin backend, sm_90, no expert TP, 32 local / 256 experts, H = I = 4096, top 8, checkpoint
   parameters with the exact shapes and dtypes, post-norm weight-first with eps 1e-8. On failure: off, stock everywhere.
2. **Build:** TP rank 0 compiles (load_inline, default shared extensions dir). Then all ranks agree, and the other ranks
   load the cached build and agree again. On failure: off, stock everywhere.
3. **Route table:** `SGLANG_H1_MARLIN_LAYERS` (empty by default; hook for a later partial-duplication decision), plus a
   per-layer **scale scan**. The in-register E4M3 decode is wrong for negative, NaN and subnormal block scales, and for
   zero scales over non-zero codes; such a layer goes to Marlin, agreed over ranks.
4. **Full self-test** on the first "ours" layer, using real packed weights while the originals are kept. It covers every
   captured decode M and verify M (8 x bs), plus extend sizes 1..16384. Each is checked eagerly, and the captured M (plus
   one chunked M) under CUDA-graph capture + 3 replays on fresh inputs. Each case is compared to an FP32 reference (true
   per-half gate/up scales) and to stock Marlin, built by stock code from the same tensors. Pass: ours L2 <= 1.1 x
   Marlin L2 + 2e-4, ours L2 < 1e-2, worst row < 5e-2, and Marlin L2 < 1e-2 (sanity check of the reference). On failure:
   off, stock everywhere (nothing was freed).
5. **Per layer:** pack, quick check (M=16 normal and M=200 concentrated, against FP32), agree, then **commit**. Commit
   points the checkpoint parameters at views of the packed storage, which frees the originals while keeping names,
   shapes and dtypes. On failure: that layer keeps its originals and gets stock Marlin from `process_weights_after_loading`.

So stock stays possible for every layer until that layer's own agreed commit. An OOM or exception anywhere is caught,
counts as a failure, and falls to stock.

## Startup-time budget (judge limit unknown)
Measured in KH1 0613a5e8d633468a and KH2 84c72d6689f54252: build 34-35 s, scale scan 0.05 s/layer, pack 0.123 s/layer,
full self-test 4.6-6.0 s, quick check 0.04 s/layer. For 60 layers: **~34 + 3 + 7.4 + 6 + 2.4 = ~53 s**, minus the stock
Marlin repack it replaces. It all happens before the server reports ready, so TTFT doesn't include it.

## How to read the `[H1]` lines (logger `sglang.srt.layers.muse_spark_h1_moe`, INFO)
- `off: ...`: H1 inactive, and why (ineligible, build, self-test). The server runs stock Marlin.
- `rank r: unsafe block scales in layers [...]`: those layers fall back to Marlin.
- `selftest L<id> r0 M<m><dist> ours a/b marlin c/d`: L2 / worst-row error vs the FP32 reference (rank 0, or any failing
  rank). `graph Ms [...]: ok` covers the replays.
- `route ours n/60 layers ...; marlin ...`: the final route table (ranges of layer ids).
- `shapes: ...`: launch plan, local expert offset, cfg.
- `selftest full PASS worst ours/marlin L2 x`: x < 1 means more accurate than stock (KH1/KH2: 0.81-0.83).
- `startup build .. selftest .. pack+check .. total ..; mem allocated ..`: load-time budget and memory after packing.
- No per-step logging. Setting `SGLANG_H1_PROFILE=1` adds startup-only timing lines (`prof M..`). They are diagnostics and
  never pick a route. `SGLANG_H1_MOE=0` disables H1.

## Safety notes
- **CUDA graphs:** routes depend on the layer table and M only. No host sync. `torch.empty` comes from the graph pool.
  The stream-K counters reset themselves inside the kernel (the last-arriving segment zeroes its counter), so they are
  zero at every launch boundary, including on replay. One workspace is shared by all layers, which is safe because
  launches are stream-ordered.
- **Determinism:** the stream-K fixup sums partials in fixed CTA order (deterministic). The GEMM2 per-pair sum of squares
  uses float `atomicAdd` from about 256 partials, so its order varies, and an output can rarely differ by 1 bf16 ulp
  between runs. A fixed-order fix is deferred (user decision).
- **Deadlock:** no waits between blocks (last-arriver fixup only). Inside a layer, the router's side stream is joined
  before the experts. DFlash's plan stream runs only prep kernels. HiCache and overlap streams don't spin on our kernel;
  at worst they share SMs.
- **Not covered before the serve check:** real TP-8 agreement, the runtime capture list (KH used the default list), the
  `process_weights_after_loading` skip, and the real checkpoint's scales.

## Regenerating the kernel-track checks
`python3 serving/h1/make_kcheck.py` writes `kcheck_h1.py` (core + adaptor). `--glue` writes `kcheck_h1_glue.py`, which
drives the real `setup_model` on fake MoE layers built from the stock classes. Both are check-only and never submitted.
