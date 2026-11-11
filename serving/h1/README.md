# H1 on SGLang v0.5.23: moe v9 NVFP4 W4A16 experts inside SGLang (ours only)

Base: **297e54fd** (v0.5.23, image `lmsysorg/sglang:v0.5.23`). Port of the a55ab7d5 H1 patch
(dojo-serving, `feat/serving-moe-verify`, `serving/h1/`).

| file | what | size |
|---|---|---|
| `patch.diff` | H1 only, 7 files | 103,080 B |
| `patch_with_s0.diff` | H1 + the S0 logging patch (`dojo-v0523-s0/serving/s0/patch.diff`), 12 files, file sets disjoint | 120,129 B |
| `make_kcheck.py` | regenerates `kcheck_h1.py` (core) and `kcheck_h1_glue.py` (`--glue`, real `setup_model` on fake layers) | |

Validator, both patches: `python3 -I serving/check_patch.py serving/h1/<patch> --tree ref/sglang-h1` gives `OK: all checks
pass` (limit 409,600 B). `patch -p1 --dry-run` applies both cleanly to the pristine `inference-dojo/ref/sglang-v0523`.
`patch_with_s0.diff` also passes `--tree dojo-v0523-s0/ref/sglang-s0`, which compiles the S0 files.

Regenerate (from this worktree root): tracked files are `git -C ref/sglang-h1 diff 297e54fd10 -- python/sglang`. The two
new files are `git -C ref/sglang-h1 diff --no-index -- /dev/null python/sglang/srt/layers/muse_spark/muse_spark_h1_{kernels,moe}.py`.
Concatenate the per-file blocks in path order. No `git add` was used, so the index is untouched.

## What changed vs old H1 (a55ab7d5)
- **Location.** The modules move into the `srt/layers/muse_spark/` package. `muse_spark_h1_kernels.py` is
  **byte-identical** to the old file, which is moe v9 56bd2e8 (md5 `ca8622b1695db3187eda9b28283e90c4`). Its docstring still
  names the old module path, which was left alone on purpose.
- **Import paths** in `muse_spark_h1_moe.py`:
  - finalize → `sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton`;
  - `sglang.srt.layers.muse_spark.muse_spark_fp4_moe`;
  - `sglang.srt.layers.muse_spark.muse_spark_layers`.
  - The `expert_tp` attribute check is gone; `moe.moe_tp_size != 1` remains.
- **Native tensors re-verified at 297e54fd.** `create_weights` (`muse_spark_nvfp4_moe.py:87-114` unpatched) gives:
  - `gate_up_proj` uint8 [32,8192,2048] and `down_proj` uint8 [32,4096,2048];
  - E4M3 scales [32,8192,256] / [32,4096,256];
  - `gate_up_proj_weight_scale_2` fp32 [32,2] and `down_proj_weight_scale_2` fp32 [32].

  The stock Marlin branch still collapses scale_2 to the gate column (`modelopt_quant.py:2738-2765`), and
  `prepare_moe_nvfp4_layer_for_marlin` reads the same attributes (it gained an optional `group_size`).
  `_marlin_expert_outputs` uses the same bank attributes and still returns `(out, local_ids)`.
- **Workspace allocated once at the maximum size** (user addition 1). All scratch (`xp`, `inter`, `ybuf`, `ss`) moves from
  per-call `torch.empty` into `Workspace`, next to the stream-K `wsp`/`cnt`. The output tensor is still allocated per call,
  like stock's output.
- **Self-test adds the prefill graph buckets** 4, 256, 1024, 4096 and 16384 (recommendation c), on top of every decode
  bs, every verify M (8·bs) and the chunked M 613.
  - All graphs are captured into **one shared graph pool** and kept alive.
  - They are then replayed **interleaved**: forward order, reverse order, forward order with skewed inputs.
  - So one workspace has to serve every graph, as it does under SGLang's runners.
- **Startup phase log lines** (user addition 2), and one FA4 compile-timing hook (below). The FA4 hook ships only in
  `patch_with_s0.diff` (diagnostic check); `patch.diff` (scored) leaves FlashAttention untouched.
- **Env vars are registered in `srt/environ.py`** (SGLang's env-var convention: verb as the second token). They were
  renamed:

  | old | new | default |
  |---|---|---|
  | `SGLANG_H1_MOE` | `SGLANG_ENABLE_MUSE_SPARK_H1_MOE` | `True` |
  | `SGLANG_H1_PROFILE` | `SGLANG_LOG_MUSE_SPARK_H1_PROFILE` | `False` |
  | `SGLANG_H1_MARLIN_LAYERS` | `SGLANG_FORCE_MUSE_SPARK_H1_MARLIN_LAYERS` | empty |
- **Owned-layer registry.** It is a module-level `WeakKeyDictionary` (`owns(experts)`) instead of a `_h1_layer`
  attribute read with `getattr`, per SGLang's no-defensive-`getattr` rule. Stock classes gain no new attribute.
- **New static refusals**, which mean stock everywhere:
  - pdmux, two-batch overlap or single-batch overlap: these could run two forwards concurrently and race the shared
    workspace;
  - `--startup-weight-load-mode overlap`: there `post_load_weights` runs on sentinel weights and the real weights are
    committed later, into our views.

  None of these is set by the judge's arguments.
- `setup_model` is split into named steps, each under 100 lines: `_agree_eligible`, `_build_all_ranks`, `_route_table`,
  `_full_selftest` and `_pack_and_commit`. The math, the packing, the tolerances and the route logic are unchanged.

## Hook list (line numbers in the patched `ref/sglang-h1`, under `python/sglang/`)
| # | file:line | change |
|---|---|---|
| 1 pack | `srt/models/muse_spark.py:1639-1642` | end of `MuseSparkTextForCausalLM.post_load_weights`, after the BF16 `prepare_trtllm_weights` loop: `muse_spark_h1_moe.setup_model(self)` if nvfp4, not int4, CUDA. Import at `:74` |
| 2 forward | `srt/layers/muse_spark/muse_spark_fp4_moe.py:649-657` | top of `MuseSpark1xFp4Experts.forward`, before `if self.use_marlin:`: `if muse_spark_h1_moe.owns(self): return experts_forward(...)`. Import at `:34` |
| 3 skip repack | `srt/layers/muse_spark/muse_spark_nvfp4_moe.py:144-146` | top of `process_weights_after_loading`: return for owned layers. Import at `:9` |
| env | `srt/environ.py:2032-2038` | the three env vars, in the "Muse Spark" section |
| log | `kernels/ops/attention/flash_attn/cute/interface.py:80, 1369/1698, 2584/2588` | FA4 compile timing (see below); **only in `patch_with_s0.diff`**, dropped from `patch.diff` (user decision 2026-11-11) |

All logic lives in two new modules: `srt/layers/muse_spark/muse_spark_h1_kernels.py` (CUDA source and repack, 1,373 lines)
and `srt/layers/muse_spark/muse_spark_h1_moe.py` (core plus SGLang glue, 775 lines). The CUDA source still builds with
`load_inline` from our module (recommendation b). The DFlash drafter (`models/dflash.py`) has no `MuseSpark1xMoE`, so it
never reaches these hooks.

## Load order: why the fallback still gets its Marlin repack
1. `DefaultModelLoader.load_model` → `load_weights_and_postprocess`, which runs `model.load_weights` first.
2. `MuseSparkForConditionalGeneration.load_weights` → `MuseSparkTextForCausalLM.load_weights`, which ends with
   `post_load_weights()` (`models/muse_spark.py:1616`). Our `setup_model` runs there and makes every decision: off,
   per-layer route, commit.
3. Only after that does `postprocess_weights` call `process_weights_after_loading` on each layer
   (`model_loader/loader.py:1080-1089`). The skip returns early **only for layers already in `owns()`**. Every other
   layer, including every layer when H1 is off, takes the stock `_process_weights_for_marlin` repack.

So the decision always comes before the skip takes effect. The serial startup mode is required and checked (see above).

## Fallback walk-through (all ranks agree; CPU/gloo MIN all-reduce on the TP group, as before)
| step | failure | result |
|---|---|---|
| eligibility | env off, no NVFP4 MoE, not sm_90, not Marlin, expert TP, shapes/params/norm mismatch, concurrency hazard, any exception | `[H1] off: ineligible ...`; nothing touched; Marlin everywhere |
| build | rank 0 `load_inline` fails | agreed → `[H1] off: extension build/load failed ...`; Marlin everywhere |
| load | rank 0 succeeded, another rank fails to load the cached build | same as build |
| scale scan | unsafe E4M3 block scales in a layer, or a scan exception | that layer (or all) → Marlin, agreed |
| full self-test | any case fails or throws on any rank (eager, graph capture, replay) | `[H1] off: self-test failed ... (nothing was freed)`; workspace freed; Marlin everywhere |
| per layer | quick check fails or throws on any rank | that layer keeps its originals → stock repack |
| all layers failed quick check | | `[H1] off: every layer failed its quick check`; workspace freed |

No checkpoint tensor is freed before its own agreed commit. Each step catches its exceptions locally, so every rank
reaches the same sequence of all-reduces and none can deadlock on a missing collective.

## Workspace memory (user addition 1)
One `Workspace` per GPU. It is allocated once, before the self-test, and shared by every layer, every decode/verify graph
and every prefill (BCG) graph. It is sized for one chunk of `MAX_M = 612` tokens, the most `plan()` ever launches at once
for any M (M > 612 runs as balanced chunks of at most 612), so the size doesn't depend on the captured sizes.

| buffer | formula (bytes) | H200, 132 SMs |
|---|---|---|
| `wsp` fp32 stream-K partials | nsm·2·4·128·64·4 | 34,603,008 |
| `cnt` int32 counters | 2^17·4 | 524,288 |
| `xp` bf16 | MAX_M·4096·2 | 5,013,504 |
| `inter` bf16 | MAX_M·8·4096·2 | 40,108,032 |
| `ybuf` bf16 | MAX_M·8·4096·2 | 40,108,032 |
| `ss` fp32 | MAX_M·8·4 | 19,584 |
| **total** | nsm·262,144 + 524,288 + MAX_M·(8,192 + 131,072 + 131,072 + 32) | **120,376,448 B = 114.8 MiB** |

At startup it is logged as `[H1] workspace <bytes> bytes (... MiB, shared by all layers and graphs)`. It is allocated
outside any graph pool, before post-capture KV sizing, so the KV pool is sized with it already taken.

The graph pool needs only our per-call output, `[M,4096]` bf16 (128 MiB at 16384). Stock Marlin allocates `cache13`
(2 GiB) and `cache2` (1 GiB) per call at M = 16384 [est]. So the prefill graph pool should shrink compared with stock.
S0's `mem stage=graphs` line would show it.

### Stream safety of the shared workspace (checked at 297e54fd)
- **Every target forward runs on one stream:** `ModelRunner.forward_stream` (`model_runner.py:469`). The scheduler
  launches forwards serially from one thread, both with and without overlap (`scheduler.py:4671-4672`).
  - Decode/verify graphs and BCG prefill segments replay on that stream, one batch at a time.
  - Capture happens at startup on the runner's capture stream, also serially.
- **MoE router side stream** (`models/muse_spark.py:799-840`): it runs only the router GEMM and routing. The main stream
  waits on it (`main_stream.wait_stream(side_stream)`) before `self.experts(...)`, and our kernels run on the main stream
  after that join.
- **DFlash:** `dflash_worker_v2.py` creates no streams. The draft forward, then the target verify, run in order on the
  same stream, and the drafter has no MoE, so it never touches the workspace. The overlap plan stream
  (`dflash_info_v2.py:20-213`) runs only metadata prep.
- **Other streams** (HiCache load/write, d2h copy, scheduler `copy_stream`, `fwd_prepare_d2h_stream`) run copies,
  never model forwards.
- **Concurrent-forward features**, all off by default and refused by `_concurrency_hazard`: two-batch overlap and
  single-batch overlap (`arg_groups/fields/exec_.py:1047-1053`), and pdmux (separate prefill/decode streams).
- **Stream-K counters** reset themselves in the kernel (the last arriver zeroes its counter), so they are zero at every
  launch boundary, including across graph replays.

**Verdict: sharing is safe for the judge's configuration.**

### Breakable CUDA graph (prefill) capture, reasoned (no GPU here)
- **Which path runs.** Prefill/extend capture defaults to BREAKABLE on CUDA (`cuda_graph_config.py:118-123`) and Muse is
  on the BCG allowlist, so our extend MoE runs inside captured prefill graphs at every bucket up to 16384.
- **How BCG captures.** It captures plain `torch.cuda.CUDAGraph` segments (`capture_begin(pool=shared_pool,
  capture_error_mode="global")`, `breakable_cuda_graph.py:399-420`) and splits them only at `@eager_on_graph` functions
  (attention). Muse's MoE has no break point, so our launches land inside a segment as ordinary kernel nodes. That is
  the same mechanism as `torch.cuda.graph(g, pool=...)`, which the self-test uses.
- **Why our forward captures.**
  - The launch plan depends only on M.
  - There is no host sync, no `.item()` and no value-dependent branching.
  - The only allocation is the output, from the graph pool. All scratch is static.
  - `cudaFuncSetAttribute` runs once per process, on the first eager launch (the self-test), never during capture.
- **Graph dedup.** It is on for Muse and keys on kernel/block/smem (`cuda_graph_dedup_mixin.py:93-118`). Our `moe_wg`
  dynamic smem grows with M, so segments holding our MoE dedup across layers within a bucket but not across buckets.
  That is correct: a mismatched signature just instantiates separately and never hits the update assert. It may cost
  some extra instantiate time and host memory.

## Startup phase log lines (user addition 2)
| phase | log line | source |
|---|---|---|
| model load (target) | `Load weight end. elapsed=… s, type=MuseSparkForConditionalGeneration, …` | stock, `model_runner.py:1373`. **Includes all of H1's startup**; subtract `[H1] phase=total` |
| model load (drafter) | second `Load weight end. … type=…DFlash…` | stock |
| FA4 compile | `FA4 forward compile: X s (cumulative Y s)` and `FA4 combine compile: …` | **new hook**, `kernels/ops/attention/flash_attn/cute/interface.py`, logger `sglang.kernels.ops.attention.flash_attn.cute.interface`, every rank, one line per cache miss |
| prefill graph capture | `Capture target prefill CUDA graph begin/end. … elapsed=…` (also `draft prefill` if captured) | stock, `cuda_graph_setup.py:685/696` |
| decode/verify capture | `Capture target verify CUDA graph end. bs=[…], elapsed=…` | stock, `cuda_graph_setup.py:788` |
| our build | `[H1] phase=build wall_s=…` | ours (rank 0): eligibility, rank-0 `load_inline`, the other ranks' cached load, both agreements |
| our scale scan | `[H1] phase=scale_scan wall_s=…` | ours |
| our self-test | `[H1] phase=selftest wall_s=…` | ours: pack of layer 0, eager cases, graph capture/replays |
| our pack | `[H1] phase=pack wall_s=…` | ours: per-layer pack + quick check + commit |
| our total | `[H1] phase=total wall_s=…` | ours |

- **Why the FA4 hook is new.** The drafter's fa4 kernels compile lazily on their first call, inside warmup and draft
  graph capture, so no stock line separates compile time from capture time. The hook times each compile-cache miss
  and logs it. It is logging-only: about 20 added lines in one file, no behaviour change. A cache hit, including a load from
  the CuTe disk cache, logs nothing.
- **Pure capture time** = `Capture … end elapsed` minus the FA4 lines that print between that `begin` and `end`.

Other `[H1]` lines (rank 0 unless failing):
- `selftest L<id> r<rank> M<m><dist> ours a/b marlin c/d` for each eager case;
- `graph Ms [...] (one pool, interleaved replays): ok`;
- `selftest full PASS worst ours/marlin L2 x`;
- `route ours n/60 layers …; marlin …; quick max L2 …`;
- `shapes: …`;
- `workspace …`.

`SGLANG_LOG_MUSE_SPARK_H1_PROFILE=1` adds `prof M… ours/marlin` timing lines at startup. They are diagnostics only and
never pick a route.

**Startup budget [est]:**
- build 34-35 s;
- scale scan ~3 s;
- self-test now ~10-15 s (40 graph sizes × 3 replays plus 43 eager sizes, each against the FP32 reference and Marlin;
  4.6-6 s before);
- pack + quick check ~10 s.

Total ≈ 60-65 s, minus the Marlin repack it replaces.

## Rule constraints considered
- **Precision unchanged.** Weights stay NVFP4: a lossless bit permutation of the E2M1 codes and E4M3 scales, with
  dequant in registers. Activations stay BF16 at Marlin's rounding points (GEMM1 out, SwiGLU out, GEMM2 out, final
  out), with FP32 accumulation. Same gate-column global-scale collapse as stock Marlin; the post-expert RMSNorm cancels
  it, as in stock. All 8 routed experts per token, every norm (pre-expert norm module, post-expert norm fused in
  finalize, weight-first, eps 1e-8, checked).
- **Same parameter names and shapes.** The registered parameters keep their names, shapes and dtypes; `.data` points
  at views of the packed storage (repacking after load is allowed). `*_weight_scale_2` and `*_input_scale` are untouched.
- **Patch contents.** Only `python/sglang/`, source files only. `srt/model_loader/` is not touched. No renames
  (two new files), no binaries, longest added line 135 chars (limit 400). Sizes: 103,080 B (H1) and 120,129 B (H1+S0)
  against 409,600 B.
- **No timing-based routing.** Routes are fixed tables (env plus scale scan), and the launch plan is a function of M
  only. There is no prefill-share routing (recommendation d: the 20% margin is deferred until after S0).
- **Integrity.** Nothing caches or replays outputs. All work runs inside the timed forward or at load. The self-test
  runs at startup, before the server is ready.
- **Style.** Per `.claude/rules`: env vars go through `Envs`, there is no defensive `getattr` in the new hooks, comments
  are ASCII, and every function stays under 100 lines.
  - **Not done:** `ruff format`. No formatter is available offline. The new module keeps the old 120-column style, and
    the kernels file has to stay byte-identical. See STATUS.md "Needs your decision".

## Kernel-track checks (not run)
`python3 serving/h1/make_kcheck.py` and `make_kcheck.py --glue` regenerate `kcheck_h1.py` and `kcheck_h1_glue.py` from the
patched tree.
- **Paths.** Both import the v0.5.23 module paths. A test-only shim aliases them to the a55ab7d5 paths if the
  kernel-track image predates the move.
- **KH2 replacements.** KH2 swaps out the server-context readers (`_tp`, `_enabled`, `_profile_enabled`,
  `_forced_marlin_layers`, `_concurrency_hazard`, `_test_ms`) and the logger, then drives the real `setup_model`.
- **Never submitted.** Both files are check-only.

## Not covered before the serve check
- Real 8-rank agreement and build on the v0.5.23 image (torch / nvcc / `-std=c++20` / sm_90a).
- The BCG capture path itself; the self-test uses `torch.cuda.graph` with a shared pool, the same capture mechanism.
- Graph dedup with our nodes.
- The real checkpoint's scales.
- Startup wall time against the check deadline.
