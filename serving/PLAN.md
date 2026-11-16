# Serving-track port plan (draft 2026-10-31, read-only analysis, no judge runs)

**Base change (2026-11-09):** the organizers moved the serving base from SGLang **a55ab7d5** to **297e54fd** (v0.5.23,
image `lmsysorg/sglang:v0.5.23`; `ref/sglang-v0523`). Sections 2, 3(a), 4, 6b and 7a below are re-pointed to 297e54fd
(marked **[297e54fd]**); older a55ab7d5 line numbers are kept only where marked. The full map with citations is
`serving/V0523.md`. Short version: the Muse files moved to `srt/layers/muse_spark/`, but the Hopper (Marlin) path is the
same code. Finalize + all-reduce fusion is Blackwell-only. Prefill runs under breakable CUDA graphs. The fa4 drafter
keeps a BF16 KV, which shrinks the KV estimate.

Status: **plan only.** No code is written and no serve check has been spent.
Line numbers refer to `ref/sglang` at a55ab7d5 under `python/sglang/srt/` unless a path says otherwise.
"Measured" = a judge job ID. "Estimated" = my arithmetic, not yet validated.

## 1. Goal and constraints
**Goal:** make stock SGLang (a55ab7d5) serve Muse Spark Open faster on 8xH200 by porting the kernel-track kernels into
its decode/verify path. Learning comes first, score second (CLAUDE.md).

**Hard rules (CLAUDE.md "Serving rules"):**
- The diff touches only `python/sglang/`, source and JSON only. Not `srt/model_loader/`. No renames, no binaries.
  At most 400 KB (409,600 bytes; was 720 KB until the 2026-11-04 rules change), and no added line over 400 chars. Prebuilt sgl-kernel is not rebuilt, so custom CUDA is built at
  runtime (`torch.utils.cpp_extension.load_inline`, or SGLang's own JIT in `python/sglang/kernels/jit/`), or written in Triton.
- Same model: 8 routed experts per token, 2,048-token sliding window, every norm, and the same registered parameter
  names and shapes (repacking after load is OK). BF16 activations and FP8 KV cache, as in stock.
- The DFlash drafter keeps its released weights. We may make it faster but never change, retrain or replace it.
- Outputs agree with stock about as well as stock agrees with itself. Exactly 220 output tokens per request.
- TTFT at each load must be ≤ 2x stock, or that load can't raise the score.
- Workload: hidden multi-turn agentic coding conversations at concurrency 1, 4, 16 and 32.

**Budget:** 1 `okc serve submit` + 3 `okc serve check` per day. Each check runs "one short rung" (okc help).
Dates per CLAUDE.md (not verified against official rules): serving runs Nov 5 to Nov 19, and the kernel track closes
Nov 4, 11:59 pm PT. HANDOFF.md (10-31 ~17Z) records that the prize amounts and serving dates were not found in
TASK.md, AGENTS.md, okc or the site.

**Size check (measured locally):** moe v9 85 KB + attn v4 66 KB + bf16 v12 59 KB = 210 KB of source, longest line
154 chars. The 400 KB and 400-char limits are not binding, even if all three are ported whole (H1 + S0 patch: 112 KB).

## 2. Serving shapes per GPU (8xH200, TP8 attention + EP8 experts)
From the kernel-track specs: TP8 gives 16 q-heads and 2 kv-heads per GPU, head_dim 64 (attn TASK.md:28,
submission_v4 `_route`). The GPU holds 32 of the 256 experts under EP8, and **every token arrives at every GPU**
(moe TASK.md:29). That matches the code: attention is TP, and MoE output is all-reduced in `_reduce_and_unpool`
(**[297e54fd]** `models/muse_spark.py:715-739`, all-reduce at :722-724; was :750-760). There are 62 layers: 46 sliding and
16 full (attn TASK.md weights). 60 of them are MoE.

**[297e54fd]** Block size = `--speculative-num-draft-tokens 8` (judge launch args; `speculative/dflash_worker_v2.py:507-524`),
so every row below holds. The spec decode capture list for `--cuda-graph-max-bs-decode 32` is bs 1-8, 10, 12, ..., 32
(`generate_decode_cuda_graph_batch_sizes`; 20 sizes), so verify M = 8 x bs <= 256. **New:** prefill/extend runs under
**breakable CUDA graphs** at 74 token buckets 4..16384 (`model_executor/cuda_graph_config.py:120-123`; Muse is on the
multimodal BCG allowlist, `configs/model_config.py:2501-2511`; buckets from `arg_groups/memory_hook.py:233-236`).

**DFlash changes which shapes matter.** With DFlash on, every target step is a TARGET_VERIFY over each request's
draft block (8 tokens per the kernel-track TASK.md "default recipe". `dflash_worker_v2.py:491-506` picks the block
size from the draft config or `speculative_num_draft_tokens`, so **confirm 8 from `okc serve init` launch args**).
The target model then (almost) never runs a 1-token decode.

| concurrency c | target verify tokens M = 8c (all GPUs) | MoE M per GPU | attention per GPU | kernel-track coverage |
|---|---|---|---|---|
| 1  | 8   | 8   | B1, q_len 8  | moe bs8, attn verify 1 (measured) |
| 4  | 32  | 32  | B4, q_len 8  | moe bs32 measured (as decode 32); attn B4 L8 validated in tests, **not timed** |
| 16 | 128 | 128 | B16, q_len 8 | moe bs128, attn verify 16 (measured) |
| 32 | 256 | 256 | B32, q_len 8 | moe bs256, attn verify 32 (measured) |

- Batches pad up to a captured CUDA-graph size (a55ab7d5: `runner/decode_cuda_graph_runner.py:332-343`,
  `base_cuda_graph_runner.py:73-93`; **[297e54fd]** bucket lookup `runner/base_cuda_graph_runner.py:171-179`), so a run can
  also see M = 8 x {2,3,12,24,...}. moe cfg 111 serves any
  M ≤ CFG_MAX_M (~612), so every verify M fits. Attention routes bucket B<8 / <24 / else (`_route`).
- Prefill and extend (TTFT) stay on stock: Marlin MoE + FA3. MoE v5/v9 lost 0.51–0.64x to Marlin at T=753/3012/16384
  (check a1bc8e7d792748cf). (Under H1 ours-only, extend MoE runs our kernel **inside the prefill BCG graphs**, see 3(a).)
- **Split-KV (row 4) is a 1-token-decode kernel.** Under DFlash it would only run if some path does L=1 target
  decode. Shape logging in H1 will show whether that happens. Until then it ranks last (see section 7).

## 3. Where each kernel plugs in
### (a) MoE experts, decode/verify (moe v9, 1.504x measured, 7495a68cfd584f37)
**[297e54fd] re-point (paths under `srt/`; details and citations in `serving/V0523.md` sections 1-3):**
- **Stock path, the same code, moved:**
  1. `MuseSpark1xFp4Experts` (`layers/muse_spark/muse_spark_fp4_moe.py:80`). Explicit `marlin` gives `use_marlin` (:133).
  2. `forward` (:634) → `_forward_marlin` (:648, :520).
  3. `_marlin_expert_outputs` (:380-518): align, Marlin GEMM1, silu_and_mul, GEMM2. The `[M,8,4096]` output is
     undefined at inactive slots.
  4. `fused_post_expert_norm_weighted_sum(..., slot_expert_ids=local_ids)` (:547-554) gives the `[M,4096]` BF16 local partial.
  5. `_reduce_and_unpool` all-reduce (`models/muse_spark.py:722-724`), then the unpooler.

  Router/routing run on the side stream, joined before the experts (`models/muse_spark.py:829-840`; join at :839-840).
- **Finalize + all-reduce is NOT fused on H200.** `FinalizePushWorkspace` needs compute capability major 10
  (`models/muse_spark.py:1109-1122`), so `ar_workspace` is None. v9's finalize contract (post-norm per pair, weighted
  sum over local slots, BF16 partial; the all-reduce stays stock) is unchanged. **v9 fits as is.**
- **Hooks:**

  | hook | location at 297e54fd |
  |---|---|
  | pack | end of `MuseSparkTextForCausalLM.post_load_weights` (`models/muse_spark.py:1619-1637`; class renamed from `MuseSpark1xForCausalLM`) |
  | forward | top of `MuseSpark1xFp4Experts.forward`, before :648 |
  | skip repack | top of `MuseSparkNvFp4FusedMoEMethod.process_weights_after_loading` (`layers/muse_spark/muse_spark_nvfp4_moe.py:141-145`) |
  | new modules | the `layers/muse_spark/` package |
  | draft worker | needs no skip: the drafter is `models/dflash.py` |

  Import fixes are listed in V0523 section 3. Upstream-style alternative: a Hopper branch inside
  `process_weights_after_loading` (V0523 section 9).
- **Weights:** natives are byte-identical to a55ab7d5 (`muse_spark_nvfp4_moe.py:87-114`): gate_up uint8 [32,8192,2048],
  e4m3 scales [32,8192,256], scale_2 fp32 [32,2]. Order: `ModelOptModelLoader` → `DefaultModelLoader.load_model`
  (`model_loader/loader.py:3827-3832`, :996-1026), then `load_weights` ending in `post_load_weights`
  (`models/muse_spark.py:1616`), then `postprocess_weights` → the Marlin repack (`loader.py:1080-1089`). **The pack-before-repack
  order still holds.** Overlap load mode is off (default `serial`, `arg_groups/fields/model.py:283-291`).
- **New: prefill BCG.** Extend batches run inside breakable CUDA graphs at buckets up to 16384 tokens (section 2). Under
  ours-only, our extend MoE is captured at every bucket. Its routes depend on M only (graph-safe by design), but KH1/KH2
  never graph-tested extend buckets, so add a few to the startup self-test.

*a55ab7d5 text below (kept for history; line numbers are a55ab7d5):*
- **Stock path on H200:** `_resolve_moe_runner_backend` picks MARLIN for sm80–sm9x (layers/muse_spark_fp4_moe.py:55-61).
  `MuseSpark1xFp4Experts.forward` → `_forward_marlin` (:697, :576) → `_marlin_expert_outputs` (:451-574: align,
  Marlin GEMM1, silu_and_mul, Marlin GEMM2) → `fused_post_expert_norm_weighted_sum` (:603-611).
- **Hook:** in `_forward_marlin` (:576), after `pre_expert_norm` (:595-596). Route to our wg g1 + g2 + finalize
  (`_wg_fn`) when **all** of these hold: `forward_mode.is_decode() or is_target_verify()`, M ≤ CFG_MAX_M[111], not
  `sp_active` (the SP path is `_forward_sp_experts`, models/muse_spark.py:893), num_local_experts == 32,
  and the startup self-test passed. Otherwise use stock Marlin unchanged. The forward_mode check needs `forward_batch`,
  which `_forward_experts` doesn't receive today (models/muse_spark.py:806). Either pass it down, or read the global
  forward context the code already uses (`get_forward()`).
- **Weights:** our layout is packed from the **native** NVFP4 tensors (`_wg_prepare`, moe v9 :1886). Marlin deletes the
  natives after repacking (`_process_weights_for_marlin`, layers/quantization/muse_spark_nvfp4_moe.py:128-140).
  `MuseSpark1xForCausalLM.load_weights` ends with `self.post_load_weights()` (models/muse_spark.py:1696). That
  runs **before** the loader's `process_weights_after_loading` (model_loader/loader.py:866 etc.), so the natives
  still exist there.
  Pack in `post_load_weights` (:1698), or at the top of `_process_weights_for_marlin` (outside model_loader, so allowed).
  Keep packed tensors as plain attributes, not registered params/buffers (rule: same registered names).
  Port **only the wg/cfg 111 layout + a13/a2 scales**. v9's `_custom_prepare` layouts 0/1 and its Marlin bank are
  kernel-track scaffolding.
- **Scale/norm parity to verify:** Marlin folds gate/up `weight_scale_2` into the gate column and relies on the
  post-expert RMSNorm to cancel the gain (:584-593). Our finalize uses `1 + post_norm_w`, eps 1e-8. Serving uses
  `MuseSpark1xRMSNormWithInputScale(eps=config.post_norm_eps, zero_centered_gamma, gain_center "one")`
  (models/muse_spark.py:600-608) and `set_post_expert_norm` (:204). Take weight/eps from the same effective weight
  stock binds. Gate/up row order (`_gateup_rows`) must match the checkpoint. The self-test settles both.
- **Concurrency:** the router runs on `side_stream` while the pooler runs on main. Main then waits on side before the
  experts (models/muse_spark.py:861-874), so nothing runs beside our persistent kernel inside a layer.

### (b) Fused sliding-window attention, verify (attn v4 routes)
**Port source (user, 2026-10-31):** the port uses the **stride-safe attention code from `dfd2a29`** (branch
`feat/attn-stride`, merged into `serving` at `b017119`; on this branch it is
`kernels/muse_attention_decode/submission.py`), not the scored `submission_v4.py` on `main`. `dfd2a29` = v4 (`fa30c95`)
plus:
- a page-table row-stride argument (`page_table.stride(0)`) for the cluster and split kernels;
- a metadata-only layout guard that sends any unsupported layout to stock SGLang (non-int32 table, column stride ≠ 1,
  non-contiguous caches, etc.).

Same routes. Check `2a2d71854b484e51` 1.3143x vs v4's 1.3146x: no timing change. Its import-time self-test passes
sliced `[:B, :n]` / `[:B]` tables and falls back on `[:, ::2]` / int64. **`main` stays the scored kernel record**; this
code is not submitted or PR'd.

- **Stock path:** `MuseSpark1xAttention.gated_attention` (models/muse_spark.py:452-483): FusedQKNorm (+RoPE) →
  `self.attn(...)` (:482) → RadixAttention → `FlashAttentionBackend.forward_extend` for TARGET_VERIFY (:1390,
  verify branch ~:1505) / `forward_decode` (:1958) → FA3 → `_fused_o_norm_gate` (:483).
- **Hook:** at `gated_attention` (:452), which replaces qk-norm + KV store + FP8 q cast + FA3 + norm-gate. That's
  exactly what our kernels fuse. Conditions: backend is `FlashAttentionBackend`, mode decode/target_verify, head_dim 64,
  16/2 heads, page size 1, no cascade/local attention, `is_prefill_aware_swa` inactive (pa_swa switches to its
  own page table, :2149-2153), ragged verify mode STATIC (`speculative/ragged_verify.py`, env
  `SGLANG_RAGGED_VERIFY_MODE`) so q_len is a fixed 8, and k/v scales as in our tests.
- **Inputs from the backend's `forward_metadata`:** `cache_seqlens_int32`, `cu_seqlens_q`, and the page table chosen
  **exactly as stock chooses it**. For sliding layers with `use_sliding_window_kv_pool` that is `swa_page_table`, or the
  translated table (:2135-2145, :1561-1565). The store location is `swa_out_cache_loc` for sliding layers, else
  `out_cache_loc` (`KVWriteLoc.for_layer`, :1985-1996).
- **Routes that apply (DFlash verify, L8):** sliding B<8 → `clrg4`. Sliding B16/B32 → `fa3pre`. Full L8 (all B) →
  `fa3pre`. Measured: sliding verify 1.25–1.32x (attn checks 4–9), full B1 1.13–1.19x (attn check 4,
  5684465dd10a4841). v4 overall 1.315x (09c1b43d7d5e4e75). fa3pre's outside-main overhead is 36–44% of sliding
  verify B16/B32 (profiling a51e23e73c494e56).
- **Fallback:** anything not matching → stock path, untouched.

### (c) Split-KV full-attention decode (attn v4 `_SPLIT_TABLE`)
- Same hook as (b), only for full layers with q_len 1 at B≈16/32 (`_SPLIT_TABLE = {(1,16):(2,56),(1,32):(2,28)}`).
  Measured: full L1 B16 201→151 µs, B32 386→271 µs (check 08f6d450732e435f). **Expected serving value ≈ 0 under
  DFlash** (see section 2). Port only if H1's shape log shows L=1 target steps.

### (d) BF16 stream projections (bf16 v12, 1.210x measured, b271db635aa34ae0). Optional
- Hooks: `qkv_proj` (QKVOGateParallelLinear, models/muse_spark.py:334-345) and the pooler
  `bf16_gemm_dispatch(hidden_states, pre_expert_proj.weight)` (:853-855; nn.Linear on CUDA, :570-575). The unpooler
  is in `_reduce_and_unpool` (:761-773, `gemm_ag` when supported, else `bf16_gemm_dispatch`).
  The dispatcher itself is `layers/quantization/unquant.py:460`.
- Routes: qkv_gate m≤16, pooler m≤32. Under DFlash M=8c, so only c=1 (M=8) and c=4 (pooler, M=32) benefit.
  In-layer saving ~0.5–1.5 µs per call (decode check 744623c9b04d4957 notes). Low priority.

## 4. Startup-compile gate (serving row 10)
**[297e54fd] re-point:**
- **H1 setup location:** H1's build + pack + self-test run inside `post_load_weights` (`models/muse_spark.py:1619-1637`).
  That is before `postprocess_weights`, the KV pool and graph capture.
- **Model-level transforms:** the generic hook is now `ModelRunner.maybe_apply_post_load_model_transforms`
  (`model_executor/model_runner.py:826`). `initialize()` calls it at :732, after `load_model()` at :715.
  `install_megakernel` at :735-741 is the "after every post-load change, before KV sizing" point; it is off without
  `--enable-nvidia-megakernel`.
- **Startup order** (`managers/scheduler.py:1128-1181`):
  1. target weights (:1130), then the draft worker (:1133);
  2. KV pools (:1136-1138);
  3. attention backends (:1144);
  4. CUDA graphs (:1145): decode/verify up to bs 32, **prefill BCG at 74 buckets up to 16384 tokens**, and the fa4
     drafter's graphs;
  5. post-capture KV resize (:1172-1181).
- **New startup costs:**
  - the fa4 drafter's CuTe-DSL JIT (`layers/attention/flashattention_backend.py:290-306`);
  - BCG capture of every prefill bucket. Under H1 ours-only, that capture also runs our kernel at each bucket.
- **Deadline:** a check now has a **40-minute** deadline (was 35). Stock startup wall time at 297e54fd is unmeasured; S0
  must log it.
- **CUDA-graph capture code:** `runner/decode_cuda_graph_runner.py` `capture()` (:1249) → `capture_one_shape` (:1368);
  prefill `runner/prefill_cuda_graph_runner.py` `capture()` (:1683) → `capture_one_shape` (:1744).

*a55ab7d5 text below (line numbers are a55ab7d5):*
- **Where:** pack weights in `post_load_weights` (models/muse_spark.py:1698). Build + self-test after the loader
  finishes: add a model hook call in `ModelRunner.maybe_apply_post_load_model_transforms`
  (model_executor/model_runner.py:777). That runs after `load_model()` (:673) and before the KV pool and graph capture.
  Skip it when `self.is_draft_worker` so the DFlash drafter is untouched. All of this happens **before the server
  reports ready**, so TTFT measurements never include it.
- **Build cost (measured):** decode_layer v7 prepare 131–133 s total (moe 34.0, attn 48.3, stream 22.3 s, check
  8c52e035a7f04d7d). load_inline is ~21–33 s per module (serving row 10).
- **Parallelism across 8 ranks:** torch's load_inline hashes source + flags into the build dir name and holds a file
  lock. Ranks that ask for the same module wait for one build and then load it. Order the builds by rank (rank r builds
  module r mod 3 first, then loads all), so three modules compile at once. Wall time ≈ max(module), ~50 s (estimated).
  Use one shared `TORCH_EXTENSIONS_DIR` on local disk. Assume a cold cache on every judge run.
- **Weight repack for 60 layers x 32 experts is not measured.** v9 packs per expert in a Python loop
  (`_wg_prepare`). Vectorize it across experts and time it in a kernel-track check (one layer x60) before any serve check.
- **Packing placement (user, 2026-10-31):** pack **layer by layer at weight-load time** (in the model's `post_load_weights`
  path, one MoE layer at a time, freeing each layer's scratch before the next). This happens **before SGLang sizes the
  KV pool**, so the ~1.33 GB per-layer transient (K1: 0.906 GB packed output + ~0.42 GB scratch) never overlaps the pool.
  Measured cost (K1 `c03cf20680254866`): 124 ms/layer → **~7.4 s for 60 layers**, GPU-bound. Left as is (user); a custom
  packing kernel would save < 2 s. Do not keep the original NVFP4 tensors after packing (ours only: one copy).
- **On failure** (compile error, self-test mismatch, OOM while packing): log once, set the route flag off, and free the
  packed tensors. Stock path, server still starts.
- **CUDA graphs:** capture goes through `runner/decode_cuda_graph_runner.py` `capture()` (:1060) → `capture_one_shape`
  (:1174) → `runner_backend/full_cuda_graph_backend.py:161`. (The brief's `cuda_graph_runner.py` doesn't exist at
  this commit.) Our ops are already graph-safe, as the kernel-track audits showed: no host sync, routes decided by
  shape/config only, `torch.empty` from the graph pool, and fixed workspaces (`wsp`, `cnt`). The routes must be decided
  at capture time from static facts (mode, captured bs, block size), never from tensor values.
- **Deadlock safety:** the persistent MoE kernel has no inter-block waits (last-arriver stream-K fixup only; v9 audit,
  HANDOFF 10-31). If another stream occupies SMs, its blocks just queue. Inside a layer nothing overlaps the experts
  anyway (section 3a). Still to check in the port: the overlap scheduler and DFlash drafter streams (`dflash_worker_v2.py`)
  for any kernel that spins waiting on ours. The attention cluster kernels use DSMEM within one cluster only.
  The `cnt` counters must be reset per launch (v9 memsets), including on graph replay.

## 5. Correctness gate
1. **Startup self-test per route** (as our prepare() validation): run the stock op and ours on synthetic inputs
   **and on this layer's real packed weights**, at every captured M / B (MoE M ∈ 8 x captured bs; attention B ∈ captured
   bs, sliding + full, odd and long contexts, SWA page tables). Run inside a CUDA graph capture + replay with fresh
   inputs. Pass if our error vs an FP32 reference is ≤ ~1.1x stock's error vs the same reference (the kernel-track
   checks.py tolerances as floor). One failure turns that route off on that rank. All ranks must agree:
   all-reduce a pass flag, so TP ranks never mix paths.
2. **Determinism:** our ops use fixed-order reductions (split_combine fixed s-order; finalize fixed k-order). **Verify**
   the stream-K last-arriver fixup sums partials in a fixed order, not arrival order. Otherwise bits change run to run.
3. **Agreement before a serve check:** we can't run the server locally (no GPU). Proxy = the kernel-track decode_layer
   check, which validates the whole layer vs reference with these exact kernels (v7 passed 13/13). Plus a kernel-track
   check whose prepare() runs the step-1 self-tests at the serving shapes above. The serve check report is the first
   real agreement measurement. Note that small logit shifts also move DFlash acceptance, which changes throughput as
   well as agreement.

## 6. Order of work and budget
Nov 1–4 (kernel track still open; checks are 20/day/problem, unscored). No GPU on the Mac, so local work is coding, lint,
diff size/line-length checks, and reading.

| # | Hypothesis (one per serve check) | Validate first | Expected gain (source) | Branch (user creates) |
|---|---|---|---|---|
| K1 | moe v9 correct + timed at M = 8x{1,2,3,4,12,16,24,32}; vectorized repack time x60 | moe kernel-track check (prepare-time selftest + PROFILE sweep); **approved by the user 2026-10-31, before Nov 4** | correctness/timing only. v9 per-bs µs at 1/8/16/32/128/256 measured (submit 7495a68cfd584f37) | `feat/moe` worktree |
| K2 | attn routes correct + timed at L8, B ∈ {1,2,3,4,12,24}, SWA-pool page tables | attn kernel-track check; **approved by the user 2026-10-31, before Nov 4** | correctness/timing only (B4 timing unmeasured today) | `feat/attention-decode` |
| H1 | **MoE v9 in verify/decode** (measurement config: ours only, one expert copy; see 7b) + startup gate + shape/route logging | K1, local diff checks | **Estimated layer-level ceiling ×1.13 (11.5–11.8% of layer time), per rung ×1.25/1.08/1.10/1.11 at c=1/4/16/32** (6b; K1 c03cf20680254866 + decode_layer stock times 8c52e035a7f04d7d) | `feat/serving-moe-verify` |
| H2 | + fused sliding/fa3pre attention for verify | K2, H1 passed | **Estimated layer-level ceiling ×1.02 (2.0–2.2%), per rung ×1.034/1.023/1.014/1.010** (6b; K2 73b6ca26f6b743fc) | `feat/serving-attn-verify` |
| H3 | + bf16 stream projections at M ≤ 32 | H2 passed | Estimated +1–2% at c=1/4, 0 at c=16/32 (bf16 v12; ~0.5–1.5 µs/call) | `feat/serving-proj` |
| H5 | **PDL** between our dependent launches (moe g1→g2→finalize, fa3pre pre→FA3→post). **Measure first, build later** (section 6a) | gap measurement (6a) | Estimated: moe ceiling ~3–4% of MoE time from hiding gaps + folding xperm/memset (profiling 60f0c9532eba47aa); attn fa3pre overhead 10–14 µs/call is the upper bound there (a51e23e73c494e56). Not measured in SGLang | `feat/serving-pdl` |


**If time remains:** split-KV (row 4), only if H1's shape log shows 1-token (L=1) target steps; ≈0 expected under DFlash.

- The combined per-layer ceiling is decode_layer v7 per-case verify, measured on 1 GPU with no comms (8118212347e94b92):
  v1 1.55–1.61x, v16 1.25–1.37x, v32 1.19–1.36x. A serving step also has 2 all-reduces/layer, the LM head, the drafter
  and the scheduler, none of which speeds up, so the real gain is lower.
- **Spend rule:** each serve check tests one row and its written prediction in NOTES.md. Submit only after a check beats
  stock at every rung that we can see. Keep one check spare per day to re-run after a fix. The first two runs are S0
  (stock + logging) and H1 (7b); their dates are in 6c.

### 6c. Run budget and the dates of the first two runs (2026-11-01, dates updated 2026-11-09)
**Budget (GET /serving, read 2026-11-01):** scored runs and checks are **separate quotas**: `per_day = 1` (scored) and
`check.per_day = 3`. A check does not use up the scored run. `okc help serve check|submit` gives no more detail.
- **A check is not a short scored run:** one rung only (**c=16**, 1 rep, 2 conversations per slot), outputs re-scored
  on 8 conversations, **40-minute deadline** (was 35; updated 2026-11-09). So a check can't show c=1, c=4 or c=32. Only a
  scored run covers every rung.
- **Days reset at 00:00 UTC = 4 pm PT** (PST from Nov 1). Serving opens **Thu Nov 12 at 9 am PT = 17:00 UTC** (moved from
  Nov 10; coordinator, 2026-11-09). So Nov 12 PT holds two budget days: **day 1 = 9 am–4 pm PT (UTC Nov 12)** and
  **day 2 = from 4 pm PT (UTC Nov 13)**. No GPU access before Nov 12, 9 am PT.
- **Window:** opens Nov 12, 9 am PT; **closes Nov 19, 11:59 pm PT**. **Target: Nov 18** (user), with Nov 19 as buffer. UTC
  budget days Nov 12–Nov 19 reach the target (8 days), so ~8 scored runs and ~24 checks.
- **Base:** SGLang 297e54fd (v0.5.23), not a55ab7d5 (see the top of this file and `serving/V0523.md`).
- **A scored run uses a whole 8xH200 node for up to 90 minutes** (site rules), so it can wait for a free node.
- Queue: the top 50 on the overall kernel board go first; our per-problem ranks are ~760–830, so expect to queue behind
  them, especially on opening day.

| run | when (PT) | budget day (UTC) | what | needs |
|---|---|---|---|---|
| S0 check | Thu Nov 12, 9 am–4 pm (morning) | Nov 12 (day 1) | stock + logging patch (ported to 297e54fd) at c=16: does the patch run, do the logs come back, startup memory lines + startup wall time vs the 40-min deadline, c=16 split and cache hits | S0 patch ported to 297e54fd |
| S0 submit | same window, after the S0 check (Nov 12 morning) | Nov 12 (day 1) | same patch, every rung: per-rung stock TTFT, split and cache hits | the user's OK to spend a scored run on a ~1.0x stock run (the slot has no other use that day) |
| H1 check | Nov 12 from 4 pm PT | Nov 13 (day 2) | MoE v9 ours only at c=16: agreement, speed, TTFT vs 2 x S0 at c=16 | H1 patch ported to 297e54fd + startup gate + self-tests (incl. prefill BCG buckets) |
| H1 submit | after a passing H1 check, same budget day | Nov 13 (day 2) | every rung: TTFT vs the 2x gate, which feeds 7b | the H1 check passed |

If the S0 check shows that server logs are **not** returned to us, stop: S0's measurements then come only from the
report's numbers, and the 7b inputs (memory, split, cache hits) need another source.

**After the H1 check, before relying on H1 for a placing scored run: upstream-review cleanup** (rules change 2026-11-04,
see "Serving rules update" below). Only if H1 shows a real speedup. No behaviour change, so the H1 check result carries over:
- **Names:** rename `muse_spark_h1_moe.py` / `muse_spark_h1_kernels.py` and the `SGLANG_H1_*` env vars to descriptive
  names (no internal "H1" label), and register the env vars in `python/sglang/srt/environ.py` (SGLang's env-var conventions).
- **Kernel source:** consider moving the 1,373 lines of CUDA out of the Python string, e.g. into SGLang's JIT kernel
  directory (`python/sglang/kernels/jit/`), if it builds the same way at startup.
- **Shape tuning:** review that the fixed cfg-111 config and the route-by-M table read as general (by token count),
  not tuned to the benchmark's load levels.
- **Guards:** keep the Hopper + NVFP4-checkpoint eligibility check and stock fallback explicit and easy to find.
- **Size:** keep the patch reviewable; drop anything only the kernel-track checks needed.

### 6b. H1/H2 estimates from K1/K2, weighted by the concurrency mix (2026-10-31)
**Method:**
- At concurrency c, a DFlash verify step has B = c requests × 8 tokens, so MoE sees M = 8c tokens per GPU.
- **H1 saving** = best-Marlin µs − v9 µs at M (K1 `c03cf20680254866`, raw cold-L2 µs, agent's routing).
- **H2 saving** = (46 × sliding saving + 16 × full saving) / 62, using v4 vs the full stock path at L=8 (K2
  `73b6ca26f6b743fc`). B16 uses K2's B12 numbers and B32 uses B24's (both proxies).
- **Divided by:** the stock per-layer time, layer-weighted 46 sliding / 16 full, from decode_layer's verify cases
  (judge `baseline_ns`, check `8c52e035a7f04d7d`): v1 267.6/273.2 µs, v16 514.6/693.5, v32 693.4/1066.3. c=4 has no
  decode_layer case, so it's interpolated linearly in batch between B1 and B16 (estimate).

| c | M | stock layer µs | H1 saving µs | H1 | H2 saving µs | H2 | H1+H2 |
|---|---|---|---|---|---|---|---|
| 1 | 8 | 269.0 | 54.5 | 20.3% (×1.254) | 8.9 | 3.3% (×1.034) | ×1.309 |
| 4 | 32 | 327.4 (est.) | 23.9 | 7.3% (×1.079) | 7.4 | 2.3% (×1.023) | ×1.106 |
| 16 | 128 | 560.8 | 49.0 | 8.7% (×1.096) | 7.7 | 1.4% (×1.014) | ×1.112 |
| 32 | 256 | 789.6 | 75.9 | 9.6% (×1.106) | 7.6 | 1.0% (×1.010) | ×1.118 |

**Weighted over the mix:**
- **Equal weight per rung:** H1 11.5% (×1.130), H2 2.0% (×1.020), both ×1.155.
- **Weighted by the API's reps** (3, 3, 3, 1 for c = 1, 4, 16, 32): H1 11.8% (×1.134), H2 2.2% (×1.022), both ×1.163.

The real scoring formula is unknown.

**[297e54fd] Do the estimates still hold? Yes, to first order (V0523 section 5).** On H200 the v0.5.23 stock layer is
the same code as the a55ab7d5 path that decode_layer's `baseline_ns` measured:
- the router is fp32 `F.linear` at M <= 8, BF16 split2 above; the CuTe GEMV is SM100-only;
- the fused routing and norm JIT kernels are unchanged (0-2 lines differ);
- the Marlin W4A16 EP kernel is the same (the new sorted/inactive-prefix fast path is non-EP only);
- finalize then a separate all-reduce (the fusion is Blackwell-only);
- `gemm_ag` for the unpooler at M <= 8;
- FA3 for the target.

So v0.5.23 did **not** speed up the Hopper verify layer, and the table above stands.

**MoE is still the largest item:** the H1 saving is 9-10% of the layer at c=16/32, versus 1-3% for H2.

What can move the numbers, and S0 must measure:
- library versions in the v0.5.23 image (torch/cuBLAS, FA3 in sgl-kernel, nvcc for `load_inline`);
- the fa4 drafter's cost (CuTe DSL with BF16 KV), which changes phi in H1's discount 1.

**These are layer-level ceilings, not serving gains.** A serving step also has 2 all-reduces per layer, the LM head, the
DFlash drafter and the scheduler, none of which speeds up. And "ours only" (7b) makes the prefill MoE slower (0.51–0.64x
of Marlin), which isn't counted here. **H2 is small** (≈1–3%): v4's sliding route is slower than FA3 alone and wins only
by fusing stock's QK-norm / cache store / norm-gate launches.

### 6a. PDL (programmatic dependent launch), candidate H5
- **Evidence:** moe profiling check 60f0c9532eba47aa (1.489x, v9 routes) found 5 launches per replay (wg g1, wg g2,
  finalize, xperm, memset). Time outside the two main GEMMs was ~8.5–9 µs: finalize ~3, xperm ~1.5, memset ~1, and
  **~4.1 µs of gaps between launches**. That is 16% at bs1 and 2–8% at larger bs. In attn check a51e23e73c494e56,
  the fa3pre route spends ~10–14 µs per call on pre, prepare_varlen, FA3 combine and post (36–44% of sliding verify
  B16/B32).
- **What CUDA graphs already remove vs what PDL targets:** SGLang replays decode/verify as full CUDA graphs
  (`runner/decode_cuda_graph_runner.py:1060`, `full_cuda_graph_backend.py:161`). That removes the **CPU** launch cost
  (Python + driver per kernel). It does **not** remove the **GPU-side** gap between dependent kernels: kernel N+1 can't
  start until kernel N has fully drained, its memory flush is done and the new grid is scheduled. The ~4.1 µs above was
  measured under graph replay, so it is that GPU-side gap. PDL (`cudaLaunchAttributeProgrammaticStreamSerialization`
  + `griddepcontrol.launch_dependents` / `.wait` in the kernels, sm_90) lets kernel N+1 start its prologue (smem
  setup, weight-ring prefetch that doesn't depend on N's output) while N's tail runs. It needs the launch attribute set
  in our load_inline launcher, and graph capture keeps it as a programmatic edge.
  On the H200 path (Marlin, FA3) stock doesn't use PDL: the `enable_pdl` hits in `ref/sglang` are TRT-LLM/FlashInfer
  and SM100 paths (`layers/moe/flashinfer_trtllm_moe.py`, `layers/quantization/fp4_utils.py`, ...). PDL only helps
  between kernels we launch ourselves. Boundaries with stock/sgl-kernel ops (Marlin, FA3, NCCL all-reduce) can't be
  changed, because their kernels don't execute `griddepcontrol.wait`.
- **First step (before building anything): measure gaps in a real SGLang step.** Profile one verify step (and one
  decode step if any occur) under CUDA graphs. Build a per-layer kernel timeline, and sum the gaps against the kernel
  time, split into gaps between our own kernels (PDL can help) and gaps next to stock ops/all-reduce (PDL can't).
  How: if serve checks return a profile, read the H1/H2 check's profile at no extra cost. Otherwise use a kernel-track
  decode_layer profile as a proxy (one layer, one GPU, no comms; before Nov 4), and treat its gap share as an upper
  bound for the serving step.
- **Decision rule:** build only if the measured gaps between our own kernels are ≥ ~3% of a verify step's time.
  Below that, fold xperm/memset into neighbours (no PDL) or drop it.
- **Position in the order:** after H2. The ceiling (~3–4% of MoE, estimated) is smaller than H1/H2 and comparable to
  H3, and it needs the H1/H2 kernels in place to have anything to overlap.

## 7. Risks
1. **Expert memory (biggest).** Keeping Marlin for prefill + our layout for verify means two copies of the experts:
   28.3 MB/expert x 32 x 60 ≈ 54 GB per GPU each, ~109 GB together on a 141 GB H200 (estimated). That leaves maybe
   ~20–25 GB for KV, graphs, drafter and activations (vs ~75 GB stock), so the radix cache evicts more prefixes.
   That means more re-prefill and worse TTFT on multi-turn loads. Full-attn KV ≈ 4 KB/token/GPU (16 layers x 2 heads x
   64 x 2 x 1 B), sliding ≈ 24 MB/request. H1 must log `max_total_num_tokens` vs stock.
2. **TTFT gate:** extend stays stock, but (1) can still raise TTFT through cache misses. Startup work happens before
   ready, so it doesn't count toward TTFT.
3. **Startup time / judge timeout:** builds ~50–110 s + repack (unmeasured, x60 layers) + self-tests. The judge's
   startup limit is unknown; read the `okc serve init` rules.
4. **Shape/layout mismatch:** EP8 vs some other EP size, `sp_active`, SWA pool vs full pool, pa_swa, ragged verify, block
   size ≠ 8, page size ≠ 1. Each is a route condition with a stock fallback. H1's log confirms which hold.
5. **CUDA-graph capture:** ops decided by tensor values, or workspace counters not reset across replays, would break
   capture/replay silently. The self-test runs under capture + replay.
6. **Determinism/agreement:** the stream-K fixup order (section 5.2). DFlash acceptance drifting with tiny logit changes.
7. **Patch-size limit:** not binding (210 KB of source today, longest line 154 chars).

## 7a. Memory budget per GPU (measured inputs, computed)
### [297e54fd] re-point (2026-11-09; supersedes the numbers below where they differ)
Paths under `ref/sglang-v0523/python/sglang/srt/`. Citations are in `serving/V0523.md` section 4.

**[src] inputs that changed or were confirmed:**
- **Post-capture KV sizing is still set by Muse** (`arg_groups/muse_spark_hook.py:19-25`, with graph dedup, borrow and
  precarve).
- **Headroom = `pre_model_load_memory x (1 - 0.85)`** (`model_executor/model_runner_components/kv_pool_runtime.py:75-77`).
  No extra reserve applies (decode max_bs 32 = max_running_requests 32, :78-92). The 1536 + 1024 MiB rule is used only
  without an explicit `--mem-fraction-static` (`arg_groups/memory_hook.py:281-296`).
- **Pool** = free after capture - headroom - mm reserve (100 MB with `--mm-feature-transport cpu`) (`kv_pool_runtime.py:142-150`;
  `mem_cache/kv_cache_configurator.py:202-219`).
- **`--hicache-size 160`** is a host pool of 160 GB per rank, split full/SWA by device size
  (`mem_cache/hybrid_cache/hybrid_pool_assembler.py:239-256`). It uses no GPU memory.
- **SWA ratio** still falls back to 0.8 (`arg_groups/fields/schedule.py:150-162`), with no Muse override. Unified memory
  is off. The request-cap SWA sizing needs `--disable-radix-cache`, so it doesn't apply (`model_executor/pool_configurator.py:986-1004`).
- **The fa4 drafter keeps a BF16 KV** (`mem_cache/kv_cache_dtype.py:92-102`), charged in the target cell
  (`mem_cache/draft_kv_budget.py:14-48`, `speculative/dflash_utils.py:121-134`).
- **Prefill BCG graphs up to 16384 tokens** are captured at startup (section 2), which adds graph-pool memory.
- **Multimodal encoders** (MuseSparkForConditionalGeneration; no `--language-only`) are loaded: ~1 GiB [est], not counted
  before.

**[est] budget (GiB):** 140.4 total - 2.5 context/NCCL - 50.6 experts (Marlin; layout unchanged) - 12.1 dense - 1.5 drafter
- ~1 encoders - **4-8 graphs** - **20.9 headroom** (0.15 x ~139) - 0.1 mm = **KV pool ≈ 44-48 (central 46)**.

**[est] cell:** 4,096 B (full) + 9,421 B (0.8 x SWA) + 2,560 B (draft: 5 layers x 2 heads x 128 x 2 B, BF16; layer count
unknown) = **16,077 B per full token** (14.0-17.6 KB for 1-8 draft layers).

**[est] tokens:** 46 GiB / 16,077 B ≈ **3.05 M** (2.9-3.2 M), about 38 conversations of 80.2K. c=32 needs 2.57 M (~84%): fits.

**[est] 7b N_max:** floor((46.0 - 1.2 x 2.57 M x 16,077 B = 46.2 GiB) / 0.844 GiB) = **0** (range 0-2). It was 7-9.

S0 replaces all of these, from:
- `Post-capture KV sizing: full_layer_tokens=..., swa_layer_tokens=...` and `... KV cache allocated ... #tokens, KV size`
  (`kv_pool_runtime.py:189-209`);
- the draft KV line (:210-217);
- `Load weight end ... avail mem` (`model_executor/model_runner.py:1373-1377`).

*a55ab7d5 analysis below (kept; its paths and line numbers are a55ab7d5):*

Analysis only: no judge run. Paths under `ref/sglang/python/sglang/srt/` are abbreviated `S/`. **[src]** = read from a file at
a55ab7d5 or from our kernel files. **[est]** = my estimate, with the reason. All sizes in MiB/GiB (1 GiB = 1024 MiB).

### Inputs
| input | value | where |
|---|---|---|
| Parallelism | TP8 attention, EP8 experts (Marlin refuses expert-TP, "Use EP equal to TP") | S/layers/muse_spark_fp4_moe.py:100,134-138; kernels/muse_moe_w4a16/TASK.md:29 **[src]** |
| Experts | 256 total, 32 local; hidden 4096, expert intermediate 4096 | moe submission.py:68-71; TASK.md:29 **[src]** |
| MoE layers | 60 of 62 (46 sliding + 16 full attention layers) | attn TASK.md:37-38 (weights 46/16); plan section 2 **[src]** |
| Native expert tensors per expert | w13 uint8 [8192,2048] = 16 MiB; w2 [4096,2048] = 8 MiB; w13 scales E4M3 [8192,256] = 2 MiB; w2 scales [4096,256] = 1 MiB; plus 2+1 fp32 global scales | S/layers/quantization/muse_spark_nvfp4_moe.py:101-106; decode_layer submission.py:56-61 **[src]** |
| Marlin copy | int32 repack of the codes (same bytes); scales end as FP8 again (`.to(half)`, then `[:,1::2]` keeps 1 B per scale); global scales bf16 [32]; workspace int32 sms*4 = 528 x 4 B ~ 2 KB per layer. The natives are deleted afterwards | S/layers/quantization/marlin_utils_fp4.py:29-44, 47-58, 382/492 (workspace), 543-564; marlin_utils.py:266-274; muse_spark_nvfp4_moe.py:128-140 **[src]** |
| Our copy (moe v9, cfg 111) | `_pack_pk(..., tile=512)`: per 128-row block 512 B codes + 64 B scales per 16-row group = 9/8 of the code bytes, so 8192x2048x9/8 = 18 MiB (w13) and 9 MiB (w2) per expert. One packing variant only (`WG_CT = {111: 512}`). Plus `wsp` (132 SMs x 2 x 4 x 128 x 64 x 4 B = 33 MiB) and `cnt` (512 KiB), shared, not per layer | submission_v9.py (main, 56bd2e8) :1863-1864, :1875-1882, :1891-1892, :1899-1900 **[src]** |
| Dense per GPU (TP8) | qkv_gate bf16 [2304,8192] 36 MiB; o [8192,1024] 16 MiB (all 62 layers). pooler [4096,8192] 64 MiB, unpooler [8192,4096] 64 MiB, router fp32 [256,8192] 8 MiB (replicated, `nn.Linear`, 60 MoE layers) | bf16_proj reference.py:15-20; S/models/muse_spark.py:571-576 **[src]** |
| KV cache | FP8 E4M3 by default; hybrid SWA pool; page size 1 as scored; 2 KV heads x head 64 per GPU; window 2,048 | S/arg_groups/overrides.py:319-321; attn TASK.md:28-29,37-38; S/model_executor/pool_configurator.py:617-660 **[src]** |
| SWA pool size | `swa_full_tokens_ratio` default **0.8** (SWA tokens = 0.8 x full tokens, whatever the layer counts) | S/arg_groups/fields/schedule.py:146-158; pool_configurator.py:756-762 **[src]** |
| KV budget rule | Muse sets `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=True`: `reserved_mem = 1536 MiB + tp*pp/8*1024 MiB = 2560 MiB`; the KV pool is then sized from the free memory **after weights and graph capture**, minus `total*(1-mem_fraction_static)` = that 2.5 GiB. Static partition (`enable_unified_memory` defaults False) | S/arg_groups/muse_spark_hook.py:23-29; S/arg_groups/memory_hook.py:271-279 (reserve), 156-158 (decode graph max_bs 512 at tp>=4); S/mem_cache/kv_cache_configurator.py:2564-2617; S/model_executor/model_runner_components/kv_pool_runtime.py:58-125; S/arg_groups/fields/memory.py:78 **[src]** |
| DFlash drafter | shares the target embedding and LM head; its own KV is charged to the same budget at `kv_heads(tp) x (head_dim+v_head_dim) x draft_layers x dtype` per full token; KV dtype follows the target (FP8) | S/models/dflash.py:3, 192-223; S/speculative/dflash_utils.py:151-165; S/model_executor/pool_configurator.py:104-112; S/model_executor/model_runner_components/spec_aux_hidden_state.py:228-275 **[src]**. Drafter layer count and size are in the released config, not in the repo: **[est]** |
| Workload | contexts ~80K tokens (kernel specs); 220 output tokens; concurrency 1/4/16/32, 2 conversations per slot (1 at c=32), 3 reps (1 at c=32) | attn TASK.md:29; plan section 7 (GET /serving) **[src]**. The "~80K per conversation" figure in the brief comes from the prefill TASK.md, which is not in this checkout; I used the decode/attn spec's "contexts around 80K". |

### 1. Per-GPU expert bytes (60 MoE layers x 32 experts)
| item | per expert | per layer (x32) | 60 layers | status |
|---|---|---|---|---|
| Marlin: codes 24 MiB + scales 3 MiB | 27 MiB (28.3 MB) | 864 MiB | **50.6 GiB** (51,840 MiB) | [src] arithmetic; global scales (60 x 32 x 2 B) and workspace (60 x 2 KB) < 0.1 MiB |
| Ours (v9): 18 + 9 MiB (codes + scales interleaved) | 27 MiB | 864 MiB | **50.6 GiB** + 33 MiB `wsp` + 0.5 MiB `cnt` | [src] arithmetic from `_pack_pk`; identical to the native bytes (as v2 noted) |
| **Both** | 54 MiB | 1,728 MiB | **101.3 GiB** | |

- Loading peak: our pack runs in `post_load_weights` while all natives still exist, then Marlin replaces natives layer by
  layer. So the peak is natives + ours (~101 GiB) + one layer of Marlin temporaries (~1 GiB), about the same as the
  steady two-copy state, so loading does not OOM before the KV pool is sized (estimated from the order in section 3(a)).

### 2. Everything else per GPU
| item | GiB | status |
|---|---|---|
| Attention weights: 62 x (36 + 16) MiB | 3.15 | [src] arithmetic |
| pooler + unpooler + router: 60 x (64 + 64 + 8) MiB | 7.97 | [src] arithmetic |
| Two dense (non-MoE) MLP layers, TP8 | ~0.2 | [est]: `intermediate_size` is not in the repo; assumed ~16K |
| Embedding + LM head, vocab-sharded | ~0.8 | [est]: vocab not in the repo; assumed ~200K x 8192 x 2 B / 8 each, if not tied |
| Norms, gates, biases | < 0.01 | [src] shapes (decode_layer submission.py:50-62) |
| **Dense total** | **~12.1** | |
| DFlash drafter weights | ~1.5 | [est]: released config not in repo; a small drafter, sharded TP8 |
| CUDA context + NCCL + allocator slack | ~2.5 | [est] |
| CUDA graphs (decode max_bs 512 + draft graphs; graph dedup/borrow/precarve are ON) | ~4.0 | [est]: range 2 to 8 GiB; the only measured way is the startup log |
| KV headroom kept free by SGLang | 2.5 | [src] memory_hook.py:271-279 (1536 + 1024 MiB) |
| GPU total | 140.4 | [est]: H200 reports ~143,771 MiB (not in the repo) |

### 3. KV capacity left
Bytes per full-attention token ("cell", SGLang's unit): 16 full layers x 256 B = 4,096 B; SWA 46 layers x 256 B x ratio 0.8 =
9,421 B; DFlash draft ~5 layers x 256 B = 1,280 B [est: layer count unknown]. **Cell = 14,797 B per full token** (pool_configurator.py:744-762).
The SWA pool is the larger part of the cell because the ratio is fixed at 0.8, but a running request only needs ~2,048 SWA
tokens, so most of it is idle at these loads.

Budget = 140.4 - 2.5 (context) - 12.1 (dense) - 1.5 (drafter) - 4.0 (graphs) - 2.5 (headroom) - experts = 117.8 GiB - experts.

| option | experts | KV budget | full-attention KV tokens | conversations of 80.2K tokens (80K + 220) |
|---|---|---|---|---|
| (a) stock, Marlin only | 50.6 | 67.2 GiB | **4.88 M** | **~61** |
| (b) two copies (Marlin + ours) | 101.3 | 16.6 GiB | **1.20 M** | **~15** |
| (c) ours only (Marlin dropped; prefill uses our MoE at 0.51-0.64x of Marlin) | 50.6 (+33 MiB) | 67.2 GiB | **4.88 M** | **~61** |

One full-MoE-layer duplicate (864 MiB) costs ~61K tokens = 0.76 conversations, so a partial port is linear in layers.

What each concurrency needs (80.2K tokens per active conversation, all must be resident to run):
| c | active tokens | stock 4.88 M | two copies 1.20 M |
|---|---|---|---|
| 1 | 0.08 M | fits (2%) | fits (7%) |
| 4 | 0.32 M | fits (7%) | fits (27%); the 8 conversations seen (2 per slot) are 0.64 M and fit too |
| 16 | 1.28 M | fits (26%); 32 conversations = 2.57 M also fit (53%) | **does not fit: 1.28 M > 1.20 M (-6%)** |
| 32 | 2.57 M | fits (53%) | **does not fit: only ~15 of 32 can run at once (47%)** |

**Where two copies hurt:** c=1 and c=4 no change. **c=16 is on the edge** (needs 1.28 M against 1.20 M; the estimate error alone
(about +/-5 GiB = +/-0.36 M tokens) decides it), so expect preemption/retraction and re-prefill of 80K contexts on some
conversations, plus no space left to keep finished conversations' prefixes cached. **c=32 is clearly hurt**: the scheduler
can run only ~15 conversations at once, and the rest queue or are retracted, with TTFT for the queued ones. Stock keeps
every one of the 32 conversations cached with room to spare, so two copies also lose the multi-turn prefix reuse that stock
gets at c=16 and c=32.

### Biggest uncertainties
1. **Graph memory** (2 to 8 GiB, est). Moves the (b) row between ~0.9 and ~1.6 M tokens (11 to 20 conversations).
2. **Drafter weights and KV** (unknown layer count). 0 to ~3 GiB, and 0 to ~2 KB/token in the cell (without the draft KV the
   cell is 13,517 B and every row is 9% larger).
3. **GPU total, vocab and dense-layer sizes** (est): together about +/-1 GiB.
4. **Actual conversation length** ("around 80K"): all the "fits" thresholds scale with it.
5. **The 0.8 SWA ratio.** If the judge's launch args set it differently the cell changes a lot (ratio 0.1 gives a cell of
   6,554 B and option (b) would hold ~2.7 M tokens = ~34 conversations). Confirm in `okc serve init` launch args and the
   startup log (`Use sliding window memory pool. full_layer_tokens=..., swa_layer_tokens=...`, pool_configurator.py:~830).
6. Whether finished conversations stay cached between turns at all in the judge's client (this decides how much more than
   "active tokens" we need).

### Needs your decision (from 7a; also listed in section 8)
- **Lower `swa_full_tokens_ratio`** for the serving launch (a default in `S/arg_groups/fields/schedule.py:146-158`, so it might
  count as a config change; rules need checking). It would give two copies back ~2.2x the KV (cell 14.8 KB to 6.6 KB) and
  would also help stock-like option (c). It is outside the brief and not planned or built. Needs the minimum SWA pool for
  c=32 (32 x (2,048 + 8 + page) ~ 66K tokens plus cached tails) checked first.
- **Partial duplication:** port N MoE layers with a duplicate copy and leave the rest on Marlin (cost 0.76 conversations per
  layer). Not in the brief.

## Official prizes and dates
Sources: the Official Rules PDF (https://openkernelchallenge.dev/terms.pdf, linked from the public `GET /api/v1/rules`,
rules version 2026-10-22.1), and the public `GET /api/v1/serving` endpoint (no token). Read 2026-10-31. Quotes are exact.

**Prizes (serving track only).** Official Rules §8:
> "Prizes will be awarded to eligible participants based on performance in the Serving Track"
> "The total cash prize pool is $100,000 USD, excluding the H200 GPU awarded to the first-place winner. Prizes will be
> awarded as follows: (i) first place: $50,000 USD and a H200 GPU; (ii) second place: $30,000 USD; (iii) third place:
> $10,000 USD; (iv) fourth place: $3,000 USD; (v) fifth place: $2,000 USD; and (vi) sixth through tenth places: $1,000
> USD each."
> "Meta may, in its sole discretion, consider participants ranked among the top 1,000 on the leaderboard at the
> conclusion of the Contest for potential employment interviews." (The rules don't say which leaderboard.)

**How winners are picked.** Official Rules §9:
> "the top twenty-five (25) entries on the serving leaderboard will be rerun at least three (3) times on a separate
> held-out set of data, alongside stock SGLang on the same set and node. Final placements will be determined based on
> the median scores of those reruns"

**What the kernel rank is worth.** `okc serve status`:
> "the top 50 on the overall kernel board when the kernel track closes and its last runs finish go first in the serving
> queue, every day, for scored and check runs; ties at the last place are all in"

**Dates.**
- Official Rules §3: "The Contest begins on October 22, 2026 at 11:00 AM Pacific Time ("PT") and ends on November 18,
  2026 at 11:59 PM PT".
- `GET /serving`, quoted (2026-10-31): "Kernel submissions close Nov 4 at 11:59 pm PT. The serving track opens Nov 5 at noon PT."
  **Changed 2026-11-04:** "The serving track opens Nov 10 at 9 am PT." (`opens` = 2026-11-10T09:00:00-08:00; close unchanged).
  The serving close is given as `2026-11-20T00:00:00-08:00`. Serving scored runs: `per_day = 1`.
- **Discrepancy (2026-10-31):** the API's serving close (Nov 20 00:00 PT) is later than the rules' contest end (Nov 18 11:59 pm PT).
  **Resolved 2026-11-04** by the organizers' announcement: "The serving track now opens Nov 10 at 9 am PT. It still closes
  Nov 19 at 11:59 pm PT." **Target Nov 18** (user), Nov 19 as buffer.

**Serving workload (from `GET /serving`).** Concurrency 1, 4, 16, 32. Each rung runs 3 reps, except concurrency 32
(1 rep), with 2 conversations per slot (1 at concurrency 32).

## 7b. Expert-memory rule (user, revised 2026-11-01): decide after two runs, stock first, then H1
Two full copies are **out** (7a: c=32 does not fit). The choice between **ours only** and **partial duplication** is made
**after two runs, in this order:**

**Run 1: stock (S0).** Stock SGLang plus logging only (no kernel changes). It measures:
1. **Baseline:** stock's TTFT p50/p90 and throughput per rung, on the same harness as H1.
2. **Prefill vs verify time split:** the share of GPU time in prefill/extend steps vs verify/decode steps, per rung.
3. **Prefix-cache hit rate** per rung (`--enable-cache-report` is in the judge's launch args; plus the radix-cache stats).
4. **The three memory unknowns, from the startup log:**
   - CUDA-graph memory;
   - DFlash drafter weights and KV (bytes per token in the cell);
   - the sliding-window KV ratio in effect (`swa_full_tokens_ratio`), plus the KV pool size actually allocated
     (`max_total_num_tokens`, `full_layer_tokens`, `swa_layer_tokens`).

**Run 2: H1 with ours only** (one expert copy in our layout; prefill/extend MoE also through v9, measured at 0.51–0.64x of
Marlin on the MoE part). It measures **our TTFT per rung against the 2x gate** (2 x S0's TTFT), plus the same logging as S0.

**Decision rule:**
- **H1's TTFT comfortably under the 2x gate at every rung → ours only.**
- **Otherwise → partial duplication:** keep Marlin copies for N MoE layers (prefill uses Marlin on those layers), sized
  from **S0's** measured numbers so c=32 still fits with a margin:

      N_max = floor( (KV_pool_S0 − 1.2 × tokens_c32 × cell_bytes_S0) / bytes_per_duplicated_layer )

  where `tokens_c32` is the active full-attention tokens at c=32 (7a: ~2.57 M) and `bytes_per_duplicated_layer` is
  864 MiB (7a, exact). The 1.2 is a 20% margin, a coordinator choice. Ours only keeps stock's pool (7a option c), so
  S0's pool is the right input.
- **Which layers to duplicate:** the ones where Marlin's prefill advantage is largest. Measure per-layer prefill MoE time
  from H1's profile if available. Otherwise duplicate uniformly; all MoE layers have the same shape.

**The judge's launch args change 7a's estimate (GET /serving `launch.args`, read 2026-11-01).** The judge passes
`--mem-fraction-static 0.85`, `--cuda-graph-max-bs-decode 32`, `--max-running-requests 32`, `--chunked-prefill-size 16384`
and `--enable-hierarchical-cache`. 7a assumed Muse's default headroom of 2.5 GiB, but with the fraction given explicitly
the post-capture KV sizing keeps `total x (1 − 0.85)` ≈ 21.1 GiB free (`kv_pool_runtime.py:58-76`), about 18.6 GiB more.
Decode graphs only go to bs 32 (7a assumed 512), which gives back maybe ~2 GiB. **Revised estimate:** pool ≈ 49–51 GiB
(≈ 3.6 M tokens; c=32's 2.57 M still fits, at ~70%), and **N_max ≈ 7–9 layers, not 29**. Hierarchical cache spills
evicted prefixes to host memory, so eviction costs a reload rather than a full re-prefill. These are estimates; S0's
startup log replaces them.

**[297e54fd] Re-estimate (2026-11-09): pool ≈ 44–48 GiB (central 46) ≈ 3.05 M tokens, and N_max ≈ 0 (range 0–2), not 7–9.**
Details are in 7a's [297e54fd] block. Two things drive the drop:
- the fa4 drafter's KV is BF16 (draft cell 2,560 B instead of 1,280 B at 5 layers);
- prefill breakable CUDA graphs up to 16384 tokens (graph pool 4–8 GiB, not ~2).

Without the 1.2 margin N_max would be ~8. With HiCache at 160 GB/rank of host memory, evicted prefixes reload instead
of re-prefilling, so whether the 1.2 margin still fits is a user decision (V0523 section 9). S0's post-capture lines
replace all of this.

## 7c. Sliding-window KV ratio (`swa_full_tokens_ratio`): allowed? Not established (2026-10-31)
**Superseded 2026-11-13:** allowed as a launch flag. RULES.md: "Your build starts with the judge's flags ... Add, change
or drop them in `flags`, or with `--flag` on check and submit. The ones `flags` lists as fixed can't be changed."
`--swa-full-tokens-ratio` is neither fixed nor on the refused list (serving/okc_init/flags). No patch to the default is
needed. **User decision 2026-11-13:** no flag changes before H1 is scored; then a separate written experiment
(candidate flags, what each changes, a general non-benchmark reason for the value, memory freed, whether it re-enables
partial duplication), brought to the user before any run. Memory limit applies (see section "okc serve init").

Checked: the Official Rules PDF (all sections; §1–16 are legal terms, nothing on patch content or server config), and
the public `GET /api/v1/serving` rules (the machine-readable Technical Rules; the `/rules` web page is JS-rendered and
unreadable here). Relevant quotes from `GET /serving` `rules.summary`:
- "a unified diff (git diff) against the base commit, changing only files under python/sglang/"
- "only source files (.py, .cu, .cuh, .h, .hpp, .c, .cc, .cpp, .json); no renames, mode changes or binary patches"
- "the model must stay the model: 8 routed experts per token, the 2,048-token window, every norm"
- "nothing below stock's precision: ..."

**Finding:** nothing addresses server launch arguments or memory-pool defaults, either way.
- Mechanically, the setting is declared in `python/sglang/srt/arg_groups/fields/schedule.py:146` (`Optional[float]`).
  SGLang already sets it per model in `python/sglang/srt/arg_groups/model_overrides/` (e.g. `deepseek_v4.py:48` and
  `inkling.py:42` set 0.1). So a Muse-specific override would follow an existing upstream pattern, and it is inside
  the allowed prefix and file types. There is no Muse Spark override at a55ab7d5 (only `muse_glimmer.py`, which
  overrides the FP4 GEMM runner).
- The ratio sizes the sliding-window KV *pool*; it does not change the 2,048-token window.
- But it is not explicitly allowed. We don't know whether the judge passes its own launch args, which would override a
  changed default. And a memory knob tuned to the benchmark's concurrency may read as tuning to the benchmark rather
  than an upstreamable speedup (our own integrity bar).

**Update 2026-11-01:** the judge's launch args (GET /serving `launch.args`) do not set `swa_full_tokens_ratio`, so a
changed default would take effect. That answers the second half of the organizer question; whether it is allowed is still open.

**Status: NOT allowed for planning** until the organizers confirm. Nothing in this plan depends on it. Organizer
question (for the user to post): *"For the serving track: may a patch change SGLang memory-pool defaults such as
`swa_full_tokens_ratio` (the sliding-window KV pool size, not the 2,048-token window itself), and does the judge launch
the server with its own fixed arguments that would override such defaults?"*

## 8. Needs your decision
**Decided by the user (2026-10-31):**
- Expert memory (two copies vs one): **measure first.** Per-GPU expert bytes (Marlin vs our layout) under the real 8xH200
  parallelism and the KV-cache capacity left at concurrency 1/4/16/32 go in section 7a before any decision.
- Shape/route logging: **folded into the first MoE serve check (H1).**
- Split-KV: **dropped from the sequence**; one line kept under "If time remains" in section 6.
- K1 and K2 (kernel-track checks before Nov 4: padded serving shapes, weight-packing time x60 layers): **approved.**
- End date: the track closes **Nov 19, 11:59 pm PT** (announcement, 2026-11-04). **Aim for Nov 18** (user, 2026-11-04),
  with Nov 19 as buffer.

**Decided by the user (2026-11-01):**
- **Determinism fix (fixed-order sum of squares in v9 GEMM2): not now.** The agreement metric is relative to stock's own
  run-to-run spread (below), and stock itself is not bit-deterministic.
- **H1 order:** KH1 (kernel-track check of the H1 startup/core module) must pass **before any SGLang wiring**. Target:
  KH1 done by Nov 3, Nov 4 as buffer (kernel track closes Nov 4, 11:59 pm PT).
- **Small-extend routing and the next main line (partial duplication + small-extend routing vs a large-batch prefill
  kernel on our layout): decided after S0.** The large-batch prefill kernel is the **higher-risk option**, given the
  kernel-track history: our hand-written large-M attempts lost to the library kernels (bf16 at m=128/256: wgmma split-K,
  CUTLASS 4.5 TMA GEMM 15-60% slower; moe v9 is 0.51-0.64x of Marlin on prefill MoE), and it would be a new kernel
  built and validated inside the serving window, where checks are 3/day.

**Still open:**
1. Expert memory strategy: **two full copies are out; ours only vs partial duplication is decided after S0 (stock) and H1 by the rule in 7b.**
2. Scoring formula: **partly answered (2026-11-01), see "Agreement and score" below.** Exact weights and the agreement
   threshold are still unpublished; confirm when serving opens (Nov 10).
3. **Ideas beyond this brief (not planned, not built):**
   - Route **small extends** (T ≤ ~256, e.g. short follow-up turns on a cached prefix) to moe v9, where it beats Marlin
     (wins at T ≤ ~256, NOTES row 2). Could cut TTFT on multi-turn loads.
   - **Prompt-lookup / n-gram drafting** from the request itself (allowed by the rules). Agentic coding repeats code
     heavily. Potentially larger than any kernel, but it interacts with DFlash. Needs its own study.
   - **Make the DFlash drafter itself faster** (allowed: same weights). Not profiled yet.
   - (PDL moved into the plan as H5 / section 6a at the user's request: measure first.)
   - Changing the CUDA-graph capture bs list to avoid padding at c=4/16/32 (a server_args default, which might count as a
     config change; rules need checking).

## Agreement and score (official site text, read 2026-11-01)
Source: the serving section of https://openkernelchallenge.dev (rendered from the site bundle; the `/rules` page is JS).
Quotes are exact.
- **Agreement:** "Your server's replies are compared with SGLang's token by token; they must agree about as closely as
  two runs of SGLang agree with each other."
- **Stock is not bit-deterministic:** "Two runs of stock SGLang differ slightly, because batching changes floating-point
  rounding. Yours has to agree with it nearly as well as it agrees with itself."
- **Not published:** the exact agreement metric and the threshold. The site's figure shows a token row, a "divergence from
  SGLang" measure and a stock spread band, which suggests a divergence measure judged against stock's own spread, not
  exact matching. The check re-scores 8 conversations (`check.rescore_conversations = 8`, GET /serving).
- **Score:** "We measure throughput (tokens/s per GPU) and interactivity (tokens/s per user) at each load. Your score is
  how far your curve sits above SGLang's, averaged across all loads." Figure label: "your curve over SGLang's, compared
  at SGLang's interactivity". TTFT is not named in the score; the 2x TTFT gate per load (CLAUDE.md) still applies.
- **Startup:** "Compilation time counts toward the run's time limit" (site text on the runtime). A check has a 35-minute (40-minute from 2026-11-09)
  deadline (`check.deadline_min`), so H1's build + pack + self-test (~50-60 s est.) counts against it.

## Serving rules update (official site, read 2026-11-04)
Source: the organizers' announcement and the serving section of https://openkernelchallenge.dev/rules (read from the
site bundle). Quotes are exact.
- **Announcement:** "The serving track now opens Nov 10 at 9 am PT. It still closes Nov 19 at 11:59 pm PT." ...
  "For the serving track in particular, we want to encourage code that SGLang maintainers could actually accept. We'll
  consult them on the top patches, and their judgment of whether a patch could be merged will be a factor in our choice
  of final winners." ... "the serving leaderboard will stay private until the track is over. You'll still see your own
  scores."
- **Rules, serving:** "Write your patch the way you'd write an SGLang pull request that maintainers could review and
  accept. A patch that special-cases the challenge's workload or its load levels, breaks other models or GPUs, or is too
  sprawling to review can be disqualified or asked to be cleaned up before it places."
- "Each submission uses a whole 8xH200 node for up to 90 minutes". "You get 1 submission and 3 check runs (`okc serve
  check`) a day, resetting at 00:00 UTC."
- Restrictions now include: "It can be at most 400 KB, with no added line over 400 characters" and "Submit readable source:
  no prebuilt or hand-edited binaries, and no compressed, encoded or obfuscated code, or code run from such data."
- **Terms:** "By submitting, you license what you submit under the Apache License 2.0 (SGLang's license, so the best work
  can go upstream)". Accepted at `okc login`; nothing else to file before the track.
- **Where to ask:** "There is now an unofficial #muse-open-kernel-channel in the SGLang Slack. Participants can use this to
  connect with others and ask questions to maintainers". The organizer questions (FP8 P, memory-pool defaults,
  server logs, (added 2026-11-13) "does the serving board keep the best or the latest scored run?", and
  "is tokens/s per user measured end to end including TTFT, or from the first token on?") can go there.
- **Effect on this plan:** every serving hypothesis is now also judged on reviewability. Prefer general mechanisms with
  clear guards and stock fallback, readable names, and small patches. See the H1 cleanup step in 6c.

## okc serve init on 297e54fd (run 2026-11-13, okc 0.8.3)
Run in a fresh scratch dir; it only fetched files (SGLang 297e54fd105e on local branch `my-patch`, RULES.md, flags,
empty patch.diff); nothing registered or reserved. Copies: `serving/okc_init/RULES.md`, `serving/okc_init/flags`.
- **Editable flags (judge defaults):** --tp-size 8, --ep-size 8, --moe-runner-backend marlin, --mem-fraction-static
  0.85, --speculative-algorithm DFLASH, --speculative-num-draft-tokens 8, --speculative-draft-attention-backend fa4,
  --mm-feature-transport cpu, --enable-hierarchical-cache, --hicache-size 160, --chunked-prefill-size 16384,
  --random-seed 1234.
- **Fixed ("Always set, and can't be changed"):** --model-path meta-models/Muse-Spark-Open-816B-A42B-NVFP4,
  --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2, --quantization modelopt_fp4, --context-length 131072,
  --enable-cache-report, --incremental-streaming-output, --max-running-requests 32, --cuda-graph-max-bs-decode 32.
- **Refused (422 before a run, uses nothing):** the precision / model / truncation / external-state / judge-set lists
  (full list in `okc_init/flags`).
- **New facts in RULES.md:**
  - "Your build can use at most 2 GB more GPU memory per GPU than stock, at peak. Raising `--mem-fraction-static`
    counts: each 0.01 is about 1.4 GB."
  - "A run whose server crashes does [use a run], including on a flag SGLang doesn't know. A run that fails for our
    infrastructure's reasons doesn't."
  - "A check run takes about 25 minutes at 16 users" (excluding queue).
  - Score: "At each load, your throughput (tokens/s per GPU) at stock's per-user speed on the same node, divided by
    stock's. Your score is the geometric mean over the loads, so stock scores 1.00." (geometric mean, newly stated)
  - "Your outputs must agree with stock SGLang's, and every request returns exactly the tokens it asks for."
  - Judge image pinned: lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f.
  - **Memory fraction can't usefully be raised (2026-11-13):** the 2 GB peak limit is about +0.01 of
    `--mem-fraction-static` (0.85 -> 0.86, ~1.4 GB, ~1-2% more KV). That would also eat most of the headroom our own
    patches need (H1 workspace 114.8 MiB, graph pools, any later buffers). Keep 0.85; free memory instead of asking
    for more.
  - **"stock's per-user speed" is not defined further** in RULES.md, the site or the API: RULES.md says only "At each
    load, your throughput (tokens/s per GPU) at stock's per-user speed on the same node, divided by stock's"; the site
    says "interactivity (tokens/s per user)" and "compared at SGLang's interactivity". Whether TTFT is inside
    tokens/s per user is unknown (organizer question). Forecast impact: NOTES.md "Score-definition rework".
  - RULES.md names Marlin routed experts as "the largest share of a decode step from 16 users up".
- **Answers to the three serving questions (2026-11-13):**
  1. Best vs latest scored run: not stated anywhere (rules, RULES.md, okc help, status JSON). Board rows carry a "Runs"
     count. Still an organizer question; plan as if the latest counts.
  2. Server logs: `okc serve status <job> --log` returns "the server's whole startup log (up to the first request)".
     Nothing after the first request is promised, so S0's in-run counters may not come back. If they don't, the
     deciding number for H1 is the H1 diagnostic's score vs the S0 check at 16 users (user, 2026-11-13).
  3. `swa_full_tokens_ratio`: allowed as a launch flag (see 7c); deferred until after H1 is scored.


## Maintainer answers (SGLang Slack #muse-open-kernel-channel, Justin Wang; recorded 2026-11-16)
1. **Out-of-window SWA slot freeing** (our question, Fri Nov 13): "Is that intentional ... Would turning it back on be
   safe for correctness and cache hits?" Answer (Sat Nov 14): **"Turning it back on is fine!"** -> the flag experiment
   is unblocked (serving/FLAG_EXPERIMENT.md). Muse's `False` override in `arg_groups/muse_spark_hook.py:24` may be dropped.
2. **Precision** (another participant's questions):
   - FP16 accumulation of QK^T and P.V inside attention (kernel-track rules allowed it): **no** for serving.
   - Split-K / split-KV partial sums held in BF16/FP16 before an FP32 combine: **no**. Keep FP32 where stock uses FP32.
   - exp2 computed another way (polynomial on FMA units) with max relative error <= ex2.approx for every input: **yes**.
3. **Verify width** (another participant): widening a verify step to 16 or 32 tokens when the width follows only the
   request's own match length or the drafter's scores: OK (earlier answer, quoted). Verifying only the first k < 8
   drafted tokens when the drafter's own scores for that request say the tail is unlikely to be accepted (never the
   load or workload): **yes**. Stock already does this for DSpark (ragged verify / `cutoff_verify_lens`).
4. **Judge client:** decoding is **greedy**; the client calls **/generate** (not /v1/chat/completions).
Still open: best vs latest scored run (withdraw wording suggests best), log after the first request, TTFT inside
tokens/s per user (judge JSON suggests end to end), FP8 P (treat as no; FP16 accumulation was a no).
