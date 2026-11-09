# S0: stock SGLang + logging only

Patch: `serving/s0/patch.diff` (`git -C ref/sglang-s0 diff 297e54fd105e974cdf401e5b4d20253a22c16f90 -- python/sglang`). Validate with
`python3 -I serving/check_patch.py serving/s0/patch.diff --tree ref/sglang-s0`.

Every added line starts with `[S0]`. Nothing changes scheduling, kernels, memory sizing or outputs. All code is in one
new module, `python/sglang/srt/utils/s0_log.py`; the call sites are one line each (H1 can carry them unchanged):

| call | where (297e54fd, v0.5.23, with the patch applied) | what |
|---|---|---|
| `step_begin(self, batch)` | `managers/scheduler.py:4661` (`run_batch`, just before "Run forward") | start event |
| `step_end(self)` | `managers/scheduler.py:4939` (`run_batch`, before `_maybe_report_active_ranks` and the return) | end event, lazy poll, periodic flush |
| `step_mark(0)` / `step_mark(1)` | `speculative/dflash_worker_v2.py:2813` / `:2976` | draft/verify boundaries (decode only) |
| `note_prompt(req)` | `managers/schedule_batch.py:2994` (`prepare_for_extend`, first chunk of each request) | cache counters |
| `cell_info(...)` | `mem_cache/kv_cache_configurator.py:3191` (`_resolve_memory_pool_config`) | sizer cell, once |
| `mem_stage(self, name)` x4 | `managers/scheduler.py:1138,1141,1150,1186` (`init_model_worker`) | startup memory |

## How timing works (no host sync)
`run_batch` records CUDA events (timing enabled) on the forward stream (`self.forward_stream` under overlap, else the
current stream): start at the top, two marks inside the DFlash decode path, end at the return. The scheduler thread
never waits: after each step it calls `Event.query()` on the oldest pending end event and, only if done, reads
`elapsed_time` (both events complete, so no sync). Events are pooled. Rank 0 only (`tp_rank==0 and pp_rank==0`).
A step's time is the **forward-stream span** from its start event to its end event. When the stream is saturated this
is GPU time. If the CPU launches slower than the GPU runs (eager prefill), the span includes launch gaps: it is the
time that step occupies the stream. Idle time between steps is not counted in any span. No event is recorded during
CUDA-graph capture (`run_batch` is not called there), and graph replays are untouched.

Kinds: **prefill** = `forward_mode.is_extend() or batch.is_extend_in_batch` (the same test the DFlash worker uses to
take its prefill path, `dflash_worker_v2.py:2345`; mixed rounds are counted as prefill). **decode** = everything else (a DFlash round:
drafter block, target verify, accept, draft-KV append).

## Runtime lines (every ~10 s while the server is busy; nothing while idle)
```
[S0] split win_s=10.0 pf_n= pf_reqs= pf_new_tok= pf_prefix_tok= pf_ms= dc_n= dc_bs_sum= dc_bs_max= dc_ctx_tok= dc_ms= dc_draft_ms= dc_verify_ms= pend= drop=
[S0] cache win_s= reqs= prompt_tok= cached_tok= dev= host= stor= cum_reqs= cum_prompt_tok= cum_cached_tok=
```
`split` fields (window = time since the previous `split` line; only steps whose end event completed in the window):
- `pf_n` prefill/extend steps; `pf_reqs` sum of batch sizes; `pf_new_tok` tokens actually computed (`extend_num_tokens`);
  `pf_prefix_tok` prefix tokens reused in those steps (sum of `prefix_lens`; a chunked request counts its prefix again
  each chunk); `pf_ms` summed stream span.
- `dc_n` decode (verify) rounds; `dc_bs_sum` sum of batch sizes (mean batch = `dc_bs_sum/dc_n`); `dc_bs_max`; `dc_ctx_tok`
  sum of `seq_lens_sum` at launch (approximate context length, host value); `dc_ms` summed span.
- `dc_verify_ms` = mark0 to mark1: target verify forward plus accept (`dflash_worker_v2.py:2813` to `:2976`, includes the
  verify-logit adjustments and sampling-mask capture). `dc_draft_ms` = `dc_ms - dc_verify_ms`: draft-block prep, the
  drafter forward and its sampling (before mark0) plus the draft-KV append (after mark1). Both are 0 if marks are
  missing. Verify has no separate "drafter steps" in this worker; the drafter runs inside the same round.
- `pend` events still waiting; `drop` steps discarded because more than 8192 were pending (should stay 0).

`cache` fields (only emitted if a request started in the window; `prepare_for_extend` runs on every rank, rank 0 prints):
`reqs` requests whose first extend chunk ran; `prompt_tok` their prompt lengths (`len(origin_input_ids)`); `cached_tok`
their cached prefix (`req.cached_tokens` at first chunk: radix hit plus any HiCache host/storage hit); `dev/host/stor`
the tier split (`split_cached_prefix_by_tier`). This equals the per-request `cached_tokens` that `--enable-cache-report`
puts in `usage.prompt_tokens_details` (`entrypoints/openai/usage_processor.py:41`), summed over requests. A retracted
and restarted request is not recounted (`retracted_stain` guard, `schedule_batch.py:2967`, plus the `_cache_breakdown_computed` flag, `:2979`).

## Startup lines (rank 0 and tp_rank 7)
```
[S0] mem stage=<weights|kv_pool|graphs|post_capture> rank= free_gb= total_gb= d_free_gb= alloc_gb= reserved_gb= ...
[S0] cell sizer= avail_gb= cell_B= full_per_tok_per_layer_B= swa_per_tok_per_layer_B= full_layers= swa_layers= draft_cell_B= fused_full_entry_B= swa_ratio= max_total_tokens= full_tokens= swa_tokens=
```
`free_gb/total_gb` = `torch.cuda.mem_get_info` (what the GPU really has free); `d_free_gb` = change since the previous
stage (negative = memory taken). Stages: `weights` after target + draft are loaded; `kv_pool` after `init_memory_pools`;
`graphs` after all CUDA-graph capture; `post_capture` after the post-capture KV resize.
- `weights` adds `target_param_gb`, `draft_param_gb` (parameters + buffers by unique storage; the draft's tensors shared
  with the target are not counted twice).
- `kv_pool` and `post_capture` add: `max_total_tokens`, `full_tokens`, `swa_tokens`, `swa_ratio_cfg` (the
  `--swa-full-tokens-ratio` value), `swa_ratio_explicit`, `swa_ratio_eff` (= swa/full tokens actually allocated), `pool`
  (class), `target_kv_gb`, `target_kv_B_per_tok`, and per draft pool `draft_kv_gb`, `draft_kv_B_per_tok`
  (or `shared_with_target` / 0 if the draft KV is fused into the target entry; then use `draft_cell_B` / `fused_full_entry_B`
  from the `cell` line). At `kv_pool` with post-capture sizing active these are the provisional pre-capture numbers
  (virtual-address-backed); the `post_capture` ones are final. The sizer in effect shows in `cell sizer=`
  (`HybridSWAPoolConfigurator`, or `SWARequestCapPoolConfigurator` if `max_running_requests` is set and radix cache is
  disabled; here radix is on, so Hybrid is expected).
- `cell` is logged once, before the pre-capture sizing: `cell_B` is the sizer's bytes per `max_total_num_tokens` token
  (full + `ratio` x swa + draft).

SGLang's own startup lines, kept as they are, give the same facts and cross-check ours: `Load weight end ... mem usage`
(`model_runner.py:1373`, one per runner so the draft shows separately), `Capture ... CUDA graph begin/end ... mem usage`
(`model_executor/model_runner_components/cuda_graph_setup.py:685-698, 759-791`), `Use sliding window memory pool. full_layer_tokens, swa_layer_tokens`
(`model_executor/pool_configurator.py:889`), `Memory pool end` (`mem_cache/kv_cache_configurator.py:500`), `Post-capture KV sizing: ...`
(`model_executor/model_runner_components/kv_pool_runtime.py:175-210`).

## Computing the 7b inputs from the log
Split the log by wall-clock into the rungs (the harness logs when each concurrency starts; or use the c=16 check alone).
- **Prefill share per rung**, over the `split` lines in the rung's interval:
  `prefill_share_of_gpu = sum(pf_ms) / (sum(pf_ms) + sum(dc_ms))`;
  `prefill_share_of_wall = sum(pf_ms) / (1000 * sum(win_s))`; `idle_share = 1 - (sum(pf_ms)+sum(dc_ms)) / (1000*sum(win_s))`.
  Within decode: `verify_share = sum(dc_verify_ms)/sum(dc_ms)`. Mean decode batch = `sum(dc_bs_sum)/sum(dc_n)`.
  Edge windows straddle rung boundaries (up to 10 s of error each); use windows fully inside the rung.
- **Prefix-cache hit rate per rung**: `sum(cached_tok) / sum(prompt_tok)` over `cache` lines in the interval (or
  the difference of `cum_*` at the interval ends). Host-tier share = `sum(host)/sum(cached_tok)`. Compute-saved view:
  `1 - sum(pf_new_tok)/sum(prompt_tok)` is roughly the same number when no chunking recompute occurs.
- **Memory unknowns** (from `mem` / `cell` lines):
  - CUDA-graph memory: `-d_free_gb` at `stage=graphs` (rank 0), cross-checked with the sum of SGLang's `Capture ... end mem usage`.
  - Drafter weights: `draft_param_gb`; drafter KV bytes/token: `draft_kv_B_per_tok` (`post_capture`) or `draft_cell_B` (`cell`).
  - `swa_full_tokens_ratio` in effect: `swa_ratio_eff` (and `swa_ratio_cfg`).
  - Pool: `max_total_tokens`, `full_tokens`, `swa_tokens`, `target_kv_gb`; bytes per token ("cell"): `cell_B`
    (target + ratio x swa + draft, per full token) and `target_kv_B_per_tok`.
  - GPU free/total after weights / KV pool / graphs / post-capture: the four `mem` lines.
  - Feed the 7b formula: `KV_pool_S0 = target_kv_gb + sum(draft_kv_gb)` at `post_capture`; `cell_bytes_S0 = cell_B`.

## Limits and caveats
- Accept length is not logged (it lives in a GPU tensor; reading it would sync). SGLang's own decode log prints it.
- Spans are stream spans, not kernel-exact GPU busy time (see above); the prefill/decode ratio is reliable, absolute
  ms less so when prefill is launch-bound.
- The last partial window before shutdown (<10 s) is not flushed; the logging only flushes from `run_batch`.
- `mem` numbers come from rank 0 and rank 7 only; EP8 ranks are symmetric to first order.
- If startup-weight-load overlap is enabled (not in the judge's args), `weights` can run before real weights commit.

## Changes at 297e54fd vs the a55ab7d5 version
- Hook points re-found by hand (no mapping doc existed when written); same predicate, same semantics. The pool configurators
  now live in `model_executor/pool_configurator.py` (`HybridSWAPoolConfigurator:656`, `SWARequestCapPoolConfigurator:971`,
  `create_memory_pool_configurator:1715`); `cell_info` reads the same private attribute names (`_cell_size`, `_full_per_token`,
  `_swa_per_token`, `_draft_cell_size`, `_fused_full_entry`, `_swa_full_tokens_ratio`), all still present at `:239-798`.
- New at this base: the DFlash draft KV can be a unified/fused pool (`mem_cache/unified_draft_pool.py`); its
  `get_kv_size_bytes()` returns 0 (`:106`, `:241`) because the bytes are fused into the target entry. Then `draft_kv_gb` reads 0
  and the draft cost is `draft_cell_B` / `fused_full_entry_B` on the `cell` line (as already noted above).
- `forward_stream` is read with `getattr`, so a missing attribute cannot silently disable the `split` lines.
- Launch flags that are new for the judge (`--speculative-draft-attention-backend fa4`, `--mm-feature-transport cpu`,
  `--hicache-size 160`) need no hook; HiCache host/storage hits already flow through `req.cached_tokens_host/_storage`.
- Not verified here (no GPU): runtime behaviour. Checked: py_compile of all five files and the validator.
