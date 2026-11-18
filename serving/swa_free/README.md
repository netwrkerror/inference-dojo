# swa_free: turn out-of-window SWA slot freeing back on (Muse Spark)

**Change:** drop `(envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False)` from `MUSE_SPARK_ENV_DEFAULTS` in
`python/sglang/srt/arg_groups/muse_spark_hook.py`, so Muse uses the upstream default (`True`, `environ.py:728`).
Base: SGLang v0.5.23 @ 297e54fd. Stock otherwise (no H1, no logging), stock launch flags.

**Why:** with freeing off, a running request keeps a sliding-window KV slot for every token it has seen; a long first
turn prefilled in 16K chunks holds all of them. With it on, slots older than the 2,048-token window are released at each
`cache_unfinished_req` (`mem_cache/unified_radix_cache.py:1211-1220, 1363-1365`, `unified_cache/components/swa.py:1061-1068`),
while the radix tree keeps one window of live SWA at each cached prefix, so later turns still hit. The SWA pool is 0.8x
the full pool (1,511,233 vs 1,889,042 tokens in S0), so without freeing it is likely the first pool to fill.

**Allowed:** maintainer (Justin Wang, SGLang Slack, 2026-11-14): "Turning it back on is fine!" Same model, precision,
window and outputs; only which free slots are reusable changes.

**Expected:** gain unquantified (pool occupancy never measured); most plausible at 16/32 users, ~neutral at 1/4.
**Verify in the startup log:** the "MuseSparkForConditionalGeneration environment defaults:" line must no longer list
`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`.

patch.diff: 532 bytes, md5 388a055b521987de4bbcc2cdbfc9cc9e; `git apply --check` on 297e54fd OK; check_patch.py OK.

## Launch flag: `--swa-full-tokens-ratio 0.25`
Freeing on is what makes a smaller SWA pool safe. SGLang's own worst-case formula (`compute_swa_request_cap` +
`_resolve_swa_prefix_tails`, `model_executor/pool_configurator.py`) bounds the live SWA slots from server settings alone
(window 2,048, 32 running requests, 8 draft tokens, 16,384-token chunks): about 394K tokens. At 0.25 the SWA pool is
788K tokens (2x that bound) and the bytes it gives up go to the full-attention pool, so full tokens rise from 1.89M to
3.15M in the same memory (+0.0 GB over stock). Same window, same layers read, so outputs are unchanged.

## Results (scored, 8xH200)
| Run | Job | Change | Score | c1 / c4 / c16 / c32 |
|---|---|---|---|---|
| S0 | e8845bb7f401493f | stock + logging | 1.005x | 1.012 / 1.003 / 1.003 / 1.002 |
| 1 | eb7599319fc74baa | freeing on | 1.030x | 1.046 / 1.015 / 1.028 / 1.030 |
| 2 | 56cd21e69a3c4643 | freeing on + `--swa-full-tokens-ratio 0.25` | 1.042x | 1.005 / 1.037 / 1.036 / 1.091 |
| 3 | 858a7e4a12244bcc | freeing on + `--swa-full-tokens-ratio 0.15` | **1.046x** | 1.019 / 1.045 / 1.031 / 1.089 |

Run 3 is the same as run 2 within noise (every load moves under 2%). At 0.25, 32 conversations already fit the full
pool, so 0.15's extra full tokens (3.83M, SWA 575K = 1.46x the bound) bought nothing measurable. Either ratio is safe.
A check with `--chunked-prefill-size 32768` (c6d1af8e4f9f47ea) doubled prefill CUDA-graph memory (15.8 -> 30.0 GB),
went +3.1 GB over stock, halved the full pool to 1.56M tokens and was not faster, so it was not submitted.

Run 2: cache hit 92% at every load (as stock), TTFT 0.91-0.96x of stock on first turns, agreement passed. Startup log:
`full_layer_tokens=3152375, swa_layer_tokens=788093`. The gain is at 32 users, where later-turn TTFT p90 fell from
3.31 s to 0.94 s: 32 conversations of ~86K tokens (~2.75M) now fit the full pool on the GPU. c1's drop vs run 1 is
inside its 9.5% run-to-run spread.
