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
