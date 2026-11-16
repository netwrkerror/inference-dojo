# Flag experiment draft: `--swa-full-tokens-ratio` (drafted 2026-11-13, nothing run)

Status: **UNBLOCKED (2026-11-16): maintainer (Justin Wang, Slack, Nov 14) says turning freeing back on "is fine".** Runs still need the user's go. H1 is withdrawn, so version (a) now goes on stock (no H1); the measured layout in section 2 is from S0 = stock, so its numbers hold.
Previous status: ON HOLD (user, 2026-11-13) pending that answer.
working (cache hit ~92%), so turning it on could raise TTFT. Nothing runs until the maintainers answer (user is asking
in the SGLang Slack). Version (b) is dropped: not worth a scored day for ~25% of the prefill loss.
Paths are under `ref/sglang-v0523/python/sglang/srt/`. Measured numbers come from the S0 scored run e8845bb7f401493f (rank 0 startup log).

## 1. What the flag changes
- The flag sets the size of the sliding-window KV pool as a fraction of the full-attention KV pool:
  `swa_tokens = full_tokens x ratio` (`model_executor/pool_configurator.py:843,881`).
  - The default is 0.8 (`arg_groups/fields/schedule.py:150-162`). Muse has no override.
  - DeepSeek-V4 and Inkling override it to 0.1 (`arg_groups/model_overrides/deepseek_v4.py:48`, `inkling.py:42`).
- It doesn't change the 2,048-token window or what any layer reads, so precision and agreement are unaffected.
- KV sizing runs after graph capture and hands the pool all the memory left over. So a smaller SWA pool has two possible effects:
  - With no other change, the freed bytes go to more full-attention tokens. That is version (a).
  - If something else claims the bytes before sizing, such as Marlin copies, they go there instead. That is version (b).

## 2. Measured layout (S0)
- **Full pool:** 1,889,042 tokens x 4,096 B (16 layers x 256 B) = 7.21 GiB.
- **SWA pool:** 1,511,233 tokens x 11,905 B (46 layers, measured: (13,620 - 4,096) / 0.8) = 16.76 GiB.
- **Target KV:** 23.96 GiB in total, at 13,620 B per full token, which matches the log.
- **Drafter KV:** 4.51 GiB of BF16 at 2,564 B per full token. It doesn't depend on the ratio.
- **Free after sizing:** 20.68 GB, which is the 0.15 headroom.

## 3. Blocker: Muse turns off freeing of out-of-window SWA slots
- `arg_groups/muse_spark_hook.py:24` sets `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=False`.
  - The upstream default is True (`environ.py:728`).
  - The commit that added it, d33dd0566a "Add muse spark runtime (3/5)", gives no reason.
- **With freeing off,** a running request keeps an SWA slot for every new token of its turn until it finishes.
  - A first-turn prompt of 80K tokens therefore holds 80K SWA slots.
  - At 32 users, about 32 x 80K = 2.5M slots would be needed, against 1.51M today. The SWA pool may already be what limits how many first turns can start at once (first-turn TTFT p90 is 184 s at 32 users). S0's per-step counters didn't come back, so this is unconfirmed.
- **Consequence:** a lower ratio on its own has no general bound and could break the 2x TTFT limit. A general bound exists only with freeing on.
- **So the experiment is two coupled changes:**
  1. A one-line patch dropping Muse's `False` override, which brings back the upstream default.
  2. The ratio flag.

  They can't be separated safely, so "one idea per run" would mean freeing on first and then the ratio. That costs two scored days.

## 4. The value: 0.25, derived from SGLang's own worst-case formula
- SGLang already computes the most SWA slots the scheduler can hold live (`compute_swa_request_cap`, `model_executor/pool_configurator.py:924-966`). It also adds room for cached prefix tails (`_resolve_swa_prefix_tails`, :1309-1351: 4 x max_running_requests tails of one window plus one page each).
- Upstream uses this formula to size the DeepSeek-V4 SWA pool. Its only inputs are server configuration (window, max running requests, draft tokens, chunked-prefill size, page size). It uses nothing from the workload: no conversation lengths, no load levels.
- With the judge's configuration:
  - **Per request:** window 2,048 + eviction interval 128 x 8 draft tokens + page 1 = 3,073, plus about 16 for decode allocation, ≈ 3,089.
  - **Live cap:** 32 x 3,089 + 2 chunks in flight x 16,384 + 1 ≈ 131.6K tokens.
  - **Prefix tails:** 4 x 32 x (2,048 + 1) ≈ 262.3K tokens.
  - **Required:** ≈ 393.9K SWA tokens, which is 0.209 of today's 1,889,042 full tokens.
- **Proposed value: 0.25**, which gives 472K SWA tokens, 20% above the formula.
  - 0.1, the DeepSeek-V4/Inkling value, would give 189K. That is below this configuration's worst case, so it's rejected.
  - The upstreamable form would be a Muse override in `arg_groups/model_overrides/`, following the Inkling pattern, together with freeing on. As a flag it's the same value.

## 5. Version (a): on top of H1, if H1 wins
- **Changes:** H1, plus freeing on (patch), plus `--swa-full-tokens-ratio 0.25`.
- **Memory:** nothing is freed for other uses. The pool's cell shrinks from 16,184 B to 4,096 + 0.25 x 11,905 + 2,564 = 9,636 B per full token, so full tokens grow from 1.889M to about 3.17M (+68%) in the same 28.47 GiB. Total GPU use doesn't change, so it stays within 2 GB of stock.
- **Expected gain:** unquantified, probably small at 1 to 16 users.
  - Cache hit is already at the judge's expected 92%, so more full tokens only turn some HiCache host hits into device hits.
  - The possible upside is at 32 users: if the SWA pool is what holds back first turns there, freeing on could cut first-turn TTFT and lift throughput.
- **Risks:**
  - We don't know why Muse turned freeing off. It could be a bug or a performance problem.
  - A flag SGLang rejects would crash the server and use the run. `--swa-full-tokens-ratio` is a known flag, so that risk is low.

## 6. Version (b): H1 with partial duplication, if H1 loses on prefill
- **Changes:** H1, plus freeing on, plus `--swa-full-tokens-ratio 0.25`, with full tokens held at today's 1,889,042. The freed SWA bytes pay for Marlin copies, which prefill uses on N layers.
- **Memory freed:** (1,511,233 - 472,261) x 11,905 B = **11.52 GiB per GPU**.
- **Layers it pays for:** each layer's Marlin copy takes 864 MiB (0.844 GiB, PLAN 7a), so **N = 13 layers**, with 0.55 GiB left over.
  - At ratio 0.5: 6.28 GiB, N = 7.
  - At the formula's minimum of 0.21: about 12.3 GiB, N = 14, with no margin.
- **2 GB peak limit:** the copies come out of the KV pool, and the pool still fills to the same memory fraction, so total GPU use matches stock.
  - Loading peaks before the pool exists, with about 49 GB free after graph capture, so the extra Marlin repack temporaries for N layers fit.
  - The judge says "at peak" but not how it measures. S0 showed +0.0 GB.
- **Prefill effect:** if H1's prefill slowdown is about 1.4x, moving 13 of 60 layers back to Marlin brings it to about 1 + 0.4 x 47/60 = 1.31x. It recovers about a quarter of the prefill loss, not all of it. Fully duplicating all 60 layers would need 50.6 GiB, which isn't possible.
- **New code needed:** about 50 lines, outside H1's brief.
  - A per-layer route in H1 for the duplicated layers: Marlin when M is at or above a fixed threshold, our kernel below it. The table is fixed, with no timing-based routing.
  - The repack skip limited to the layers we own alone.
  - The natives kept until Marlin repacks the duplicated layers.

## 7. Needs your decision (nothing built or run)
1. Freeing on is a prerequisite for any ratio change, and Muse's reason for turning it off is unknown. Either accept the risk, or ask the organizers or maintainers first.
2. Whether to spend one scored day on freeing on alone before adding the ratio, for attributable results, or to run both together.
3. Version (b)'s new routing code (section 6) would need its own brief before it's built.
4. Another option, not drafted: pay for Marlin copies from full tokens at the current ratio (66.5K full tokens per layer, 3.5% of the pool). This is only sensible if we learn the full pool isn't full at 32 users, which S0 didn't tell us.
