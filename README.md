# inference-dojo

My entry and learning log for the [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev/)
(Oct 22 – Nov 19, 2026): make Meta's Muse Spark Open (816B-parameter MoE, 42B active, NVFP4 experts) run faster on
NVIDIA H200 than stock SGLang.

The goal, in order: learn GPU kernels and LLM serving properly, then rank well. I joined five days after launch, with no
local GPU; every run went through the challenge's judge.

## Results

### Kernel track (1x H200, final board)

| Problem | What it is | Best | Final rank |
|---|---|---|---|
| `muse_moe_w4a16` | Routed MoE experts, NVFP4 weights | **1.504x** | 994 / ~1,420 |
| `muse_decode_layer` | One whole decoder layer at decode | **1.381x** | 938 / ~1,300 |
| `muse_attention_decode` | Gated attention decode over an FP8 KV cache | **1.315x** | 1,159 / ~1,380 |
| `muse_bf16_proj` | Dense BF16 projections + FP32 router | **1.210x** | 1,065 / ~1,740 |
| `muse_prefill_layer` | One whole layer at prefill | not submitted | — |

Speedups are against SGLang's own kernels at the scored shapes. Ranks fell a long way after the last submissions as the
boards kept growing; the scores didn't change.

### Serving track (8x H200, full SGLang server)

**1.046x** over stock SGLang (score = throughput at stock's per-user speed, geometric mean over 1/4/16/32 concurrent
users), 277th of 356 by score. Write-up: [PR #8](https://github.com/netwrkerror/inference-dojo/pull/8); the
organizers' copy of the entry is
[paradigmxyz/muse-spark-open-kernel-challenge#277](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/277).

## What worked

- **Warp-specialized NVFP4 MoE GEMM** (`kernels/muse_moe_w4a16`, PRs [#2](https://github.com/netwrkerror/inference-dojo/pull/2), [#6](https://github.com/netwrkerror/inference-dojo/pull/6)): one persistent CTA per SM; a producer
  thread streams losslessly repacked NVFP4 weights through a TMA bulk-copy + mbarrier shared-memory ring, consumer warps
  dequantize in registers and run `mma.sync`. Stream-K work split with a deterministic last-arriver fixup (no CTA ever
  waits on another). Beat SGLang's Marlin at every batch size, 1–256. The last gain came from a split-phase barrier wait
  that overlaps barrier latency with the dequant.
- **Split-KV (flash-decoding) attention** (`kernels/muse_attention_decode`, PRs [#1](https://github.com/netwrkerror/inference-dojo/pull/1), [#3](https://github.com/netwrkerror/inference-dojo/pull/3)): full-attention decode at batch
  16/32 split across many blocks, merged in a fixed order with a log-sum-exp combine. Sliding-window layers use a fused
  thread-block-cluster kernel that merges partial softmax states over DSMEM, replacing ~8 small launches with one.
- **Weight-streaming projections** (`kernels/muse_bf16_proj`, PR [#4](https://github.com/netwrkerror/inference-dojo/pull/4)): the FP32 router as BF16 hi + lo with FP32
  accumulation, skinny split-K for small batches, and a cluster kernel that streams weights at ~4.4 TB/s with a DSMEM
  split-K reduce.
- **Composition** (`kernels/muse_decode_layer`, PRs [#5](https://github.com/netwrkerror/inference-dojo/pull/5), [#7](https://github.com/netwrkerror/inference-dojo/pull/7)): the three kernels above swapped into SGLang's layer behind
  fixed route tables, each validated against an FP32 reference in `prepare()` with a fall-back to stock.
- **Serving: freeing out-of-window sliding-window KV slots** (`serving/swa_free`): Muse Spark had turned off an upstream
  SGLang default that frees sliding-window cache slots once they leave the 2,048-token window. Turning it back on (a
  one-line patch, approved by an SGLang maintainer) made a smaller sliding-window pool safe, and
  `--swa-full-tokens-ratio 0.25` (sized from SGLang's own worst-case formula) moved that memory to the full-attention
  pool: 1.89M → 3.15M tokens, so 32 long conversations fit on the GPU. The gain was almost all at 32 users (1.09x there).

## What didn't

- **Our MoE kernel inside the real server** (serving "H1", withdrawn at 0.844x): decode got 9–12% faster at 1–16 users,
  but prefill ran about 1.36x slower than Marlin, and first-turn prefill dominates end-to-end time in multi-turn
  workloads. Lesson: a kernel-track win roughly halves inside a real step, and the score is end-to-end, so prefill has to
  hold up too.
- **Bigger prefill chunks** (`--chunked-prefill-size 32768`): the prefill CUDA graphs are sized from the chunk, so their
  memory doubled (15.8 → 30.0 GB), the KV pool halved, and prefill wasn't faster. 16K-token chunks are already
  compute-bound.
- **Other MoE backends on Hopper:** on H200, SGLang only runs Muse's NVFP4 experts on Marlin; every other backend is
  Blackwell-only or changes precision.

## How the work was done

- One branch per problem or serving hypothesis, one commit per scored version (with job IDs and scores in the message),
  merged through PRs. Every scored kernel version is frozen as `submission_vN.py`.
- Correctness first: every route self-tests against an FP32 reference at load time and falls back to the stock path on
  failure. Routes come from fixed tables, never from timing at load time.
- [CLAUDE.md](CLAUDE.md) holds the working rules (challenge constraints, budgets, workflow) used throughout.

## Layout

```
kernels/<problem>/   submission.py (final), submission_vN.py (every scored version), baseline.py (SGLang's kernel),
                     TASK.md / AGENTS.md (challenge-provided spec)
serving/swa_free/    the serving patch, its flags and results
serving/check_patch.py  local validator for serving patches against the rules
```

Other serving branches (`feat/serving-v0523-h1`, `feat/serving-v0523-s0`, `serving`) keep the withdrawn MoE experiment,
the stock baseline, and the serving plan.

## License

Apache 2.0, see [LICENSE](LICENSE).
