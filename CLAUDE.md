# inference-dojo — Claude Code guide

## What this repo is
My entry and learning log for the **Muse Spark Open Kernel Challenge** (openkernelchallenge.dev):
make Meta's Muse Spark Open (816B MoE, 42B active) run faster on NVIDIA H200 vs stock SGLang.

**Goal order:** 1) learn GPU kernels + LLM serving deeply, 2) rank well.
Never trade understanding for score. Before writing any change, explain it first (see "How we work").

## Timeline (Pacific Time)
- **Kernel track:** now → **Nov 4, 11:59 pm PT**. No prizes, but the **top 50 on the overall kernel
  leaderboard get priority for serving nodes**.
- **Serving track:** **Nov 12, 9 am PT → Nov 19, 11:59 pm PT** (moved twice by the organizers). Target Nov 18. All prize money is here.
- Daily limits reset at **00:00 UTC** (= 5 pm PT during PDT, 4 pm PT after Nov 1).

## Daily budgets (check `okc problems` for current numbers)
- Kernel: **10 submissions + 20 checks per problem per day.** Cheap: iterate freely, but always `okc check` before submitting.
- Serving: **1 submission + 3 checks per day** (`okc serve check`). Scarce: every check must test one
  written-down hypothesis from NOTES.md. Never spend a serving check on an untested idea that a kernel check could validate.

## Environment
- Kernel track ran in the `lmsysorg/sglang:dev-muse-spark-open` image; **serving runs in `lmsysorg/sglang:v0.5.23`**. Usable: PyTorch, Triton, FlashInfer, DeepGEMM,
  TileLang, CuTe DSL, CUTLASS. **Nothing else, no network.** Don't import anything not in the image.
- Kernel problems: 1× H200 SXM (Hopper, sm_90). Serving: 8× H200 node.
- My Mac has no NVIDIA GPU. All GPU runs go through the `okc` CLI to the judge. Locally: edit, lint, reason.
- SGLang reference source: `ref/sglang-v0523` (gitignored) at **297e54fd** (v0.5.23), the serving base since 2026-11-09.
  `ref/sglang` stays at **a55ab7d5** (the kernel-track source and the old serving base) for history.
  Read the real serving baseline in `ref/sglang-v0523`; don't guess from memory.

## Repo layout
```
inference-dojo/
  CLAUDE.md          this file
  NOTES.md           lab notebook: every attempt, result, and why
  kernels/<problem>/ one folder per problem, created by `okc init <problem>`
      submission.py      working file (edit this)
      baseline.py        SGLang's kernel: what we're timed against (never edit)
      submission_vN.py   frozen copy of every version submitted for a score
  serving/           SGLang patches for the serving track (diffs + notes)
  ref/sglang-v0523/  SGLang @ 297e54fd, v0.5.23: the serving base (gitignored, read-only reference)
  ref/sglang/        SGLang @ a55ab7d5: kernel track / old serving base (gitignored, read-only reference)
```

## Problems (kernel track)
| Problem | What it is | Has weights / prepare() |
|---|---|---|
| muse_bf16_proj | Dense BF16 projections (+ FP32 router) | yes |
| muse_attention_decode | Gated attention decode over FP8 KV cache | no |
| muse_moe_w4a16 | Routed MoE experts, NVFP4 weights | yes |
| muse_decode_layer | Whole decoder layer, decode | yes |
| muse_prefill_layer | Whole prefill layer | yes |

## Kernel rules (hard constraints, check every change against these)
- Single Python file defining `kernel_fn`. Native CUDA only via `torch.utils.cpp_extension.load_inline` in the file.
- `prepare(weights)` is untimed, runs once, up to 300 s: repacking weights is allowed and encouraged.
- **CUDA-graph capturable:** no `.item()`, `.cpu()`, `torch.cuda.synchronize()`, no host sync, no allocations
  or control flow that depend on input *values*. Branching on fixed shapes/config is fine.
- **Precision is fixed:** NVFP4 stays NVFP4, BF16 stays BF16 (lossless compression OK, dequant inside kernels OK).
  Exception: FP32 router weights may run as BF16 hi + lo with FP32 accumulation.
- Activations stay BF16 wherever SGLang keeps them BF16. FP8 KV cache stays FP8.
  Exception: attention queries may be rounded to FP8 E4M3, nothing coarser.
- Attention attends to **every** key it should (full sliding window / full context). No top-k, sparse,
  block-skipping, or skipping values by attention weight.

## Serving rules (hard constraints)
- Patch SGLang at commit **297e54fd** (v0.5.23; it was a55ab7d5 until 2026-11-09); submit a diff touching **only `python/sglang/`**, only source files and JSON configs.
- Not allowed: touching `python/sglang/srt/model_loader/`, renaming files, binary changes. Max 400 KB, no added line > 400 chars.
- Write the patch like an SGLang PR maintainers could accept: their judgment of mergeability is a factor in picking winners.
  No special-casing the workload or its load levels, nothing that breaks other models/GPUs, nothing too sprawling to review.
  The serving leaderboard is private until the track ends.
  Prebuilt sgl-kernel binaries are not rebuilt.
- Same model: 8 routed experts/token, 2,048-token sliding window, every norm, same registered parameter names and shapes
  (repacking after load is OK). BF16 activations and FP8 KV cache as in stock.
- Drafter is **DFlash with its released weights**: may make it faster, never change/retrain/replace it. Other drafting may
  only use the requests themselves (prompt lookup, n-grams).
- Outputs must agree with stock SGLang about as well as stock agrees with itself. Exactly 220 output tokens per request.
- Time to first token at each load ≤ 2× stock, or that load can't raise the score.
- Workload: hidden multi-turn agentic coding conversations, concurrency 1, 4, 16, 32.

## Integrity: non-negotiable
Only real, upstreamable speedups. Top submissions are hand-read and re-run on held-out data; ranking uses medians.
Never: tamper with timing or the harness, do work outside timed calls, cache or replay outputs, lower precision,
special-case the benchmark's inputs. If a run violates this, stop and tell me so I can `okc withdraw <job>`.
When a speedup looks too good, assume a bug or a rule violation until proven otherwise.

## How we work
1. **Explain before coding.** For each change, state: is the baseline memory-bound or compute-bound at these shapes
   (do the bytes/FLOPs arithmetic), what the change does, the expected gain, and which rule it could brush against.
2. **One idea per version.** Small diffs so results are attributable.
3. **Always `okc check` before a scored submission.** Correctness first, then speed.
4. **Freeze every scored version** as `submission_vN.py` and log it in NOTES.md (score, per-shape notes, why it won or lost).
5. **Read the judge's per-shape results/profiles** before the next idea. Slow shapes tell you what to fix.
6. **Teach as you go.** After a win, explain it so I could redraw it on a whiteboard. Name the concept
   (e.g. split-K, coalescing, tensor-core MMA, TMA, persistent kernels, flash-decoding).
7. Prefer reusing kernels already in the image (SGLang/FlashInfer/DeepGEMM/CUTLASS) per shape before writing new ones.

## Git workflow
- **Never work on `main`.** `main` only receives finished, reviewed work via a PR.
- **Before writing any code, tell me the branch name** so I can create it first. Claude Code writes to whatever
  branch is checked out, so the branch must exist before edits start.
- **Branch per unit of work:**
  - Kernel track: one branch per problem, e.g. `feat/bf16-proj`, `feat/attention-decode`.
  - Serving track: one branch per hypothesis, e.g. `feat/serving-ngram-draft`.
  - Repo/docs changes: `docs/...` or `chore/...`.
- **One commit per kernel version**, using conventional commits that include the score, e.g.
  `perf(bf16-proj): v3 split-K for m<=8 (1.04x)` or `fix(attention-decode): v2 correctness on long context`.
  Update NOTES.md in the same commit.
- **Open a PR when a problem or hypothesis reaches a milestone** (new best score, or closing it out), not for every version.
  PR description: what changed and why, scores before/after, how it was verified (`okc check` / scored job ids),
  rule constraints considered, and a "What I learned" section.
- **I merge PRs myself**, with a merge commit (no squash) so each problem's history stays visible.
  Don't push to `main`, merge, rebase shared branches, or force-push.
- After a merge: `git checkout main && git pull`, delete the branch, and start the next one from fresh `main`.
- Never commit secrets: the `okc` login token, API keys, or anything under `ref/`.

## Commands
Run from the problem's folder (e.g. `kernels/muse_bf16_proj/`). `okc help <command>` shows options.

Kernels
- `okc problems`: list problems and today's remaining budget
- `okc show <problem>`: describe a problem (shapes, spec)
- `okc init <problem> [dir]`: write starter, spec and AGENTS.md
- `okc check <problem> <file>`: full test + timing, **unscored**. Always run before submit.
- `okc submit <problem> <file>`: test + timing, **scored** (goes on the board)
- `okc status <job>` / `okc jobs`: a run's result / recent runs
- `okc leaderboard [problem]`: overall board, or one problem's
- `okc withdraw <job>`: take a run off its board
- Add `--no-wait` to return immediately, `--json` for machine-readable output.

Serving (from Nov 12)
- `okc serve init [dir]`: fetch the pinned SGLang + patch rules
- `okc serve diff [dir]`: write the patch to patch.diff
- `okc serve check <patch.diff>`: one short rung, unscored (3/day)
- `okc serve submit <patch.diff>`: full 8×H200 run, scored (1/day)
- `okc serve status [job]` / `okc serve jobs` / `okc serve leaderboard`

Never write the output of `okc api token` into any file, log or commit.

## Challenge-provided files
`okc init` writes an `AGENTS.md` and a spec into each problem folder. **Read them before working on that problem.**
They are the organizers' official guidance; where they conflict with this file, the official rules win.