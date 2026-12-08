# Kimi-K3.1 wide monokernel: DSA layers hand-off (report and open items)

Status as of 8 Dec 2026. Node: Crusoe reservation 394337 (MI355X, gfx950, TP8). Image:
`lmsysorg/sglang-rocm:v1.0.0-rocm724-mi35x-20261201`. Model `moonshotai/Kimi-K3.1-Pro`, DFlash speculative decoding (6 draft tokens).

## Branches

| Repo | Branch | Contents |
|---|---|---|
| `katariinamahkonen/sglang` | `k31-dsa-pre-vup-hook` (this branch) | SGLang-side hook (`forward_pre_vup`) and this report |
| `katariinamahkonen/sgl-amd-mono` | `k31-dsa-wide-handoff` | The monokernel code (`sgl_amd_mono/kimi_k31/`), the P/Q layer bench, and the serving harness with its results under `test/e2e/kimi_k31_dsa_wide/` |

The SGLang hook is inert unless something calls `forward_pre_vup`, so it does not change non-wide serving.

## What it does

The wide monokernel step (`kda_layer`, 256 CTAs x 512 threads) used to cover only the KDA layers. Now it also covers the 24 DSA layers, so one run covers layers 1..92 (68 KDA + 24 DSA, 116 launches per step).

A DSA layer runs in three parts:

1. **P launch** (`kda_layer(dsa_pre=True)`): the previous layer's tail, the seam, stage-1 stacked projections (`qkv_a | g_proj | indexer wk | indexer weights`), q/kv RMSNorm, and stage 2 (`q_b | indexer wq_b`). It writes its outputs into an arena.
2. **SGLang attention** between P and Q, through `_dsa_attention` in `wide.py`. It calls `KimiK3MLAAttention.forward_pre_vup` (this branch), which returns the sparse MLA output in latent space `[rows, 12, 512]`, before W_UV. The indexer's q/k/w come from P's outputs.
3. **Q launch** (`kda_layer(post_only=True, vup=True)`): V up-projection (with `w_vc` as `[1536, 512]`), output gate from the arena, o_proj, residual stream, MLP seam, MoE front, routing, routed experts, and shared down.

Per-kind scratch and counters (K, P, Q are separate) are needed. A shared scratch corrupted Q's front accumulators earlier.

## Serving results (same reservation, same image, bench as `bench_spec.py`)

User decode tok/s is the mean of two passes at temperature 1.0. ITL is the mean inter-token latency.

| Concurrency | Wide baseline (KDA only) | Wide + DSA | Change | ITL baseline → DSA |
|---|---|---|---|---|
| c1 | 250.4 | 251.6 | +0.5% (within noise) | 4.03 → 4.02 ms |
| c2 | 181.5 | 195.9 | +7.9% | 5.55 → 5.14 ms (-7%) |
| c4 | 153.7 | 164.0 | +6.7% | 6.55 → 6.16 ms (-6%) |

Acceptance length on the DSA run: 3.17–3.29 (baseline ~3.1–3.2 from earlier runs). A broken attention path would usually show up as lower acceptance, so this is encouraging but not proof.

Raw files: `test/e2e/kimi_k31_dsa_wide/results/` on `k31-dsa-wide-handoff`.

## Correctness so far

- The greedy smoke test (3 prompts, temperature 0, 200 tokens) gives coherent text on both the DSA arm and the `off` arm (DSA disabled, KDA-only wide).
- Prompt 1 (why the sky is blue): byte-identical between arms.
- Prompt 2 (Fibonacci) and prompt 3 (planets): identical for the first 89–156 characters of the reasoning, then they take different but fluent paths. Every response was cut at 200 tokens inside the reasoning, so **final answers were never compared**. This check is inconclusive; it is not evidence of a bug and not evidence of correctness.
- The P/Q kernels were checked earlier with `layer_bench.py` against a stand-in attention output. The real P → SGLang attention → Q path has not been checked numerically against SGLang's reference.

## Fixes made in this round (worth knowing for any future work on this path)

1. **RMSNorm epsilon.** The model's `rms_norm_eps` is `1e-5`. P's kernel had `1e-6` hard-coded for the q/kv norms. It now takes `qk_eps` from the layer.
2. **Wave tiling for P's GEMMs.** With 64-column tiles (required so the stage-1 cuts are tile boundaries) and 8 waves, each wave's tile must be a multiple of 16 in both dimensions. P's in-proj and o_proj now use a 2 x 4 wave layout with `bm` a multiple of 32. The CPU precheck checks this.
3. **SGLang's `_hip` move.** SGLang now keeps the MoE tail and next-read state on `KimiK3MoE._hip` (sgl-project/sglang#51369). The repo's `wide.py` predated this and read those names from `moe` directly. It now reads `_defer_routed_cast_eligible`, `_forward_shared_casting_routed`, `next_attn_read`, `_fused_latent_tail_eligible`, `_column_tail_and_next_read`, `_column_split_tail` and `forward_routed_a8w4` from `moe._hip`, matching the working baseline overlay. This also fixed the KDA-only path.
4. **Column tail row cap.** `_column_exit` uses `next_attn_read.max_tokens`, as the baseline does. The earlier `SGLANG_ROCM_K3_COLUMN_TAIL_MAX_TOKENS` env name does not exist in this image. The DSA run never evaluated that line (its last layer had no next read), but the `off` arm did, so the final code should get one more full DSA run.

## How to run

The harness is in `test/e2e/kimi_k31_dsa_wide/` on the `k31-dsa-wide-handoff` branch.

- `run.sh`: starts the server container, runs `smoke.py`, runs `bench_spec.py` (c1/c2/c4, 2 passes), then `accept_len.py`. Set `STAGES=dsa` (default) or `STAGES=off`, `SKIP_BENCH=1` to skip the bench, `PROFILE=1` for profiles.
- `run_server.sh`: arm `dsa` uses the DSA path; arm `off` sets `SGLANG_AMD_MONO_K31_WIDE_DSA=0`. It copies the two patched SGLang files from `sglang_overlay/` into the image after comparing them with `sglang_orig/`.
- `precheck.sh`: checks the SGLang files against the image, the overlay import, the attribute names, and a CPU-only build of K/P/Q for every bucket, plus the wave-tile rule.
- Staging expected in the run directory: `overlay_dsa/` (a copy of `sgl_amd_mono/` from the handoff branch), `sglang_overlay/` (the patched SGLang files from this branch), and `sglang_orig/` (the image's original two files).
- Containers set `HSA_COREDUMP_PATTERN=/dev/null`, so GPU core dumps do not land in `/home`.
- A full start takes about 25 minutes (weight load ~1.5 min, compile of 6 buckets x K/P/Q, then CUDA graph capture).

## What should still be done (in order)

1. **Make the correctness check decisive.** Compare the `dsa` and `off` arms on fixed prompts using top-5 logprobs for the first ~32 generated tokens and prefill logits. Also raise `max_tokens` in `smoke.py` (~1024) so final answers are compared.
2. **Check P → attention → Q numerically** on real activations against SGLang's own reference path, not the stand-in attention used in `layer_bench.py`.
3. **Re-run the final code end to end** (the `dsa` and `off` arms with bench) on a fresh allocation. Confirm there is no `wide backbone raised` line, and record the acceptance length and bench.
4. **Find out where the remaining time goes.** c1 shows no gain. Profile the DSA segment (`PROFILE=1`) and look at the P and Q launch cost per DSA layer, the SGLang attention call, and the 116 launches per step. The earlier Dec 4 test showed no c4 cycle-time gain from the post-half work, so the kernel-level savings have only partly shown up in serving.
5. **Reduce warmup time.** About 25 minutes is spent compiling 6 buckets x K/P/Q and capturing CUDA graphs. Caching compiled kernels would make iteration faster.
6. **Baseline profiling hang.** The `start_profile` step hung in an earlier baseline run. It is still unexplained.
7. **Check other files for the same `_hip` lag.** The `_hip` fix was found in `wide.py` only. Look for similar direct reads in `spec.py` and the gfx950 modules before relying on them.
8. **Housekeeping on the cluster.** Remove the staging directories and temporary copies (`~/20261208-hook`, `~/20261208-wide-baseline`, `~/k31fetch.sh`, `~/k31stop.sh`, the `~/launch-*.txt` files, and the `/tmp` staging copies on the local side). A local notes file (`clusters/Crusoe_usage.md`) contains plaintext credentials. Do not copy them anywhere, and rotate them.

## Caveats

- The `off` arm is the same overlay with DSA disabled, so it is a KDA-only wide run, not SGLang's native path. Its bench was not re-measured in this session (the serving bench for the baseline comes from an earlier run on the same image).
- Bench numbers are from one reservation, two passes per concurrency, at temperature 1.0 with `max_tokens` 1024. Most responses hit the cap, so the numbers reflect steady-state decode.
