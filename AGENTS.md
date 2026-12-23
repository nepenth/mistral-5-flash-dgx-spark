# AGENTS.md — Coding Agent Guide for `mistral-5-flash-dgx-spark`

This repository documents and packages our **Hyperflare TP2 RoCEv2** serving recipe for **Mistral 5 Flash Pruned (`TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`, rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`)** with **unmodified BF16 Pixtral Vision** on **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** clusters connected over dual-rail 200GbE ConnectX-7 RoCEv2.

## Quick Orientation

- **Primary Model:** `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (dead-neuron width-pruned MXFP4 routed experts + MXFP8 dense/attention + BF16 GDP/latent/Pixtral ViT, 1M context, depth-5 MTP, lossless NVFP4 draft head, lossless BF12 `lm_head`).
- **Qualification Label (REQUIRED):** Always label 2× GB10 NemoChonk TP2 benchmarks, configs, and PR validation notes **`SM121 / RoCE TP2 unqualified`**.
- **Zero External Comparisons:** Keep this repository standalone. Do not add comparative tables, claims, or references to other community recipes or inference engines.
- **Keep Vision Full BF16:** Do not quantize the Pixtral 30-layer vision encoder; it occupies only ~1.6 GiB/node (`~0.8 GiB/rank` max savings is not worth vision precision loss).

## Core Serving Invariants (Flash V3.3 Champion)

1. **Lossless Memory Stack (`98,812.49 MiB` retained rank 0, `46` graphs):**
   - Lossless `csf_32x2_v1` MXFP4 routed-expert block-scale compression (`flashinfer#699` + `hyperflare-recipes#638`, **`-4.61 GiB/rank`**).
   - Lossless BF12 + CSR `lm_head`, lossless NVFP4 `draft_head`, FP8 MTP KV cache (`--mtp-kv-cache fp8`), TP2 column-sharded embeddings (`hyperflare-recipes#619`).
   - `CUDA_DEVICE_MAX_CONNECTIONS=32`, no `--prefix-cache-disk` (`NVIDIA/hyperflare-inference#740`), fresh exports without `--reuse-weights`.
2. **Speed & Tail-Latency Stack:**
   - `csf_inline_phase2=True` for 128-aligned ungated `clamped_relu2` (`flashinfer#703`, **`-1.8%` to `-6.1%`** SM121 MoE latency, `cos=0.9999996` at `M=1024/4096`). Full Phase-1 `csf_inline_scales=True` stays disabled on ungated `clamped_relu2` (`tile_n == 64` divergence).
   - `--mixed-prefill` (`hyperflare-recipes#610`) + **`--scheduler-policy balanced`**: `balanced` prices output cadence so `kind="mixed"` launches jump **`50×`** (`2 → 100`) during 75k concurrent prefills, slashing `mixed_itl` `max` by **`-30.0%`** vs V3.2.
   - Native async `grammar_delivery` + `NVIDIA/hyperflare-inference#1223` + `#880` (`8e5adac`).
3. **Memory & Concurrency Budget:**
   - Boot at **`--memory-limit -3G --kv-cache-limit 3145728`** (`3.0M` hot KV tokens = `12.7 GiB/GPU`) to retain full **`max_concurrency: 4`** with **`3.0–3.9 GiB/node`** `MemAvailable`, `Swap: 0B`, and `0` Xids.
   - Higher limits (e.g., `3.25M`) auto-throttle `max_concurrency` `4 → 2` in `model.rs:2565` due to rank 1 cache-budget headroom.
4. **Startup Ordering:** Always start `flare-rank1.service` (NO core ref argument) before `flare-cluster.service` (`--tensor-parallel 2`). Use standard FHS paths (`/opt/flare`, `/var/cache/flare-flash-pruned`, `/var/lib/flare`) under a dedicated `nologin` `flare` user.

## Public Repo Hygiene (MANDATORY)

- Never commit personal names, local usernames, private domains, hardcoded `/home/<real-user>` paths, internal hostnames, public IPs, approval keys, or real link-local IPv6 GIDs. Use `<user>`, `<WORKER_HOST>`, `<EXPORT_TAG>`, `<APPROVAL_KEY>`, and RFC-1918 lab subnets (`192.168.100.x`).
- Always run before committing:
  ```bash
  ./scripts/check-privacy.sh --all
  ```
- Configure repo-local git identity (`nepenth` / `16943149+nepenth@users.noreply.github.com`).
