# AGENTS.md — Coding Agent Guide for `mistral-5-flash-dgx-spark`

This repository documents and packages our **Hyperflare TP2 RoCEv2** serving recipe for **Mistral 5 Flash Pruned (`TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`, rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`)** with **unmodified BF16 Pixtral Vision** on **2× NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121)** clusters connected over dual-rail 200GbE ConnectX-7 RoCEv2.

## Quick Orientation

- **Primary Model:** `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (dead-neuron width-pruned MXFP4 routed experts + MXFP8 dense/attention + BF16 GDP/latent/Pixtral ViT, 1M context, depth-5 MTP, lossless NVFP4 draft head, lossless BF12 `lm_head`).
- **Target Platform Note:** 2× GB10 SM121 over dual-rail RoCEv2 TP2 is a community-validated setup (upstream Hyperflare targets SM120 PCIe). Only add upstream's `unqualified` tag inside upstream Hyperflare PRs if reviewers expect it.
- **Zero External Comparisons:** Keep this repository standalone. Do not add comparative tables, claims, or references to other community recipes or inference engines.
- **Keep Vision Full BF16:** Do not quantize the Pixtral 30-layer vision encoder; it occupies only ~1.6 GiB/node (`~0.8 GiB/rank` max savings is not worth vision precision loss).

## Core Serving Invariants (Flash V3.6 Champion)

1. **Lossless Memory Stack (`98.60 / 97.70 GiB` loaded, `46` graphs, `1,052` kernels / `55.01 MiB` cubin):**
   - Lossless `csf_32x2_v1` MXFP4 routed-expert block-scale compression (`flashinfer#699` + `hyperflare-recipes#638`, **`-4.61 GiB/rank`**).
   - Lossless BF12 + CSR `lm_head`, lossless NVFP4 `draft_head`, FP8 MTP KV cache (`--mtp-kv-cache fp8`), TP2 column-sharded embeddings (`hyperflare-recipes#619`).
   - `CUDA_DEVICE_MAX_CONNECTIONS=32`, no `--prefix-cache-disk` (`NVIDIA/hyperflare-inference#740`), fresh exports without `--reuse-weights`.
2. **Speed & Tail-Latency Stack:**
   - Full Phase-1 + Phase-2 inline CSF for ungated `clamped_relu2` (`flashinfer#736`, stacked on `#703`, fixing 8 section-1 assumptions in `w4a8_phase1.py`; bitwise `0.00000` SM121 parity, **`-4.6%` to `-18.2%`** real `moe-L09` latency, SM120 defaults preserved) + 9 Dec 23 GB10 `24 MiB` L2 streaming PRs + `hyperflare-inference#1349` & `#1364`.
   - `--mixed-prefill` (`hyperflare-recipes#610`) + **`--scheduler-policy balanced`**: `balanced` prices output cadence so `kind="mixed"` launches jump **`50×`** (`2 → 100`) during 75k concurrent prefills, slashing `mixed_itl` `max` by **`-30.0%`** vs V3.2.
   - Native async `grammar_delivery` + `NVIDIA/hyperflare-inference#1223` + `#880` (`8e5adac`).
3. **Memory & Concurrency Budget:**
   - Boot at **`--memory-limit -3G --kv-cache-limit 3145728`** (`3.0M` hot KV tokens = `12.7 GiB/GPU`) to retain full **`max_concurrency: 4`** with **`3.2 / 3.6 GiB`** `MemAvailable`, `Swap: 0B`, and `0` Xids.
   - Higher limits (e.g., `3.25M`) auto-throttle `max_concurrency` `4 → 2` in `model.rs:2565` due to rank 1 cache-budget headroom.
4. **Startup Ordering & Switching:** Always manage switches via [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch) using [`profiles/mistral5-flash-flare.conf`](profiles/mistral5-flash-flare.conf) (`COHOSTED_SERVICES=0` leaves co-hosted voice services stopped for full UMA headroom; use `llm-switch adopt` to record already-running units with zero downtime). When launching manually, always start `flare-rank1.service` (NO core ref argument) before `flare-cluster.service` (`--tensor-parallel 2`). Use standard FHS paths (`/opt/flare`, `/var/cache/flare-flash-pruned`, `/var/lib/flare`) under a dedicated `nologin` `flare` user.

## Public Repo Hygiene (MANDATORY)

- Never commit personal names, local usernames, private domains, hardcoded `/home/<real-user>` paths, internal hostnames, public IPs, approval keys, or real link-local IPv6 GIDs. Use `<user>`, `<WORKER_HOST>`, `<EXPORT_TAG>`, `<APPROVAL_KEY>`, and RFC-1918 lab subnets (`192.168.100.x`).
- Always run before committing:
  ```bash
  ./scripts/check-privacy.sh --all
  ```
- Configure repo-local git identity (`nepenth` / `16943149+nepenth@users.noreply.github.com`).

## Release Assets (REQUIRED)

- For every promoted recipe milestone, generate and commit both the `.svg` source and rendered `2×` `.png` (via `rsvg-convert -z 2`) inside `assets/`:
  - `tool-eval-bench-<ver>.{svg,png}` (16-category `A`–`P` Hard Mode breakdown, `pass/partial/fail`, safety flags, and `spark-eval-v2` perf/quality strip).
  - `speed-card-<ver>.{svg,png}` (single-user `C=1`, multi-user aggregate `C=4`, cold prefill, warm TTFT, and decode breakdown bars).
  - `eval-scorecard-<ver>.{svg,png}` (`spark-eval-v2` quality deltas and `tool-eval-bench` vs prior champion).
  - `streaming-demo-<ver>.{svg,png}` (animated 1:1 wall-clock SVG + static PNG captured from live SSE timestamps across Prose, Code, and Strict JSON — plus optional `.mp4` for X).
- Keep all graphics free of private domains/paths/hostnames and label recipe versions distinctly from Hyperflare versions (`Recipe v3.x`, not `Hyperflare v3.x`).
