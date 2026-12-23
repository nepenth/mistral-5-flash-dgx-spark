<div align="center">

<img src="assets/mistral5-flash-benchmark-card.svg" alt="Mistral 5 Flash Pruned MXFP4+MXFP8 + BF16 Pixtral Vision on 2x DGX Spark — Hyperflare V3.6 TP2 RoCE Benchmark Card" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--123-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Weights-Pruned%20MXFP4%2BMXFP8%20%2B%20BF16%20Vision-10b981?style=for-the-badge)](#architecture--123-gib-memory-budget)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%203.0M%20Hot%20KV%20%40%20C%3D4-06b6d4?style=for-the-badge)](#architecture--123-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-SM121%20%2F%20RoCE%20TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![License](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Hyperflare V3.6 TP2 RoCEv2 serving recipe for dead-neuron width-pruned <code>TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300</code> (full BF16 30-layer Pixtral Vision preserved) on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over dual-rail 200GbE ConnectX-7 RoCEv2.</strong><br />
  <strong>−55.6%</strong> <code>speed_mixed_itl</code> max (<code>1,033.6 → 458.4 ms</code>, p95 <strong><code>300.7 ms</code></strong>) · <strong>−6.1%</strong> <code>lane6_contention</code> (<strong><code>134.2 s</code></strong>) · <strong>+23.3%</strong> <code>code 1k C=4</code> (<strong><code>68.5 tok/s</code></strong>) · <strong>1,910 tok/s</strong> <code>PREFIX 64k</code> cold prefill · <strong>95.0 / 94.3 s</strong> 75k cold prefills · <strong>24/24</strong> exact constrained JSON (<code>42.14 tok/s</code> T=0, 6/6 &gt; V3.5) · <strong>94/100</strong> <code>tool-eval-bench</code> Hard Mode (<code>★★★★★</code>) · <strong>3.0M</strong> hot KV @ <code>C=4</code>, <code>0 B</code> swap, <code>0</code> Xids.
</p>

[Highlights](#-highlights) ·
[Benchmarks](#-benchmarks) ·
[Architecture & Memory](#-architecture--123-gib-memory-budget) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-pr-ledger) ·
[AGENTS.md](AGENTS.md)

</div>

> **Qualification Notice:** All 2× NVIDIA DGX Spark (`GB10 SM121`, dual-rail 200GbE ConnectX-7 RoCEv2) NemoChonk TP2 benchmarks, configs, and PR validation notes in this repository are **`SM121 / RoCE TP2 unqualified`**.
>
> **Production Winner:** Flash **V3.6 (`--scheduler-policy balanced`, `3.0M` KV @ `C=4`, full Phase-1+Phase-2 inline CSF + L2 streaming + `#1349`)** is promoted to production (`:8000`, `spark-llm`, `systemd`), superseding V3.3 (`balanced`). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md#9-flash-v35--v36-l2-streaming--full-phase-1phase-2-inline-csf--promoted) for full V3.5/V3.6 results and pairwise KL parity verification, and [Section 8](docs/BENCHMARKS.md#8-v34-ablation-rejected--v33-balanced-promoted) for the rejected V3.4 ablation.

---

## Highlights

- **Full Phase-1 + Phase-2 inline CSF ([`flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736)):** Fixed 8 section-1 assumptions in `W4A8MaterializedPhase1Kernel` for ungated `clamped_relu2` (`sections == 1`, avoiding expert `E+1` OOB reads on expert `511`), keeping SM120 defaults strictly untouched. Verified **bitwise exact (`max_abs = 0.00000`, `5/5` CUDA-graph replay `PASS`)** across 15 shapes (`M=1..1024`, incl. `packed_m32`), **`−4.6%` to `−18.2%`** faster on real `moe-L09.safetensors` weights (`w1=0.166x / w2=0.153x`), and **`−98` kernels / `−4.76 MiB` cubin**.
- **2× smoother mixed prefill + decode:** Combining **9 Dec 23 GB10 L2 streaming PRs**, **`#1349`** (RoCE inline small payloads), **`#736`**, and **`--scheduler-policy balanced`** cuts `spark-eval-v2` `speed_mixed_itl` **`p95` by `−49.0%`** (`589.3 → 300.7 ms`), **`max` by `−55.6%`** (`1,033.6 → 458.4 ms`), `lane6_contention` wall by **`−6.1%`** (`142.97 → 134.20 s`), and `10×` cold RoCE stress by **`−60%`** (`0.90–1.09 → 0.28–0.45 s`).
- **Full BF16 Pixtral Vision preserved:** `tier1_vision = 1.0`, **`3/3`** `256×256` RGB smoke checks in `0.39–0.40 s` on live `:8000`. We deliberately keep the 30-layer ViT in BF16 rather than quantizing it (`~0.8 GiB/rank` max savings is not worth vision precision loss).
- **Verified lossless parity:** Pairwise 25-prompt `logprobs_canary.json` KL matches baseline run-to-run variance identically (`V3.2 vs V3.6`: `20/25` top-1, mean KL **`0.2636`** vs `V3.2 vs V3.3`: `20/25` top-1, mean KL **`0.2623`**). Every non-timeout `spark-eval-v2` lane (`tier1`, `lane2`–`lane5`) matches V3.3 at `0.0%` delta.
- **Lossless memory engineering:** `csf_32x2_v1` MXFP4 block-scale compression (`-4.61 GiB/rank`), BF12 + CSR `lm_head`, NVFP4 `draft_head`, FP8 MTP KV cache, and TP2 column-sharded embeddings (`hyperflare-recipes#619`) fit **`422B-A24B` pruned** + **`3.0M` hot KV tokens** at full **`max_concurrency: 4`** with **`3.2 / 3.6 GiB`** `MemAvailable`, `Swap: 0B`, and `0` Xids.

---

## Benchmarks

<p align="center">
  <img src="assets/throughput-sweep.svg" alt="Flash V3.3 vs V3.5 vs V3.6 prefill, throughput, and mixed ITL tail latency on 2x GB10 SM121" width="100%" />
</p>

| Metric (`SM121 / RoCE TP2 unqualified`) | Flash V3.3 (`thr` / `bal`) | Flash V3.5 (`balanced`) | **Flash V3.6 (`balanced`, Prod)** |
| :--- | :---: | :---: | :---: |
| **KV Cache @ `C=4`** | `3.0M` (`12.7 GiB`) | `3.0M` (`12.7 GiB`) | **`3.0M` (`12.7 GiB`)** |
| **Kernels / Cubin** | `1,142` / `55.90 MiB` | `1,150` / `59.77 MiB` | **`1,052` / `55.01 MiB`** (`−98` kernels) |
| **`10×` Cold RoCE Stress** | `0.90–1.09 s` | `0.34–0.39 s` | **`0.28–0.45 s`** (`10/10`) |
| **`spark-eval-v2` `speed_mixed_itl` p95 / max** | `589.3 / 1,033.6 ms` | — | **`300.7 / 458.4 ms`** (`−49.0% / −55.6%`) |
| **`spark-eval-v2` `lane6_contention` wall** | `142.97 s` | — | **`134.20 s`** (`−6.1%`, `0` err/to) |
| **`spark-eval-v2` `speed_code_1k_c4_tps`** | `55.56 tok/s` | — | **`68.51 tok/s`** (`+23.3%`) |
| **`spark-eval-v2` `composite_v2`** | **`0.9453`** (`thr`) | — | `0.9088` *(120s timeout on `l1-compaction-64k`)* |
| **`tool-eval-bench` Hard Mode (`T=0.0`)** | **`97/100`** (dep `79`) | — | `94/100` (dep `76`, `★★★★★`, `100/6/3`) |
| **`bench_constrained_json` (`24/24` exact)** | **`43.81 tok/s`** (`T=0`) | `41.10 tok/s` (`T=0`) | `42.14 tok/s` (**`6/6`** > V3.5) |
| **`b=1, w=4` / `b=1, w=6` Round (`ms/rd`)** | — | `77.00 / 91.31` | **`75.19 / 89.00`** (`−2.4% / −2.5%`) |
| **`PREFIX 32k` / `64k` Cold (`tok/s`)** | `1,756 / 1,816` | `1,861 / 1,887` | `1,836` / **`1,910`** (`+5.2%` 64k) |
| **`mixed_itl` `75k` Cold p1 / p2** | `105.4 / 103.9 s` | `98.6 / 97.0 s` | **`95.0 / 94.3 s`** (`−9.9% / −9.2%`) |
| **Live `MemAvailable` / `Swap` / `Xids`** | `3.0–3.9 GiB` / `0B` / `0` | `3.0–3.4 GiB` / `0B` / `0` | **`3.2 / 3.6 GiB` / `0B` / `0`** |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete V3.1–V3.6 progression, real `moe-L09.safetensors` microbenchmark, pairwise `logprobs_canary.json` KL verification, `spark-eval-v2` lanes, and 16-category `tool-eval-bench` Hard Mode tables.

---

## Architecture & 123 GiB Memory Budget

<p align="center">
  <img src="assets/sm121-memory-architecture.svg" alt="2x GB10 SM121 unified memory architecture for Mistral 5 Flash V3.6" width="100%" />
</p>

- **Loaded footprint:** **`98.60 GiB` (rank 0) / `97.70 GiB` (rank 1)** (`46` CUDA graphs, **`1,052` kernels in `863` modules**, `55.01 MiB` cubin).
- **KV cache:** `12.7 GiB/GPU` (`3,145,728` tokens, `24,576` pages, `292` shared snapshot slots) under `--memory-limit -3G` retains full **`max_concurrency: 4`**.
  - *Why not `3.25M`?* At `3,407,872` tokens (`13.7 GiB`), rank 1's `13.84 GiB` cache budget fails the `slots=4` metadata probe in `model.rs:2565` and auto-throttles `max_concurrency` `4 → 2`.
- **Headroom:** **`3.2 GiB` (rank 0) / `3.6 GiB` (rank 1)** `MemAvailable`, **`Swap: 0B`**, **`0` Xids** on live production `:8000` (`Startup complete. 284.6s`).
- **Prefix cache safety:** In-RAM prefix cache only — keep `--prefix-cache-disk` disabled on GB10 (`NVIDIA/hyperflare-inference#740`).

---

## Quick Start

Full reproducible build and patching steps live in [docs/BUILD.md](docs/BUILD.md).

1. **Apply patches** from [`patches/`](patches/README.md) onto your `flashinfer`, `hyperflare-recipes`, and `hyperflare-inference` checkouts (keeping `local-*.patch` strictly local).
2. **Build & install** the Hyperflare binary into `/opt/flare/bin/flare-flash-v36`:
   ```bash
   ./scripts/build-stack.sh
   ```
3. **Export the TP2 core** (rank 1 first, then rank 0; fresh export without `--reuse-weights`):
   ```bash
   # On rank 1 (<WORKER_HOST>):
   ROLE=rank1 ./scripts/export-core.sh
   # On rank 0:
   ROLE=rank0 ./scripts/export-core.sh
   ```
4. **Serve via [`nepenth/llm-switch`](https://github.com/nepenth/llm-switch) (recommended) or systemd:**
   - **Using [`llm-switch`](https://github.com/nepenth/llm-switch):** copy [`profiles/mistral5-flash-flare.conf`](profiles/mistral5-flash-flare.conf) into `/etc/llm-switch/profiles/` (replace `<EXPORT_TAG>` and configure `LLM_SWITCH_FLARE_TRUST_ARGS`), then validate and switch (or `adopt` an already-running unit with zero downtime):
     ```bash
     llm-switch validate mistral5-flash-flare
     llm-switch switch mistral5-flash-flare    # pauses co-hosted voice; COHOSTED_SERVICES=0 leaves it stopped
     llm-switch adopt mistral5-flash-flare     # record already-running unit without restarting
     ```
   - **Direct systemd:** use [`systemd/flare-rank1.service`](systemd/flare-rank1.service) (rank 1 first) and [`systemd/flare-cluster.service`](systemd/flare-cluster.service) (rank 0), after replacing `<EXPORT_TAG>` and `<APPROVAL_KEY>`.
5. **Verify:**
   ```bash
   python3 benchmarks/check_think_off.py --base-url http://127.0.0.1:8000/v1 --model spark-llm
   ```

---

## Hardware & Model Compatibility

- **Validated hardware:** 2× NVIDIA DGX Spark / ASUS Ascent GX10 (`GB10 SM121`, `123 GiB` unified LPDDR5X/node, dual-rail 200GbE ConnectX-7 RoCEv2).
- **Qualification:** **`SM121 / RoCE TP2 unqualified`**.
- **Model checkpoint:** [`TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300`](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) @ rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`.

---

## Upstream PR Ledger

<p align="center">
  <img src="assets/upstream-pr-status.svg" alt="Upstream PR status ledger for Mistral 5 Flash SM121 support" width="100%" />
</p>

| PR | Status | Summary |
| :--- | :---: | :--- |
| [`local-inference-lab/flashinfer#699`](https://github.com/local-inference-lab/flashinfer/pull/699) | **`Ready To Merge`** (`4a35c127`) | 128-aligned ungated `clamped_relu2` MXFP4 W4A8 CSF scale compression |
| [`local-inference-lab/flashinfer#703`](https://github.com/local-inference-lab/flashinfer/pull/703) | **`Ready To Merge`** (`65921d44`, stacked on `#699`) | `csf_inline_phase2=True` for ungated `clamped_relu2` (SM121-only, GPU+CUDA-graph parity verified) |
| [`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736) | Open (`abf2cef3`, stacked on `#703`) | Full Phase-1+Phase-2 inline CSF for ungated `clamped_relu2` (SM120 defaults preserved, bitwise `0.00000` SM121 parity) |
| [`local-inference-lab/hyperflare-recipes#620`](https://github.com/local-inference-lab/hyperflare-recipes/pull/620) | **`Ready To Merge`** (`bdba0639`) | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| [`local-inference-lab/hyperflare-recipes#638`](https://github.com/local-inference-lab/hyperflare-recipes/pull/638) | Open (`26147c4e`, re-review requested) | Wire `--expert-scale-compression csf` (`-4.61 GiB/rank`), non-arena `torch.empty` expansion scratch |
| [`local-inference-lab/hyperflare-recipes#619`](https://github.com/local-inference-lab/hyperflare-recipes/pull/619) | Open (`2af46eec`, Changes Requested) | TP>1 column-sharded `tok_embeddings.weight` via `PreparedShardedEmbedding` |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | **`Ready To Merge`** (`8e5adacf`) | Symmetric Chat thinking shorthand normalization & `default_value="none"` preservation |
