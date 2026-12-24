<div align="center">

<img src="assets/mistral5-flash-benchmark-card.svg" alt="Mistral 5 Flash Pruned MXFP4+MXFP8 + BF16 Pixtral Vision on 2x DGX Spark — Hyperflare V3.7 TP2 RoCE Benchmark Card" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--123-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Weights-Pruned%20MXFP4%2BMXFP8%20%2B%20BF16%20Vision-10b981?style=for-the-badge)](#architecture--123-gib-memory-budget)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%203.0M%20Hot%20KV%20%40%20C%3D4-06b6d4?style=for-the-badge)](#architecture--123-gib-memory-budget)
[![Setup](https://img.shields.io/badge/Setup-Community%20SM121%20TP2-0ea5e9?style=for-the-badge)](#hardware--model-compatibility)
[![License](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Hyperflare V3.7 TP2 RoCEv2 serving recipe for dead-neuron width-pruned <code>TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300</code> (full BF16 30-layer Pixtral Vision preserved) on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over dual-rail 200GbE ConnectX-7 RoCEv2.</strong><br />
  <strong>0.9463</strong> <code>composite_v2</code> (<strong>+0.0375</strong> vs V3.6, <code>lane1_longctx</code> <strong>0.9933</strong>) · <strong>+29.5%</strong> <code>code 1k C=1</code> (<strong><code>35.95 tok/s</code></strong>) · <strong>+18.3%</strong> <code>json C=1</code> (<strong><code>62.83 tok/s</code></strong>) · <strong>2,036.7 / 1,948 tok/s</strong> <code>32k / 64k</code> cold prefill · <strong>24/24</strong> exact constrained JSON (<strong><code>43.80 tok/s</code></strong> T=0) · <strong>94/100</strong> <code>tool-eval-bench</code> Hard Mode (dep <strong>77</strong>, <strong>−11.5%</strong> wall) · <strong>9/9</strong> <code>256×256</code> Vision (<code>#1407</code>) · <strong>−210.38 MiB/GPU</strong> (<code>#628</code>) · <strong>3.0M</strong> hot KV @ explicit <code>C=4</code>, <code>0 B</code> swap, <code>0</code> Xids.
</p>

[Highlights](#-highlights) ·
[Benchmarks](#-benchmarks) ·
[Architecture & Memory](#-architecture--123-gib-memory-budget) ·
[Quick Start](#-quick-start) ·
[Upstream PRs](#-upstream-pr-ledger) ·
[AGENTS.md](AGENTS.md)

</div>

> **Environment Note:** Community-validated on 2× NVIDIA DGX Spark (`GB10 SM121`, dual-rail 200GbE ConnectX-7 RoCEv2 TP2). Upstream Hyperflare recipes officially target SM120 PCIe.
>
> **Production Winner:** Flash **V3.7 (`--scheduler-policy balanced`, explicit `--max-concurrency 4`, `3.0M` KV, `#628` + `#664` + `#679` + `#683` + full Phase-1+2 inline CSF + L2 streaming + `#1349` + `#1364` + helios `#1407`)** is promoted to production (`:8000`, `spark-llm`, `systemd`), superseding V3.6. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md#10-flash-v37-628--664--679--683--helios-1407-mixedvision-fix--promoted) for full V3.7 results, [Section 9](docs/BENCHMARKS.md#9-flash-v35--v36-l2-streaming--full-phase-1phase-2-inline-csf--promoted) for V3.5/V3.6 + KL parity, and [Section 8](docs/BENCHMARKS.md#8-v34-ablation-rejected--v33-balanced-promoted) for the rejected V3.4 ablation.

---

## Highlights

- **V3.7 throughput & quality jump (`#628` + `#664` + `#679` + `#683` + `#1364`):** Combining `hyperflare-recipes#628` (`retain_scale_rows=False`, **`−210.38 MiB/GPU`** weights), `#664` (GB10 `GlobalKVTap` Split-K), `#679` (`head_exchange` `evict_first`), `#683` (`vocabulary_sampling` `B*W>=4` widening + fused `raw_lse`), and upstream merged `#1364` (multi-rank `grammar_delivery`) lifts `spark-eval-v2` `composite_v2` to **`0.9463`** (`+0.0375` vs V3.6), `speed_json_c1_tps` **`+18.3%`**, `speed_code_1k_c1_tps` **`+29.5%`**, `speed_code_8k_c4_tps` **`+15.4%`**, `speed_prefill_32k_tps` **`2,036.7 tok/s`** (`+3.5%`), and cuts `tool-eval-bench` Hard Mode wall time by **`−11.5%`** (`2,509.5 → 2,220.2 s`, dep **`77/100`**).
- **Helios `Mixed`+Vision bug fix ([`hyperflare-inference#1407`](https://github.com/NVIDIA/hyperflare-inference/pull/1407)):** Discovered and fixed a missing `Self::is_text_only_prefill_request` guard in `helios` `policy.rs` and `service.rs` where `PreparedMixedW1Core` silently dropped image features whenever `GraphKind::Mixed` beat `Prefill` (small images or concurrent decode). Restores `256×256` Pixtral Vision from `0/3` to **`9/9`** (`text_first 3/3`, `image_first 3/3`, concurrent 256-tok text decode + Vision `3/3`).
- **Full Phase-1 + Phase-2 inline CSF ([`flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736)):** Fixed 8 section-1 assumptions in `W4A8MaterializedPhase1Kernel` for ungated `clamped_relu2` plus ungated TMA CSF byte accounting at both `stage_compact_1bit_codes_tma` call sites, keeping SM120 defaults strictly untouched. Verified **bitwise exact (`max_abs = 0.00000`, `5/5` CUDA-graph replay `PASS`)** across 15 shapes (`M=1..1024`, incl. `packed_m32`), **`−4.6%` to `−18.2%`** faster on real `moe-L09.safetensors` weights (`w1=0.166x / w2=0.153x`), and **`125 passed, 51 skipped`** on CPU pytest.
- **Full BF16 Pixtral Vision preserved:** `tier1_vision = 1.0`, **`3/3`** `256×256` RGB smoke checks live on `:8000` (`9/9` on `:8011` including concurrent decode). We deliberately keep the 30-layer ViT in BF16 rather than quantizing it (`~0.8 GiB/rank` max savings is not worth vision precision loss).
- **Lossless memory engineering & deterministic `C=4`:** `csf_32x2_v1` MXFP4 block-scale compression (`-4.61 GiB/rank`), `#628` (`-210.38 MiB/GPU`), BF12 + CSR `lm_head`, NVFP4 `draft_head`, FP8 MTP KV cache, and TP2 column-sharded embeddings (`hyperflare-recipes#619`) fit **`422B-A24B` pruned** + **`3.0M` hot KV tokens** at explicit **`--max-concurrency 4`** with **`2.9 / 3.5 GiB`** `MemAvailable`, `Swap: 0B`, `0` Xids, and **`263.4 s`** startup (`−51.3 s` vs V3.6).

---

## Benchmarks

### How Fast Is It in Practice?

Real-time **1:1 wall-clock** streaming capture from live `:8000` (`T=0.0`, thinking off, exact SSE token-arrival timestamps) across **Prose**, **Code**, and **Strict JSON** (`response_format={"type":"json_object"}`):

<p align="center">
  <img src="assets/streaming-demo-v37.svg" alt="Real-time 1:1 wall-clock streaming capture for Prose, Code, and Strict JSON on Mistral 5 Flash Recipe v3.7" width="100%" />
</p>

<p align="center">
  <img src="assets/speed-card-v37.png" alt="Mistral 5 Flash Recipe v3.7 real-world speeds on 2x DGX Spark GB10 SM121" width="100%" />
</p>

<p align="center">
  <img src="assets/tool-eval-bench-v37.png" alt="tool-eval-bench Hard Mode and spark-eval-v2 scorecard for Mistral 5 Flash Recipe v3.7" width="100%" />
</p>

<p align="center">
  <img src="assets/eval-scorecard-v37.png" alt="Mistral 5 Flash Recipe v3.6 vs v3.7 spark-eval-v2 and tool-eval-bench deltas" width="100%" />
</p>

<p align="center">
  <img src="assets/throughput-sweep.svg" alt="Flash V3.3 vs V3.6 vs V3.7 prefill, throughput, and eval comparison on 2x GB10 SM121" width="100%" />
</p>

| Metric (`SM121 / RoCEv2 TP2`) | Flash V3.3 (`thr` / `bal`) | Flash V3.6 (`balanced`) | **Flash V3.7 (`balanced`, Prod)** |
| :--- | :---: | :---: | :---: |
| **KV Cache @ Explicit `C=4`** | `3.0M` (`12.7 GiB`) | `3.0M` (`12.7 GiB`) | **`3.0M` (`12.7 GiB`)** |
| **Retained Storage (r0 / r1)** | — | `99,110 / 99,314 MiB` | **`98,882 / 99,104 MiB`** (`−210.38 MiB/GPU` wt) |
| **Kernels / Modules / Boot** | `1,142` / — / — | `1,052` / `863` / `314.7 s` | **`1,072` / `864` / `263.4 s`** |
| **`spark-eval-v2` `composite_v2`** | `0.9453` (`thr`) | `0.9088` *(120s timeout)* | **`0.9463`** (`+0.0375` vs V3.6) |
| **`spark-eval-v2` `empirical` / `judge`** | — | `0.9065 / 0.9143` | **`0.9417 / 0.9571`** |
| **`spark-eval-v2` `lane1_longctx_score`** | — | `0.8333` | **`0.9933`** (`+0.1600`) |
| **`spark-eval-v2` `degeneration_clean_rate`** | — | `0.9565` | **`0.9783`** |
| **`spark-eval-v2` `speed_json_c1_tps`** | — | `53.1 tok/s` | **`62.83 tok/s`** (`+18.3%`) |
| **`spark-eval-v2` `speed_code_1k_c1_tps`** | — | `27.75 tok/s` | **`35.95 tok/s`** (`+29.5%`) |
| **`spark-eval-v2` `speed_prose_8k_c4_tps`** | — | `47.65 tok/s` | **`52.91 tok/s`** (`+11.0%`) |
| **`spark-eval-v2` `speed_code_8k_c4_tps`** | — | `47.58 tok/s` | **`54.91 tok/s`** (`+15.4%`) |
| **`spark-eval-v2` `speed_prefill_32k_tps`** | — | `1,968.1 tok/s` | **`2,036.7 tok/s`** (`+3.5%`) |
| **`tool-eval-bench` Hard Mode (`T=0.0`)** | **`97/100`** (dep `79`) | `94/100` (dep `76`, `100/6/3`) | **`94/100`** (dep **`77`**, `98/9/2`, **`2,220.2 s`**, `−11.5%`) |
| **`bench_constrained_json` (`24/24` exact)** | `43.81 tok/s` (`T=0`) | `42.14 tok/s` (`T=0`) | **`43.80 tok/s`** (`T=0`, `T=0.6`: `42.24`, Think: `40.78`) |
| **`PREFIX 32k` / `64k` Cold (`tok/s`)** | `1,756 / 1,816` | `1,836 / 1,910` | **`1,891 / 1,948`** *(fast-gate `3.125M`)* |
| **`PREFIX 32k` / `64k` Warm TTFT** | — | `256 / 218 ms` | **`156 / 159 ms`** (`−39.1% / −27.1%`) |
| **`mixed_itl` `75k` Cold mean / max** | — | `174.2 / 824.4 ms` | **`160.4 / 757.5 ms`** (`p50 77.2` / `p99 696.1`) |
| **`256×256` RGB Vision (`#1407`)** | — | `3/3` (solo) | **`9/9`** (solo + concurrent decode) |
| **Live `MemAvailable` / `Swap` / `Xids`** | `3.0–3.9 GiB` / `0B` / `0` | `3.2 / 3.6 GiB` / `0B` / `0` | **`2.9 / 3.5 GiB` / `0B` / `0`** |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete V3.1–V3.7 progression, real `moe-L09.safetensors` microbenchmark, pairwise `logprobs_canary.json` KL verification, `spark-eval-v2` lanes, and 16-category `tool-eval-bench` Hard Mode tables.

---

## Architecture & 123 GiB Memory Budget

<p align="center">
  <img src="assets/sm121-memory-architecture.svg" alt="2x GB10 SM121 unified memory architecture for Mistral 5 Flash V3.7" width="100%" />
</p>

- **Retained storage:** **`98,882.49 MiB` (rank 0) / `99,104.49 MiB` (rank 1)** (`−228 / −210 MiB` vs V3.6; weights **`−210.38 MiB/GPU`** from `#628` `retain_scale_rows=False`), `46` CUDA graphs, **`1,072` kernels in `864` modules** (`288.09 MiB` cubin data, not resident VRAM).
- **KV cache & deterministic `C=4`:** `12.7 GiB/GPU` (`3,145,728` tokens, `24,576` pages, `292` shared snapshot slots) under `--memory-limit -3G` with explicit **`--max-concurrency 4`** leaves `1.09–1.22 GiB` spare cache budget margin.
  - *Why not `3.125M` or `3.25M`?* At `3.25M` (`3,407,872` tokens), rank 1 auto-throttles `C=4 → C=2`. Even at `3.125M` (`3,276,800` tokens), `6.61 GiB` of host build page cache triggers an auto-clamp to `C=3`. Pinning `--max-concurrency 4 --kv-cache-limit 3145728` guarantees `C=4` unconditionally.
- **Headroom:** **`2.9 GiB` (rank 0) / `3.5 GiB` (rank 1)** `MemAvailable`, **`Swap: 0B`**, **`0` Xids** on live production `:8000` (`Startup complete. 263.4s`).
- **Prefix cache safety:** In-RAM prefix cache only — keep `--prefix-cache-disk` disabled on GB10 (`NVIDIA/hyperflare-inference#740`).

---

## Quick Start

Full reproducible build and patching steps live in [docs/BUILD.md](docs/BUILD.md).

1. **Apply patches** from [`patches/`](patches/README.md) onto your `flashinfer`, `hyperflare-recipes`, and `hyperflare-inference` checkouts (keeping `local-*.patch` strictly local).
2. **Build & install** the Hyperflare binary into `/opt/flare/bin/flare-flash-v37`:
   ```bash
   ./scripts/build-stack.sh
   ```
3. **Export the TP2 core** (rank 1 first, then rank 0; fresh export without `--reuse-weights`; upstream `#1324` supports `--checkpoint-token-file` for multi-host gated downloads without exposing tokens in argv):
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
- **Upstream Matrix:** Community-validated on 2× GB10 SM121 / RoCEv2 TP2 (upstream Hyperflare targets SM120 PCIe).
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
| [`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736) | Open (`6e798925`, stacked on `#703`, re-review requested) | Full Phase-1+Phase-2 inline CSF + ungated TMA CSF byte fix + parity test (SM120 defaults preserved, bitwise `0.00000` SM121) |
| [`local-inference-lab/hyperflare-recipes#620`](https://github.com/local-inference-lab/hyperflare-recipes/pull/620) | **`Ready To Merge`** (`bdba0639`) | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| [`local-inference-lab/hyperflare-recipes#638`](https://github.com/local-inference-lab/hyperflare-recipes/pull/638) | Open (`43e95d2`, re-review requested, `Depends-On: #736`) | Wire `--expert-scale-compression csf` (`-4.61 GiB/rank`), retained-storage scratch + `tiered_packer` guard |
| [`local-inference-lab/hyperflare-recipes#619`](https://github.com/local-inference-lab/hyperflare-recipes/pull/619) | Open (`2af46eec`, Changes Requested) | TP>1 column-sharded `tok_embeddings.weight` via `PreparedShardedEmbedding` |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | **`Ready To Merge`** (`8e5adacf`) | Symmetric Chat thinking shorthand normalization & `default_value="none"` preservation |
| [`NVIDIA/hyperflare-inference#1407`](https://github.com/NVIDIA/hyperflare-inference/pull/1407) | Open (`4eca7de`) | Exclude multimodal prefills (`image_slot`/`vision_patches`/`audio_slot`) from `GraphKind::Mixed` (`256×256` Vision `0/3 → 9/9`) |
