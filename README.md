<div align="center">

<img src="assets/mistral5-flash-benchmark-card.svg" alt="Mistral 5 Flash Pruned MXFP4+MXFP8 + BF16 Pixtral Vision on 2x DGX Spark — Hyperflare TP2 RoCE Benchmark Card" width="100%" />

<br />

[![Hardware](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark%20%2F%20GB10%20SM121-0ea5e9?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture--123-gib-memory-budget)
[![Weights](https://img.shields.io/badge/Weights-Pruned%20MXFP4%2BMXFP8%20%2B%20BF16%20Vision-10b981?style=for-the-badge)](#engineering-stack)
[![Context](https://img.shields.io/badge/Context-1M%20Window%20%C2%B7%203.0M%20Hot%20KV%20%40%20C%3D4-06b6d4?style=for-the-badge)](#architecture--123-gib-memory-budget)
[![Status](https://img.shields.io/badge/Qualification-SM121%20%2F%20RoCE%20TP2%20Unqualified-f59e0b?style=for-the-badge)](#hardware--model-compatibility)
[![License](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Hyperflare V3.3 TP2 RoCEv2 serving recipe for dead-neuron width-pruned <code>TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300</code> (full BF16 30-layer Pixtral Vision preserved) on dual NVIDIA DGX Spark / ASUS Ascent GX10 (GB10 SM121) clusters over dual-rail 200GbE ConnectX-7 RoCEv2.</strong><br />
  <strong>97/100</strong> (<code>211/218</code>, deployability <strong>79</strong>, <strong>11/16</strong> categories at 100%, Cat I <strong>20/20</strong>) on 109-scenario <code>tool-eval-bench</code> Hard Mode · <strong>0.9453</strong> <code>spark-eval-v2</code> composite (<strong>0.9571</strong> judge, <strong>1.000</strong> protocol/vision/multiturn/Lane 6) · <strong>24/24</strong> exact constrained JSON (<strong>43.81 tok/s</strong> T=0.0, <strong>62.6 tok/s</strong> eval) · <strong>1,816 tok/s</strong> 64k prefill (<code>170 ms</code> warm) · <strong><code>mixed_itl</code> max −30.0%</strong> with <code>--scheduler-policy balanced</code> · <strong>3.0M</strong> hot KV @ <code>C=4</code>, <code>0 B</code> swap, <code>0</code> Xids.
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
> **Production Winner:** Flash **V3.6 (`--scheduler-policy balanced`, `3.0M` KV @ `C=4`, full Phase-1+Phase-2 inline CSF + L2 streaming + `#1349`)** is promoted to production (`:8000`, `spark-llm`, `systemd`), superseding V3.3 (`balanced`). V3.6 delivers **−49.0%** `speed_mixed_itl` p95 (**`300.7 ms`**), **−55.6%** max (**`458.4 ms`**), **−6.1%** `lane6_contention` wall (**`134.2 s`**), **+23.3%** `code 1k C=4` (**`68.5 tok/s`**), **−60%** cold RoCE stress (`0.28–0.45 s`), **`1,910 tok/s`** `PREFIX 64k` cold prefill, **`95.0 / 94.3 s`** `75k` cold prefills, **`24/24`** strict JSON (6/6 suites faster than V3.5), **`94/100`** (`★★★★★ Excellent`) `tool-eval-bench` Hard Mode, and **−98 kernels / −4.76 MiB cubin**, with verified pairwise logprobs canary parity against V3.2/V3.3 (`top-1 20/25`, `KL mean 0.2636` vs self-baseline `0.2623`); see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#9-flash-v35--v36-l2-streaming--full-phase-1phase-2-inline-csf--promoted).

---

## Highlights

- **Quality records:** `spark-eval-v2` **`composite_v2 = 0.9453`** (`empirical_v2 = 0.9402`, `semantic_judge_v2 = 0.9571`) and `tool-eval-bench` Hard Mode **`97/100`** (`211/218`, `deployability = 79`, `★★★★★ Excellent`, `11/16` categories at `100%`, `0` crashes/timeouts).
- **Full BF16 Pixtral Vision preserved:** `tier1_vision = 1.0`, `0.34 s` PNG smoke check. We deliberately keep the 30-layer ViT in BF16 rather than quantizing it (`~0.8 GiB/rank` max savings is not worth vision precision loss).
- **Lossless memory engineering:** `csf_32x2_v1` MXFP4 routed-expert block-scale compression (`-4.61 GiB/rank`), lossless BF12 + CSR `lm_head`, lossless NVFP4 `draft_head`, FP8 MTP KV cache, and TP2 column-sharded embeddings (`hyperflare-recipes#619`) fit **`422B-A24B` pruned** + **`3.0M` hot KV tokens** at full **`max_concurrency: 4`** with **`3.0–3.9 GiB/node`** `MemAvailable`, `Swap: 0B`, and `0` Xids.
- **`--mixed-prefill` + `--scheduler-policy balanced` unlock:** Under `--scheduler-policy throughput`, `kind="mixed"` fired only **`2×`** during 75k concurrent prefills. Switching to **`--scheduler-policy balanced`** raised `kind="mixed"` to **`100×`** (`50×` increase), cutting `mixed_itl` **`max` by `−30.0%`** (`1,524.0 → 1,067.6 ms`) and **`p99` by `−13.3%`** (`787.1 → 682.5 ms`) vs V3.2 while cutting `c1_c4_bench` total prefill time (`353.16s → 342.20s`, `−3.1%`).

---

## Benchmarks

<p align="center">
  <img src="assets/throughput-sweep.svg" alt="Flash V3.2 vs V3.3 throughput and mixed ITL tail latency on 2x GB10 SM121" width="100%" />
</p>

| Metric (`SM121 / RoCE TP2 unqualified`) | Flash V3.2 (`throughput`) | Flash V3.3 (`throughput`) | Flash V3.3 (`balanced`) |
| :--- | :---: | :---: | :---: |
| **KV Cache @ `C=4`** | `3.0M` (`12.7 GiB`) | `3.0M` (`12.7 GiB`) | **`3.0M` (`12.7 GiB`)** |
| **`spark-eval-v2` `composite_v2`** | `0.9378` | **`0.9453`** | — |
| **`tool-eval-bench` Hard Mode** | `95/100` (`208/218`, dep `78`) | **`97/100`** (`211/218`, dep **`79`**) | — |
| **Constrained JSON Exactness** | `24/24` (`43.38 tok/s` T=0) | **`24/24`** (**`43.81 tok/s`** T=0) | — |
| **`PREFIX 64k` Cold / Warm TTFT** | `1,796 tok/s` / `179 ms` | `1,809 tok/s` / `173 ms` | **`1,816 tok/s` / `170 ms`** |
| **`CODE 8k C=4` Aggregate** | `93.84 tok/s` | **`100.72 tok/s`** (`+7.3%`) | `91.90 tok/s` |
| **`PROSE 1k C=4` / `CODE 1k C=4`** | `71.48` / `83.21 tok/s` | `70.01` / `87.89 tok/s` | **`74.69` / `91.51 tok/s`** |
| **`COUNT 1k C=4` Aggregate** | `172.11 tok/s` | `168.05 tok/s` | **`176.89 tok/s`** |
| **`mixed_itl` p95 / p99 / max (75k × 2)** | `702.2 / 787.1 / 1,524.0 ms` | `697.4 / 701.3 / 1,257.6 ms` | **`669.8 / 682.5 / 1,067.6 ms`** |
| **`kind="mixed"` Launches (75k ITL)** | `0` | `2` (`+150` prefill) | **`100`** (`+60` prefill) |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the complete `c1_c4_bench`, `bench_constrained_json`, `mixed_itl_bench`, `spark-eval-v2` (all lanes + speed suite), and 16-category `tool-eval-bench` Hard Mode tables.

---

## Architecture & 123 GiB Memory Budget

<p align="center">
  <img src="assets/sm121-memory-architecture.svg" alt="2x GB10 SM121 unified memory architecture for Mistral 5 Flash V3.3" width="100%" />
</p>

- **Loaded footprint:** `98,812.49 MiB` retained rank 0 (`46` CUDA graphs, `1,142` kernels in `936` modules); `98.14–98.69 GiB` loaded at serve time.
- **KV cache:** `12.7 GiB/GPU` (`3,145,728` tokens, `24,576` pages, `292` shared snapshot slots) under `--memory-limit -3G` retains full **`max_concurrency: 4`**.
  - *Why not `3.25M`?* At `3,407,872` tokens (`13.7 GiB`), rank 1's `13.83 GiB` cache budget fails the `slots=4` metadata probe in `model.rs:2565` and auto-throttles `max_concurrency` `4 → 2`.
- **Headroom:** `3.0–3.9 GiB/node` `MemAvailable`, **`Swap: 0B`**, **`0` Xids** across full evaluation suites.
- **Prefix cache safety:** In-RAM prefix cache only — keep `--prefix-cache-disk` disabled on GB10 (`NVIDIA/hyperflare-inference#740`).

---

## Quick Start

Full reproducible build and patching steps live in [docs/BUILD.md](docs/BUILD.md).

1. **Apply patches** from [`patches/`](patches/README.md) onto your `flashinfer`, `hyperflare-recipes`, and `hyperflare-inference` checkouts (keeping `local-*.patch` strictly local).
2. **Build & install** the Hyperflare binary into `/opt/flare/bin/flare-flash`:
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
4. **Serve via systemd** using [`systemd/flare-rank1.service`](systemd/flare-rank1.service) (rank 1 first) and [`systemd/flare-cluster.service`](systemd/flare-cluster.service) (rank 0), after replacing `<EXPORT_TAG>` and `<APPROVAL_KEY>`.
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
| [`local-inference-lab/flashinfer#699`](https://github.com/local-inference-lab/flashinfer/pull/699) | **`Ready To Merge`** | 128-aligned ungated `clamped_relu2` MXFP4 W4A8 CSF scale compression |
| [`local-inference-lab/flashinfer#703`](https://github.com/local-inference-lab/flashinfer/pull/703) | Open (`65921d44`, stacked on `#699`) | `csf_inline_phase2=True` for ungated `clamped_relu2` (SM121-only, GPU+CUDA-graph parity verified, `-1.8%` to `-6.1%` MoE) |
| [`local-inference-lab/hyperflare-recipes#620`](https://github.com/local-inference-lab/hyperflare-recipes/pull/620) | **`Ready To Merge`** | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| [`local-inference-lab/hyperflare-recipes#638`](https://github.com/local-inference-lab/hyperflare-recipes/pull/638) | Open (`4113d29`, Round-2 review) | Wire `--expert-scale-compression csf` (`ExpertScaleCompressionParameters` + `scale_compressed_device_bytes`, `-4.61 GiB/rank`) |
| [`local-inference-lab/hyperflare-recipes#619`](https://github.com/local-inference-lab/hyperflare-recipes/pull/619) | Open (updated w/ `#610` + `--packed-prefill`) | TP>1 column-sharded `tok_embeddings.weight` via `PreparedShardedEmbedding` |
| [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | **`Ready To Merge`** | Symmetric Chat thinking shorthand normalization & `default_value="none"` preservation |
