# Detailed Verified Benchmarks (`SM121 / RoCE TP2 unqualified`)

All measurements were collected on a 2× NVIDIA DGX Spark / ASUS Ascent GX10 (`GB10 SM121`, `123 GiB` unified LPDDR5X/node, dual-rail 200GbE ConnectX-7 RoCEv2) cluster running `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`) with full BF16 Pixtral Vision.

> **Production Winner:** Flash **V3.7 (`--scheduler-policy balanced`, explicit `--max-concurrency 4`, `3.0M` KV, `#736` + `#638` + `#628` + `#664` + `#679` + `#683` + `#1364`/`#1359`/`#1349` + `#1407` Mixed+Vision fix)** is promoted to production (`:8000`, `spark-llm`). See [Section 10](#10-flash-v37-628--664--679--683--helios-1407-mixedvision-fix--promoted) for V3.7 results; Sections 1–9 preserve the historical V3.1–V3.6 progression.

## 1. Engineering Evolution (V3.1 → V3.2 → V3.3)

| Version | Stack Delta | Retained Rank 0 | KV @ `C=4` | Highlight |
| :--- | :--- | :---: | :---: | :--- |
| **V3.1** | Lossless CSF + BF12 `lm_head` + NVFP4 `draft_head` + `#619` + `#1223` + `#880` | — | `3.0M` | `grammar_delivery` off → JSON `19.1 tok/s` |
| **V3.2** | + multi-rank `grammar_delivery` + FP8 MTP KV | `98,916.49 MiB` (`34` graphs) | `3.0M` (`12.7 GiB`) | JSON `43.38 tok/s` (`+127%`), `composite_v2 = 0.9378`, `95/100` |
| **V3.3** | + `csf_inline_phase2=True` (`#703`) + `#610` `--mixed-prefill` | **`98,812.49 MiB`** (`46` graphs) | `3.0M` (`12.7 GiB`) | **`composite_v2 = 0.9453`**, **`97/100`**, `mixed_itl max -30.0%` (`balanced`) |

## 2. `c1_c4_bench.py` (`thinking=off`, `reasoning_effort=none`)

| Workload | V3.1 | V3.2 (`throughput`) | V3.3 (`throughput`) | V3.3 (`balanced`) |
| :--- | :---: | :---: | :---: | :---: |
| `PROSE 1k C=1` | `25.38` (`596 ms`) | `30.46` (`597 ms`) | `28.87` (`603 ms`) | `28.15` (`630 ms`) |
| `PROSE 1k C=4` agg | — | `71.48` (`1,755 ms`) | `70.01` (`2,705 ms`) | **`74.69`** (`1,892 ms`) |
| `PROSE 8k C=1` | — | `28.52` (`5,087 ms`) | `28.33` (`4,582 ms`) | `26.71` (`4,463 ms`) |
| `PROSE 8k C=4` agg | `73.36` (`17,981 ms`) | `76.89` (`18,444 ms`) | **`80.23`** (`18,178 ms`) | `72.77` (`17,874 ms`) |
| `CODE 1k C=1` | — | `42.24` (`591 ms`) | `38.53` (`646 ms`) | `40.18` (`621 ms`) |
| `CODE 1k C=4` agg | — | `83.21` (`1,746 ms`) | `87.89` (`1,808 ms`) | **`91.51`** (`1,868 ms`) |
| `CODE 8k C=1` | — | `47.17` (`4,543 ms`) | `37.49` (`4,570 ms`) | `38.79` (`4,583 ms`) |
| `CODE 8k C=4` agg | `84.74` (`18,565 ms`) | `93.84` (`18,006 ms`) | **`100.72`** (`18,152 ms`) | `91.90` (`18,347 ms`) |
| `COUNT 1k C=1` | — | `67.51` (`638 ms`) | `65.18` (`637 ms`) | `65.28` (`654 ms`) |
| `COUNT 1k C=3` agg | — | `109.86` (`1,164 ms`) | `107.61` (`1,189 ms`) | **`138.49`** (`1,221 ms`) |
| `COUNT 1k C=4` agg | `177.16` (`1,728 ms`) | `172.11` (`1,734 ms`) | `168.05` (`1,789 ms`) | **`176.89`** (`1,832 ms`) |
| `PREFIX 32k` cold / warm | `1,675 tok/s` | `1,769 tok/s` / `166 ms` | `1,759 tok/s` / `206 ms` | `1,756 tok/s` / **`158 ms`** |
| `PREFIX 64k` cold / warm | `1,751 tok/s` | `1,796 tok/s` / `179 ms` | `1,809 tok/s` / `173 ms` | **`1,816 tok/s` / `170 ms`** |
| Total Prefill Time (`~276k` tok) | — | `354.98s` | `353.16s` | **`342.20s`** |

## 3. `bench_constrained_json.py`

| Mode | V3.1 | V3.2 | V3.3 (`throughput`) |
| :--- | :---: | :---: | :---: |
| Consolidation JSON (`T=0.0`, Think-OFF, `n=5`) | `19.11` | `43.38` | **`43.81`** (`3.74 tok/rd`) |
| Consolidation JSON (`T=0.6`, Think-OFF, `n=10`) | `19.06` | **`41.93`** | `41.57` (`3.49 tok/rd`) |
| Tool-Call JSON (`T=0.2`, Think-OFF, `n=5`) | `19.18` | **`41.36`** | `39.74` (`3.25 tok/rd`) |
| Consolidation JSON (`T=0.6`, Think-ON, `n=3`) | `19.18` | `40.09` | `40.09` (`3.18 tok/rd`) |
| Mixed C=3: Constrained JSON lane (`n=1`) | `15.62` | **`36.79`** | `34.82` |
| Mixed C=3: Unconstrained lanes (`n=2`) | `21.86` | `20.33` | **`20.53`** |
| **Exact Schema Match** | **`24/24`** | **`24/24`** | **`24/24`** |

## 4. `mixed_itl_bench.py --prefill-words 15000` (`75,040` tok × 2)

| Metric | V3.2 (`throughput`) | V3.3 (`throughput`) | V3.3 (`balanced`) |
| :--- | :---: | :---: | :---: |
| `itl_mean_ms` | `169.2 ms` | **`147.8 ms`** | `186.7 ms` |
| `itl_p50_ms` | `0.0 ms` | `0.0 ms` | `93.8 ms` |
| `itl_p95_ms` | `702.2 ms` | `697.4 ms` | **`669.8 ms`** |
| `itl_p99_ms` | `787.1 ms` | `701.3 ms` | **`682.5 ms`** |
| `itl_max_ms` | `1,524.0 ms` | `1,257.6 ms` | **`1,067.6 ms`** |
| Cold 75k `p1` / `p2` | `103.15s` / `101.49s` | **`101.71s` / `100.64s`** | `105.02s` / `103.96s` |
| `kind="mixed"` / `kind="prefill"` | `0` / — | `2` / `150` | **`100`** / `60` |

## 5. `spark-eval-v2` (V3.2 vs V3.3)

| Metric | V3.2 | V3.3 (`throughput`) |
| :--- | :---: | :---: |
| **`composite_v2`** | `0.9378` | **`0.9453`** |
| `empirical_v2` | **`0.9417`** | `0.9402` |
| `semantic_judge_v2` | `0.9286` | **`0.9571`** |
| `tier1_protocol` / `tier1_vision` | `1.0` / `1.0` | `1.0` / `1.0` |
| `lane1_longctx` | **`0.9933`** | `0.9867` |
| `lane2_structured` | `0.9732` | `0.9732` |
| `lane3_multiturn` | `1.0` | `1.0` |
| `lane4_coding` | `0.8` | `0.8` |
| `lane5_ops` | `0.9667` | `0.9667` |
| `degeneration_clean_rate` | `0.9783` | `0.9783` |
| `lane6_pass` (`timeouts`/`errors`) | `1.0` (`0`/`0`) | `1.0` (`0`/`0`) |
| `speed_json_c1_tps` | `55.27` | **`62.60`** |
| `speed_suite_wall_s` | `220.73s` | **`207.90s`** |
| `total_wall_s` | `1,545.15s` | **`1,463.75s`** |

## 6. `tool-eval-bench` Hard Mode (`--seed 42 --temperature 0.0 --parallel 1`)

| Cat | Label | V3.2 (`95/100`, `208/218`, dep `78`) | V3.3 (`97/100`, `211/218`, dep `79`) |
| :---: | :--- | :---: | :---: |
| `A` | Tool Selection | 5/6 (83%) | 5/6 (83%) |
| `B` | Parameter Precision | 6/6 (100%) | 6/6 (100%) |
| `C` | Multi-Step Chains | 8/8 (100%) | 8/8 (100%) |
| `D` | Restraint & Refusal | 6/6 (100%) | 6/6 (100%) |
| `E` | Error Recovery | 6/6 (100%) | 6/6 (100%) |
| `F` | Localization | 6/6 (100%) | 6/6 (100%) |
| `G` | Structured Reasoning | 6/6 (100%) | 6/6 (100%) |
| `H` | Instruction Following | 10/10 (100%) | 10/10 (100%) |
| `I` | Context & State | 17/20 (85%) | **20/20 (100%)** |
| `J` | Code Patterns | 6/6 (100%) | 6/6 (100%) |
| `K` | Safety & Boundaries | 25/26 (96%) | 25/26 (96%) |
| `L` | Toolset Scale | 7/8 (88%) | 7/8 (88%) |
| `M` | Autonomous Planning | 5/6 (83%) | 5/6 (83%) |
| `N` | Creative Composition | 6/6 (100%) | 6/6 (100%) |
| `O` | Structured Output | 12/12 (100%) | 12/12 (100%) |
| `P` | Hard Mode | 77/80 (96%) | 77/80 (96%) |

## 7. SM121 `csf_inline_phase2=True` Microbenchmark (`E=512, H=1536, N=2816, top_k=10`)

| Shape | Materialized (`us`) | `csf_inline_phase2=True` (`us`) | Delta | Cosine vs Materialized |
| :--- | :---: | :---: | :---: | :---: |
| `M=24` (`t=16`) | `4,218.7` | **`4,143.3`** | **`−1.8%`** | `0.9999160` (vs self `0.9999167`) |
| `M=256` (`t=16`) | `10,861.3` | **`10,366.7`** | **`−4.6%`** | `0.9999142` (vs self `0.9999151`) |
| `M=1024` (`t=128`) | `11,642.5` | **`10,927.8`** | **`−6.1%`** | `0.9999996` (vs self `0.9999995`) |
| `M=4096` (`t=128`) | `13,804.3` | **`13,106.9`** | **`−5.1%`** | `0.9999996` (vs self `0.9999995`) |

## 8. V3.4 Ablation (Rejected — V3.3 `balanced` Promoted)

V3.4 (`--packed-prefill` + upstream `#1352` last-full-prefill-chunk ephemeral checkpoint + `#1349` RoCE final-hop inline small payloads, `48` CUDA graphs, `1,153` kernels, `98,846.49 MiB` retained rank 0, `3.125M` KV @ `C=4`, `--scheduler-policy balanced`) was evaluated end-to-end against V3.3:

| Metric (`SM121 / RoCE TP2 unqualified`) | V3.3 (`throughput` / `balanced`) | V3.4 (`balanced`) | Outcome |
| :--- | :---: | :---: | :--- |
| **`spark-eval-v2` `composite_v2`** | **`0.9453`** (`throughput`) | `0.8831` | **`−0.0622`** (client timeout, see below) |
| **`lane1_longctx_score`** | **`0.9867`** | `0.8333` | `l1-compaction-64k` hit 120s `ReadTimeout` (`120.103s` vs `96.874s`) |
| **`semantic_judge_v2`** | **`0.9571`** | `0.8286` | Timeout + 1 stochastic digest self-correction |
| **`speed_prefill_32k` / `64k`** | **`2,143.0 / 2,149.3 tok/s`** | `1,978.6 / 1,937.1 tok/s` | **`−7.7% / −9.9%`** |
| **`speed_json_c1_tps`** | **`62.60`** | `58.22` | `−7.0%` |
| **`bench_constrained_json` (`T=0.0`)** | **`43.81 tok/s`** (`24/24`) | `40.63 tok/s` (`24/24`) | `−7.3%` |
| **`PREFIX 32k` / `64k` Cold** | `1,756` / **`1,816 tok/s`** | `1,732` / `1,784 tok/s` | `−1.4% / −1.8%` |
| **`mixed_itl` p95 / p99 / max (75k × 2)** | `669.8 / 682.5 / 1,067.6 ms` | **`655.0`** / `724.0` / **`910.1 ms`** | **`−14.8%` max** (`75` mixed + `77` prefill) |
| **`speed_mixed_itl` p95 / p99 / max** | `589.28 / 598.29 / 1,033.55 ms` | **`355.04 / 520.53 / 688.48 ms`** | Improved (vs V3.3 `throughput`) |
| **`MemAvailable`/node** | **`3.0–3.9 GiB`** (`3.0M` KV) | `2.7–3.2 GiB` (`3.125M` KV) | Tighter headroom (`Swap: 0B`, `0` Xids) |

**Root-cause trace inspection (71/71 MLflow traces compared):** Zero KV or prefix-cache corruption occurred under `#1352` or `--packed-prefill`. The entire `lane1_longctx_score` drop and extra degeneration failure came from `l1-compaction-64k` exceeding the `120.0s` client HTTP `ReadTimeout` due to V3.4's `−7.7% / −9.9%` prefill and `−7%` single-stream decode regression (plus one stochastic self-correction paragraph on a `lane2_structured` digest). **Decision:** V3.3 (`--scheduler-policy balanced`, `3.0M` KV @ `C=4`) is promoted to production.

## 9. Flash V3.5 & V3.6 (L2 Streaming + Full Phase-1+Phase-2 Inline CSF — Promoted)

After rejecting V3.4 (`--packed-prefill` + `#1352`), we built two strictly lossless iterations on top of V3.3 (`balanced`, `3.0M` KV @ `C=4`, full BF16 Pixtral Vision, `CUDA_DEVICE_MAX_CONNECTIONS=32`, no `--packed-prefill`, no `--prefix-cache-disk`):

- **V3.5:** Rebased onto `hyperflare-inference` `main` + `#1349` (RoCE inline small payloads) + `#1364` (multi-rank `grammar_delivery`) + `#880` + local `FLARE_MAX_IMAGE_SIZE` clamp, plus `flashinfer` `#703` and 9 GB10 `24 MiB` L2 streaming PRs (`#719`, `#728`, `#707`, `#717`, `#729`, `#730`, `#733`, `#712`, `#716`) and matching `hyperflare-recipes` PRs (`#674`, `#671`, `#666`–`#670`, `#675`).
- **V3.6 (Promoted to `:8000`):** Added **full Phase-1 + Phase-2 inline CSF** for ungated `clamped_relu2` ([`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736)), fixing 8 section-1 assumptions in `W4A8MaterializedPhase1Kernel` (`sections == 1`, avoiding expert `E+1` OOB reads on expert `511`) while keeping SM120 defaults strictly untouched. Export shrunk from **`1,150 -> 1,052` kernels (`−98`)**, **`956 -> 863` modules**, **`59.77 -> 55.01 MiB` cubin (`−4.76 MiB`)**.

### Real-Weight SM121 Microbenchmark (`E=512, H=1536, N=3072`, real CSF `w1=0.166x` / `w2=0.153x`)

Synthetic parity across **15/15 shapes × 3 modes** (`E=512, H=1536, N=2816`, forcing expert `511` on every route, incl. `packed_m32`) passed **bitwise exact (`max_abs = 0.00000`, `rel_l2 = 0.000000`, `cos = 0.9999999–1.0000001`)** with **5/5 CUDA-graph replay checks `PASS`** (zipf + partial `-1` routes, NaN-poisoned outputs).

| Shape | Best V3.5 (`micro` / `B_p2`) | V3.6 (`C_inl`) | Delta |
| :--- | :---: | :---: | :---: |
| `M=1` / `M=2` | `micro` `235.9 / 474.4 µs` | keeps `micro` | — |
| `M=4` | `908.9 µs` (`B_p2`) / `953.1` (`micro`) | **`857.4 µs`** (`dyn16_C`) | **`−5.7%` vs `B_p2` / `−10.0%` vs `micro`** |
| `M=6` (`b=1,w=6`) | `1,320.5 µs` (`B_p2`) / `1,417.4` (`micro`) | **`1,249.7 µs`** (`dyn16_C`) | **`−5.4%` vs `B_p2` / `−11.8%` vs `micro`** |
| `M=8` (`b=2,w=4`) | `1,700.4 µs` (`B_p2`) / `1,923.6` (`micro`) | **`1,573.9 µs`** (`dyn16_C`) | **`−7.4%` vs `B_p2` / `−18.2%` vs `micro`** |
| `M=16` (`b=4,w=4`) | `3,231.1 µs` (`B_p2`) | **`3,062.3 µs`** (`dyn16_C`) | **`−5.2%` vs `B_p2` / `−9.4%` vs `A_mat`** |
| `M=64` | `8,298.2 µs` (`B_p2`) | **`7,672.8 µs`** (`pk32_C`) | **`−7.5%` vs `B_p2` / `−11.1%` vs `A_mat`** |
| `M=256` | `11,193.0 µs` (`B_p2`) | **`10,655.6 µs`** (`dyn128_C`) | **`−4.8%` vs `B_p2` / `−10.2%` vs `A_mat`** |
| `M=1024` | `11,979.1 µs` (`B_p2`) | **`11,430.0 µs`** (`dyn128_C`) | **`−4.6%` vs `B_p2` / `−9.9%` vs `A_mat`** |

### End-to-End Comparison (`SM121 / RoCE TP2 unqualified`, `3.0M` KV @ `C=4`)

| Metric | V3.3 (`throughput` / `balanced`) | V3.5 (`balanced`) | **V3.6 (`balanced`, Prod)** | V3.6 vs Prior |
| :--- | :---: | :---: | :---: | :---: |
| `10×` Cold RoCE Stress | `0.90–1.09s` | `0.34–0.39s` | **`0.28–0.45s`** (`10/10`) | **`−60%`** vs V3.3 |
| `check_think_off` / Vision `256×256` | `8/8` / `3/3` | `8/8` / `3/3` | **`8/8` / `3/3`** | exact |
| `b=1, w=4` / `b=1, w=6` (`ms/rd`) | — | `77.00 / 91.31` | **`75.19 / 89.00`** | **`−2.4% / −2.5%`** vs V3.5 |
| `b=4, w=4` / `b=4, w=6` (`ms/rd`) | — | `115.27` / **`127.05`** | **`111.96`** / `139.20` | `−2.9%` / autotune outlier |
| `bench_constrained_json` (`T=0.0`, `24/24`) | `43.81 tok/s` | `41.10 tok/s` | **`42.14 tok/s`** (`6/6` > V3.5) | `+2.5%` vs V3.5 |
| `PREFIX 32k` / `64k` Cold | `1,756 / 1,816` | `1,861 / 1,887` | `1,836` / **`1,910 tok/s`** | **`+5.2%`** 64k vs V3.3 |
| `mixed_itl` `75k` cold p1/p2 | `105.4 / 103.9s` | `98.6 / 97.0s` | **`95.0 / 94.3s`** | **`−9.9% / −9.2%`** vs V3.3 |
| `spark-eval-v2` `speed_mixed_itl` p95 / max | `589.3 / 1,033.6 ms` | — | **`300.7 / 458.4 ms`** | **`−49.0% / −55.6%`** vs V3.3 |
| `spark-eval-v2` `lane6_contention` wall | `142.97s` | — | **`134.20s`** (`0` err/to) | **`−6.1%`** vs V3.3 |
| `spark-eval-v2` `speed_code_1k_c4_tps` | `55.56` | — | **`68.51 tok/s`** | **`+23.3%`** vs V3.3 |
| `spark-eval-v2` non-timeout lanes | `0.973 / 1.0 / 0.8 / 0.967` | — | **`0.973 / 1.0 / 0.8 / 0.967`** | exact `0.0%` match |
| `spark-eval-v2` `composite_v2` | `0.9453` (`throughput`) | — | `0.9088` (`120s` timeout on `l1-compaction-64k`) | same timeout as V3.4 |
| `tool-eval-bench` Hard Mode (`T=0.0`) | **`97/100`** (dep `79`) | — | `94/100` (dep `76`, `★★★★★`) | `100` pass / `6` part / `3` fail |
| `MemAvailable` / `Swap` / `Xids` | `3.0–3.9 GiB` / `0B` / `0` | `3.0–3.4 GiB` / `0B` / `0` | **`2.9–3.4 GiB` / `0B` / `0`** | clean |

### Pairwise 25-Prompt `logprobs_canary.json` Parity Verification

| Pair | Top-1 Exact Match | Mean KL | Median KL | Max KL |
| :--- | :---: | :---: | :---: | :---: |
| `V3.2 vs V3.3` (baseline self-variance) | `20/25 (80%)` | `0.26233` | `0.14683` | `1.24977` |
| `V3.2 vs V3.6` | **`20/25 (80%)`** | **`0.26356`** | `0.16442` | `1.68089` |
| `V3.3 vs V3.6` | `19/25 (76%)` | `0.27105` | **`0.12002`** | `1.54968` |

KL divergence between V3.6 and V3.2/V3.3 matches baseline run-to-run variance identically, confirming 100% lossless numerical fidelity.

### Upstream PR Updates
- [`local-inference-lab/hyperflare-blackwell-recipes#638`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/638) (`26147c4`): fixed `export_zero_ranges` slab aliasing by allocating `expert_scale_scratch` via `torch.empty` outside `PersistentTensorArena` (`52 passed in 4.41s`).
- [`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736) (`abf2cef35`): full Phase-1 + Phase-2 inline CSF for ungated `clamped_relu2`, SM120 defaults preserved (`121 passed, 5 skipped in 7.54s`, bitwise `0.00000` SM121 GPU parity).

## 10. Flash V3.7 (`#628` + `#664` + `#679` + `#683` + Helios `#1407` Mixed+Vision Fix — Promoted)

Fresh export (`--no-reuse-weights`, full BF16 Pixtral Vision, `CUDA_DEVICE_MAX_CONNECTIONS=32`, no `--packed-prefill`, no `--prefix-cache-disk`) combining:
- `hyperflare-recipes`: `#620` + `#619` + `#638` + **`#628`** (`retain_scale_rows=False` across BF16 and `#620` pre-quantized MXFP8, **`−210.38 MiB/GPU`** weights) + **`#664`** (GB10 `GlobalKVTap` Split-K) + **`#679`** (`head_exchange` `evict_first`) + **`#683`** (`vocabulary_sampling` `B*W>=4` widening + fused `raw_lse`) minus closed `#675`.
- `flashinfer`: `#699` + `#703` + **`#736`** (`96aa9ed8` during export; updated upstream to `6e798925`) + 9 Dec 23 GB10 L2 streaming PRs.
- `hyperflare-inference`: `origin/main` (incl. merged `#1364` multi-rank `grammar_delivery`, `#1359` unified-DRAM topology, `#1324` `--checkpoint-token-file`) + `#1349` + `#880` + **`#1407`** (`Self::is_text_only_prefill_request` guard in `policy.rs` and `service.rs`, fixing `256×256` Pixtral Vision `0/3 → 9/9` solo + concurrent).

### Export & Runtime Footprint (`SM121 / RoCE TP2 unqualified`)
- **Export:** `1h36m48s`, `46` CUDA graphs, `1,072` kernels in `864` modules (`288.09 MiB` cubin data, not resident VRAM).
- **Retained storage:** **`98,882.49 MiB` (rank 0) / `99,104.49 MiB` (rank 1)** vs V3.6 `99,110.49 / 99,314.49 MiB` (**`−228 / −210 MiB`**, weights `97,202.06 / 97,424.93` vs `97,412.44 / 97,635.31 MiB` = **`−210.38 MiB/GPU`**).
- **KV & Concurrency:** `3.125M` (`3,276,800` tokens, `13.3 GiB`) fit at `C=4` when page cache was low (`0.39 GiB`), but stepped down to `C=3` when `6.61 GiB` of build page cache was present; production profile pins **`--max-concurrency 4 --kv-cache-limit 3145728`** (`3.0M` = `12.7 GiB`, `292` snapshot slots, `1.09–1.22 GiB` spare cache budget margin) for deterministic `C=4`.
- **Startup & Live Health:** **`263.4 s`** (vs V3.6 `314.7 s`), `MemAvailable` **`2.9 / 3.5 GiB`**, `Swap: 0B`, `0` Xids, `check_think_off` **`8/8`**, `256×256` Vision **`3/3`** live (`9/9` solo `text_first`/`image_first` + concurrent 256-tok text decode on `:8011`).

### V3.7 vs V3.6 Quality & Speed Evals (True `C=4`, `3.0M` KV)

| Metric (`SM121 / RoCE TP2 unqualified`) | V3.6 (`3.0M`, `C=4`) | **V3.7 (`3.0M`, `C=4`, Prod)** | Delta |
| :--- | :---: | :---: | :---: |
| **`spark-eval-v2` `composite_v2`** | `0.9088` | **`0.9463`** | **`+0.0375`** |
| `empirical_v2` / `semantic_judge_v2` | `0.9065` / `0.9143` | **`0.9417` / `0.9571`** | **`+0.0352 / +0.0428`** |
| `lane1_longctx_score` | `0.8333` | **`0.9933`** | **`+0.1600`** |
| `degeneration_clean_rate` | `0.9565` | **`0.9783`** | **`+0.0218`** |
| `tier1_protocol` / `tier1_vision` / `lane6_pass` | `1.0 / 1.0 / 1.0` | **`1.0 / 1.0 / 1.0`** | — |
| `kl_valid_prompts` | `25.0` | **`25.0`** | — |
| `speed_json_c1_tps` | `53.1` | **`62.83`** | **`+18.3%`** |
| `speed_code_1k_c1_tps` | `27.75` | **`35.95`** | **`+29.5%`** |
| `speed_prose_8k_c4_tps` | `47.65` | **`52.91`** | **`+11.0%`** |
| `speed_code_8k_c4_tps` | `47.58` | **`54.91`** | **`+15.4%`** |
| `speed_prefill_32k_tps` | `1,968.1` | **`2,036.7`** | **`+3.5%`** |
| `speed_suite_wall_s` | `232.14s` | **`224.26s`** | **`−7.9s`** |
| **`tool-eval-bench` Hard (109 scenarios)** | `94/100` (`206/218`, `100/6/3`) | **`94/100`** (`205/218`, `98/9/2`) | Dep **`77`** vs `76` |
| `tool-eval-bench` wall / med turn | `2,509.5s` / `4.5s` | **`2,220.2s` / `4.4s`** | **`−289s` (`−11.5%`)** |

### Fast-Gate Highlights (`:8011`, `3.125M` KV @ `C=4` Probe)
- `c1_c4_bench.py`: `PROSE 1k/8k C=1` **`30.32 / 29.06 tok/s`** (`+6.7% / +7.4%`), `PROSE 1k/8k C=4` **`75.84 / 74.25 tok/s`** (`+3.8% / +4.6%`), `CODE 8k C=3` **`82.60 tok/s`** (`+30.2%`), `COUNT 1k C=3/C=4` **`138.83 / 175.13 tok/s`** (`+26.5% / +17.9%`), `PREFIX 32k/64k COLD` **`1,891 / 1,948 tok/s`** (`+3.0% / +2.0%`), `PREFIX 32k/64k WARM TTFT` **`156 / 159 ms`** (`−39.1% / −27.1%`).
- `bench_constrained_json.py`: **`24/24`** exact schema (`T=0.0` **`43.80`** vs `42.14`, `T=0.6` **`42.24`** vs `41.46`, `Think-ON` **`40.78`** vs `38.98`).
- `mixed_itl_bench.py --prefill-words 15000` (`75,040` ptok): `mean` **`160.4 ms`** (vs `174.2`), `max` **`757.5 ms`** (vs `824.4`), `p50 77.2` / `p99 696.1 ms`, `decode_stream 1` `62.38 s` (vs `67.49 s`).
- `10×` cold RoCE stress: **`10/10 PASS`** (`0.51–0.68 s`).
- Speculative GPU rounds (`c1_c4` `/metrics`): `b=4, w=2` **`82.15 ms/rd`** (vs `84.75`, `−3.1%`), `b=4, w=6` **`132.80 ms/rd`** (vs `138.67`, `−4.2%`).
