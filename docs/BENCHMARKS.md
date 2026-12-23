# Detailed Verified Benchmarks (`SM121 / RoCE TP2 unqualified`)

All measurements were collected on a 2× NVIDIA DGX Spark / ASUS Ascent GX10 (`GB10 SM121`, `123 GiB` unified LPDDR5X/node, dual-rail 200GbE ConnectX-7 RoCEv2) cluster running `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` (rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`) with full BF16 Pixtral Vision.

> **Production Winner:** Flash **V3.3 (`--scheduler-policy balanced`, `3.0M` KV @ `C=4`)** is promoted to production (`:8000`, `spark-llm`). See [Section 8](#8-v34-ablation-rejected--v33-balanced-promoted) for the V3.4 ablation root-cause analysis.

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
