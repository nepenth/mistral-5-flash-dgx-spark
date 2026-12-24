# Patches

All 2× GB10 NemoChonk TP2 runs referenced here are community-validated on dual-rail 200GbE ConnectX-7 RoCEv2 (`SM121 / RoCEv2 TP2`; upstream targets SM120 PCIe).

## Upstream PR Patches

| Patch File | Upstream PR | Status | Purpose |
| :--- | :--- | :---: | :--- |
| `flashinfer-699-csf-clamped-relu2.patch` | [`local-inference-lab/flashinfer#699`](https://github.com/local-inference-lab/flashinfer/pull/699) | `Ready To Merge` (`4a35c127`) | Allow 128-aligned ungated `clamped_relu2` MXFP4 W4A8 CSF scale compression; preserve `A16` inline CSF |
| `flashinfer-703-csf-inline-phase2.patch` | [`local-inference-lab/flashinfer#703`](https://github.com/local-inference-lab/flashinfer/pull/703) | `Ready To Merge` (`65921d44`, stacked on `#699`) | Enable `csf_inline_phase2=True` for 128-aligned ungated `clamped_relu2` on SM121 (`-1.8%` to `-6.1%` MoE latency) |
| `flashinfer-736-csf-inline-phase1.patch` | [`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736) | Open (`6e798925`, stacked on `#703`, re-review requested) | Enable full Phase-1+Phase-2 inline CSF for ungated `clamped_relu2` (SM120 defaults preserved, padded N=384 reader, ungated TMA CSF byte accounting fix, standalone TMA parity test, `-4.6%` to `-18.2%` real `moe-L09`) |
| `recipes-619-sharded-embeddings.patch` | [`local-inference-lab/hyperflare-recipes#619`](https://github.com/local-inference-lab/hyperflare-recipes/pull/619) | Open (`2af46eec`, Changes Requested) | Column-shard `tok_embeddings.weight` across TP>1 via `PreparedShardedEmbedding`; forwards `embedding_runtime` through mixed & packed prefill |
| `recipes-620-pruned-mxfp4.patch` | [`local-inference-lab/hyperflare-recipes#620`](https://github.com/local-inference-lab/hyperflare-recipes/pull/620) | `Ready To Merge` (`bdba0639`) | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| `recipes-638-csf-scales.patch` | [`local-inference-lab/hyperflare-recipes#638`](https://github.com/local-inference-lab/hyperflare-recipes/pull/638) | Open (`43e95d2`, re-review requested, `Depends-On: flashinfer#736`) | Wire `--expert-scale-compression csf` (`-4.61 GiB/rank`), allocate mutable `expert_scale_scratch` inside `retained_storage_context()`, SM120/121 + `tiered_packer` guards |
| `inference-880-chat-thinkoff-default-none.patch` | [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | `Ready To Merge` (`8e5adacf`) | Preserve truthy Chat thinking shorthands when a core declares `default_value = "none"` |
| `inference-1407-mixed-exclude-multimodal.patch` | [`NVIDIA/hyperflare-inference#1407`](https://github.com/NVIDIA/hyperflare-inference/pull/1407) | Open (`4eca7de`) | Exclude non-text-only prompts (`image_slot`/`vision_patches`/`audio_slot`) from `GraphKind::Mixed` in `policy.rs` and `service.rs` (fixes `256×256` Vision `0/3 → 9/9`) |

## Additional Upstream Stack Changes (Flash V3.7)

- `NVIDIA/hyperflare-inference`: `origin/main` (incl. merged `#1364` multi-rank `grammar_delivery`, `#1359` unified-DRAM topology, `#1324` multi-host export `--checkpoint-token-file`) + `#1349` (RoCE inline small payloads) + `#880` + `#1407` (Mixed+Vision fix), plus local `FLARE_MAX_IMAGE_SIZE` clamp in `max_side_patch_merge.rs`.
- `local-inference-lab/hyperflare-recipes`: `#620` + `#619` + `#638` + `#628` (`retain_scale_rows=False` across BF16 and `#620` pre-quantized MXFP8, **`-210.38 MiB/GPU`**) + `#664` (GB10 `GlobalKVTap` Split-K) + `#679` (`head_exchange` `evict_first`) + `#683` (`vocabulary_sampling` `B*W>=4` widening + fused `raw_lse`) minus closed `#675`.
- `local-inference-lab/flashinfer`: `#699` + `#703` + `#736` + 9 Dec 23 GB10 `24 MiB` L2 streaming PRs (`#719`, `#728`, `#707`, `#717`, `#729`, `#730`, `#733`, `#712`, `#716`).

## Local-Only SM121 GB10 Patches (Do NOT Push Upstream)

| Patch File | Purpose |
| :--- | :--- |
| `local-gb10-tp2-admit.patch` | Admits TP2 export for pruned Flash on unified-memory SM121 GB10 (`123 GiB`/node) |
| `local-multi-rank-grammar-delivery.patch` | Historical V3.1–V3.6 multi-rank async `grammar_delivery` patch (superseded upstream by merged `NVIDIA/hyperflare-inference#1364`, which replaced `#1223`) |
