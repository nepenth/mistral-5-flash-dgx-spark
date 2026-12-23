# Patches

All 2× GB10 NemoChonk TP2 validation runs referenced here are **`SM121 / RoCE TP2 unqualified`**.

## Upstream PR Patches

| Patch File | Upstream PR | Status | Purpose |
| :--- | :--- | :---: | :--- |
| `flashinfer-699-csf-clamped-relu2.patch` | [`local-inference-lab/flashinfer#699`](https://github.com/local-inference-lab/flashinfer/pull/699) | `Ready To Merge` (`4a35c127`) | Allow 128-aligned ungated `clamped_relu2` MXFP4 W4A8 CSF scale compression; preserve `A16` inline CSF |
| `flashinfer-703-csf-inline-phase2.patch` | [`local-inference-lab/flashinfer#703`](https://github.com/local-inference-lab/flashinfer/pull/703) | `Ready To Merge` (`65921d44`, stacked on `#699`) | Enable `csf_inline_phase2=True` for 128-aligned ungated `clamped_relu2` on SM121 (`-1.8%` to `-6.1%` MoE latency) |
| `flashinfer-736-csf-inline-phase1.patch` | [`local-inference-lab/flashinfer#736`](https://github.com/local-inference-lab/flashinfer/pull/736) | Open (`abf2cef3`, stacked on `#703`) | Enable full Phase-1+Phase-2 inline CSF for ungated `clamped_relu2` (8 section-0 fixes in `w4a8_phase1.py`; SM120 defaults preserved; bitwise `0.00000` SM121 parity; `-4.6%` to `-18.2%` real `moe-L09`) |
| `recipes-619-sharded-embeddings.patch` | [`local-inference-lab/hyperflare-recipes#619`](https://github.com/local-inference-lab/hyperflare-recipes/pull/619) | Open (`2af46eec`, Changes Requested) | Column-shard `tok_embeddings.weight` across TP>1 via `PreparedShardedEmbedding`; forwards `embedding_runtime` through mixed & packed prefill |
| `recipes-620-pruned-mxfp4.patch` | [`local-inference-lab/hyperflare-recipes#620`](https://github.com/local-inference-lab/hyperflare-recipes/pull/620) | `Ready To Merge` (`bdba0639`) | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| `recipes-638-csf-scales.patch` | [`local-inference-lab/hyperflare-recipes#638`](https://github.com/local-inference-lab/hyperflare-recipes/pull/638) | Open (`26147c4e`, updated for re-review) | Wire `--expert-scale-compression csf` (`-4.61 GiB/rank`), allocate mutable `expert_scale_scratch` via `torch.empty` outside `PersistentTensorArena` |
| `inference-880-chat-thinkoff-default-none.patch` | [`NVIDIA/hyperflare-inference#880`](https://github.com/NVIDIA/hyperflare-inference/pull/880) | `Ready To Merge` (`8e5adacf`) | Preserve truthy Chat thinking shorthands when a core declares `default_value = "none"` |

## Additional Upstream Stack Changes (Flash V3.5 / V3.6)

- `NVIDIA/hyperflare-inference`: `main` (`11149c2cb`) + `#1349` (RoCE inline small payloads) + `#1364` (multi-rank `grammar_delivery`), plus a local `FLARE_MAX_IMAGE_SIZE` clamp in `max_side_patch_merge.rs`.
- `local-inference-lab/flashinfer`: 9 Dec 23 GB10 `24 MiB` L2 streaming PRs (`#719`, `#728`, `#707`, `#717`, `#729`, `#730`, `#733`, `#712`, `#716`).
- `local-inference-lab/hyperflare-recipes`: matching L2 streaming PRs (`#674`, `#671`, `#666`–`#670`, `#675`).

## Local-Only SM121 GB10 Patches (Do NOT Push Upstream)

| Patch File | Purpose |
| :--- | :--- |
| `local-gb10-tp2-admit.patch` | Admits TP2 export for pruned Flash on unified-memory SM121 GB10 (`123 GiB`/node) |
| `local-multi-rank-grammar-delivery.patch` | Enables multi-rank async `grammar_delivery` (paired with `NVIDIA/hyperflare-inference#1223`, `+127%` constrained JSON) |
