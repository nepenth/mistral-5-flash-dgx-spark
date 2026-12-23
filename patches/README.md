# Patches

All 2× GB10 NemoChonk TP2 validation runs referenced here are **`SM121 / RoCE TP2 unqualified`**.

## Upstream PR Patches

| Patch File | Upstream PR | Status | Purpose |
| :--- | :--- | :---: | :--- |
| `flashinfer-699-csf-clamped-relu2.patch` | `local-inference-lab/flashinfer#699` | `Ready To Merge` | Allow 128-aligned ungated `clamped_relu2` MXFP4 W4A8 CSF scale compression; preserve `A16` inline CSF |
| `flashinfer-703-csf-inline-phase2.patch` | `local-inference-lab/flashinfer#703` | Open (stacked on `#699`) | Enable `csf_inline_phase2=True` for 128-aligned ungated `clamped_relu2` (`-1.8%` to `-6.1%` SM121 MoE latency) |
| `recipes-619-sharded-embeddings.patch` | `local-inference-lab/hyperflare-recipes#619` | Open (updated w/ `#610` + `--packed-prefill`) | Column-shard `tok_embeddings.weight` across TP>1 via `PreparedShardedEmbedding`; forwards `embedding_runtime` through mixed & packed prefill |
| `recipes-620-pruned-mxfp4.patch` | `local-inference-lab/hyperflare-recipes#620` | `Ready To Merge` | Dead-neuron width-pruned MXFP4 and pre-quantized MXFP8 checkpoint support |
| `recipes-638-csf-scales.patch` | `local-inference-lab/hyperflare-recipes#638` | Open (ready for review) | Wire `--expert-scale-compression csf` (`-4.61 GiB/rank`) and disable integrated `prefill_stream_overlap` |
| `inference-880-chat-thinkoff-default-none.patch` | `NVIDIA/hyperflare-inference#880` | `Ready To Merge` | Preserve truthy Chat thinking shorthands when a core declares `default_value = "none"` |

## Local-Only SM121 GB10 Patches (Do NOT Push Upstream)

| Patch File | Purpose |
| :--- | :--- |
| `local-gb10-tp2-admit.patch` | Admits TP2 export for pruned Flash on unified-memory SM121 GB10 (`123 GiB`/node) |
| `local-multi-rank-grammar-delivery.patch` | Enables multi-rank async `grammar_delivery` (paired with `NVIDIA/hyperflare-inference#1223`, `+127%` constrained JSON) |
