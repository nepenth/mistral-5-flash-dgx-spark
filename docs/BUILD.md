# Build, Export & Serve Guide

> **Environment:** Community-validated on 2× GB10 SM121 over dual-rail 200GbE ConnectX-7 RoCEv2 TP2 (upstream Hyperflare targets SM120 PCIe).

## 1. Prerequisites

- 2× NVIDIA DGX Spark / ASUS Ascent GX10 (`GB10 SM121`, `123 GiB` unified LPDDR5X/node) connected via dual-rail 200GbE ConnectX-7 RoCEv2 on an RFC-1918 lab subnet (e.g., `192.168.100.10` / `192.168.100.11`).
- Dedicated `nologin` system user (`flare`) and FHS directories:
  - `/opt/flare/bin`
  - `/opt/flare/src/hyperflare-flash`
  - `/var/lib/flare`
  - `/var/cache/flare-flash-pruned`
- Pre-downloaded checkpoint snapshot under `/var/cache/flare-flash-pruned/huggingface`:
  - `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` @ rev `ad015955e04c32b54ed38f74f515667fb73bdd0e`.
- Disk headroom: `>= 200 GiB` free on rank 0 cache mount and `>= 100 GiB` free on rank 1 cache mount.

## 2. Apply Patches

Check [`patches/README.md`](../patches/README.md) for the exact PR status before applying:

1. **`flashinfer`:** `flashinfer-699-csf-clamped-relu2.patch`, `flashinfer-703-csf-inline-phase2.patch`, then `flashinfer-736-csf-inline-phase1.patch` (plus the 9 Dec 23 GB10 L2 streaming PRs `#719/#728/#707/#717/#729/#730/#733/#712/#716`).
2. **`hyperflare-recipes`:** `recipes-620-pruned-mxfp4.patch`, `recipes-619-sharded-embeddings.patch`, `recipes-638-csf-scales.patch`, `#628` (`retain_scale_rows=False` across BF16 and `#620` pre-quantized MXFP8), `#664` (`GlobalKVTap` Split-K), `#679` (`head_exchange` `evict_first`), `#683` (`vocabulary_sampling` widening + fused `raw_lse`), matching L2 streaming PRs (minus closed `#675`), plus local-only SM121 patches `local-gb10-tp2-admit.patch` and `local-multi-rank-grammar-delivery.patch` (never push local patches upstream).
3. **`hyperflare-inference`:** `origin/main` (incl. merged `#1364` multi-rank `grammar_delivery`, `#1359` unified-DRAM topology, `#1324` `--checkpoint-token-file`) + `#1349` (RoCE inline small payloads) + `inference-880-chat-thinkoff-default-none.patch` + `inference-1407-mixed-exclude-multimodal.patch` (Mixed+Vision fix, plus local `FLARE_MAX_IMAGE_SIZE` clamp in `max_side_patch_merge.rs`).

Keep identical file contents (`sha256sum`) across both cluster nodes.

## 3. Build Binary

```bash
./scripts/build-stack.sh
```

Copy `/opt/flare/bin/flare-flash` to rank 1 (`install -m 0755 -o root -g flare`).

## 4. Export TP2 Core (Fresh Only)

Always run a fresh export without `--reuse-weights` and without `--prefix-cache-disk` (`NVIDIA/hyperflare-inference#740`):

```bash
# On both hosts, install an identical 0600 shared token file for #1324:
#   umask 077 && openssl rand -hex 32 > /tmp/export.token
# On rank 1 (<WORKER_HOST>):
CHECKPOINT_TOKEN_FILE=/tmp/export.token ROLE=rank1 ./scripts/export-core.sh

# On rank 0:
CHECKPOINT_TOKEN_FILE=/tmp/export.token ROLE=rank0 ./scripts/export-core.sh
# Delete /tmp/export.token on both hosts once export finishes.
```

Expected export summary (V3.7 production):
- `46` CUDA graphs, **`1,072` kernels in `864` modules (`288.09 MiB` cubin data, not resident VRAM)**.
- **`98,882.49 MiB` retained on rank 0 / `99,104.49 MiB` on rank 1** (weights **`−210.38 MiB/GPU`** vs V3.6 via `#628` `retain_scale_rows=False`); `0` `external-0` errors; `Swap: 0B`; `0` Xids.
- `12` mixed shapes: `[4,6,512], [4,4,512], [4,2,512], [4,1,1024], [4,1,512], [4,1,256], [2,6,512], [2,4,512], [2,2,512], [2,1,1024], [2,1,512], [2,1,256]`.
- Do **not** pass `--packed-prefill` (rejected in V3.4 due to prefill regression and tighter memory headroom).

## 5. Deployment (`llm-switch` & Systemd)

**Recommended ([`nepenth/llm-switch`](https://github.com/nepenth/llm-switch)):** Drop [`profiles/mistral5-flash-flare.conf`](../profiles/mistral5-flash-flare.conf) into `/etc/llm-switch/profiles/` (replace `<EXPORT_TAG>` and set `LLM_SWITCH_FLARE_TRUST_ARGS` in `/etc/llm-switch/llm-switch.env`), then:

```bash
llm-switch validate mistral5-flash-flare
llm-switch switch mistral5-flash-flare    # deploys both units; COHOSTED_SERVICES=0 leaves voice stopped
llm-switch adopt mistral5-flash-flare     # track already-running units without restarting
```

Note: `profiles/mistral5-flash-flare.conf` passes explicit `--max-concurrency 4 --kv-cache-limit 3145728` so `C=4` is guaranteed deterministically even if Linux page cache fluctuates, supports split head/worker cache dirs (`FLARE_CACHE_DIR` / `FLARE_WORKER_CACHE_DIR`), `FLARE_CONFIG_FILE`, `FLARE_CONFIG_DIR`, and `COHOSTED_SERVICES=0` (so any co-hosted voice stack is paused before boot and stays stopped because Flash V3.7 uses full UMA headroom).

**Manual systemd:**

1. Copy `systemd/flare-rank1.service` to rank 1 `/etc/systemd/system/` and `systemd/flare-cluster.service` to rank 0 `/etc/systemd/system/`.
2. Replace `<EXPORT_TAG>` and `<APPROVAL_KEY>` with your locally exported tag and signing key.
3. Run `systemctl daemon-reload`, then start **rank 1 first**, then **rank 0**:
   ```bash
   # Rank 1:
   sudo systemctl enable --now flare-rank1.service
   # Rank 0:
   sudo systemctl enable --now flare-cluster.service
   ```
4. Verify:
   - Startup completes in `~263 s` on steady-state cached rank 1.
   - Logs confirm `concurrency 4`, `3145728 KV tokens`, `12.7 GiB`, and `2 rails per peer`.
   - `curl -sf http://127.0.0.1:8000/v1/models` reports `"max_concurrency": 4`.
   - `free -h` reports `Swap: 0B` and `dmesg | grep -i Xid` is empty.
