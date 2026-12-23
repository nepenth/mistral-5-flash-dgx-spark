# Build, Export & Serve Guide

> **Qualification:** All 2× GB10 NemoChonk TP2 steps below are **`SM121 / RoCE TP2 unqualified`**.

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

1. **`flashinfer`:** `flashinfer-699-csf-clamped-relu2.patch`, then `flashinfer-703-csf-inline-phase2.patch`.
2. **`hyperflare-recipes`:** `recipes-620-pruned-mxfp4.patch`, `recipes-619-sharded-embeddings.patch`, `recipes-638-csf-scales.patch`, plus local-only SM121 patches `local-gb10-tp2-admit.patch` and `local-multi-rank-grammar-delivery.patch` (never push local patches upstream).
3. **`hyperflare-inference`:** `inference-880-chat-thinkoff-default-none.patch` (and `#1223` async grammar / RoCE `CUDA_DEVICE_MAX_CONNECTIONS=32` support from `main`).

Keep identical file contents (`sha256sum`) across both cluster nodes.

## 3. Build Binary

```bash
./scripts/build-stack.sh
```

Copy `/opt/flare/bin/flare-flash` to rank 1 (`install -m 0755 -o root -g flare`).

## 4. Export TP2 Core (Fresh Only)

Always run a fresh export without `--reuse-weights` and without `--prefix-cache-disk` (`NVIDIA/hyperflare-inference#740`):

```bash
# On rank 1 (<WORKER_HOST>):
ROLE=rank1 ./scripts/export-core.sh

# On rank 0:
ROLE=rank0 ./scripts/export-core.sh
```

Expected export summary (V3.3 baseline):
- `46` CUDA graphs, `1,142` kernels in `936` modules (`55.90 MiB` cubin).
- `98,812.49 MiB` retained on rank 0; `0` `external-0` errors; `Swap: 0B`; `0` Xids.
- `12` mixed shapes: `[4,6,512], [4,4,512], [4,2,512], [4,1,1024], [4,1,512], [4,1,256], [2,6,512], [2,4,512], [2,2,512], [2,1,1024], [2,1,512], [2,1,256]`.

To enable `--packed-prefill` (V3.4 experimental), pass `EXTRA_FLAGS="--packed-prefill"` on rank 0.

## 5. Systemd Deployment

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
