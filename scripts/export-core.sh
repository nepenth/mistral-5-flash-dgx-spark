#!/usr/bin/env bash
# Export Mistral 5 Flash Pruned MXFP4+MXFP8 + BF16 Pixtral Vision (TP2 RoCEv2).
# Environment: SM121 / RoCEv2 TP2 (community-validated; upstream targets SM120 PCIe).
# Run rank 1 first (`ROLE=rank1`), then rank 0 (`ROLE=rank0`).
set -euo pipefail

ROLE="${ROLE:-rank0}"
SRC_ROOT="${SRC_ROOT:-/opt/flare/src/hyperflare-flash}"
VENV_IGNITION="${VENV_IGNITION:-/opt/flare/venv/bin/ignition}"
CACHE_DIR="${CACHE_DIR:-/var/cache/flare-flash-pruned}"
RENDEZVOUS="${RENDEZVOUS:-192.168.100.10:29500}"
CHECKPOINT_TOKEN_FILE="${CHECKPOINT_TOKEN_FILE:-}"
TOKEN_ARGS=()
if [[ -n "${CHECKPOINT_TOKEN_FILE}" ]]; then
  TOKEN_ARGS=(--checkpoint-token-file "${CHECKPOINT_TOKEN_FILE}")
fi
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

export PYTHONPATH="${SRC_ROOT}/hyperflare-recipes:${SRC_ROOT}/hyperflare-inference:${SRC_ROOT}/flashinfer/flashinfer/experimental:${SRC_ROOT}/flashinfer${PYTHONPATH:+:${PYTHONPATH}}"
export FLARE_CACHE_DIR="${CACHE_DIR}"
export FLARE_CONFIG_DIR="${CACHE_DIR}/config"
export FLARE_CACHE_HOME="${CACHE_DIR}"
export HF_HOME="${CACHE_DIR}/huggingface"
export HF_HUB_CACHE="${CACHE_DIR}/huggingface/hub"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS=32

if [[ "${ROLE}" == "rank1" ]]; then
  exec "${VENV_IGNITION}" join \
    --config "${CACHE_DIR}/config/config.toml" \
    --rank 1 --ranks 2 --gpu 0 "${TOKEN_ARGS[@]}" "${RENDEZVOUS}"
elif [[ "${ROLE}" == "rank0" ]]; then
  # Fresh export only: never pass --reuse-weights or --prefix-cache-disk (#740).
  # shellcheck disable=SC2086
  exec "${VENV_IGNITION}" export nemochonk-flash-pruned-mxfp4 \
    --config "${CACHE_DIR}/config/config.toml" \
    --gpus 0 --ranks 2 --rendezvous "${RENDEZVOUS}" "${TOKEN_ARGS[@]}" \
    --max-concurrency 4 \
    --prefill-chunk-size 1024 \
    --image-concurrency 1 \
    --draft-head-quantization nvfp4 \
    --lm-head-quantization bf12 \
    --expert-scale-compression csf \
    --mtp-kv-cache fp8 \
    --mixed-prefill \
    --mtp-draft-tokens 5 \
    --autotune-effort default \
    --compile-workers 1 \
    ${EXTRA_FLAGS} \
    --verbose
else
  echo "Usage: ROLE=rank1|rank0 $0" >&2
  exit 1
fi
