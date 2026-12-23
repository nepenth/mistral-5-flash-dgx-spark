#!/usr/bin/env bash
# Build the Hyperflare + FlashInfer + hyperflare-recipes stack for Mistral 5 Flash
# on 2x NVIDIA DGX Spark (GB10 SM121 / RoCE TP2 unqualified).
set -euo pipefail

SRC_ROOT="${SRC_ROOT:-/opt/flare/src/hyperflare-flash}"
INSTALL_BIN="${INSTALL_BIN:-/opt/flare/bin/flare-flash}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> Checking source trees under ${SRC_ROOT}"
for d in flashinfer hyperflare-recipes hyperflare-inference; do
  if [[ ! -d "${SRC_ROOT}/${d}" ]]; then
    echo "ERROR: missing ${SRC_ROOT}/${d}" >&2
    exit 1
  fi
done

echo "==> Patch order (apply only patches not yet merged into your checkouts):"
ls -1 "${REPO_ROOT}/patches/"*.patch

echo "==> Building flare-cli release binary"
cd "${SRC_ROOT}/hyperflare-inference"
cargo build --locked --release --manifest-path flare-cli/Cargo.toml

echo "==> Installing ${INSTALL_BIN} (mode 0755, root:flare)"
install -m 0755 -o root -g flare flare-cli/target/release/flare "${INSTALL_BIN}"
echo "Done. Copy ${INSTALL_BIN} to rank 1 as well."
