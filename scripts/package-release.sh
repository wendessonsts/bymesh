#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${BYMESH_TARGET:-$(rustc -vV | sed -n 's/^host: //p')}"
VERSION="$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$ROOT_DIR/Cargo.toml" | head -n 1)"
OUTPUT_DIR="${BYMESH_RELEASE_DIR:-$ROOT_DIR/dist}"
PACKAGE_NAME="bymesh-${VERSION}-${TARGET}"
BUILD_DIR="$ROOT_DIR/target/$TARGET/release"
PACKAGE_DIR="$OUTPUT_DIR/$PACKAGE_NAME"

cargo build --release --locked --target "$TARGET" --workspace

rm -rf "$PACKAGE_DIR"
mkdir -p "$PACKAGE_DIR/bin"
cp "$BUILD_DIR/bymesh" "$PACKAGE_DIR/bin/bymesh"
cp "$BUILD_DIR/bymesh-worker" "$PACKAGE_DIR/bin/bymesh-worker"

if [[ -n "${BYMESH_RPC_SERVER_BIN:-}" ]]; then
    cp "$BYMESH_RPC_SERVER_BIN" "$PACKAGE_DIR/bin/ggml-rpc-server"
fi

cp "$ROOT_DIR/LICENSE" "$PACKAGE_DIR/LICENSE"
cp "$ROOT_DIR/README.md" "$PACKAGE_DIR/README.md"
tar -C "$OUTPUT_DIR" -czf "$OUTPUT_DIR/$PACKAGE_NAME.tar.gz" "$PACKAGE_NAME"
printf 'pacote criado: %s\n' "$OUTPUT_DIR/$PACKAGE_NAME.tar.gz"
