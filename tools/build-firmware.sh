#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build every Spectre-Sense firmware variant (OTA image + full-flash merged image).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO/firmware/src/spectre-sense"
MAJ=$(sed -n 's/^#define SPECTRE_FW_MAJOR \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
MIN=$(sed -n 's/^#define SPECTRE_FW_MINOR \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
PAT=$(sed -n 's/^#define SPECTRE_FW_PATCH \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
VER="v${MAJ}.${MIN}.${PAT}"
OUT="$REPO/firmware/builds/v${MAJ}.${MIN}"
CLI="${ARDUINO_CLI:-}"
if [ -z "$CLI" ]; then CLI="$(command -v arduino-cli || true)"; fi
if [ -z "$CLI" ] || [ ! -x "$CLI" ]; then
  for c in "$HOME/Downloads"/arduino-ide_*/resources/app/lib/backend/resources/arduino-cli; do
    [ -x "$c" ] && CLI="$c"
  done
fi
[ -x "$CLI" ] || { echo "arduino-cli not found; set ARDUINO_CLI"; exit 1; }
mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== esp32 (classic) =="
"$CLI" compile --fqbn 'esp32:esp32:esp32:FlashSize=4M,PartitionScheme=default' --output-dir "$TMP/esp32" "$SRC"
echo "== esp32s3 (generic) =="
"$CLI" compile --fqbn 'esp32:esp32:esp32s3:FlashSize=8M,PSRAM=disabled,PartitionScheme=default' --output-dir "$TMP/s3" "$SRC"
echo "== esp32s3 (XIAO) =="
"$CLI" compile --fqbn 'esp32:esp32:XIAO_ESP32S3:PartitionScheme=default_8MB' --output-dir "$TMP/xiao" "$SRC"

for kind in esp32 s3 xiao; do
  cp "$TMP/$kind/spectre-sense.ino.bin" "$OUT/spectre-sense-$kind-${VER}-ota.bin"
  cp "$TMP/$kind/spectre-sense.ino.merged.bin" "$OUT/spectre-sense-$kind-${VER}-merged.bin"
done
ls -l "$OUT"
