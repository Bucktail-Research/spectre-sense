#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Spectre-Sense - install/sync the PC stack into ~/.local and (re)start user services.
#
#   tools/install-pc.sh                             copy code, create venv, install services
#   tools/install-pc.sh --no-systemd                skip systemd unit install/restart
#   tools/install-pc.sh --migrate-from <old-name>   one-time move of a pre-rename data dir
#
# Environment: SPECTRE_BASE_DIR (default: ~/.local/share/spectre-sense)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${SPECTRE_BASE_DIR:-$HOME/.local/share/spectre-sense}"
BIN="$HOME/.local/bin"
VIEW="$BASE/viewer"
CFG="${SPECTRE_CONFIG_DIR:-$HOME/.config/spectre-sense}"
USE_SYSTEMD=1
MIGRATE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --no-systemd) USE_SYSTEMD=0; shift ;;
    --migrate-from) MIGRATE="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ -n "$MIGRATE" ]; then
  OLD="$HOME/.local/share/$MIGRATE"
  if [ -d "$OLD" ] && [ ! -e "$BASE" ]; then mv "$OLD" "$BASE"; echo "migrated data dir: $OLD -> $BASE"; fi
  OLDC="$HOME/.config/$MIGRATE"
  if [ -d "$OLDC" ] && [ ! -e "$CFG" ]; then mv "$OLDC" "$CFG"; echo "migrated config dir: $OLDC -> $CFG"; fi
fi

mkdir -p "$VIEW/static" "$BASE/training" "$BASE/models" "$BASE/config/examples" "$BIN" "$CFG"
cp "$REPO/viewer/server.py" "$REPO/viewer/csi_features.py" "$REPO/viewer/geometry.py" \
   "$REPO/viewer/geo_model.py" "$REPO/viewer/dataset_epoch.py" "$REPO/viewer/torch_unified.py" \
   "$REPO/viewer/unified_dataset.py" "$REPO/viewer/spectre_paths.py" "$REPO/viewer/floorplan_schema.py" "$VIEW/"
[ -f "$VIEW/floorplan.json" ] || cp "$REPO/config/examples/floorplan.example.json" "$VIEW/floorplan.json"
cp -a "$REPO/viewer/static/." "$VIEW/static/"
cp -a "$REPO/config/examples/." "$BASE/config/examples/"
# Firmware images for the browser flasher and LAN OTA (built by tools/build-firmware.sh).
if [ -f "$REPO/firmware/version.h" ]; then
  mkdir -p "$BASE/firmware/builds"
  cp "$REPO/firmware/version.h" "$BASE/firmware/version.h"
  cp "$REPO/firmware/targets.json" "$BASE/firmware/targets.json"
  for d in "$REPO"/firmware/builds/v*; do
    [ -d "$d" ] || continue
    mkdir -p "$BASE/firmware/builds/$(basename "$d")"
    cp "$d"/*-merged.bin "$d"/*-ota.bin "$BASE/firmware/builds/$(basename "$d")/" 2>/dev/null || true
  done
fi
cp "$REPO/viewer/spectre_paths.py" "$BIN/"
cp "$REPO/collector/spectre-sense-collector.py" "$BIN/"
cp "$REPO/trainer/spectre-sense-train.py" "$BIN/"
cp "$REPO/tools/spectre-sense-geo-train.py" "$REPO/tools/spectre-sense-unified-train.py" \
   "$REPO/tools/spectre-sense-eval.py" "$BIN/"
cp "$REPO/contrib/router-watchdog/spectre-sense-router-reboot.py" "$BIN/"
chmod +x "$BIN"/spectre-sense-*.py

for name in train geo-train unified-train eval router-reboot; do
  cat > "$BIN/spectre-sense-$name" <<WRAP
#!/bin/sh
exec "$BASE/venv/bin/python" "$BIN/spectre-sense-$name.py" "\$@"
WRAP
  chmod +x "$BIN/spectre-sense-$name"
done

if [ ! -x "$BASE/venv/bin/python" ]; then python3 -m venv "$BASE/venv"; fi
"$BASE/venv/bin/python" -m pip install --quiet --upgrade pip
"$BASE/venv/bin/python" -m pip install --quiet -r "$REPO/requirements.txt"

if [ "$USE_SYSTEMD" = 1 ]; then
  mkdir -p "$HOME/.config/systemd/user"
  for unit in spectre-sense-collector.service spectre-sense-viewer.service; do
    sed "s|%h/.local/share/spectre-sense|$BASE|g" "$REPO/systemd/$unit" > "$HOME/.config/systemd/user/$unit"
  done
  systemctl --user daemon-reload
  systemctl --user enable spectre-sense-collector.service spectre-sense-viewer.service
  systemctl --user restart spectre-sense-collector.service spectre-sense-viewer.service
fi

echo "Installed. Viewer: http://localhost:8090  (data: $BASE)"
