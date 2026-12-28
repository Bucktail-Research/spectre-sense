#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build Spectre-Sense firmware targets from firmware/targets.json (OTA + merged
# images), then write ESP Web Tools manifests, SHA256SUMS and a self-contained
# installer bundle under <out>/installer/ (publish to Pages / attach to a Release).
#
#   tools/build-firmware.sh                  build every target
#   tools/build-firmware.sh --list           show targets
#   tools/build-firmware.sh --target s3      build selected target(s), e.g. --target s3,xiao
#   tools/build-firmware.sh --no-installer   skip manifests/installer bundle
#   tools/build-firmware.sh --out DIR        override the output directory
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$REPO/firmware/src/spectre-sense"
MAJ=$(sed -n 's/^#define SPECTRE_FW_MAJOR \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
MIN=$(sed -n 's/^#define SPECTRE_FW_MINOR \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
PAT=$(sed -n 's/^#define SPECTRE_FW_PATCH \([0-9]*\).*/\1/p' "$REPO/firmware/version.h")
VER="v${MAJ}.${MIN}.${PAT}"
OUT="$REPO/firmware/builds/v${MAJ}.${MIN}"
TARGETS=""
WANT_LIST=0
NO_INST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --list) WANT_LIST=1; shift ;;
    --target) TARGETS="${TARGETS:+$TARGETS,}${2:-}"; shift 2 ;;
    --target=*) TARGETS="${TARGETS:+$TARGETS,}${1#*=}"; shift ;;
    --no-installer) NO_INST=1; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [ "$WANT_LIST" = 1 ]; then
  python3 - "$REPO/firmware/targets.json" <<'PY'
import json, sys
for t in json.load(open(sys.argv[1])).get("targets") or []:
    print("%-8s %-28s %s" % (t["key"], t.get("label", t["key"]), t["fqbn"]))
PY
  exit 0
fi

CLI="${ARDUINO_CLI:-}"
if [ -z "$CLI" ]; then CLI="$(command -v arduino-cli || true)"; fi
if [ -z "$CLI" ] || [ ! -x "$CLI" ]; then
  for c in "$HOME/Downloads"/arduino-ide_*/resources/app/lib/backend/resources/arduino-cli; do
    [ -x "$c" ] && CLI="$c"
  done
fi
[ -x "$CLI" ] || { echo "arduino-cli not found; set ARDUINO_CLI"; exit 1; }

# Read the selected targets from targets.json: key<TAB>fqbn<TAB>file<TAB>label
mapfile -t LINES < <(python3 - "$REPO/firmware/targets.json" "$TARGETS" <<'PY'
import json, sys
path, want = sys.argv[1], sys.argv[2]
targets = json.load(open(path)).get("targets") or []
keys = [w for w in want.split(",") if w]
known = {t["key"] for t in targets}
bad = [k for k in keys if k not in known]
if bad:
    sys.stderr.write("unknown target(s): %s (known: %s)\n" % (", ".join(bad), ", ".join(sorted(known))))
    sys.exit(2)
for t in targets:
    if keys and t["key"] not in keys:
        continue
    print("%s\t%s\t%s\t%s" % (t["key"], t["fqbn"], t.get("file", t["key"]), t.get("label", t["key"])))
PY
)
[ "${#LINES[@]}" -gt 0 ] || { echo "no targets selected"; exit 2; }

mkdir -p "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
KEYS=()
for line in "${LINES[@]}"; do
  IFS=$'\t' read -r KEY FQBN FILE LABEL <<< "$line"
  echo "== $LABEL [$KEY] ($FQBN) =="
  "$CLI" compile --fqbn "$FQBN" --output-dir "$TMP/$KEY" "$SRC" >/dev/null
  cp "$TMP/$KEY/spectre-sense.ino.bin" "$OUT/spectre-sense-$FILE-${VER}-ota.bin"
  cp "$TMP/$KEY/spectre-sense.ino.merged.bin" "$OUT/spectre-sense-$FILE-${VER}-merged.bin"
  KEYS+=("$KEY")
done

if [ "$NO_INST" = 0 ]; then
  python3 "$REPO/tools/make_installer.py" --builds "$OUT" --version "${MAJ}.${MIN}.${PAT}" --targets "${KEYS[@]}"
fi
ls -l "$OUT"
