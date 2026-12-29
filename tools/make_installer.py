#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 StrangePelaton and Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Turn built firmware images into shareable artifacts.

Given a build directory (firmware/builds/vX.Y) this writes:

  manifest-<key>.json   ESP Web Tools manifest per built target (relative part path)
  SHA256SUMS            checksums of the images
  installer/            a self-contained static installer page: index.html + manifests
                        + images + the vendored esp-web-tools modules. Publish that
                        folder on GitHub Pages, any static host, or zip it into a
                        GitHub Release so anybody can flash from the browser.

Usage:
  tools/make_installer.py --builds firmware/builds/v3.1 --version 3.1.2
  tools/make_installer.py --builds DIR --version VER --targets s3 --no-installer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "viewer" / "static" / "vendor" / "esp-web-tools"

INSTALLER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Install Spectre-Sense firmware</title>
<!-- Vendored ESP Web Tools (Apache-2.0): flashes ESP boards from the browser over USB. -->
<script type="module" src="./esp-web-tools/install-button.js"></script>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #0b0f17; color: #e6edf7; font: 15px/1.5 system-ui, "Segoe UI", sans-serif; }
  main { max-width: 760px; margin: 0 auto; padding: 32px 16px 64px; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; }
  h2 { font-size: 1.05rem; margin: 28px 0 10px; }
  .muted { color: #8ea0bc; font-size: 13px; }
  .card { background: #121826; border: 1px solid #25324a; border-radius: 12px; padding: 18px; margin: 14px 0; }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 10px 0; }
  button[slot="activate"] { background: #38bdf8; color: #05131f; border: 0; border-radius: 8px; padding: 9px 16px; font-weight: 700; cursor: pointer; }
  code { background: #0f172a; padding: 1px 5px; border-radius: 4px; }
  a { color: #7dd3fc; }
  li { margin: 4px 0; }
</style>
</head>
<body>
<main>
  <h1>Spectre-Sense firmware</h1>
  <div class="muted">Version __VERSION__ &middot; browser flashing over USB (Chrome or Edge, secure page).</div>

  <div class="card">
    <h2>1. Flash a board</h2>
    <p class="muted">Plug the board in over USB, pick its model and confirm the browser dialog.
       A fresh flash erases the board's settings - set Wi-Fi, name and server afterwards
       from the viewer's <em>Firmware</em> panel (or over serial).</p>
    __BUTTONS__
  </div>

  <div class="card">
    <h2>2. Afterwards</h2>
    <ul class="muted">
      <li>Open the Spectre-Sense viewer (usually <code>http://localhost:8090</code>) &rarr;
          <em>Firmware</em> &rarr; <em>Set Wi-Fi, name and server over USB</em>.</li>
      <li>The node then shows up under <em>Discover nodes</em> - press <em>Pair</em> and place it in <em>Layout</em>.</li>
      <li>Later updates: <em>Firmware</em> &rarr; <em>Update paired nodes over Wi-Fi (OTA)</em>, or the OTA images
          published with this installer.</li>
    </ul>
  </div>

  <div class="card">
    <h2>Files in this bundle</h2>
    <ul class="muted">
      <li><code>*-merged.bin</code> - full flash images used by the buttons above (offset 0).</li>
      <li><code>*-ota.bin</code> - application images for OTA updates.</li>
      <li><code>manifest-&lt;key&gt;.json</code> - ESP Web Tools manifests (one per board).</li>
      <li><code>SHA256SUMS</code> - checksums.</li>
    </ul>
    <div class="muted">Source &amp; licence: <a href="https://github.com/Bucktail-Research/spectre-sense">Spectre-Sense</a> (GPL-3.0-or-later; firmware includes LGPL-2.1/Apache-2.0 parts - see THIRD-PARTY-NOTICES.md).</div>
  </div>
</main>
</body>
</html>
"""

BUTTON = """    <div class="row">
      <esp-web-install-button manifest="./manifest-{key}.json">
        <button slot="activate">Flash {label}</button>
        <span slot="unsupported" class="muted">This browser cannot flash - use Chrome or Edge.</span>
        <span slot="not-allowed" class="muted">Flashing needs a secure page (https).</span>
      </esp-web-install-button>
      <span class="muted">{notes}</span>
    </div>"""


def load_targets() -> dict[str, dict[str, Any]]:
    data = json.loads((ROOT / "firmware" / "targets.json").read_text(encoding="utf-8"))
    return {str(t["key"]): t for t in (data.get("targets") or [])}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--builds", required=True, help="build directory, e.g. firmware/builds/v3.1")
    ap.add_argument("--version", required=True, help="firmware version, e.g. 3.1.2")
    ap.add_argument("--targets", nargs="*", default=None, help="limit to these target keys (default: all built)")
    ap.add_argument("--no-installer", action="store_true", help="only write manifests + SHA256SUMS")
    args = ap.parse_args()

    builds = Path(args.builds)
    version = args.version.lstrip("v")
    if not builds.is_dir():
        print("build dir not found: %s" % builds, file=sys.stderr)
        return 2
    targets = load_targets()
    keys = args.targets if args.targets else list(targets)

    built: list[tuple[str, dict[str, Any], Path, Path]] = []
    for key in keys:
        meta = targets.get(key)
        if meta is None:
            print("unknown target: %s" % key, file=sys.stderr)
            return 2
        stem = "%s-v%s" % (meta.get("file", key), version)
        merged = builds / ("spectre-sense-%s-merged.bin" % stem)
        ota = builds / ("spectre-sense-%s-ota.bin" % stem)
        if not merged.is_file():
            print("skip %s: %s not built yet" % (key, merged.name))
            continue
        manifest = {
            "name": "Spectre-Sense (%s)" % meta.get("label", key),
            "version": version,
            "new_install_prompt_erase": True,
            "builds": [{
                "chipFamily": meta.get("chip_family", "ESP32"),
                "parts": [{"path": merged.name, "offset": 0}],
            }],
        }
        (builds / ("manifest-%s.json" % key)).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        built.append((key, meta, merged, ota))

    if not built:
        print("nothing built for version %s in %s" % (version, builds), file=sys.stderr)
        return 1

    sums = []
    for _key, _meta, merged, ota in built:
        sums.append("%s  %s" % (sha256(merged), merged.name))
        if ota.is_file():
            sums.append("%s  %s" % (sha256(ota), ota.name))
    (builds / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    if not args.no_installer:
        inst = builds / "installer"
        if inst.exists():
            shutil.rmtree(inst)
        inst.mkdir(parents=True)
        for key, _meta, merged, ota in built:
            shutil.copy2(merged, inst / merged.name)
            if ota.is_file():
                shutil.copy2(ota, inst / ota.name)
            shutil.copy2(builds / ("manifest-%s.json" % key), inst / ("manifest-%s.json" % key))
        shutil.copy2(builds / "SHA256SUMS", inst / "SHA256SUMS")
        if VENDOR.is_dir():
            shutil.copytree(VENDOR, inst / "esp-web-tools")
        else:
            print("warning: %s missing - installer page will not find esp-web-tools" % VENDOR, file=sys.stderr)
        buttons = "\n".join(
            BUTTON.format(key=key, label=meta.get("label", key), notes=meta.get("notes", ""))
            for key, meta, _merged, _ota in built)
        (inst / "index.html").write_text(
            INSTALLER_HTML.replace("__VERSION__", version).replace("__BUTTONS__", buttons),
            encoding="utf-8")
        print("installer -> %s (%d boards, %.1f MB)" % (
            inst, len(built), sum(p.stat().st_size for p in inst.rglob("*") if p.is_file()) / 1e6))
    print("manifests + SHA256SUMS -> %s" % builds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
