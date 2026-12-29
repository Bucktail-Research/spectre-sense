# Changelog

## 0.5.5 - unreleased

* Layout-aware training: every recorded frame is stamped with the floorplan revision
  (`floorplan_schema.floorplan_rev`: dimensions, walls/doors, node positions / kind /
  link flags). `dataset_epoch.filter_sessions(..., current_rev=...)` now drops
  sessions and Empty House baselines recorded under another layout, plus legacy
  sessions with no stamp (`require_layout_match` / `allow_unknown_layout` in
  `config/dataset_epoch.json`). Moving/resizing nodes, editing walls or adding a
  node changes the rev, so retraining after a layout change automatically ignores
  pre-change sessions and training asks for a fresh Empty House instead of mixing
  old geometry with the new one.
* Trainers (legacy v3, geometry v4, unified) store `floorplan_rev` in the model
  bundle/meta and log `layout_rev` + dropped session counts. The viewer refuses to
  load a model trained for another layout (`model trained for a different floorplan
  layout (rev … -> …) — retrain required`), and `PUT /api/floorplan`,
  `POST /api/floorplan/nodes|pair|unpair` report `models_stale` on any layout change
  (previously only a changed node set).
* `/api/model/status` reports `floorplan_rev`, `model_floorplan_rev`, `layout_stale`
  and per-layout session counts (`layout_sessions`, `stale_layout_sessions`,
  `unknown_layout_sessions`); the AI panel shows the model load error, a *This
  layout* session counter and a tip naming the sessions ignored by training.

* Viewer tabs: **📡 Live & Record** (floorplans + training card), **🗂 Sessions & AI**
  (recorded sessions, ML exports, AI model panel) and **🔧 Firmware & Nodes** (USB
  flashing, provisioning, OTA, mesh nodes, node discovery, RF links). The map-only
  toolbar controls (2D/3D, modes, toggles, gain) and the mode banners only show on
  the Live tab; Layout / Record Pin / Edit Nodes automatically switch to it.
* Training setup moved into one compact card directly under the floorplan: the
  *Start Recording* button (+ *Empty house* checkbox and duration pills) is on the
  first row, then the subject chips, `＋ Add subject`, the staged-subject list and
  the activity pills. Room / note / z-offset and the guided spatial targets moved
  into a collapsed *More options* disclosure; the `empty` activity pill is replaced
  by the *Empty house* checkbox. No scrolling between the map and the session setup.
* Default example roster is now 1 adult, 1 child, 1 medium dog and 1 cat
  (`Adult 1`, `Child 1`, `Dog 1`, `Cat 1`; `config/examples/roster.example.json`).
* `＋ Add subject` can add adults, children, small / medium / large dogs and cats -
  optional name, auto-numbered, custom subjects persist in browser storage
  (migrates the old `csiMeshCustomPeopleV1` key) and are saved with the session;
  custom chips get a ✕ to remove them from the roster.
* Dogs carry a `size` (small / medium / large) with its own height profile:
  `csi_features.DOG_Z`, `norm_dog_size()`, `default_z_for()`; the size is stored on
  the session entity, editable in the staged row and shown in the session list.
  Legacy roster dogs without a size keep the large-dog heights; the default cat
  icon is now 🐈.

## 0.5.4 - unreleased

* Fix node hangs / watchdog resets caused by aggressive HTTP `/status` probing:
  the viewer's `/api/firmware/nodes` hit every node in parallel on every call, and
  with two browser clients that was a burst every ~2.5 s. Slow or abandoned
  connections stall the ESP32 WebServer's request parser inside `loop()` for
  seconds, which stops UDP/beacons (node looks offline ~10-20 s, Wi-Fi stays
  associated) and ends in a watchdog reset (`reset: wdt`).
  - `firmware_nodes()` now caches results for 4 s and probes sequentially.
  - Viewer polls firmware status every 15 s instead of 5 s and skips polling
    while the tab is hidden.
* Firmware 3.1.4: `http_status` buffer is `static` (off the loop stack), and
  `/status` reports `stack` (loop task high-water mark) plus `prev_step`,
  `prev_loops`, `prev_ms` - an RTC-memory breadcrumb of the loop phase (1 serial,
  2 http, 3 wifi check, 4 frame processing, 5 beacon/udp, 6 OTA, 0 end) that was
  running when the previous reset happened.

## 0.5.3 - unreleased

* Firmware 3.1.3: `/status` now reports why the chip last reset (`reset`:
  poweron / sw / panic / int_wdt / task_wdt / wdt / brownout / deepsleep / ext);
  useful to tell an OTA/reboot from a power dip or a crash when a node drops
  offline. Rebuilt all targets + installer bundle.
* `GET /api/firmware/nodes` returns the reset reason; the Firmware OTA list shows
  `last reset ...` next to the firmware string.

## 0.5.2 - unreleased

* Server-side USB serial and flashing (works in any browser, incl. snap Chromium
  which has no `serial-port` interface, so Web Serial sees no devices):
  - `GET /api/serial/ports` lists local `/dev/ttyACM*`, `/dev/ttyUSB*`,
    `/dev/serial/by-id/*` with udev model/serial and accessibility, plus whether
    esptool was found (PATH or arduino-cli's ESP32 tools package).
  - `POST /api/serial/send` `{port, text, wait_ms}` writes the firmware serial
    commands line by line at 115200 8N1 (DTR/RTS dropped to avoid resetting
    UART-bridge boards) and returns the node's reply.
  - `POST /api/firmware/flash` `{port, variant[, dry_run]}` runs esptool
    `write-flash 0x0 <merged.bin>` for a target from `targets.json`.
* Firmware panel: "Flash via server (esptool)" (port + board) and "Send via
  server" (Wi-Fi/name/server over the local port), sharing the log pane.

## 0.5.1 - unreleased

* Fix: `GET /api/info` returned the default-route interface (e.g. the house Wi-Fi
  address) instead of the LAN the nodes are on; it now prefers the subnet seen in
  the collector's node `src_ip`s, so the Firmware panel pre-fills the right
  "Server (this PC)" address for new nodes.
* Fix: the Firmware OTA list trusted the collector's `fw` label (the collector
  hard-codes the `spectre-sense-v` prefix for every CSM3 packet), so nodes running
  older `csi-mesh-*` firmware looked "up to date". New `GET /api/firmware/nodes`
  asks each node's `/status` for its real firmware/board; the panel shows that and
  offers Update / reports "no HTTP answer".
* OTA board override for old firmware without a `board` field:
  `config/nodes.local.json` `{"kinds": {"<mac>": "xiao"}}` is honoured by the
  server (`ota_push`) and `tools/push-ota.py`.

## 0.5.0 - unreleased

* `firmware/targets.json` is the single source of truth for firmware variants
  (key, label, chip_family, file, fqbn, notes); the viewer reads it, so a new
  board target shows up in the Firmware panel, manifests and OTA detection.
* `tools/build-firmware.sh`: `--list`, `--target <key[,key]>`, `--out`,
  `--no-installer`; writes per-board `manifest-<key>.json`, `SHA256SUMS` and a
  self-contained `installer/` bundle (`tools/make_installer.py`) with the
  vendored ESP Web Tools, ready for any HTTPS host.
* `.github/workflows/firmware.yml`: lints + unit tests, builds all targets,
  deploys the installer bundle to GitHub Pages on `main`, and attaches images,
  manifests, checksums and an installer zip to tagged GitHub Releases.
* Viewer: "Try a build from someone else" - add an ESP Web Tools manifest URL as
  a USB flasher (kept in browser storage) and push a custom OTA image from a URL
  to a paired node (`POST /api/firmware/ota {node, url}`; 4 MB cap, ESP image
  magic check, waits for a new version).
* `install-pc.sh` copies `targets.json` next to the images.

## 0.4.0 - unreleased

* **No-CLI node bring-up**: new Firmware panel in the viewer.
  - Flash a blank board from the browser over USB (vendored ESP Web Tools +
    merged images served by the viewer: `GET /api/firmware/manifest`, `/api/firmware/bin`).
  - Provision Wi-Fi SSID/password, node name and the PC destination over USB
    serial (Web Serial -> the firmware's `WIFI`/`NAME`/`DEST`/`STATUS` commands).
  - Update paired nodes over Wi-Fi from the browser (`POST /api/firmware/ota`),
    with per-node board detection via `/status` and version confirmation.
* `GET /api/firmware/status`, `GET /api/info` (LAN IP hint for DEST).
* `tools/install-pc.sh` copies `firmware/version.h` and built images into
  `$BASE/firmware/`; `tools/push-ota.py` XIAO file name aligned with the build script.
* ESP Web Tools 10.4.0 vendored in `viewer/static/vendor/esp-web-tools/` (Apache-2.0).

## 0.3.0 - unreleased

* **Node discovery & pairing**: `GET /api/discovery` lists MACs the collector hears
  that are not on the floorplan; `POST /api/floorplan/pair` adds one (id from the
  node name, least-populated floor by default, first free spot, idempotent by MAC);
  `POST /api/floorplan/unpair` removes one explicitly.
* Viewer: new **Discover nodes** card (floor picker + Pair button) and a
  *Discovered nodes* box in the Layout editor that pairs into the draft.
* Paired nodes are part of the floorplan, so they stay on the map while offline
  and only disappear when explicitly deleted.

## 0.2.0 - unreleased

* **Layout editor** in the viewer (`Layout` mode): add/delete floors with their
  dimensions, draw rooms (rectangles that maintain their walls and label), draw
  walls/doors, place and drag nodes in x/y/z, switch the whole editor between
  feet and metres, choose grid spacing + snap.
* `viewer/floorplan_schema.py`: floorplan validation, normalisation and a
  revision hash; `PUT /api/floorplan` saves atomically with a backup in
  `<BASE>/backups/`, rejects stale revisions (409) and invalid layouts (400),
  and flags when the node set changed (`models_stale`).
* `POST /api/floorplan/validate` and `rev` in `GET /api/floorplan`.
* Unit tests: `tests/test_floorplan_schema.py`.

## 0.1.0 — unreleased

* First public cut of the project as **Spectre-Sense** (previously a private
  working copy under a different name).
* Licence: GPL-3.0-or-later for code, CC BY-NC-SA 4.0 for docs/examples;
  attribution to Fresnel Guard in `NOTICE.md`.
* Removed all personal/site-specific data from the repository: home floorplan
  replaced by `config/examples/floorplan.example.json`, subject roster moved to
  `config/roster.json` (example in `config/examples/roster.example.json`),
  environment-specific paths replaced by `viewer/spectre_paths.py` and
  `SPECTRE_*` environment variables.
* Firmware: version in `firmware/version.h`, build-variant `board` field in
  `/status`, empty default telemetry destination, NVS namespace migration.
* Tooling: `tools/push-ota.py` resolves version/board automatically,
  `tools/install-pc.sh` creates the venv and installs requirements,
  new `tools/check_privacy.py` / `tools/check_spdx.py` lints.
* Router watchdog helper moved to `contrib/router-watchdog/` (optional).
