# Spectre-Sense

Wi-Fi **CSI sensing mesh**: a handful of ESP32 nodes measure how the 2.4 GHz radio
channel between them changes, and a PC turns those changes into **presence, coarse
location, posture** and (optionally) **identity**.

No cameras, no microphones, no wearables — just channel state information (CSI)
collected between nodes that already talk to each other over Wi-Fi.

> Informed by [Fresnel Guard](https://github.com/adriancubasalvarez/fresnel-guard)
> by @Adriancubas1980 — see [`NOTICE.md`](NOTICE.md). No code from it is included.

**Licence:** code [GPL-3.0-or-later](LICENSE), documentation/examples
[CC BY-NC-SA 4.0](LICENSE-DOCS.md). See [Licence](#licence) below.

---

## Status

Research-grade, early. Tested with a mix of classic ESP32, ESP32-S3 and
XIAO ESP32-S3 nodes and a Linux PC running the viewer. Expect to tune it for
your own home.

## How it works (in one minute)

1. **Firmware** (`firmware/src/spectre-sense/spectre-sense.ino`): each node joins
   your Wi-Fi, probes the other nodes with ESP-NOW and the access point with
   pings, and turns the CSI of every link into a compact binary UDP snapshot
   (`CSM3`, 10 Hz — see [`firmware/PROTOCOL.md`](firmware/PROTOCOL.md)).
2. **Collector** (`collector/spectre-sense-collector.py`): listens on UDP 41235
   and maintains `latest.json` (per-node, per-link statistics).
3. **Viewer / recorder / server** (`viewer/server.py`): serves the web UI on
   port 8090, records labelled sessions, runs inference, and starts training.
4. **Models**: a feature pipeline (`viewer/csi_features.py`), a geometric prior
   from the floorplan (`viewer/geometry.py`: first-Fresnel-zone kernels and
   image-source reflections) and learned tomography (`viewer/geo_model.py`).
   Trainers: `trainer/spectre-sense-train.py` (legacy heads) and
   `tools/spectre-sense-geo-train.py` (geometry model).

Physics in one line: a body (mostly water) blocks the first Fresnel zone between
an RX/TX pair, so amplitude drops when someone crosses that line, while nearby
motion mostly changes the *pattern* across subcarriers.

## Hardware

| Role | What |
|---|---|
| Nodes (3+) | Classic ESP32 DevKit, ESP32-S3 DevKitC-1 / Heltec V3, Seeed XIAO ESP32-S3 |
| AP | any 2.4 GHz access point you control (20 MHz channel, WPA2) |
| PC | Linux, Python 3.10+; GPU optional (PyTorch, see `requirements-gpu.txt`) |

Nodes must be able to associate to the same AP so they can exchange ESP-NOW
frames and ping the gateway. Put at least 3 nodes per floor you want to watch.

## Quick start

Repository: <https://github.com/Bucktail-Research/spectre-sense>

```bash
git clone https://github.com/Bucktail-Research/spectre-sense.git
```

### 1. Install the PC stack

```bash
./tools/install-pc.sh          # copies code to ~/.local/share/spectre-sense,
                               # creates the venv, installs requirements + user services
```

Viewer: <http://localhost:8090>. Logs: `journalctl --user -u spectre-sense-viewer -f`.

### 2. Flash and provision a node (browser - no CLI needed)

The viewer has three tabs: **📡 Live & Record** (floorplans + the training card),
**🗂 Sessions & AI** (recorded sessions, ML exports, model training) and
**🔧 Firmware & Nodes** (flashing, USB provisioning, OTA, mesh nodes, node discovery
and RF links). Open **🔧 Firmware & Nodes** for the whole bring-up:

1. **Flash a board over USB** - plug in a blank node, press *Flash ESP32 (classic)* /
   *ESP32-S3* / *XIAO ESP32-S3* and follow the browser dialog (ESP Web Tools writes
   the merged image over Web Serial; a fresh flash erases the board's settings).
2. **Set Wi-Fi, name and server over USB** - connect the board, fill in the SSID and
   password, a node name (e.g. `s3-1`) and the server address (pre-filled with this
   PC's LAN IP - the *server* is the PC running the collector), then
   *Connect USB serial* -> *Send to node*. The log shows the node's JSON replies;
   *Read status* prints its current configuration.
3. Open **Discover nodes** (same tab) and press **Pair** (see 4b), then place the node in **Layout** (4).

Flashing and USB provisioning need **Chrome or Edge on a secure page**, so open the
viewer at `http://localhost:8090` on the PC that runs it (or serve it over HTTPS).
Over Wi-Fi OTA (step 6) works from any browser.

If the browser cannot see the USB port - e.g. **snap Chromium**, whose snap has no
`serial-port` interface, so Web Serial reports "no compatible devices" - use
the **server** rows instead: *Flash via server (esptool)* and *Send via server*.
The viewer process on the PC talks to `/dev/ttyACM*` directly (your user must be
in the `dialout` group; esptool is picked up from the arduino-cli ESP32 core or
`$PATH`/`SPECTRE_ESPTOOL`). APIs: `GET /api/serial/ports`,
`POST /api/serial/send` `{port, text, wait_ms}`,
`POST /api/firmware/flash` `{port, variant}`.

The panel serves images built once on the server with `arduino-cli` + the ESP32
Arduino core **pinned to `esp32:esp32@3.3.13`** (`arduino-cli core install
esp32:esp32@3.3.13`) - core 4.x removed `esp_wifi_config_espnow_rate`, which the
firmware needs to get CSI on ESP-NOW frames. Targets (boards) live in
`firmware/targets.json`:

```bash
./tools/build-firmware.sh                  # build every target in firmware/targets.json
./tools/build-firmware.sh --list           # show targets (key, label, fqbn)
./tools/build-firmware.sh --target s3      # build only one target (or s3,xiao)
# -> firmware/builds/vX.Y/: spectre-sense-<file>-vX.Y.Z-{ota,merged}.bin,
#    manifest-<key>.json (ESP Web Tools), SHA256SUMS and installer/ (publishable bundle)
```

`tools/install-pc.sh` copies `version.h`, `targets.json` and those images into
`~/.local/share/spectre-sense/firmware/` so the viewer can offer them. Adding a
board = add an entry to `firmware/targets.json` (`key`, `label`, `chip_family`,
`file`, `fqbn`) and build with `--target <key>`; the viewer reads `targets.json`
so the new board appears in the Firmware panel, manifests and OTA detection
automatically.

#### Sharing builds: GitHub Pages installer, Releases, "try someone else's build"

`tools/build-firmware.sh` writes a self-contained **installer bundle** at
`firmware/builds/vX.Y/installer/` (`index.html` + per-board manifests + images +
the vendored ESP Web Tools). Drop that folder on any HTTPS host and anybody can
flash a board from the browser.

The repo's GitHub Actions workflow (`.github/workflows/firmware.yml`) does this
for you:

* every push/PR runs the lints + unit tests and builds all targets;
* a push to `main` publishes the installer bundle to **GitHub Pages**
  (enable *Settings → Pages → Source: GitHub Actions*; the installer is then at
  `https://bucktail-research.github.io/spectre-sense/`);
* pushing a tag like `v3.1.2` creates/updates a **GitHub Release** with the
  OTA + merged images, manifests, `SHA256SUMS` and the installer bundle as a zip.

**Trying a build from someone else** (fork, PR, custom experiment) without
rebuilding anything:

* *Flasher manifest URL (USB)* — paste the URL of any ESP Web Tools manifest
  (e.g. a fork's `manifest-s3.json` on Pages/Releases) and press **Add USB
  flasher**; a button appears and flashes a board over USB from your viewer
  (kept in browser storage, removable with ✕).
* *Push custom OTA* — pick an online paired node, paste the URL of an
  `...-ota.bin`, and the server downloads it (≤4 MB, must start with the ESP
  image magic `0xE9`), pushes it to the node's `/update` and waits for the node
  to report a different firmware version.

#### CLI equivalents (optional)

```
# USB serial at 115200 baud, JSON replies:   # HTTP once the node is on Wi-Fi:
WIFI <ssid>	<password>                       curl -X POST http://<node>:8080/config \
NAME node-2                                     -d 'ssid=...&pass=...&dest_ip=...&dest_port=41235'
DEST <pc-ip> 41235
STATUS
```

Settings persist in NVS; OTA updates keep them.

### 3. Describe your rooms (layout editor)

Open the viewer and press **Layout** in the toolbar — or copy the example JSON
and edit it by hand:

```bash
cp config/examples/floorplan.example.json viewer/floorplan.json
cp config/examples/roster.example.json  config/roster.json   # optional: your people/pets
```

In **Layout** mode you can:

* **Floors** — add/delete floors, set each floor's width and depth and the storey
  height; `z_base` and the 3D stack follow automatically.
* **Rooms** — pick the Room tool and drag a rectangle (or type X/Y/width/depth).
  A room adds its four walls and a label, and stays in sync when moved/resized.
  Walls and doors can also be drawn one by one.
* **Nodes** — add nodes (`+ Node` or the Node tool), drag them on the floor, or
  type X / Y / height-above-floor / absolute Z. Set the MAC so live telemetry
  maps onto the node; use *Use as transmitter* and `heatmap_floors` as needed.
* **Units** — switch between **feet** and **metres** for every input, readout and
  grid label. Storage is always feet (the geometry constants and models use
  feet); the editor converts for display.
* **Grid & snap** — choose the grid spacing and snap while dragging.

**Save layout** validates and writes `floorplan.json` (a timestamped backup goes
to `<SPECTRE_BASE_DIR>/backups/`). Any change that affects geometry — node
positions, walls/floors or the node set — bumps the layout revision
(`floorplan_rev`), flags the models stale and makes training ignore sessions
recorded under the old layout (see *Record and train* below). Each floor has
`walls`, `doors`, `stairs`, `fixtures`, `labels` and `rooms`; `nodes` carry
`floor`, `x`, `y`, `z`, `z_offset_ft` and `mac`.

### 4. Pair discovered nodes

**Prerequisite:** discovery works at the UDP layer, so a node must first be
provisioned (step 2) - joined to the mesh AP with `DEST` pointing at this PC -
before it can appear here. A freshly flashed board has no Wi-Fi credentials and
is invisible until you provision it over USB.

Once a node has Wi-Fi + `DEST` configured it starts sending `CSM3` packets and the
collector writes it to `latest.json` (keyed by its MAC). The viewer's **Discover
nodes** card lists every MAC the collector hears that is **not on the floorplan
yet** (name, MAC, firmware, IP, links, online/offline):

* pick a floor in *Place on floor* (or leave *Auto (least populated)*) and press
  **Pair** — the node is added to `floorplan.json` with its own id (from the node's
  `NAME`), a free starting position on that floor, and `z = floor z_base + 3 ft`.
  Open **Layout** to drag it where it really sits.
* you can also pair from inside **Layout** (the *Discovered nodes* box adds the
  node to the current floor in your draft; it is written on **Save layout**).
* **Persistence**: a paired node is part of the floorplan, so it stays on the map
  (shown grey/offline) when the device is unplugged, loses power or drops off
  Wi-Fi. It only disappears if you delete it explicitly — in **Layout**, select
  the node and press *Delete selected* (or `POST /api/floorplan/unpair`).
* pairing is idempotent by MAC: pressing Pair again for an already-paired MAC
  returns the existing node instead of creating a duplicate.
* after pairing a new node the layout changes (new link pairs), so the models are
  flagged stale (`models_stale`) — retrain when you are done placing nodes; sessions
  recorded before the layout change are ignored automatically by the trainers.

API: `GET /api/discovery`, `POST /api/floorplan/pair` (`{mac, name?, floor?, x?, y?}`),
`POST /api/floorplan/unpair` (`{id}`).

### 5. Record and train

Everything for a training session sits in the **📡 Live & Record** tab, in one
compact card directly under the floorplans (record button on top, then the
subjects - no scrolling between the map and the controls):

* **The card, top to bottom** - *Start Recording* (2 s countdown) + *Empty house*
  checkbox + duration pills; the subject chips; `＋ Add subject` (kind + optional
  name); the staged-subject list; the activity pills (for the selected subject);
  and a collapsed *More options* row with room / note / z-offset and the guided
  spatial targets.
* **Subject chips** - the example roster is **1 adult, 1 child, 1 medium dog and
  1 cat** (`Adult 1`, `Child 1`, `Dog 1`, `Cat 1`). Click a chip to select it,
  switch to **Record Pin** mode (toolbar) and tap a floorplan to drop its start
  pin; for *walking* (or after *Set End Pin*) the next tap sets the end pin.
* **＋ Add subject** - add any number of **adult**, **child**, **small dog**,
  **medium dog**, **large dog** or **cat** subjects (blank name auto-numbers
  them). Added subjects are kept in browser storage (✕ on the chip removes them)
  and are saved with the session; dog size sets the default heights and can be
  changed in the staged row.
* **Empty House**: 2–3 minutes with nobody moving (this is the per-link
  calibration baseline) - tick *Empty house* and press *Start Recording*.
* **Multi-subject sessions**: stage each subject (subject chip -> activity ->
  tap the floor), then press *Start Recording* once for the whole group.
* Press **Train Both Models** in the **🗂 Sessions & AI** tab (or run the trainers
  from the CLI); recorded sessions, exports and the AI model panel live there.

Roster entries can also come from `config/roster.json` (see
`config/examples/roster.example.json`); dogs take a `"size"`: `small`,
`medium` or `large`.

**Layout changes invalidate older sessions.** Every recorded frame is stamped with
the floorplan layout revision (`floorplan_schema.floorplan_rev`: dimensions,
walls/doors, node positions/kind/link flags). Training keeps only sessions — and
Empty House baselines — recorded under the current revision, so after moving or
resizing nodes, editing walls/floors or adding/removing a node you must record a
fresh Empty House and new sessions, then retrain: pre-change sessions are ignored
automatically (and training refuses to start without a current-layout Empty
House). A saved model also carries its `floorplan_rev`; the viewer refuses to
load it after a layout change — `model trained for a different floorplan layout …
retrain required` — and the AI panel shows a *This layout* session count.
Legacy sessions with no layout stamp are ignored too; set `allow_unknown_layout:
true` in `config/dataset_epoch.json` to keep them (`require_layout_match: false`
disables the layout filter entirely).

Models and sessions stay in `~/.local/share/spectre-sense/{models,training}` —
never commit them.

### 6. Firmware updates over the air (OTA)

```bash
./tools/push-ota.py --list        # nodes seen by the collector
./tools/push-ota.py node-3        # canary, then the rest
./tools/push-ota.py --all
```

The target version is read from `firmware/version.h`; the per-board variant is
taken from the node's `/status` (`board`).


## Configuration

All paths are resolved by `viewer/spectre_paths.py` and can be overridden:

| Variable | Default | Meaning |
|---|---|---|
| `SPECTRE_BASE_DIR` | `~/.local/share/spectre-sense` | runtime data: `latest.json`, `models/`, `training/` |
| `SPECTRE_CONFIG_DIR` | `~/.config/spectre-sense` | per-user config (`roster.json`, optional `env`) |
| `SPECTRE_FLOORPLAN` | `<viewer>/floorplan.json` | floorplan JSON |
| `SPECTRE_ROSTER` | `<config>/roster.json` | subject roster (falls back to `config/examples/roster.example.json`) |
| `SPECTRE_HOST` / `SPECTRE_PORT` | `0.0.0.0` / `8090` | viewer bind address |
| `SPECTRE_VIEWER_DIR` | auto | where the viewer/model code lives |

Per-install files that must never be committed: `viewer/floorplan.json`,
`config/roster.json`, `config/nodes.local.json`, recordings and models.

## Repository layout

```
firmware/        ESP32 sketch (src/spectre-sense), version.h, PROTOCOL.md
collector/       UDP -> latest.json collector
viewer/          web UI (static/) + features, geometry, models, HTTP server
trainer/         legacy feature-v3 trainer
tools/           build firmware, push OTA, train geometry/unified, eval, install, lints
contrib/         optional site-specific helpers (router watchdog)
config/examples/ example floorplan, roster, dataset epoch
systemd/         user units for collector + viewer
tests/           python unit tests
```

## Checks

```bash
python3 tools/check_spdx.py          # licence headers on every code file
python3 tools/check_privacy.py       # no personal data / MACs / paths in the tree
python3 -m py_compile viewer/*.py collector/*.py trainer/*.py tools/*.py
python3 -m unittest discover -s tests
python3 viewer/geometry.py --floorplan config/examples/floorplan.example.json --selftest
```

## Known limits

* Single-antenna 2.4 GHz HT20 **amplitude** CSI only — no phase, AoA, ToF or MIMO;
  the ray/Fresnel model is a geometric prior, not full-wave simulation.
* Presence/location need several nodes per floor (≥3) and vary with reflections,
  so recalibrate when you move a node.
* Nodes and the viewer have **no authentication**; run them on a trusted LAN.
* It is a hobby/research tool, not a security product.

## Licence

* **Code** — GNU GPL v3.0 or later: [`LICENSE`](LICENSE). You may use, modify and
  redistribute it, including commercially, but derivatives must stay open under
  the same licence and keep the notices.
* **Docs, diagrams, example configs/data** — CC BY-NC-SA 4.0: [`LICENSE-DOCS.md`](LICENSE-DOCS.md).
* **Attribution** — [`NOTICE.md`](NOTICE.md) (Fresnel Guard credit; GPL-3.0 §7(b)
  attribution term that must be preserved in copies and forks).
* **Third-party components** — [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
* **Name** — [`TRADEMARK.md`](TRADEMARK.md).
* **Contributing** — [`CONTRIBUTING.md`](CONTRIBUTING.md) (DCO sign-off, inbound = outbound, no CLA).
