# Third-party components

Spectre-Sense depends on the following third-party software. Nothing is vendored
into this repository; the packages are installed by the user and the firmware is
compiled by the user with the Arduino toolchain.

## PC stack (Python)

| Component | Licence | Used by |
|---|---|---|
| NumPy | BSD-3-Clause | viewer, trainers, tools |
| SciPy | BSD-3-Clause | trainers (indirect) |
| scikit-learn | BSD-3-Clause | `trainer/spectre-sense-train.py` |
| LightGBM | MIT | `trainer/spectre-sense-train.py` |
| joblib | BSD-3-Clause | model bundles |
| PyTorch (optional) | BSD-3-Clause | `viewer/torch_unified.py`, `tools/spectre-sense-unified-train.py` |
| Python standard library | PSF-2.0 | everything |

## Firmware (compiled binaries)

| Component | Licence | Notes |
|---|---|---|
| Arduino-ESP32 core | LGPL-2.1 | linked into the firmware images |
| ESP-IDF | Apache-2.0 | linked into the firmware images |
| Espressif Wi-Fi/BT precompiled libraries | Espressif licence | included in the Arduino core |
| ESP Web Tools 10.4.0 (browser flashing) | Apache-2.0 | **vendored** unmodified in `viewer/static/vendor/esp-web-tools/` (see its README + LICENSE) |

Build-time tools only (not distributed): `arduino-cli` and `esptool` (GPL-2.0 and
GPL-2.0 respectively), `arduino-esp32` platform files.

## Licence notes for firmware binaries

Firmware images built from this project contain LGPL-2.1 (Arduino-ESP32) and
Apache-2.0 (ESP-IDF) code. When you redistribute an image, ship this file and
the relevant licence texts, and make the corresponding sources available —
`tools/build-firmware.sh` plus the pinned board core version in this repository
are the build recipe used to produce them.
