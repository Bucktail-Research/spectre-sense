# Changelog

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
