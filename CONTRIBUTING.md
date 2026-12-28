# Contributing to Spectre-Sense

Thanks for helping! This project is licensed **GPL-3.0-or-later** (code) and
**CC BY-NC-SA 4.0** (docs, examples). It is meant to stay open: forks and
improvements are welcome, closed derivatives are not.

## Ground rules

1. **Inbound = outbound.** By contributing you agree your contribution is
   licensed under the same terms as the file you are changing
   (GPL-3.0-or-later for code, CC BY-NC-SA 4.0 for docs/examples).
   There is **no CLA** — please sign off your commits instead:
   `git commit -s` (Developer Certificate of Origin, <https://developercertificate.org>).
2. **Only contribute code you wrote or that is GPL-3.0-compatible**
   (MIT/BSD/Apache-2.0/LGPL are fine if you keep their notices).
   Do **not** paste code from projects with non-commercial, GPL-2.0-only or
   proprietary licences. If an idea comes from somewhere else, add it to
   `NOTICE.md` and describe it instead of copying code.
3. **Every code file needs an SPDX header** (run `tools/check_spdx.py`).
4. **No personal data.** Do not commit your floorplan, roster, node MACs,
   Wi-Fi credentials, recordings or built binaries. Use
   `config/examples/` for anything you share. Run `tools/check_privacy.py`.
5. Keep `firmware/PROTOCOL.md` and the collector/trainer in sync when you
   change the wire format, and bump `firmware/version.h`.

## Typical workflow

```bash
python3 tools/check_spdx.py
python3 tools/check_privacy.py
python3 -m py_compile viewer/*.py collector/*.py trainer/*.py tools/*.py
```

Then open a pull request describing the change and how you tested it.

## Development pointers

* Firmware is one Arduino sketch: `firmware/src/spectre-sense/spectre-sense.ino`;
  build all variants with `tools/build-firmware.sh`.
* PC stack: `tools/install-pc.sh` syncs the code to `~/.local/share/spectre-sense`
  and manages the user services.
* Geometry / Fresnel / ray prior: `viewer/geometry.py` (`--selftest` works on
  `config/examples/floorplan.example.json`).

## Reporting security concerns

See `SECURITY.md` — please do not open public issues for vulnerabilities.
