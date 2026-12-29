# NOTICE

**Spectre-Sense** — Wi-Fi CSI sensing mesh for presence, coarse location, posture
and (optional) identity. Copyright (C) 2026 StrangePelaton and Spectre-Sense contributors.

* Code: GNU General Public License v3.0 or later (`GPL-3.0-or-later`) — see `LICENSE`.
* Documentation, diagrams, example configurations and sample data: CC BY-NC-SA 4.0 — see `LICENSE-DOCS.md`.
* Third-party components and their licences: `THIRD-PARTY-NOTICES.md`.
* Name and logo policy: `TRADEMARK.md`.

## Attribution to prior art

Spectre-Sense was designed after studying **Fresnel Guard**
(<https://github.com/adriancubasalvarez/fresnel-guard>, by @Adriancubas1980;
code GPL-3.0, content CC BY-NC-SA 4.0). The ideas taken from it are:

* the plain-language first-Fresnel-zone framing and the signal-strength table
  used to reason about body shadowing versus link length;
* the calibration-lifecycle heuristics (calibration sanity check, slow idle drift
  tracking, automatic invalidation when a board is moved or a transmitter's
  power/rate changes, keeping calibration across transient link loss);
* a robust-statistics approach to thresholds (median-of-three packet filter,
  trimmed means, MAD/p95-based thresholds);
* a synthetic multipath channel model driving the real decision code in host tests;
* the browser-based firmware installer pattern (ESP Web Tools manifests).

**No code or content from Fresnel Guard is included in this repository.**
All source files, diagrams and texts here were written for Spectre-Sense.

## Required attribution (GPL-3.0 section 7(b))

Under section 7(b) of the GNU General Public License v3, the copyright holders
require the following attribution to be preserved in all copies and modified
versions of the program, and in the legal notices displayed by works containing it:

> This software is Spectre-Sense (https://github.com/Bucktail-Research/spectre-sense). It was informed by Fresnel
> Guard (<https://github.com/adriancubasalvarez/fresnel-guard>) by
> @Adriancubas1980. No Fresnel Guard code is included.

If you fork or redistribute Spectre-Sense, keep this file, keep the copyright
and licence headers in the source files, and keep the attribution above visible
(for example in your README or about screen).
