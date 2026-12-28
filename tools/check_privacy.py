#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Fail if personal data, site-specific identifiers or the old project name
found their way back into the repository.

Run from anywhere:  python3 tools/check_privacy.py
Exit code 0 = clean, 1 = findings printed with file:line.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", "build", "builds", "__pycache__", ".venv", "venv", "node_modules"}
SKIP_FILES = {"LICENSE", "LICENSES", "CODE_OF_CONDUCT.md", "check_privacy.py"}
BINARY_SUFFIXES = {".bin", ".joblib", ".png", ".jpg", ".jpeg", ".ico", ".gz", ".zip", ".elf", ".map"}

PATTERNS: list[tuple[str, str]] = [
    (r"/home/[A-Za-z0-9._-]+/", "absolute home path"),
    (r"/Users/[A-Za-z0-9._-]+/", "absolute macOS home path"),
    (r"\b(Ryan|Gail|Tula|Lock|Denali|Nisha|Stella|Raya|Zoe)\b", "personal name"),
    (r"\b192\.168\.\d{1,3}\.\d{1,3}\b", "private IP address"),
    (r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b", "MAC address"),
    (r"csi-mesh|csi_mesh|CSI Mesh|CSI-Mesh", "old project name"),
    (r"Archer C7", "site-specific router model"),
]

# Lines that are legitimate exceptions: (path fragment, pattern fragment) -> reason.
ALLOW: list[tuple[str, str, str]] = [
    ("firmware/src/spectre-sense/spectre-sense.ino", "old project name", "NVS migration from the pre-rename namespace"),
    ("tools/push-ota.py", "old project name", "legacy firmware version prefix for OTA compatibility"),
    ("CHANGELOG.md", "old project name", "history note"),
    ("NOTICE.md", "old project name", "prior-art note"),
    ("README.md", "old project name", "history note"),
    ("contrib/router-watchdog/", "site-specific router model", "the helper targets this router family (optional contrib)"),
    ("contrib/router-watchdog/", "private IP address", "documented example LAN address"),
    ("contrib/router-watchdog/", "absolute home path", "# is not used; remove if it appears"),
]

# Placeholder MACs used by the example floorplan (locally administered, obviously fake).
PLACEHOLDER_MAC = re.compile(r"^(02:00:00:00:00:\d\d|aa:bb:cc:dd:ee:ff)$")  # example/placeholder MACs


def _iter_files() -> list[Path]:
    out: list[Path] = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        rel = p.relative_to(ROOT)
        if p.name in SKIP_FILES or rel.parts[0] in SKIP_FILES:
            continue
        if p.suffix.lower() in BINARY_SUFFIXES:
            continue
        out.append(p)
    return out


def _allowed(rel: str, kind: str) -> bool:
    for path_frag, kind_frag, _reason in ALLOW:
        if path_frag in rel and kind_frag in kind:
            return True
    return False


def main() -> int:
    findings: list[str] = []
    compiled = [(re.compile(rgx), name) for rgx, name in PATTERNS]
    scanned = 0
    for path in _iter_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        scanned += 1
        rel = path.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for rx, kind in compiled:
                for m in rx.finditer(line):
                    if kind == "MAC address" and PLACEHOLDER_MAC.match(m.group(0)):
                        continue
                    if _allowed(rel, kind):
                        continue
                    findings.append(f"{rel}:{lineno}: {kind}: {m.group(0)!r}")
    if findings:
        print("privacy check FAILED:")
        for f in findings[:200]:
            print("  " + f)
        if len(findings) > 200:
            print(f"  ... and {len(findings) - 200} more")
        return 1
    print(f"privacy check ok ({scanned} files scanned)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
