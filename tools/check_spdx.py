#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Every source file must carry the project SPDX licence identifier.

Run from anywhere:  python3 tools/check_spdx.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "builds", "__pycache__", ".venv", "venv", "LICENSES", "vendor"}  # vendor: third-party bundles
CODE_SUFFIXES = {".py", ".sh", ".ino", ".h", ".c", ".cpp", ".js", ".css", ".service", ".timer"}
NEEDLE = "SPDX-License-Identifier: GPL-3.0-or-later"


def main() -> int:
    missing: list[str] = []
    count = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in CODE_SUFFIXES and path.name != "index.html":
            continue
        count += 1
        try:
            head = path.read_text(encoding="utf-8")[:600]
        except (UnicodeDecodeError, OSError):
            continue
        if NEEDLE not in head:
            missing.append(path.relative_to(ROOT).as_posix())
    if missing:
        print("SPDX check FAILED; add this header to:")
        for m in missing:
            print("  " + m)
        return 1
    print(f"SPDX check ok ({count} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
