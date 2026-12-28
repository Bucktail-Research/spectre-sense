# SPDX-License-Identifier: GPL-3.0-or-later
# Spectre-Sense — shared path/config resolution.
# Copyright (C) 2026 Spectre-Sense contributors.
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.  It comes with NO WARRANTY; see LICENSE.  Attribution: NOTICE.md.
"""Single source of truth for runtime locations (no script hardcodes a home dir).

Everything can be redirected with environment variables:

  SPECTRE_BASE_DIR     runtime data        (default ~/.local/share/spectre-sense)
  SPECTRE_VIEWER_DIR   viewer/model code   (default: this directory)
  SPECTRE_CONFIG_DIR   per-user config     (default ~/.config/spectre-sense)
  SPECTRE_FLOORPLAN    floorplan JSON      (default <viewer>/floorplan.json)
  SPECTRE_ROSTER       roster JSON         (default <config>/roster.json)
  SPECTRE_REPO_DIR     repository root     (auto-detected from this file)
"""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "spectre-sense"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def base_dir() -> Path:
    return _env_path("SPECTRE_BASE_DIR", Path.home() / ".local" / "share" / APP_NAME)


def config_dir() -> Path:
    return _env_path("SPECTRE_CONFIG_DIR", Path.home() / ".config" / APP_NAME)


def bin_dir() -> Path:
    return _env_path("SPECTRE_BIN_DIR", Path.home() / ".local" / "bin")


def repo_dir() -> Path:
    """Repository root when running from a checkout (<repo>/viewer/spectre_paths.py)."""
    env = os.environ.get("SPECTRE_REPO_DIR")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent


def viewer_dir() -> Path:
    env = os.environ.get("SPECTRE_VIEWER_DIR")
    if env:
        return Path(env).expanduser()
    here = Path(__file__).resolve().parent
    if (here / "csi_features.py").exists():
        return here
    for cand in (repo_dir() / "viewer", base_dir() / "viewer"):
        if (cand / "csi_features.py").exists():
            return cand
    return here


def floorplan_path() -> Path:
    env = os.environ.get("SPECTRE_FLOORPLAN")
    if env:
        return Path(env).expanduser()
    for cand in (viewer_dir() / "floorplan.json", repo_dir() / "viewer" / "floorplan.json"):
        if cand.exists():
            return cand
    return viewer_dir() / "floorplan.json"


def roster_path() -> Path:
    env = os.environ.get("SPECTRE_ROSTER")
    if env:
        return Path(env).expanduser()
    for cand in (config_dir() / "roster.json", repo_dir() / "config" / "roster.json"):
        if cand.exists():
            return cand
    return config_dir() / "roster.json"


def examples_dir() -> Path:
    """Example config files shipped with the project (or installed alongside it)."""
    for cand in (repo_dir() / "config" / "examples", base_dir() / "config" / "examples"):
        if cand.is_dir():
            return cand
    return repo_dir() / "config" / "examples"
