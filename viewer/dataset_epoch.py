# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Dataset epoch / cutoff helpers for post-Fresnel-ray-unification training.

The epoch keeps only sessions recorded at/after the geometry/Fresnel/ray
cutoff and requires a fresh Empty House session inside that epoch. Old
archived empty baselines are never used by default.

Sessions are also matched against the current floorplan layout revision
(``floorplan_schema.floorplan_rev``, stamped on every recorded frame): moving
nodes, walls or floors changes the rev, so sessions recorded before the layout
change are ignored instead of being mixed with the new geometry. Legacy sessions
without a rev stamp are ignored unless ``allow_unknown_layout`` is set.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

def _default_config_path() -> Path:
    env = os.environ.get("SPECTRE_EPOCH_CONFIG")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent / "config" / "dataset_epoch.json",
        Path.home() / ".local" / "share" / "spectre-sense" / "config" / "dataset_epoch.json",
        here.parent.parent / "config" / "examples" / "dataset_epoch.example.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


CONFIG_PATH = _default_config_path()


def load_epoch_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or _default_config_path())
    cfg: dict[str, Any] = {
        "name": "fresnel-ray-unified",
        "fresnel_ray_unified_at": None,
        "cutoff_epoch": None,
        "feature_version": 4,
        "baseline_policy": "current",
        "require_fresh_empty": True,
        "allow_precutoff_empty_calibration": False,
        "precutoff_empty_calibration_min_links": None,
        # Only train on sessions recorded under the current floorplan layout
        # (nodes/walls/floors). Sessions without a layout stamp are legacy.
        "require_layout_match": True,
        "allow_unknown_layout": False,
        "config_path": str(p),
    }
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    if cfg.get("cutoff_epoch") is None and cfg.get("fresnel_ray_unified_at"):
        try:
            s = str(cfg["fresnel_ray_unified_at"]).replace("Z", "+00:00")
            d = dt.datetime.fromisoformat(s)
            cfg["cutoff_epoch"] = float(d.timestamp())
        except Exception:
            cfg["cutoff_epoch"] = 0.0
    if cfg.get("cutoff_epoch") is None:
        cfg["cutoff_epoch"] = 0.0
    cfg["cutoff_epoch"] = float(cfg["cutoff_epoch"])
    return cfg


def _parse_time(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str) and v:
        try:
            return dt.datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None
    return None


def session_times(session: dict[str, Any]) -> list[float]:
    out: list[float] = []
    for rec in (session.get("frames") or []):
        if not isinstance(rec, dict):
            continue
        t = _parse_time(rec.get("updated_epoch"))
        if t is None:
            t = _parse_time(rec.get("captured_at"))
        if t is not None:
            out.append(t)
    return out


def session_start_epoch(session: dict[str, Any]) -> float | None:
    ts = session_times(session)
    return min(ts) if ts else None


def session_floorplan_rev(session: dict[str, Any]) -> str | None:
    """Floorplan layout revision a session was recorded under (from its frames).

    Frames recorded before layout stamping existed carry no ``floorplan_rev`` and
    return None (treated as a legacy/unknown layout)."""
    counts: dict[str, int] = {}
    for rec in (session.get("frames") or []):
        if not isinstance(rec, dict):
            continue
        rev = rec.get("floorplan_rev")
        if rev:
            counts[str(rev)] = counts.get(str(rev), 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


def session_empty_label(session: dict[str, Any]) -> bool:
    labels: list[dict[str, Any]] = []
    if isinstance(session.get("label"), dict):
        labels.append(session["label"])
    for rec in (session.get("frames") or []):
        if isinstance(rec, dict) and isinstance(rec.get("label"), dict):
            labels.append(rec["label"])
    for lab in labels:
        if int(lab.get("present", 1) or 0) == 0 or str(lab.get("activity", "")).lower() == "empty":
            return True
    return False


def session_max_links(session: dict[str, Any]) -> int:
    """Max number of links carrying CSI amplitude (amp) in any frame."""
    best = 0
    for rec in (session.get("frames") or []):
        if not isinstance(rec, dict):
            continue
        links = rec.get("links") or {}
        n = 0
        for ld in links.values():
            if isinstance(ld, dict) and ld.get("amp"):
                n += 1
        if n > best:
            best = n
            if best >= 49:
                break
    return best


def session_has_link_data(session: dict[str, Any]) -> bool:
    return session_max_links(session) > 0


def session_is_empty(session: dict[str, Any]) -> bool:
    """Empty-labeled AND actually contains CSI link data (usable calibration)."""
    return session_empty_label(session) and session_has_link_data(session)


def filter_sessions(sessions: list[dict[str, Any]],
                    config: dict[str, Any] | None = None,
                    current_rev: str | None = None) -> dict[str, Any]:
    """Keep sessions recorded in this epoch AND under the current floorplan layout.

    ``current_rev`` is ``floorplan_schema.floorplan_rev(fp)`` for the layout the
    model is being trained for. When given (and ``require_layout_match`` is on),
    sessions recorded under a different layout - or legacy sessions with no layout
    stamp at all, unless ``allow_unknown_layout`` is set - are dropped, so moving
    nodes/walls never silently mixes old geometry with the new one.
    """
    cfg = config or load_epoch_config()
    cutoff = float(cfg.get("cutoff_epoch", 0.0) or 0.0)
    check_layout = bool(current_rev) and bool(cfg.get("require_layout_match", True))
    allow_unknown = bool(cfg.get("allow_unknown_layout", False))
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    unknown: list[str] = []
    dropped_layout: list[dict[str, Any]] = []
    dropped_unknown_layout: list[dict[str, Any]] = []
    layout_ok: dict[int, bool] = {}
    for s in sessions:
        ok = True
        if check_layout:
            rev = session_floorplan_rev(s)
            if rev is None:
                ok = allow_unknown
                if not ok:
                    dropped_unknown_layout.append(s)
            elif rev != str(current_rev):
                ok = False
                dropped_layout.append(s)
        layout_ok[id(s)] = ok
        start = session_start_epoch(s)
        if start is None:
            unknown.append(str(s.get("session_id")))
            dropped.append(s)
            continue
        (kept if (start >= cutoff and ok) else dropped).append(s)
    empties: list[dict[str, Any]] = []
    invalid_empties: list[dict[str, Any]] = []
    valid_kept: list[dict[str, Any]] = []
    for s in kept:
        if not session_empty_label(s):
            valid_kept.append(s)
            continue
        if session_has_link_data(s):
            empties.append(s)
            valid_kept.append(s)
        else:
            invalid_empties.append(s)
    kept = valid_kept
    # Pre-cutoff calibration fallbacks must still belong to the current layout.
    precutoff_empties = [s for s in dropped if session_is_empty(s) and layout_ok.get(id(s), True)]
    layout_dropped_empties = [s for s in (dropped_layout + dropped_unknown_layout) if session_empty_label(s)]
    return {
        "config": cfg,
        "sessions": kept,
        "dropped": dropped,
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "empty_sessions": empties,
        "empty_ids": [str(s.get("session_id")) for s in empties],
        "invalid_empty_sessions": invalid_empties,
        "invalid_empty_ids": [str(s.get("session_id")) for s in invalid_empties],
        "precutoff_empty_sessions": precutoff_empties,
        "precutoff_empty_ids": [str(s.get("session_id")) for s in precutoff_empties],
        "unknown_time_ids": unknown,
        "cutoff_epoch": cutoff,
        "layout_rev": str(current_rev) if check_layout else None,
        "layout_filter": check_layout,
        "allow_unknown_layout": allow_unknown,
        "dropped_layout_ids": [str(s.get("session_id")) for s in dropped_layout],
        "dropped_unknown_layout_ids": [str(s.get("session_id")) for s in dropped_unknown_layout],
        "layout_dropped_empty_ids": [str(s.get("session_id")) for s in layout_dropped_empties],
    }


def calibration_empty_sessions(info: dict[str, Any],
                               config: dict[str, Any] | None = None,
                               min_links: int | None = None) -> tuple[list[dict[str, Any]], str]:
    """Choose Empty House sessions for calibration only.

    1. Valid post-cutoff Empty House sessions with CSI links.
    2. If allowed by config, full-link pre-cutoff Empty House fallback (used only
       for calibration; it never adds training frames/labels).
    """
    cfg = config or info.get("config") or load_epoch_config()
    fresh = list(info.get("empty_sessions") or [])
    if fresh:
        return fresh, "fresh_epoch"
    if bool(cfg.get("allow_precutoff_empty_calibration", False)):
        pre = []
        for s in (info.get("precutoff_empty_sessions") or []):
            if min_links is not None and session_max_links(s) < int(min_links):
                continue
            pre.append(s)
        if pre:
            return pre, "precutoff_empty_fallback"
    return [], "none"


def require_fresh_empty(info: dict[str, Any], config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    cfg = config or info.get("config") or load_epoch_config()
    empties = list(info.get("empty_sessions") or [])
    if empties:
        return empties
    if not bool(cfg.get("require_fresh_empty", True)):
        return []
    stale = list(info.get("layout_dropped_empty_ids") or [])
    if stale:
        shown = ", ".join(stale[:3]) + (", ..." if len(stale) > 3 else "")
        raise RuntimeError(
            "No Empty House session recorded under the current floorplan layout (rev " +
            str(info.get("layout_rev")) + "). " + str(len(stale)) +
            " Empty House baseline(s) from before the layout change were ignored (" + shown +
            "). Record a new Empty House session under the current layout before training.")
    when = cfg.get("fresnel_ray_unified_at") or cfg.get("cutoff_epoch")
    raise RuntimeError(
        "No fresh Empty House session at/after the Fresnel/ray epoch cutoff (" +
        str(when) + "). Record a new Empty House session before training; "
        "old pre-cutoff/archived baselines are intentionally ignored.")
