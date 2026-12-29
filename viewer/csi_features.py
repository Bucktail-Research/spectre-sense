# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""
Shared CSI feature engineering + label helpers + live predictor (feature version 3).

Imported by BOTH spectre-sense-train.py (training) and viewer/server.py (live inference)
so training and live features are computed by exactly the same code.

Canonical frame ("cframe"):
    {"t": epoch_float,
     "links": {"<rx_id>__<tx_id>": {
         "kind", "amp": [32 normalized magnitudes], "astd": [32 temporal stds],
         "rssi", "rssi_std", "motion", "motion_std", "age_ms", "frames", "csi_len"}}}

Features are computed over a 1-second time window of snapshots (10 Hz), using the
empty-house calibration (per-link mean/scale) stored in the model bundle.
No fps/base heuristics, no NaN imputation: missing links are explicit validity flags.
"""

from __future__ import annotations

import math
import time
import warnings
from collections import deque
from typing import Any

import numpy as np

FEATURE_VERSION = 3
NUM_BINS = 32
MODEL_BINS = 16
WINDOW_S = 1.0
WINDOW = 10            # nominal snapshots per window at 10 Hz (metadata/UI)
MIN_WINDOW_FRAMES = 2
LINK_STALE_MS = 2500.0
MAX_AGE_MS = 6000.0
GRID_COLS = 10
GRID_ROWS = 7
HEAT_COLS = 40
HEAT_ROWS = 26
GLOBAL_FEATS = 2
PER_LINK = 8 + 2 * MODEL_BINS   # 40 features per canonical link

ACTIVITIES = ["standing", "sitting", "laying_down", "walking"]

# ---------------------------------------------------------------- roster ----
_HUMAN_Z = {"standing": 3.5, "walking": 3.5, "sitting": 2.5, "laying_down": 1.0}
_CHILD_Z = {"standing": 2.3, "walking": 2.3, "sitting": 1.8, "laying_down": 0.8}
_SMALL_DOG_Z = {"standing": 1.2, "walking": 1.2, "sitting": 1.0, "laying_down": 0.5}
_LAB_Z = {"standing": 2.0, "walking": 2.0, "sitting": 1.6, "laying_down": 0.7}          # medium dog
_DANE_Z = {"standing": 2.5, "walking": 2.5, "sitting": 2.0, "laying_down": 0.8}         # large dog
_CAT_Z = {"standing": 1.0, "walking": 1.0, "sitting": 0.8, "laying_down": 0.5}
DOG_SIZES = ("small", "medium", "large")
DOG_Z = {"small": _SMALL_DOG_Z, "medium": _LAB_Z, "large": _DANE_Z}


def norm_dog_size(value: Any) -> str | None:
    s = str(value or "").strip().lower()
    if s in ("small", "sm", "s", "tiny", "puppy", "little"):
        return "small"
    if s in ("medium", "med", "m", "mid", "average", "normal"):
        return "medium"
    if s in ("large", "lg", "l", "big", "giant", "xl"):
        return "large"
    return None


def _default_roster() -> list[dict[str, Any]]:
    """Generic fallback roster: 1 adult, 1 child, 1 medium dog and 1 cat.

    Edit config/roster.json (see config/examples/roster.example.json) or add
    subjects from the viewer's training card to change it."""
    return [
        {"name": "Adult 1", "species": "human", "age_group": "adult", "breed": "", "icon": "\U0001F9CD", "color": "#38bdf8", "z": dict(_HUMAN_Z)},
        {"name": "Child 1", "species": "human", "age_group": "child", "breed": "", "icon": "\U0001F9D2", "color": "#34d399", "z": dict(_CHILD_Z)},
        {"name": "Dog 1", "species": "dog", "size": "medium", "breed": "", "icon": "\U0001F415", "color": "#fb923c", "z": dict(_LAB_Z)},
        {"name": "Cat 1", "species": "cat", "breed": "", "icon": "\U0001F408", "color": "#e879f9", "z": dict(_CAT_Z)},
    ]


def _load_roster() -> list[dict[str, Any]]:
    """Load the roster from JSON: SPECTRE_ROSTER, config/roster.json, or the shipped example."""
    import json as _json
    import os as _os
    from pathlib import Path as _Path

    here = _Path(__file__).resolve().parent
    candidates: list[_Path] = []
    env = _os.environ.get("SPECTRE_ROSTER")
    if env:
        candidates.append(_Path(env).expanduser())
    candidates += [
        here.parent / "config" / "roster.json",
        _Path.home() / ".config" / "spectre-sense" / "roster.json",
        here.parent / "config" / "examples" / "roster.example.json",
    ]
    for path in candidates:
        try:
            if not path.is_file():
                continue
            raw = _json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = raw.get("roster") if isinstance(raw, dict) else raw
        if not isinstance(items, list) or not items:
            continue
        out: list[dict[str, Any]] = []
        for it in items:
            if not isinstance(it, dict) or not it.get("name"):
                continue
            species = str(it.get("species") or "human").strip().lower()
            if species not in ("human", "dog", "cat"):
                species = "human"
            entry: dict[str, Any] = {"name": str(it["name"]).strip()[:40], "species": species}
            if species == "human":
                child = str(it.get("age_group") or "adult").strip().lower() == "child"
                entry["age_group"] = "child" if child else "adult"
                entry["z"] = dict(_CHILD_Z if child else _HUMAN_Z)
                default_icon = "\U0001F9D2" if child else "\U0001F9CD"
            elif species == "dog":
                # legacy dog entries without a size were drawn at large-dog heights
                size = norm_dog_size(it.get("size")) or "large"
                entry["size"] = size
                entry["z"] = dict(DOG_Z[size])
                default_icon = "\U0001F415"
            else:
                entry["z"] = dict(_CAT_Z)
                default_icon = "\U0001F408"
            entry["breed"] = str(it.get("breed") or "")
            entry["icon"] = str(it.get("icon") or default_icon)
            entry["color"] = str(it.get("color") or "#94a3b8")
            out.append(entry)
        if out:
            return out
    return _default_roster()


ROSTER: list[dict[str, Any]] = _load_roster()
ROSTER_BY_NAME = {r["name"].lower(): r for r in ROSTER}


def norm_age_group(value: Any, family: str = "human") -> str | None:
    if str(family or "").lower() != "human":
        return None
    s = str(value or "").strip().lower()
    if s in ("child", "kid", "kids", "minor", "youth", "young"):
        return "child"
    if s in ("adult", "grown", "grownup", "grown-up"):
        return "adult"
    return None

ACTIVITY_ALIASES = {
    "standing": "standing", "stand": "standing", "still": "standing",
    "sitting": "sitting", "sit": "sitting", "seated": "sitting",
    "laying_down": "laying_down", "laying": "laying_down", "lying": "laying_down",
    "lying_down": "laying_down", "laying down": "laying_down", "lying down": "laying_down",
    "walking": "walking", "walk": "walking", "moving": "walking",
    "empty": "empty",
}


def norm_activity(a: Any, default: str = "standing") -> str:
    s = str(a or "").strip().lower()
    return ACTIVITY_ALIASES.get(s, default)


def subject_info(name: str) -> dict[str, Any]:
    r = ROSTER_BY_NAME.get(str(name or "").strip().lower())
    if r:
        return r
    return {"name": str(name or "Unknown"), "species": "human", "age_group": "adult", "breed": "",
            "icon": "\U0001F9CD", "color": "#94a3b8", "z": dict(_HUMAN_Z)}


def default_z_offset(name: str, activity: str, age_group: str | None = None) -> float:
    info = subject_info(name)
    act = norm_activity(activity)
    ag = norm_age_group(age_group, info.get("species", "human"))
    if ag is None:
        ag = norm_age_group(info.get("age_group"), info.get("species", "human"))
    if ag == "child":
        return float(_CHILD_Z.get(act, 2.3))
    return float((info.get("z") or _HUMAN_Z).get(act, 3.0))


def default_z_for(species: str, activity: str, age_group: str | None = None,
                  size: str | None = None) -> float:
    """Height above the floor (ft) from species / age group / dog size + activity."""
    act = norm_activity(activity)
    sp = str(species or "human").lower()
    if sp == "dog":
        return float(DOG_Z[norm_dog_size(size) or "medium"].get(act, 2.0))
    if sp == "cat":
        return float(_CAT_Z.get(act, 1.0))
    ag = norm_age_group(age_group, "human") or "adult"
    return float((_CHILD_Z if ag == "child" else _HUMAN_Z).get(act, 3.5))


# ------------------------------------------------------------- floorplan ----
def floor_defs(fp: dict[str, Any]) -> dict[int, dict[str, float]]:
    dim = fp.get("dimensions", {}) or {}
    W = float(dim.get("width_ft", 40.0))
    D = float(dim.get("depth_ft", 26.0))
    out: dict[int, dict[str, float]] = {}
    for f in fp.get("floors", []) or []:
        fid = int(f["id"])
        zb = float(f.get("z_base", (fid - 1) * 9.0))
        out[fid] = {
            "width_ft": float(f.get("width_ft", W)),
            "depth_ft": float(f.get("depth_ft", D)),
            "z_base": zb,
            "slice_z": float(f.get("slice_z", zb + 3.5)),
        }
    if not out:
        for fid in (1, 2, 3):
            out[fid] = {"width_ft": W, "depth_ft": D, "z_base": (fid - 1) * 9.0, "slice_z": (fid - 1) * 9.0 + 3.5}
    return out


def canonical_link_pairs(fp: dict[str, Any]) -> list[tuple[str, str]]:
    """Fixed sorted list of all (rx_id, tx_id) pairs (matches FloorplanStore)."""
    nodes = fp.get("nodes", {}) or {}
    rx_nodes = sorted(nid for nid, n in nodes.items() if n.get("kind") == "mesh")
    all_tx = sorted(nid for nid, n in nodes.items() if n.get("link", True))
    return [(rx, tx) for rx in rx_nodes for tx in all_tx if rx != tx]


# ------------------------------------------------------- frame conversion ----
def _pad_vec(v: Any, n: int, fill: float) -> list[float]:
    out = [float(x) for x in (v or [])[:n]]
    while len(out) < n:
        out.append(fill)
    return out


def _link_from_v3(ld: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(ld, dict) or "amp" not in ld:
        return None
    raw_amp = [float(x) for x in (ld.get("amp") or [])]
    raw_astd = [float(x) for x in (ld.get("astd") or [])]
    # Recorded sessions may store the compact MODEL_BINS form (16 bins): expand each value twice
    # so the linear 32-bin -> 16-bin resampling used by features is exactly preserved.
    if len(raw_amp) == MODEL_BINS and NUM_BINS == 2 * MODEL_BINS:
        raw_amp = [v for x in raw_amp for v in (x, x)]
        raw_astd = [v for x in _pad_vec(raw_astd, MODEL_BINS, 0.0) for v in (x, x)]
    amp = _pad_vec(raw_amp, NUM_BINS, 1.0)
    if not any(x > 0.0 for x in amp):
        return None
    astd = _pad_vec(raw_astd, NUM_BINS, 0.0)
    return {
        "kind": str(ld.get("kind", "mesh")),
        "amp": amp,
        "astd": astd,
        "rssi": float(ld.get("rssi", -100.0) or -100.0),
        "rssi_std": float(ld.get("rssi_std", 0.0) or 0.0),
        "motion": float(ld.get("motion", 0.0) or 0.0),
        "motion_std": float(ld.get("motion_std", 0.0) or 0.0),
        "age_ms": float(ld.get("age_ms", 0.0) or 0.0),
        "frames": int(ld.get("frames", 0) or 0),
        "csi_len": int(ld.get("csi_len", 0) or 0),
    }


def cframe_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    links: dict[str, Any] = {}
    for key, ld in (rec.get("links") or {}).items():
        link = _link_from_v3(ld)
        if link is not None:
            links[key] = link
    return {"t": float(rec.get("updated_epoch") or 0.0), "links": links}


def cframe_from_snapshot(snap: dict[str, Any], fp: dict[str, Any]) -> dict[str, Any]:
    """Convert a live collector latest.json snapshot to a canonical frame (v3 links only)."""
    fp_nodes = fp.get("nodes", {}) or {}
    mac_to_id = {str(n["mac"]).lower(): nid for nid, n in fp_nodes.items() if n.get("mac")}
    raw_nodes = snap.get("nodes", {}) or {}
    links: dict[str, Any] = {}
    for nid, cfg in fp_nodes.items():
        if cfg.get("kind") != "mesh":
            continue
        mac = str(cfg.get("mac", "")).lower()
        entry = raw_nodes.get(mac)
        if not entry:
            continue
        age_s = (float(entry.get("age_s")) if entry.get("age_s") is not None else 9999.0)
        online = bool(entry.get("online", False)) and age_s <= 6.0
        if not online:
            continue
        tel = entry.get("telemetry") or {}
        if int(tel.get("protocol", 0) or 0) != 3:
            continue
        for peer_mac_raw, linfo in (tel.get("links") or {}).items():
            tx_id = mac_to_id.get(str(peer_mac_raw).lower())
            if not tx_id or tx_id == nid:
                continue
            link = _link_from_v3(linfo)
            if link is None or link["age_ms"] > MAX_AGE_MS:
                continue
            links[nid + "__" + tx_id] = link
    return {"t": float(snap.get("updated_epoch") or 0.0), "links": links}


# ---------------------------------------------------------- calibration -----
def _default_cal_entry() -> dict[str, Any]:
    return {
        "amp_mean": [1.0] * NUM_BINS,
        "amp_scale": [0.10] * NUM_BINS,
        "astd_mean": [0.0] * NUM_BINS,
        "astd_scale": [0.05] * NUM_BINS,
        "rssi_mean": -70.0, "rssi_scale": 10.0, "rssi_std_mean": 1.0,
        "motion_mean": 0.02, "motion_scale": 0.05, "motion_std_mean": 0.01,
        "n": 0,
    }


def build_calibration(cframes: list[dict[str, Any]], pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Build per-link empty-house baseline mean/scale from empty cframe snapshots."""
    keys = [rx + "__" + tx for rx, tx in pairs]
    acc: dict[str, dict[str, list[Any]]] = {
        k: {"amp": [], "astd": [], "rssi": [], "rssi_std": [], "motion": [], "motion_std": []}
        for k in keys
    }
    for cf in cframes:
        for k, ld in (cf.get("links") or {}).items():
            a = acc.get(k)
            if a is None:
                continue
            if float(ld.get("age_ms", 0.0)) > LINK_STALE_MS:
                continue
            if len(ld.get("amp") or []) != NUM_BINS or len(ld.get("astd") or []) != NUM_BINS:
                continue
            a["amp"].append(ld["amp"])
            a["astd"].append(ld["astd"])
            a["rssi"].append(float(ld.get("rssi", -70.0)))
            a["rssi_std"].append(float(ld.get("rssi_std", 1.0)))
            a["motion"].append(float(ld.get("motion", 0.02)))
            a["motion_std"].append(float(ld.get("motion_std", 0.01)))
    out: dict[str, Any] = {"version": 3, "links": {}}
    for k, a in acc.items():
        n = len(a["amp"])
        if n < 2:
            out["links"][k] = _default_cal_entry()
            continue
        A = np.asarray(a["amp"], dtype=np.float64)
        S = np.asarray(a["astd"], dtype=np.float64)
        R = np.asarray(a["rssi"], dtype=np.float64)
        RS = np.asarray(a["rssi_std"], dtype=np.float64)
        M = np.asarray(a["motion"], dtype=np.float64)
        MS = np.asarray(a["motion_std"], dtype=np.float64)
        out["links"][k] = {
            "amp_mean": np.round(A.mean(axis=0), 5).tolist(),
            "amp_scale": np.maximum(A.std(axis=0), 0.03).round(5).tolist(),
            "astd_mean": np.round(S.mean(axis=0), 5).tolist(),
            "astd_scale": np.maximum(S.std(axis=0), 0.02).round(5).tolist(),
            "rssi_mean": round(float(R.mean()), 3),
            "rssi_scale": round(float(max(R.std(), 1.0)), 3),
            "rssi_std_mean": round(float(RS.mean()), 3),
            "motion_mean": round(float(M.mean()), 5),
            "motion_scale": round(float(max(M.std(), 0.01)), 5),
            "motion_std_mean": round(float(MS.mean()), 5),
            "n": int(n),
        }
    return out


def _resample16(vec: Any) -> np.ndarray:
    a = np.asarray(vec, dtype=np.float64).reshape(-1)
    if a.size == 0:
        return np.ones(MODEL_BINS, dtype=np.float64)
    if a.size == NUM_BINS:
        return a.reshape(MODEL_BINS, NUM_BINS // MODEL_BINS).mean(axis=1)
    xs = np.linspace(0.0, 1.0, a.size)
    return np.interp(np.linspace(0.0, 1.0, MODEL_BINS), xs, a)


def prepare_calibration(calibration: dict[str, Any] | None) -> dict[str, Any] | None:
    if not calibration:
        return None
    if calibration.get("_prepared"):
        return calibration
    prepared: dict[str, Any] = {}
    for key, c in (calibration.get("links") or {}).items():
        try:
            prepared[key] = {
                "amp_ref": _resample16(c.get("amp_mean") or [1.0] * NUM_BINS),
                "amp_scale": np.maximum(_resample16(c.get("amp_scale") or [0.1] * NUM_BINS), 0.02),
                "astd_ref": _resample16(c.get("astd_mean") or [0.0] * NUM_BINS),
                "astd_scale": np.maximum(_resample16(c.get("astd_scale") or [0.05] * NUM_BINS), 0.02),
                "rssi_mean": float(c.get("rssi_mean", -70.0)),
                "rssi_scale": float(max(float(c.get("rssi_scale", 10.0)), 1.0)),
                "motion_mean": float(c.get("motion_mean", 0.02)),
                "motion_scale": float(max(float(c.get("motion_scale", 0.05)), 0.01)),
            }
        except Exception:
            continue
    return {"_prepared": True, "links": prepared}


# -------------------------------------------------------------- features ----
def feature_names(pairs: list[tuple[str, str]]) -> list[str]:
    names: list[str] = ["window_quality", "link_coverage"]
    for rx, tx in pairs:
        k = rx + "__" + tx
        names.extend([
            k + "__valid", k + "__quality", k + "__age", k + "__rssi_z",
            k + "__rssi_std", k + "__motion_z", k + "__motion_std", k + "__amp_spatial_std",
        ])
        names.extend(k + "__amp_" + str(i) for i in range(MODEL_BINS))
        names.extend(k + "__astd_" + str(i) for i in range(MODEL_BINS))
    return names


def _zero_link_feats() -> list[float]:
    return [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * (2 * MODEL_BINS)


LINK_ACTIVITY_NAMES = [
    "valid", "quality", "age_norm", "rssi_z", "rssi_std", "motion_z", "motion_std",
    "amp_spatial_std", "amp_resid_rms", "astd_resid_rms", "amp_temporal_std",
    "astd_temporal_std", "amp_change_energy", "amp_peak_abs",
]


def window_link_descriptors(window: list[dict[str, Any]], pairs: list[tuple[str, str]],
                            calibration: dict[str, Any] | None = None) -> np.ndarray:
    """Per-link calibrated perturbation descriptors, shape (len(pairs), K).

    These are the geometry-model inputs. They retain no node-pair identity once
    paired with geometry kernels, so a learned tomography model can apply the
    same response model to different node combinations.
    """
    if not window:
        raise ValueError("empty window")
    if calibration is not None and not calibration.get("_prepared"):
        calibration = prepare_calibration(calibration)
    cal_links = (calibration or {}).get("links") or {}
    n_win = len(window)
    out = np.zeros((len(pairs), len(LINK_ACTIVITY_NAMES)), dtype=np.float32)
    for li, (rx, tx) in enumerate(pairs):
        key = rx + "__" + tx
        recs: list[dict[str, Any]] = []
        for cf in window:
            ld = (cf.get("links") or {}).get(key)
            if ld is not None and float(ld.get("age_ms", 0.0)) <= LINK_STALE_MS:
                recs.append(ld)
        if not recs:
            out[li, 0] = 0.0
            out[li, 2] = 1.0
            continue
        amp = np.asarray([ld["amp"] for ld in recs], dtype=np.float64)
        astd = np.asarray([ld["astd"] for ld in recs], dtype=np.float64)
        rssi = np.asarray([ld["rssi"] for ld in recs], dtype=np.float64)
        rssi_std = np.asarray([ld["rssi_std"] for ld in recs], dtype=np.float64)
        motion = np.asarray([ld["motion"] for ld in recs], dtype=np.float64)
        motion_std = np.asarray([ld["motion_std"] for ld in recs], dtype=np.float64)
        ages = np.asarray([ld["age_ms"] for ld in recs], dtype=np.float64)
        amp16 = _resample16(amp.mean(axis=0))
        astd16 = _resample16(astd.mean(axis=0))
        c = cal_links.get(key)
        if c:
            amp_resid = np.clip((amp16 - c["amp_ref"]) / c["amp_scale"], -30.0, 30.0)
            astd_resid = np.clip((astd16 - c["astd_ref"]) / c["astd_scale"], -30.0, 30.0)
            rssi_z = float(np.clip((rssi.mean() - c["rssi_mean"]) / c["rssi_scale"], -10.0, 10.0))
            motion_z = float(np.clip((motion.mean() - c["motion_mean"]) / c["motion_scale"], -30.0, 30.0))
            frames_resid = np.clip(
                (_resample_frames16(amp) - c["amp_ref"][None, :]) / c["amp_scale"][None, :],
                -30.0, 30.0)
            frames_astd = np.clip(
                (_resample_frames16(astd) - c["astd_ref"][None, :]) / c["astd_scale"][None, :],
                -30.0, 30.0)
        else:
            amp_resid = np.clip(amp16 - 1.0, -30.0, 30.0)
            astd_resid = np.clip(astd16, -30.0, 30.0)
            rssi_z = float(np.clip((rssi.mean() + 60.0) / 20.0, -10.0, 10.0))
            motion_z = float(np.clip(motion.mean(), -30.0, 30.0))
            frames_resid = np.clip(_resample_frames16(amp) - 1.0, -30.0, 30.0)
            frames_astd = np.clip(_resample_frames16(astd), -30.0, 30.0)
        quality = float(len(recs)) / float(max(1, n_win))
        age_norm = min(1.0, float(ages.min()) / LINK_STALE_MS)
        amp_temp_std = float(np.mean(np.std(frames_resid, axis=0))) if len(recs) > 1 else 0.0
        astd_temp_std = float(np.mean(np.std(frames_astd, axis=0))) if len(recs) > 1 else 0.0
        change_energy = (float(np.mean(np.abs(np.diff(frames_resid, axis=0))))
                         if len(recs) > 1 else 0.0)
        out[li] = [
            1.0, quality, age_norm, rssi_z, float(np.clip(rssi_std.mean(), 0.0, 10.0)),
            motion_z, float(np.clip(motion_std.mean(), 0.0, 10.0)),
            float(np.clip(amp16.std(), 0.0, 3.0)),
            float(np.sqrt(np.mean(amp_resid ** 2))),
            float(np.sqrt(np.mean(astd_resid ** 2))),
            amp_temp_std, astd_temp_std, change_energy,
            float(np.max(np.abs(amp_resid))),
        ]
    return out


def _resample_frames16(amp: np.ndarray) -> np.ndarray:
    """Resample a (n_frames, NUM_BINS) array to (n_frames, MODEL_BINS)."""
    a = np.asarray(amp, dtype=np.float64)
    if a.ndim == 1:
        return _resample16(a)[None, :]
    return np.stack([_resample16(row) for row in a], axis=0)


def window_features(window: list[dict[str, Any]], pairs: list[tuple[str, str]], calibration: dict[str, Any] | None = None) -> np.ndarray:
    """Feature vector over a time window of cframes (oldest first, includes the current snapshot)."""
    if not window:
        raise ValueError("empty window")
    if calibration is not None and not calibration.get("_prepared"):
        calibration = prepare_calibration(calibration)
    cal_links = (calibration or {}).get("links") or {}
    n_win = len(window)
    keys = [rx + "__" + tx for rx, tx in pairs]
    per: dict[str, list[dict[str, Any]]] = {k: [] for k in keys}
    for cf in window:
        lk = cf.get("links") or {}
        for k in keys:
            ld = lk.get(k)
            if ld is not None and float(ld.get("age_ms", 0.0)) <= LINK_STALE_MS:
                per[k].append(ld)

    feats: list[float] = []
    valid_flags: list[float] = []
    for k in keys:
        L = per[k]
        if not L:
            valid_flags.append(0.0)
            feats.extend(_zero_link_feats())
            continue
        valid_flags.append(1.0)
        amp = np.asarray([ld["amp"] for ld in L], dtype=np.float64)
        astd = np.asarray([ld["astd"] for ld in L], dtype=np.float64)
        rssi = np.asarray([ld["rssi"] for ld in L], dtype=np.float64)
        rssi_std = np.asarray([ld["rssi_std"] for ld in L], dtype=np.float64)
        motion = np.asarray([ld["motion"] for ld in L], dtype=np.float64)
        motion_std = np.asarray([ld["motion_std"] for ld in L], dtype=np.float64)
        ages = np.asarray([ld["age_ms"] for ld in L], dtype=np.float64)
        amp16 = _resample16(amp.mean(axis=0))
        astd16 = _resample16(astd.mean(axis=0))
        c = cal_links.get(k)
        if c:
            amp_resid = np.clip((amp16 - c["amp_ref"]) / c["amp_scale"], -30.0, 30.0)
            astd_resid = np.clip((astd16 - c["astd_ref"]) / c["astd_scale"], -30.0, 30.0)
            rssi_z = float(np.clip((rssi.mean() - c["rssi_mean"]) / c["rssi_scale"], -10.0, 10.0))
            motion_z = float(np.clip((motion.mean() - c["motion_mean"]) / c["motion_scale"], -30.0, 30.0))
        else:
            amp_resid = np.clip(amp16 - 1.0, -30.0, 30.0)
            astd_resid = np.clip(astd16, -30.0, 30.0)
            rssi_z = float(np.clip((rssi.mean() + 60.0) / 20.0, -10.0, 10.0))
            motion_z = float(np.clip(motion.mean(), -30.0, 30.0))
        quality = float(len(L)) / float(max(1, n_win))
        age_norm = min(1.0, float(ages.min()) / LINK_STALE_MS)
        spatial_std = float(np.clip(amp16.std(), 0.0, 3.0))
        rstd = float(np.clip(rssi_std.mean(), 0.0, 10.0))
        mstd = float(np.clip(motion_std.mean(), 0.0, 10.0))
        feats.extend([1.0, quality, age_norm, rssi_z, rstd, motion_z, mstd, spatial_std])
        feats.extend(amp_resid.tolist())
        feats.extend(astd_resid.tolist())

    coverage = float(np.mean(valid_flags)) if valid_flags else 0.0
    win_quality = min(1.0, float(n_win) / 5.0)
    return np.asarray([win_quality, coverage] + feats, dtype=np.float64)


def session_feature_matrix(cframes: list[dict[str, Any]], pairs: list[tuple[str, str]],
                           calibration: dict[str, Any] | None = None) -> np.ndarray:
    cal = prepare_calibration(calibration) if calibration is not None else None
    n = len(cframes)
    dim = GLOBAL_FEATS + PER_LINK * len(pairs)
    X = np.zeros((n, dim), dtype=np.float64)
    if n == 0:
        return X
    ts = np.asarray([float(c.get("t") or 0.0) for c in cframes], dtype=np.float64)
    j0 = 0
    for i in range(n):
        t_end = ts[i]
        while j0 < i and ts[j0] < t_end - WINDOW_S:
            j0 += 1
        X[i] = window_features(cframes[j0:i + 1], pairs, cal)
    return X


# --------------------------------------------------------------- labels -----
def _pt(d: dict[str, Any] | None, fdefs: dict[int, dict[str, float]]) -> dict[str, Any] | None:
    if not isinstance(d, dict):
        return None
    fl = d.get("floor")
    x = d.get("x_ft")
    y = d.get("y_ft")
    if fl is None or x is None or y is None:
        return None
    fl = int(fl)
    z = d.get("z_ft")
    if z is None:
        off = d.get("z_offset_ft")
        zb = fdefs.get(fl, {}).get("z_base", 0.0)
        z = zb + (float(off) if off is not None else 3.5)
    return {"floor": fl, "x_ft": float(x), "y_ft": float(y), "z_ft": float(z)}


def normalize_entities(raw: Any, fdefs: dict[int, dict[str, float]]) -> list[dict[str, Any]]:
    # note: age_group is normalized per entity below; humans default to adult
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("entities must be a list")
    out: list[dict[str, Any]] = []
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise ValueError("entity #" + str(i + 1) + " must be an object")
        name = str(e.get("name") or e.get("subject") or "").strip()[:40]
        if not name:
            raise ValueError("entity #" + str(i + 1) + " is missing a name")
        info = subject_info(name)
        species = str(e.get("species") or info["species"]).lower()
        if species not in ("human", "dog", "cat"):
            species = info["species"]
        age_group = (norm_age_group(e.get("age_group") or e.get("age"), species)
                     or norm_age_group(info.get("age_group"), species)
                     or ("adult" if species == "human" else None))
        size = None
        if species == "dog":
            size = norm_dog_size(e.get("size")) or norm_dog_size(info.get("size")) or "medium"
        activity = norm_activity(e.get("activity"), "standing")
        if activity == "empty":
            activity = "standing"
        src = e.get("start") if isinstance(e.get("start"), dict) else e
        start = _pt(src, fdefs)
        if start is None:
            raise ValueError(name + ": a start pin (floor, x, y) is required")
        if start["floor"] not in fdefs:
            raise ValueError(name + ": unknown floor " + str(start["floor"]))
        if src.get("z_ft") is None and src.get("z_offset_ft") is None:
            start["z_ft"] = fdefs[start["floor"]]["z_base"] + default_z_for(species, activity, age_group, size)
        end = None
        es = e.get("end")
        if isinstance(es, dict) and es.get("floor") is not None and es.get("x_ft") is not None:
            end = _pt(es, fdefs)
        if end is not None:
            if end["floor"] not in fdefs:
                raise ValueError(name + ": unknown end floor " + str(end["floor"]))
            if es.get("z_ft") is None and es.get("z_offset_ft") is None:
                end["z_ft"] = fdefs[end["floor"]]["z_base"] + default_z_for(species, activity, age_group, size)
        for p in (start, end):
            if p is None:
                continue
            fd = fdefs[p["floor"]]
            p["x_ft"] = round(max(0.0, min(fd["width_ft"], p["x_ft"])), 2)
            p["y_ft"] = round(max(0.0, min(fd["depth_ft"], p["y_ft"])), 2)
            p["z_ft"] = round(p["z_ft"], 2)
        ent = {
            "name": info["name"] if name.lower() in ROSTER_BY_NAME else name,
            "species": species, "activity": activity, "start": start, "end": end,
        }
        if species == "human":
            ent["age_group"] = age_group or "adult"
        elif species == "dog":
            ent["size"] = size
        if e.get("note"):
            ent["note"] = str(e.get("note"))[:120]
        out.append(ent)
    return out


def primary_entity(entities: list[dict[str, Any]]) -> dict[str, Any] | None:
    for e in entities:
        if e.get("species") == "human":
            return e
    return entities[0] if entities else None


def label_from_entities(entities: list[dict[str, Any]], present: int | None = None) -> dict[str, Any]:
    if present is None:
        present = 1 if entities else 0
    p = primary_entity(entities) if present else None
    if p is None:
        return {"present": 0, "activity": "empty", "floor": None, "x_ft": None, "y_ft": None, "z_ft": None}
    s = p["start"]
    return {"present": 1, "activity": p.get("activity", "standing"), "floor": s["floor"],
            "x_ft": s["x_ft"], "y_ft": s["y_ft"], "z_ft": s["z_ft"]}


def entities_of_label(label: dict[str, Any], fdefs: dict[int, dict[str, float]]) -> list[dict[str, Any]]:
    if not label:
        return []
    if int(label.get("present", 1) or 0) == 0:
        return []
    ents = label.get("entities")
    if isinstance(ents, list):
        try:
            return normalize_entities(ents, fdefs)
        except ValueError:
            pass
    p = _pt(label, fdefs)
    if p is None:
        return []
    act = norm_activity(label.get("activity"), "standing")
    return [{"name": str(label.get("subject") or "Person"), "species": "human",
             "activity": "standing" if act == "empty" else act, "start": p, "end": None}]


def entity_pos_at(ent: dict[str, Any], t: float, fdefs: dict[int, dict[str, float]]) -> dict[str, Any]:
    s = ent["start"]
    e = ent.get("end")
    if not e:
        return {"floor": s["floor"], "x_ft": s["x_ft"], "y_ft": s["y_ft"], "z_ft": s["z_ft"]}
    t = max(0.0, min(1.0, float(t)))
    x = s["x_ft"] + (e["x_ft"] - s["x_ft"]) * t
    y = s["y_ft"] + (e["y_ft"] - s["y_ft"]) * t
    z = s["z_ft"] + (e["z_ft"] - s["z_ft"]) * t
    if s["floor"] == e["floor"]:
        fl = s["floor"]
    else:
        best = None
        for fid, fd in fdefs.items():
            if fd["z_base"] <= z + 0.5 and (best is None or fd["z_base"] > fdefs[best]["z_base"]):
                best = fid
        fl = best if best is not None else (s["floor"] if t < 0.5 else e["floor"])
    return {"floor": int(fl), "x_ft": x, "y_ft": y, "z_ft": z}


def frame_t(i: int, n: int) -> float:
    return 0.0 if n <= 1 else i / (n - 1)


def entity_counts(entities: list[dict[str, Any]]) -> dict[str, Any]:
    humans = [e for e in entities if e.get("species") == "human"]
    return {
        "entity_count": len(entities),
        "human_count": len(humans),
        "adult_count": sum(1 for e in humans if e.get("age_group") != "child"),
        "child_count": sum(1 for e in humans if e.get("age_group") == "child"),
        "dog_count": sum(1 for e in entities if e.get("species") == "dog"),
        "cat_count": sum(1 for e in entities if e.get("species") == "cat"),
        "entity_names": "|".join(e.get("name", "") for e in entities),
        "entity_age_groups": "|".join(
            (e.get("age_group") or "") if e.get("species") == "human" else e.get("species", "")
            for e in entities),
    }


# ------------------------------------------------------------- occupancy ----
def occupancy_targets(positions_per_frame: list[list[dict[str, Any]]], fdefs: dict[int, dict[str, float]],
                      house_w: float, house_d: float, sigma_ft: float = 3.0) -> np.ndarray:
    floors = sorted(fdefs.keys())
    cells = GRID_COLS * GRID_ROWS
    Y = np.zeros((len(positions_per_frame), len(floors) * cells), dtype=np.float64)
    cw = house_w / GRID_COLS
    ch = house_d / GRID_ROWS
    gx_c = (np.arange(GRID_COLS) + 0.5) * cw
    gy_c = (np.arange(GRID_ROWS) + 0.5) * ch
    for i, plist in enumerate(positions_per_frame):
        for p in plist:
            if p["floor"] not in floors:
                continue
            fi = floors.index(p["floor"])
            d2 = (gx_c[None, :] - p["x_ft"]) ** 2 + (gy_c[:, None] - p["y_ft"]) ** 2
            g = np.exp(-d2 / (2 * sigma_ft ** 2)).reshape(-1)
            sl = slice(fi * cells, (fi + 1) * cells)
            Y[i, sl] = np.maximum(Y[i, sl], g)
    return Y


def extract_peaks(heat: np.ndarray, fdefs: dict[int, dict[str, float]], house_w: float, house_d: float,
                  thresh: float = 0.35, max_peaks: int = 8, allowed_floors: set[int] | None = None,
                  cols: int | None = None, rows: int | None = None) -> list[dict[str, Any]]:
    floors = sorted(fdefs.keys())
    cols = int(cols) if cols else GRID_COLS
    rows = int(rows) if rows else GRID_ROWS
    cw = house_w / cols
    ch = house_d / rows
    H = np.nan_to_num(np.asarray(heat, dtype=np.float64)).reshape(len(floors), rows, cols)
    cands: list[dict[str, Any]] = []
    for fi, fid in enumerate(floors):
        if allowed_floors is not None and fid not in allowed_floors:
            continue
        fd = fdefs[fid]
        for gy in range(rows):
            for gx in range(cols):
                v = float(H[fi, gy, gx])
                if v < thresh:
                    continue
                nb = H[fi, max(0, gy - 1):gy + 2, max(0, gx - 1):gx + 2]
                if v < float(nb.max()):
                    continue
                ox = oy = 0.0
                if 0 < gx < cols - 1:
                    l, r = H[fi, gy, gx - 1], H[fi, gy, gx + 1]
                    den = l - 2 * v + r
                    if den < 0:
                        ox = 0.5 * (l - r) / den
                if 0 < gy < rows - 1:
                    u, d = H[fi, gy - 1, gx], H[fi, gy + 1, gx]
                    den = u - 2 * v + d
                    if den < 0:
                        oy = 0.5 * (u - d) / den
                x = (gx + 0.5 + max(-0.5, min(0.5, ox))) * cw
                y = (gy + 0.5 + max(-0.5, min(0.5, oy))) * ch
                if x > fd["width_ft"] + 0.5 or y > fd["depth_ft"] + 0.5:
                    continue
                x = min(x, fd["width_ft"])
                y = min(y, fd["depth_ft"])
                cands.append({"floor": fid, "x": round(float(x), 2), "y": round(float(y), 2),
                              "z": round(fd["z_base"] + 3.0, 2), "strength": round(v, 3)})
    cands.sort(key=lambda c: -c["strength"])
    kept: list[dict[str, Any]] = []
    for c in cands:
        if all(not (k["floor"] == c["floor"] and math.hypot(k["x"] - c["x"], k["y"] - c["y"]) < 3.0) for k in kept):
            kept.append(c)
    return kept[:max_peaks]


# ------------------------------------------------------------- predictor ----
def _imp(X: np.ndarray, med: np.ndarray | None) -> np.ndarray:
    Xc = np.array(X, dtype=np.float64, copy=True)
    bad = np.isnan(Xc)
    if bad.any():
        if med is None:
            Xc[bad] = 0.0
        else:
            Xc[bad] = np.take(med, np.where(bad)[1])
    return Xc


def dist_score(dm: dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Standardized RMS distance of X from the empty baseline (or overall centroid)."""
    Xi = _imp(X, dm.get("impute"))
    if dm.get("empty_mean") is not None:
        z = (Xi - np.asarray(dm["empty_mean"])) / np.asarray(dm["empty_std"])
    else:
        z = (Xi - np.asarray(dm["mean"])) / np.asarray(dm["std"])
    z = np.clip(z, -8.0, 8.0)
    return np.sqrt(np.mean(z ** 2, axis=1))


def ood_score(dm: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Xi = _imp(X, dm.get("impute"))
    z = (Xi - np.asarray(dm["mean"])) / np.asarray(dm["std"])
    z = np.clip(z, -8.0, 8.0)
    return np.sqrt(np.mean(z ** 2, axis=1))


def weighted_spot_estimates(neighbors, cluster_radius: float = 5.0, cluster_sigma: float = 4.0,
                            min_support: float = 0.02, merge_radius: float = 3.0) -> list[dict[str, Any]]:
    """Continuous spot estimates from weighted reference neighbors.

    Solo references (one entity) are combined into a weighted centroid (smooth
    interpolation between nearby trained positions / walking paths).  Multi-entity
    references are density-clustered so dogs / multiple subjects stay separate.
    """
    if not neighbors:
        return []
    cands: list[dict[str, Any]] = []
    solo_by_floor: dict[int, list[tuple[float, float, float]]] = {}
    solo_support: dict[int, float] = {}
    multi_pts: dict[int, list[tuple[float, float, float]]] = {}
    for ps, w in neighbors:
        w = float(w)
        if w <= 1e-12 or not ps:
            continue
        if len(ps) == 1:
            try:
                p = ps[0]; fl = int(p[0]); px = float(p[1]); py = float(p[2])
            except Exception:
                continue
            solo_by_floor.setdefault(fl, []).append((px, py, w))
            solo_support[fl] = solo_support.get(fl, 0.0) + w
        else:
            per = max(1, len(ps))
            for p in ps:
                try:
                    fl = int(p[0]); px = float(p[1]); py = float(p[2])
                except Exception:
                    continue
                multi_pts.setdefault(fl, []).append((px, py, w / per))
    if solo_support:
        fl = max(solo_support, key=solo_support.get)
        pts = solo_by_floor.get(fl) or []
        sw = sum(q[2] for q in pts)
        if sw > 0:
            cands.append({"floor": fl, "x": sum(q[0] * q[2] for q in pts) / sw,
                          "y": sum(q[1] * q[2] for q in pts) / sw,
                          "support": sw, "kind": "solo"})
    for fl, pts0 in multi_pts.items():
        pts = list(pts0)
        while pts:
            best_i = 0; best_s = -1.0
            for i, (x, y, _w) in enumerate(pts):
                s = 0.0
                for (x2, y2, w2) in pts:
                    d2 = (x - x2) ** 2 + (y - y2) ** 2
                    if d2 <= cluster_radius * cluster_radius:
                        s += w2 * math.exp(-d2 / (2.0 * cluster_sigma * cluster_sigma))
                if s > best_s:
                    best_s = s; best_i = i
            x0, y0, _ = pts[best_i]
            grp: list[tuple[float, float, float]] = []
            keep: list[tuple[float, float, float]] = []
            for q in pts:
                if (q[0] - x0) ** 2 + (q[1] - y0) ** 2 <= cluster_radius * cluster_radius:
                    grp.append(q)
                else:
                    keep.append(q)
            pts = keep
            sw = sum(q[2] for q in grp)
            if sw < min_support:
                continue
            cands.append({"floor": fl, "x": sum(q[0] * q[2] for q in grp) / sw,
                          "y": sum(q[1] * q[2] for q in grp) / sw,
                          "support": sw, "kind": "multi"})
    merged: list[dict[str, Any]] = []
    for c in sorted(cands, key=lambda z: -float(z["support"])):
        hit = None
        for m in merged:
            if int(m["floor"]) == int(c["floor"]) and math.hypot(m["x"] - c["x"], m["y"] - c["y"]) <= merge_radius:
                hit = m; break
        if hit is None:
            merged.append(dict(c))
        else:
            tw = float(hit["support"]) + float(c["support"])
            if tw > 0:
                hit["x"] = (hit["x"] * hit["support"] + c["x"] * c["support"]) / tw
                hit["y"] = (hit["y"] * hit["support"] + c["y"] * c["support"]) / tw
                hit["support"] = tw
    merged.sort(key=lambda z: -float(z["support"]))
    return merged


class LivePredictor:
    """Keeps a rolling window of live cframes and runs the trained v3 bundle."""

    def __init__(self, bundle: dict[str, Any] | None = None) -> None:
        self.bundle = bundle
        self.buf: deque = deque(maxlen=400)
        self.last_epoch = -1.0
        self.pres_ema: float | None = None
        self.floor_ema: dict[int, float] = {}
        self.act_ema: dict[str, float] = {}
        self.smooth: dict[str, float] | None = None
        self.smooth_floor: int | None = None
        self.trail: deque = deque(maxlen=40)
        self.last_present_t = 0.0
        self.last_out: dict[str, Any] | None = None
        self.ignore_clock = False  # replay/eval mode: treat frames as current
        self.compute_heat = True
        self.occ: dict[str, Any] | None = None
        self.occ_tracks: list[dict[str, Any]] = []
        self.heat_ema: dict[int, np.ndarray] | None = None
        self.heat_anchor: dict[str, Any] | None = None
        self.last_heat_t = 0.0
        self.last_conf_t = 0.0
        self.pairs: list[tuple[str, str]] = []
        self.cal: dict[str, Any] | None = None
        self.fdefs: dict[int, dict[str, float]] = {}
        self.house_w = 40.0
        self.house_d = 26.0
        self._prepare_bundle()

    def _prepare_bundle(self) -> None:
        b = self.bundle
        if b:
            self.pairs = [tuple(p) for p in (b.get("links") or [])]
            self.cal = prepare_calibration(b.get("calibration")) if b.get("calibration") else None
            self.fdefs = {int(k): v for k, v in (b.get("floor_defs") or {}).items()}
            self.house_w = float(b.get("house_w", 40.0))
            self.house_d = float(b.get("house_d", 26.0))
        else:
            self.pairs = []
            self.cal = None
            self.fdefs = {}
            self.house_w = 40.0
            self.house_d = 26.0
        self._prepare_occ()

    def _prepare_occ(self) -> None:
        self.occ = None
        b = self.bundle
        if not b:
            return
        oh = (b.get("heads") or {}).get("occupancy")
        if not isinstance(oh, dict) or oh.get("type") != "knn":
            return
        try:
            conf = oh.get("confidence") if isinstance(oh.get("confidence"), dict) else None
            self.occ = {
                "mu": np.asarray(oh["mu"], dtype=np.float64),
                "sd": np.asarray(oh["sd"], dtype=np.float64),
                "pca_mean": np.asarray(oh.get("pca_mean"), dtype=np.float64),
                "components": np.asarray(oh["pca_components"], dtype=np.float64),
                "refs": np.asarray(oh["refs"], dtype=np.float64),
                "ref_pos": oh.get("ref_pos") or [],
                "k": int(oh.get("k", 5)),
                "sigma_ft": float(oh.get("sigma_ft", 2.2)),
                "max_peaks": int(oh.get("max_peaks", 8)),
                "refine_radius_ft": float(oh.get("refine_radius_ft", 4.0)),
                "candidate_threshold": float(oh.get("candidate_threshold", oh.get("threshold", 0.08))),
                "dot_threshold": float(oh.get("dot_threshold", 0.55)),
                "heat_distance_scale": float(oh.get("heat_distance_scale", 4.0)),
                "legacy": conf is None and ("T" in oh or "confidence_scale" in oh),
                "tau": float(oh.get("tau", 1.5)),
                "T": max(float(oh.get("T", 0.5)), 1e-3),
                "sink_factor": float(oh.get("sink_factor", 4.0)),
                "confidence_scale": float(oh.get("confidence_scale", 0.5)),
                "conf": None,
            }
            if conf is not None:
                self.occ["conf"] = {
                    "mean": np.asarray(conf.get("mean", [0, 0, 0, 0]), dtype=np.float64),
                    "std": np.maximum(np.asarray(conf.get("std", [1, 1, 1, 1]), dtype=np.float64), 1e-6),
                    "coef": np.asarray(conf.get("coef", [0, 0, 0, 0]), dtype=np.float64),
                    "intercept": float(conf.get("intercept", 0.0)),
                }
        except Exception:
            self.occ = None

    def _refine_peak(self, peak: dict[str, Any], refs: np.ndarray, wn: np.ndarray) -> tuple[float, float]:
        o = self.occ
        if not o:
            return float(peak["x"]), float(peak["y"])
        fid = int(peak["floor"])
        px0 = float(peak["x"]); py0 = float(peak["y"])
        R = max(1.0, float(o.get("refine_radius_ft", 4.0)))
        r2 = R * R
        sx = sy = sw = 0.0
        for rj, wi in zip(refs, wn):
            if wi <= 1e-9:
                continue
            for pos in o["ref_pos"][int(rj)]:
                try:
                    pf = int(pos[0]); px = float(pos[1]); py = float(pos[2])
                except Exception:
                    continue
                if pf != fid:
                    continue
                dx = px - px0; dy = py - py0
                if dx * dx + dy * dy <= r2:
                    sx += float(wi) * px; sy += float(wi) * py; sw += float(wi)
        if sw > 0:
            return sx / sw, sy / sw
        return px0, py0

    def _occupancy_heat(self, x: np.ndarray, dist_empty: float = 0.0) -> tuple[dict[int, np.ndarray] | None, list[dict[str, Any]], dict[str, Any] | None]:
        o = self.occ
        if not o:
            return None, [], None
        z = np.clip((x - o["mu"]) / o["sd"], -10.0, 10.0)
        zp = (z - o["pca_mean"]) @ o["components"].T
        refs = o["refs"]
        if refs.size == 0:
            return None, [], None
        d = np.sqrt(np.mean((refs - zp[None, :]) ** 2, axis=1))
        k = min(o["k"], len(d))
        order = np.argsort(d)[:k]
        dd = d[order]
        if dd.size == 0:
            return None, [], None
        if o.get("legacy"):
            w = np.exp(-0.5 * (dd / o["T"]) ** 2)
            ws = float(math.exp(-0.5 * (o["sink_factor"] ** 2)))
            tot = float(w.sum()) + ws
            wn = w / max(tot, 1e-12)
            p_top = max(0.0, min(1.0, float(o.get("confidence_scale", 0.5))))
        else:
            w = np.exp(-(dd - float(dd[0])) / max(float(o.get("tau", 1.5)), 1e-3))
            wn = w / max(float(w.sum()), 1e-12)
            floor_support: dict[int, float] = {}
            for rj, wi in zip(order, wn):
                fls = {int(pos[0]) for pos in o["ref_pos"][int(rj)] if isinstance(pos, (list, tuple)) and len(pos) >= 3}
                for fl in fls:
                    floor_support[fl] = floor_support.get(fl, 0.0) + float(wi)
            agree = max(floor_support.values()) if floor_support else 0.0
            conc = float(wn.max()) if wn.size else 0.0
            p_top = 0.5
            cm = o.get("conf")
            if cm is not None:
                feat = np.asarray([float(dd[0]), float(agree), float(conc), float(dist_empty)], dtype=np.float64)
                fn = (feat - cm["mean"]) / cm["std"]
                zlog = float(np.dot(cm["coef"], fn) + cm["intercept"])
                p_top = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zlog))))
            else:
                p_top = max(0.0, min(1.0, float(agree)))
            p_top = max(0.0, min(1.0, p_top))
        cw = self.house_w / HEAT_COLS
        ch = self.house_d / HEAT_ROWS
        xs = (np.arange(HEAT_COLS) + 0.5) * cw
        ys = (np.arange(HEAT_ROWS) + 0.5) * ch
        sig = max(0.5, o["sigma_ft"])
        floors = sorted(self.fdefs.keys())
        neighbors = [(o["ref_pos"][int(oi)], float(wi)) for wi, oi in zip(wn, order) if wi > 1e-9]
        ests = weighted_spot_estimates(neighbors)
        if o.get("legacy"):
            heat_match = p_top
        else:
            dsc = max(float(o.get("heat_distance_scale", 3.5)), 1e-3)
            # Wider visibility curve than the dot-confidence scale: distant matches remain
            # visible (and respond to the UI gain), while the strongest matches saturate.
            heat_match = math.exp(-0.5 * (float(dd[0]) / (2.0 * dsc)) ** 2)
        top_sup_heat = max((float(e.get("support", 0.0)) for e in ests), default=0.0)
        disp: dict[int, np.ndarray] = {fid: np.zeros((HEAT_ROWS, HEAT_COLS), dtype=np.float64) for fid in floors}
        if top_sup_heat <= 0:
            return disp, [], None
        heat_ests: list[dict[str, Any]] = []
        if top_sup_heat >= 0.55 or heat_match >= 0.65:
            # Confident / single-spot match: render the top continuous spot(s).
            self.heat_anchor = None
            for e in ests:
                if float(e.get("support", 0.0)) < 0.5 * top_sup_heat:
                    continue
                ee = dict(e)
                ee["heat_strength"] = heat_match * (float(e.get("support", 0.0)) / top_sup_heat)
                heat_ests.append(ee)
        else:
            # Ambiguous multi-entity / far match: merge into one smoothly anchored blob
            # instead of letting several recorded pin positions flash in sequence.
            floor_support: dict[int, float] = {}
            for e in ests:
                fl = int(e["floor"])
                floor_support[fl] = floor_support.get(fl, 0.0) + float(e.get("support", 0.0))
            bf = max(floor_support, key=floor_support.get) if floor_support else int(ests[0]["floor"])
            pts = [e for e in ests if int(e["floor"]) == bf]
            sw = sum(float(e.get("support", 0.0)) for e in pts)
            if sw <= 0:
                return disp, [], None
            bx = sum(float(e["x"]) * float(e.get("support", 0.0)) for e in pts) / sw
            by = sum(float(e["y"]) * float(e.get("support", 0.0)) for e in pts) / sw
            anchor = self.heat_anchor
            if anchor is not None and int(anchor.get("floor", -1)) == bf:
                bx = 0.22 * bx + 0.78 * float(anchor["x"])
                by = 0.22 * by + 0.78 * float(anchor["y"])
                hs = 0.5 * heat_match + 0.5 * float(anchor.get("strength", heat_match))
            else:
                hs = heat_match
            self.heat_anchor = {"floor": bf, "x": bx, "y": by, "strength": hs}
            heat_ests = [{"floor": bf, "x": bx, "y": by, "support": sw, "heat_strength": hs}]
        for e in heat_ests:
            fl = int(e["floor"])
            if fl not in disp:
                continue
            hs = float(e.get("heat_strength", 0.0))
            if hs <= 1e-4:
                continue
            px = float(e["x"]); py = float(e["y"])
            gx = np.exp(-((xs - px) ** 2) / (2.0 * sig * sig))
            gy = np.exp(-((ys - py) ** 2) / (2.0 * sig * sig))
            disp[fl] += hs * np.outer(gy, gx)
        for fid in floors:
            fd = self.fdefs.get(fid) or {}
            w_ft = float(fd.get("width_ft", self.house_w))
            d_ft = float(fd.get("depth_ft", self.house_d))
            disp[fid] = np.clip(disp[fid], 0.0, 1.0) * ((xs[None, :] <= w_ft) & (ys[:, None] <= d_ft))
        candidate_thr = float(o.get("candidate_threshold", 0.08))
        candidates: list[dict[str, Any]] = []
        if ests:
            top_sup = max(float(e.get("support", 0.0)) for e in ests)
            for e in ests:
                sup = float(e.get("support", 0.0))
                if sup <= 0:
                    continue
                rel = sup / max(top_sup, 1e-12)
                strength = max(0.0, min(1.0, p_top * rel))
                if strength < candidate_thr:
                    continue
                fl = int(e["floor"])
                if fl not in self.fdefs:
                    continue
                fd = self.fdefs.get(fl) or {}
                rx = max(0.0, min(float(fd.get("width_ft", self.house_w)), float(e["x"])))
                ry = max(0.0, min(float(fd.get("depth_ft", self.house_d)), float(e["y"])))
                candidates.append({"floor": fl, "x": rx, "y": ry,
                                   "z": float(fd.get("z_base", 0.0)) + 3.0,
                                   "strength": strength,
                                   "support": round(rel, 3), "kind": e.get("kind")})
        top = max(candidates, key=lambda c: float(c.get("strength", 0.0))) if candidates else None
        return disp, candidates, top

    def _update_tracks(self, candidates: list[dict[str, Any]], t: float) -> None:
        o = self.occ
        if not o:
            return
        prev_t = self.last_heat_t
        dt = 0.1 if prev_t <= 0 else max(0.01, min(0.5, t - prev_t))
        if prev_t > 0 and (t < prev_t - 0.5 or t - prev_t > 2.5):
            self.occ_tracks = []
            dt = 0.1
        matched: set[int] = set()
        for tr in self.occ_tracks:
            tr["x"] = float(tr["x"]) + float(tr["vx"]) * dt
            tr["y"] = float(tr["y"]) + float(tr["vy"]) * dt
            tr["vx"] = float(tr["vx"]) * 0.92
            tr["vy"] = float(tr["vy"]) * 0.92
            tr["missed"] = float(tr.get("missed", 0.0)) + dt
        for cand in sorted(candidates, key=lambda c: -float(c.get("strength", 0.0))):
            best = None; bestd = 1e9
            for j, tr in enumerate(self.occ_tracks):
                if j in matched or int(tr["floor"]) != int(cand["floor"]):
                    continue
                d = math.hypot(float(tr["x"]) - float(cand["x"]), float(tr["y"]) - float(cand["y"]))
                if d < bestd:
                    bestd = d; best = j
            gate = 4.5 + 5.0 * dt
            if best is not None and bestd <= gate:
                tr = self.occ_tracks[best]; matched.add(best)
                ix = float(cand["x"]) - float(tr["x"])
                iy = float(cand["y"]) - float(tr["y"])
                a = 0.45; b = 0.12
                tr["x"] = float(tr["x"]) + a * ix
                tr["y"] = float(tr["y"]) + a * iy
                tr["vx"] = max(-6.0, min(6.0, float(tr["vx"]) + b * ix / max(dt, 1e-3)))
                tr["vy"] = max(-6.0, min(6.0, float(tr["vy"]) + b * iy / max(dt, 1e-3)))
                tr["strength"] = 0.5 * float(tr["strength"]) + 0.5 * float(cand.get("strength", 0.0))
                tr["z"] = float(cand.get("z", tr.get("z", 0.0)))
                tr["floor"] = int(cand["floor"])
                tr["missed"] = 0.0
            else:
                if len(self.occ_tracks) < int(o.get("max_peaks", 8)) + 4:
                    self.occ_tracks.append({"floor": int(cand["floor"]), "x": float(cand["x"]),
                                            "y": float(cand["y"]), "vx": 0.0, "vy": 0.0,
                                            "z": float(cand.get("z", 0.0)),
                                            "strength": float(cand.get("strength", 0.0)), "missed": 0.0})
                    matched.add(len(self.occ_tracks) - 1)
        for j, tr in enumerate(self.occ_tracks):
            if j not in matched:
                tr["strength"] = float(tr["strength"]) * 0.82
        self.occ_tracks = [tr for tr in self.occ_tracks if float(tr.get("missed", 0.0)) <= 0.8]
        self.occ_tracks.sort(key=lambda tr: -float(tr["strength"]))
        self.occ_tracks = self.occ_tracks[:int(o.get("max_peaks", 8)) + 4]
        self.last_heat_t = t

    def reset(self) -> None:
        self.buf.clear()
        self.last_epoch = -1.0
        self.pres_ema = None
        self.floor_ema = {}
        self.act_ema = {}
        self.smooth = None
        self.smooth_floor = None
        self.trail.clear()
        self.last_present_t = 0.0
        self.last_out = None
        self.occ_tracks = []
        self.heat_ema = None
        self.heat_anchor = None
        self.last_heat_t = 0.0
        self.last_conf_t = 0.0

    def push(self, cframe: dict[str, Any]) -> bool:
        t = float(cframe.get("t") or 0.0)
        if t <= 0.0:
            return False
        if t < self.last_epoch - 5.0:
            self.buf.clear()
            self.last_epoch = -1.0
        if t <= self.last_epoch:
            return False
        self.last_epoch = t
        self.buf.append(cframe)
        return True

    def _stale_out(self, reason: str, t0: float) -> dict[str, Any]:
        heads = (self.bundle or {}).get("heads", {})
        out = {"model_ready": True, "present": None, "reason": reason, "stale": True,
               "trail": list(self.trail), "peaks": [], "heatmaps": None,
               "location_confidence": None, "location_tol_ft": None, "location_note": None,
               "heads": sorted(k for k, v in heads.items() if v),
               "inference_ms": round((time.perf_counter() - t0) * 1000, 2)}
        return out

    def predict(self) -> dict[str, Any]:
        b = self.bundle
        if not b:
            return {"model_ready": False}
        if not self.buf:
            return {"model_ready": True, "present": None, "reason": "no live frames yet"}
        t0 = time.perf_counter()
        t_end = self.last_epoch
        now = time.time()
        age = 0.0 if self.ignore_clock else max(0.0, now - t_end)
        if age > 5.0:
            self.pres_ema = None
            self.floor_ema = {}
            self.act_ema = {}
            self.smooth = None
            self.occ_tracks = []
            self.heat_ema = None
            self.heat_anchor = None
            self.last_heat_t = 0.0
            if now - self.last_present_t > 2.0:
                self.trail.clear()
        while self.buf and self.buf[0]["t"] < t_end - 8.0:
            self.buf.popleft()
        window = [cf for cf in self.buf if cf["t"] >= t_end - WINDOW_S]
        if age > 2.0 or len(window) < MIN_WINDOW_FRAMES:
            return self._stale_out("stale" if age > 2.0 else "warming up", t0)
        try:
            x = window_features(window, self.pairs, self.cal)
        except Exception as exc:
            return {"model_ready": True, "error": "features: " + str(exc)}
        X = x.reshape(1, -1)
        heads = b.get("heads", {})
        out: dict[str, Any] = {
            "model_ready": True,
            "heads": sorted(k for k, v in heads.items() if v),
            "stale": False,
            "window_frames": len(window),
            "n_links_valid": int(round(float(x[1]) * len(self.pairs))) if self.pairs else 0,
        }
        dm = b.get("dist")
        dist = None
        ood_d = None
        if dm:
            try:
                dist = float(dist_score(dm, X)[0])
                ood_d = float(ood_score(dm, X)[0])
                out["dist"] = round(dist, 3)
            except Exception:
                dist = None
                ood_d = None
        present = True
        conf = None
        ph = heads.get("presence")
        if ph:
            mm = ph["model"]
            classes = list(ph.get("classes") or mm.classes_)
            proba = mm.predict_proba(X)[0]
            p1 = float(proba[classes.index(1)]) if 1 in classes else 0.0
            self.pres_ema = p1 if self.pres_ema is None else self.pres_ema + 0.35 * (p1 - self.pres_ema)
            present = self.pres_ema >= 0.5
            conf = self.pres_ema if present else (1.0 - self.pres_ema)
            out["presence_source"] = "classifier"
            out["presence_prob"] = round(p1, 3)
        elif dm and dm.get("empty_threshold") is not None:
            present = dist is not None and dist > float(dm["empty_threshold"])
            out["presence_source"] = "empty_baseline_distance"
        else:
            out["presence_source"] = "assumed_present"
        out["present"] = bool(present)
        out["confidence"] = round(float(conf), 3) if conf is not None else None
        if not present:
            if now - self.last_present_t > 2.0:
                self.smooth = None
                self.smooth_floor = None
                self.floor_ema = {}
                self.act_ema = {}
                self.trail.clear()
                self.occ_tracks = []
                self.heat_ema = None
                self.last_heat_t = 0.0
            out.update({"floor": None, "floor_probs": None, "x": None, "y": None, "z": None,
                        "activity": None, "activity_confidence": None, "identity": None,
                        "identity_confidence": None, "species": None, "is_unknown": False,
                        "peaks": [], "heatmaps": None, "trail": list(self.trail),
                        "inference_ms": round((time.perf_counter() - t0) * 1000, 2)})
            self.last_out = out
            return out
        self.last_present_t = now

        floor = None
        floor_probs = None
        fh = heads.get("floor")
        if fh:
            mm = fh["model"]
            proba = mm.predict_proba(X)[0]
            classes = [int(c) for c in (fh.get("classes") or mm.classes_)]
            for c, p in zip(classes, proba):
                p = float(p)
                self.floor_ema[c] = p if c not in self.floor_ema else self.floor_ema[c] + 0.30 * (p - self.floor_ema[c])
            floor_probs = {str(c): round(float(self.floor_ema[c]), 3) for c in classes}
            floor = int(max(self.floor_ema, key=lambda c: self.floor_ema[c]))
        elif len(b.get("occupied_floors", []) or []) == 1:
            floor = int(b["occupied_floors"][0])
            floor_probs = {str(floor): 1.0}
        elif b.get("occupied_floors"):
            floor = int(b["occupied_floors"][0])

        px = py = None
        lh = heads.get("location")
        if lh:
            try:
                px = float(lh["x"].predict(X)[0])
                py = float(lh["y"].predict(X)[0])
                out["raw_x"] = round(px, 2)
                out["raw_y"] = round(py, 2)
            except Exception:
                px = py = None

        activity = None
        act_conf = None
        ah = heads.get("activity")
        if ah:
            mm = ah["model"]
            proba = mm.predict_proba(X)[0]
            classes = [str(c) for c in (ah.get("classes") or mm.classes_)]
            for c, p in zip(classes, proba):
                p = float(p)
                self.act_ema[c] = p if c not in self.act_ema else self.act_ema[c] + 0.35 * (p - self.act_ema[c])
            best = max(self.act_ema, key=lambda c: self.act_ema[c])
            activity = best
            act_conf = round(float(self.act_ema[best]), 3)
        elif b.get("single_activity"):
            out["activity_note"] = "posture model not trained"

        identity = None
        id_conf = None
        species = None
        is_unknown = False
        ood = False
        ih = heads.get("identity")
        thr = float(b.get("unknown_threshold", 0.55))
        if ih:
            mm = ih["model"]
            proba = mm.predict_proba(X)[0]
            k = int(np.argmax(proba))
            iclasses = [str(c) for c in (ih.get("classes") or mm.classes_)]
            cand = iclasses[k]
            id_conf = float(proba[k])
            if dm and dm.get("ood_threshold") is not None and ood_d is not None:
                ood = ood_d > float(dm["ood_threshold"])
            if id_conf < thr or ood:
                identity = "Unknown"
                is_unknown = True
            else:
                identity = cand
            species = subject_info(identity)["species"] if not is_unknown else None
            out["identity_candidate"] = cand
            out["identity_ood"] = bool(ood)
        out["unknown_threshold"] = thr

        if floor is not None and int(floor) not in self.fdefs:
            floor = None
        if px is not None and floor is None:
            floor = min(self.fdefs) if self.fdefs else 1
        fd = self.fdefs.get(int(floor), {"width_ft": self.house_w, "depth_ft": self.house_d, "z_base": 0.0}) if floor is not None else None
        pz = None
        if px is not None and fd is not None:
            px = max(0.0, min(float(fd["width_ft"]), px))
            py = max(0.0, min(float(fd["depth_ft"]), py))
            pz = float(fd["z_base"]) + default_z_offset(identity if identity and not is_unknown else "Person", activity or "standing")
        loc_conf_pre: float | None = None
        loc_tol_pre: float | None = None
        dot_thr_pre = 0.55
        lh_conf = (heads.get("location") or {}).get("confidence")
        if px is not None and floor is not None and isinstance(lh_conf, dict):
            try:
                fconf = max(self.floor_ema.values()) if self.floor_ema else (
                    max(floor_probs.values()) if floor_probs else 0.0)
                feat = []
                for fname in (lh_conf.get("features") or []):
                    if fname == "floor_conf":
                        val = float(fconf)
                    elif fname == "px":
                        val = float(px)
                    elif fname == "py":
                        val = float(py)
                    elif fname == "dist_empty":
                        val = float(dist) if dist is not None else 0.0
                    elif str(fname).startswith("is_floor_"):
                        try:
                            flid = int(str(fname).split("_")[-1])
                        except Exception:
                            flid = -1
                        val = 1.0 if int(floor) == flid else 0.0
                    else:
                        val = 0.0
                    feat.append(val)
                fn = ((np.asarray(feat, dtype=np.float64) - np.asarray(lh_conf.get("mean", []), dtype=np.float64))
                      / np.maximum(np.asarray(lh_conf.get("std", []), dtype=np.float64), 1e-6))
                zc = float(np.dot(np.asarray(lh_conf.get("coef", []), dtype=np.float64), fn)
                           + float(lh_conf.get("intercept", 0.0)))
                loc_conf_pre = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, zc))))
                loc_tol_pre = float(lh_conf.get("tol_ft", 8.0))
                dot_thr_pre = float(lh_conf.get("dot_threshold", 0.55))
            except Exception:
                loc_conf_pre = None
        elif px is not None:
            loc_conf_pre = 1.0
        show_dot_reg = bool(px is not None and fd is not None and (loc_conf_pre is None or loc_conf_pre >= dot_thr_pre))
        location_note: str | None = None
        if show_dot_reg:
            if (self.smooth is None or floor != self.smooth_floor
                    or math.hypot(px - self.smooth["x"], py - self.smooth["y"]) > 12.0):
                self.smooth = {"x": px, "y": py, "z": pz}
            else:
                a = 0.30
                self.smooth = {"x": a * px + (1 - a) * self.smooth["x"],
                               "y": a * py + (1 - a) * self.smooth["y"],
                               "z": a * pz + (1 - a) * self.smooth["z"]}
            self.smooth_floor = floor
            sx = max(0.0, min(float(fd["width_ft"]), self.smooth["x"]))
            sy = max(0.0, min(float(fd["depth_ft"]), self.smooth["y"]))
            sz = self.smooth["z"]
            if not self.trail or self.trail[-1].get("t") != self.last_epoch:
                self.trail.append({"t": self.last_epoch, "floor": int(floor), "x": round(sx, 2),
                                   "y": round(sy, 2), "z": round(sz, 2)})
            out.update({"x": round(sx, 2), "y": round(sy, 2), "z": round(sz, 2)})
            self.last_conf_t = now
        else:
            self.smooth = None
            self.smooth_floor = None
            out.update({"x": None, "y": None, "z": None})
            if self.trail and self.trail[-1].get("t") == self.last_epoch:
                self.trail.pop()
            if now - self.last_conf_t > 2.0:
                self.trail.clear()
            location_note = "heat only - spot confidence below 55%"

        peaks: list[dict[str, Any]] = []
        heatmaps: dict[str, Any] | None = None
        location_conf: float | None = loc_conf_pre if show_dot_reg else None
        location_source: str | None = "location_regressor" if show_dot_reg else None
        floor_source: str | None = "floor_classifier" if show_dot_reg else None
        location_tol_ft: float | None = loc_tol_pre if show_dot_reg else None
        if self.compute_heat and self.occ is not None:
            try:
                disp, cands, top = self._occupancy_heat(x, float(dist) if dist is not None else 0.0)
                if disp is not None:
                    if self.heat_ema is None:
                        self.heat_ema = {fid: arr.copy() for fid, arr in disp.items()}
                    else:
                        for fid, arr in disp.items():
                            prev = self.heat_ema.get(fid)
                            self.heat_ema[fid] = arr.copy() if prev is None else (0.45 * arr + 0.55 * prev)
                    heatmaps = {}
                    for fid in sorted(self.fdefs.keys()):
                        arr = self.heat_ema.get(fid)
                        if arr is None:
                            arr = np.zeros((HEAT_ROWS, HEAT_COLS), dtype=np.float64)
                        arr = np.clip(arr, 0.0, 1.0)
                        heatmaps[str(fid)] = {"width": HEAT_COLS, "height": HEAT_ROWS,
                                              "peak": round(float(arr.max()), 3),
                                              "values": [round(float(v), 3) for v in arr.reshape(-1)]}
                self._update_tracks(cands or [], t_end)
                dot_thr = float(self.occ.get("dot_threshold", 0.55))
                occ_peaks: list[dict[str, Any]] = []
                for tr in self.occ_tracks:
                    if float(tr["strength"]) >= dot_thr:
                        fd_t = self.fdefs.get(int(tr["floor"]), {})
                        xlim = float(fd_t.get("width_ft", self.house_w))
                        ylim = float(fd_t.get("depth_ft", self.house_d))
                        occ_peaks.append({"floor": int(tr["floor"]),
                                          "x": round(max(0.0, min(xlim, float(tr["x"]))), 2),
                                          "y": round(max(0.0, min(ylim, float(tr["y"]))), 2),
                                          "z": round(float(tr["z"]), 2),
                                          "strength": round(min(1.0, float(tr["strength"])), 3)})
                occ_peaks.sort(key=lambda p: -p["strength"])
                occ_peaks = occ_peaks[:int(self.occ.get("max_peaks", 8))]
                if show_dot_reg:
                    rx = out.get("x"); ry = out.get("y")
                    peaks = [p for p in occ_peaks
                             if not (rx is not None and p["floor"] == floor and ry is not None
                                     and math.hypot(p["x"] - rx, p["y"] - ry) < 3.0)]
                    location_conf = loc_conf_pre
                    location_source = "location_regressor"
                    floor_source = "floor_classifier"
                    location_tol_ft = loc_tol_pre
                    self.last_conf_t = now
                elif occ_peaks:
                    tp = occ_peaks[0]
                    floor = int(tp["floor"]); px = float(tp["x"]); py = float(tp["y"]); pz = float(tp["z"])
                    location_conf = float(tp["strength"])
                    location_source = "occupancy_knn"
                    floor_source = "occupancy_knn"
                    oc = self.occ.get("confidence") if isinstance(self.occ.get("confidence"), dict) else {}
                    location_tol_ft = float(oc.get("tol_ft", 6.0)) if oc else None
                    self.smooth = {"x": px, "y": py, "z": pz}
                    self.smooth_floor = floor
                    if self.trail and self.trail[-1].get("t") == self.last_epoch:
                        self.trail.pop()
                    self.trail.append({"t": self.last_epoch, "floor": floor, "x": round(px, 2),
                                       "y": round(py, 2), "z": round(pz, 2)})
                    self.last_conf_t = now
                    peaks = occ_peaks[1:]
                    out.update({"x": round(px, 2), "y": round(py, 2), "z": round(pz, 2)})
                    location_note = None
                else:
                    peaks = []
                    if not show_dot_reg:
                        location_conf = None
                        location_source = None
                        out.update({"x": None, "y": None, "z": None})
                        location_note = "heat only - no spot >=55% confidence"
                        if self.trail and self.trail[-1].get("t") == self.last_epoch:
                            self.trail.pop()
                        if now - self.last_conf_t > 2.0:
                            self.trail.clear()
                    else:
                        location_note = None
            except Exception:
                peaks = []
                heatmaps = None
                if not show_dot_reg:
                    location_conf = None
                    location_source = None

        out.update({
            "floor": int(floor) if floor is not None else None,
            "floor_probs": floor_probs,
            "floor_source": floor_source,
            "activity": activity,
            "activity_confidence": act_conf,
            "identity": identity,
            "identity_confidence": round(id_conf, 3) if id_conf is not None else None,
            "species": species,
            "is_unknown": is_unknown,
            "trail": list(self.trail),
            "peaks": peaks,
            "heatmaps": heatmaps,
            "location_confidence": round(location_conf, 3) if location_conf is not None else None,
            "location_source": location_source,
            "location_tol_ft": round(location_tol_ft, 2) if location_tol_ft is not None else None,
            "location_note": location_note,
            "inference_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        self.last_out = out
        return out
