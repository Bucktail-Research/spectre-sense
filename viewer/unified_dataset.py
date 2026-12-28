# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Unified v4 feature dataset builder + per-session cache.

Produces compact arrays for the PyTorch/CV unified model:
  X: (N, L, 40)  per-link calibrated CSI/temporal features (from csi_features)
  present, single, floor_idx, xy_norm, xy_mask
  occupancy: (N, F*rows*cols) Gaussian occupancy targets on floor_ids
  primary_floor/x/y: for spatial holdout grouping

Cache files live under training/cache/unified_v1/ and are keyed by session
content, floorplan pairs, feature dimensions, and calibration digest.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

import csi_features as cf
import geo_model as gm


def load_raw_sessions(path: str | Path) -> list[dict[str, Any]]:
    groups: "OrderedDict[str, list[dict[str, Any]]]" = OrderedDict()
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict) or rec.get("session_id") is None:
                continue
            sid = str(rec["session_id"])
            groups.setdefault(sid, []).append(rec)
    out = []
    for sid, frames in groups.items():
        frames.sort(key=lambda r: (int(r.get("frame_idx", 0) or 0),
                                   float(r.get("updated_epoch", 0.0) or 0.0)))
        out.append({"session_id": sid, "frames": frames,
                    "label": frames[-1].get("label") or {}})
    return out


def calibration_digest(calibration: dict[str, Any]) -> str:
    try:
        raw = json.dumps(calibration, sort_keys=True, separators=(",", ":"))
    except Exception:
        raw = repr(sorted((calibration or {}).get("links", {}).keys()))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def geometry_basis_flat(floorplan: dict[str, Any], pairs: list[tuple[str, str]],
                        floor_ids: list[int], cols: int, rows: int,
                        use_ray: bool = True) -> np.ndarray:
    from geometry import FloorplanGeometry
    g = FloorplanGeometry(floorplan)
    basis = g.geometry_basis(pairs, floor_ids=floor_ids, cols=cols, rows=rows,
                             use_ray=use_ray)
    key = "ray" if use_ray else "fresnel"
    return np.concatenate([basis[key][int(fid)] for fid in floor_ids], axis=1).astype(np.float32)


def _cache_path(cache_dir: Path, sid: str, key: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in sid)
    return cache_dir / (safe + "__" + key + ".npz")



def build_session_arrays(session: dict[str, Any],
                         pairs: list[tuple[str, str]],
                         fdefs: dict[int, dict[str, float]],
                         calibration: dict[str, Any],
                         floor_ids: list[int],
                         cols: int, rows: int,
                         house_w: float, house_d: float,
                         cache_dir: str | Path | None = None,
                         sigma_ft: float = 3.0,
                         force: bool = False) -> dict[str, Any]:
    """Extract/cache one session's unified per-frame arrays."""
    sid = str(session["session_id"])
    frames = session["frames"]
    L = len(pairs)
    cache_key = None
    cp = None
    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        key_src = {
            "sid": sid, "n": len(frames),
            "first": frames[0].get("updated_epoch") if frames else None,
            "last": frames[-1].get("updated_epoch") if frames else None,
            "pairs": [list(p) for p in pairs],
            "floor_ids": floor_ids, "cols": cols, "rows": rows,
            "dims": [house_w, house_d], "feature_major": 3,
            "model_bins": cf.MODEL_BINS,
            "cal": calibration_digest(calibration),
        }
        cache_key = hashlib.sha1(json.dumps(key_src, sort_keys=True).encode()).hexdigest()[:16]
        cp = _cache_path(cache_root, sid, cache_key)
        if cp.exists() and not force:
            z = np.load(cp, allow_pickle=False)
            return {k: z[k] for k in z.files}
    N = len(frames)
    cframes = []
    for rec in frames:
        c = cf.cframe_from_record(rec)
        cframes.append(c if c is not None else {"t": 0.0, "links": {}})
    Xfull = cf.session_feature_matrix(cframes, pairs, calibration)
    per = Xfull[:, 2:].reshape(N, L, cf.PER_LINK).astype(np.float32)
    per = np.clip(np.nan_to_num(per, nan=0.0, posinf=30.0, neginf=-30.0), -30.0, 30.0)

    present = np.zeros(N, dtype=np.float32)
    single = np.zeros(N, dtype=bool)
    floor_idx = np.full(N, -1, dtype=np.int16)
    xy_norm = np.zeros((N, 2), dtype=np.float32)
    xy_mask = np.zeros(N, dtype=bool)
    primary_floor = np.full(N, -1, dtype=np.int16)
    primary_x = np.full(N, np.nan, dtype=np.float32)
    primary_y = np.full(N, np.nan, dtype=np.float32)
    positions: list[list[dict[str, Any]]] = []
    fl_to_idx = {int(f): i for i, f in enumerate(floor_ids)}
    for i, rec in enumerate(frames):
        label = rec.get("label") or session.get("label") or {}
        ents = cf.entities_of_label(label, fdefs)
        pres = int(label.get("present", 1 if ents else 0) or 0)
        if pres and not ents:
            pres = 0
        present[i] = float(pres)
        t = cf.frame_t(i, N)
        epos = []
        for e in ents:
            p = cf.entity_pos_at(e, t, fdefs)
            epos.append({**p, "name": e["name"], "species": e["species"],
                         "activity": e["activity"]})
        positions.append(epos)
        prim = None
        if epos:
            hum = [p for p in epos if p["species"] == "human"]
            prim = hum[0] if hum else epos[0]
            primary_floor[i] = int(prim["floor"])
            primary_x[i] = float(prim["x_ft"])
            primary_y[i] = float(prim["y_ft"])
        if pres == 1 and len(epos) == 1 and prim is not None:
            single[i] = True
            fid = int(prim["floor"])
            if fid in fl_to_idx:
                floor_idx[i] = fl_to_idx[fid]
                xy_norm[i, 0] = 2.0 * float(prim["x_ft"]) / max(house_w, 1e-6) - 1.0
                xy_norm[i, 1] = 2.0 * float(prim["y_ft"]) / max(house_d, 1e-6) - 1.0
                xy_mask[i] = True
    ymap = gm.target_heatmaps(positions, floor_ids, cols, rows, house_w, house_d,
                              sigma_ft=sigma_ft)
    occ = np.concatenate([ymap[int(fid)] for fid in floor_ids], axis=1).astype(np.float32)
    out = {
        "X": per, "present": present, "single": single,
        "floor_idx": floor_idx, "xy_norm": xy_norm, "xy_mask": xy_mask,
        "primary_floor": primary_floor, "primary_x": primary_x, "primary_y": primary_y,
        "occupancy": occ,
        "t": np.asarray([float(c.get("t") or 0.0) for c in cframes], dtype=np.float64),
    }
    if cp is not None:
        tmp = cp.with_suffix(".npz.tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **out)
        tmp.replace(cp)
    return out

