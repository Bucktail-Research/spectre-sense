# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Geometry-aware learned tomography for Spectre-Sense (v4 prototype).

Maps calibrated per-link perturbation descriptors through floorplan-derived
Fresnel/ray geometry kernels to a continuous occupancy grid. The model never
uses node-pair IDs as features, so changing the node combination changes the
geometry basis rather than requiring a different model.

First learned-RTI stage: a per-cell Ridge decoder over geometry-weighted link
perturbations. Fast, deterministic, and compatible with the existing
numpy/scipy/sklearn environment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import Ridge

import csi_features as cf
from geometry import FloorplanGeometry, WAVELENGTH_FT

MODEL_TYPE = "geometry_tomography_ridge_v1"


def grid_centers(house_w: float, house_d: float, cols: int, rows: int):
    xs = (np.arange(cols) + 0.5) * (house_w / cols)
    ys = (np.arange(rows) + 0.5) * (house_d / rows)
    return xs, ys


def target_heatmaps(positions_per_frame: list[list[dict[str, Any]]],
                    floor_ids: list[int], cols: int, rows: int,
                    house_w: float, house_d: float,
                    sigma_ft: float = 3.0) -> dict[int, np.ndarray]:
    """Per-floor Gaussian occupancy targets, shape (N, rows*cols)."""
    xs, ys = grid_centers(house_w, house_d, cols, rows)
    gx, gy = np.meshgrid(xs, ys)
    n = len(positions_per_frame)
    out = {fid: np.zeros((n, rows * cols), dtype=np.float32) for fid in floor_ids}
    for i, plist in enumerate(positions_per_frame):
        for p in plist:
            fid = int(p["floor"])
            if fid not in out:
                continue
            d2 = ((gx - float(p["x_ft"])) ** 2 + (gy - float(p["y_ft"])) ** 2).reshape(-1)
            g = np.exp(-d2 / (2.0 * sigma_ft * sigma_ft)).astype(np.float32)
            out[fid][i] = np.maximum(out[fid][i], g)
    return out


class LearnedTomographyModel:
    """Per-cell Ridge decoder over Fresnel + ray-weighted link descriptors."""

    def __init__(self, basis: dict[str, Any], floor_ids: list[int] | None = None,
                 alpha: float = 10.0, descriptor_names: list[str] | None = None) -> None:
        self.basis = basis
        self.pairs = list(basis["pair_ids"])
        self.floor_ids = [int(f) for f in (floor_ids or basis["floor_ids"])]
        self.cols = int(basis["cols"])
        self.rows = int(basis["rows"])
        self.house_w = float(basis["house_w"])
        self.house_d = float(basis["house_d"])
        self.alpha = float(alpha)
        self.descriptor_names = list(descriptor_names or cf.LINK_ACTIVITY_NAMES)
        self.coefs: dict[int, np.ndarray] = {}
        self.intercepts: dict[int, np.ndarray] = {}

    def n_features(self) -> int:
        return 4 * len(self.descriptor_names)

    def features_one(self, P: np.ndarray, fid: int) -> np.ndarray:
        """P (L,K) -> (C, 4K) geometry-weighted cell features."""
        Gf = np.asarray(self.basis["fresnel"][fid], dtype=np.float64)
        Gr = np.asarray(self.basis["ray"][fid], dtype=np.float64)
        P = np.asarray(P, dtype=np.float64)
        P2 = P * P
        return np.concatenate([
            Gf.T @ P, Gr.T @ P,
            (Gf * Gf).T @ P2, (Gr * Gr).T @ P2,
        ], axis=1)

    def _aggregate(self, P: np.ndarray, fid: int) -> tuple[np.ndarray, ...]:
        """Vectorized geometry aggregation: (N,L,K) -> four (N,C,K) arrays."""
        P = np.asarray(P, dtype=np.float32)
        Gf = np.asarray(self.basis["fresnel"][fid], dtype=np.float32)
        Gr = np.asarray(self.basis["ray"][fid], dtype=np.float32)
        N, L, K = P.shape
        C = Gf.shape[1]
        Pmat = P.transpose(1, 0, 2).reshape(L, N * K)
        P2 = P * P
        P2mat = P2.transpose(1, 0, 2).reshape(L, N * K)

        def _mm(G: np.ndarray, mat: np.ndarray) -> np.ndarray:
            return (G.T @ mat).reshape(C, N, K).transpose(1, 0, 2)

        return (_mm(Gf, Pmat), _mm(Gr, Pmat),
                _mm(Gf * Gf, P2mat), _mm(Gr * Gr, P2mat))

    def fit(self, P: np.ndarray, Y: dict[int, np.ndarray],
            sample_weight: np.ndarray | None = None,
            verbose: bool = False) -> "LearnedTomographyModel":
        """Fit per-cell Ridge decoders. P: (N,L,K); Y[fid]: (N,C)."""
        P = np.asarray(P, dtype=np.float64)
        N, L, K = P.shape
        D = 4 * K
        if D != self.n_features():
            raise ValueError("descriptor count mismatch: %d vs %d" %
                             (K, len(self.descriptor_names)))
        for fid in self.floor_ids:
            C = int(self.basis["fresnel"][fid].shape[1])
            if fid not in Y or Y[fid].shape != (N, C):
                raise ValueError("target shape mismatch for floor %s: expected %s" %
                                 (fid, (N, C)))
            Xf, Xr, Xf2, Xr2 = self._aggregate(P, fid)
            coefs = np.zeros((C, D), dtype=np.float32)
            ints = np.zeros(C, dtype=np.float32)
            yf = np.asarray(Y[fid], dtype=np.float64)
            for ci in range(C):
                X = np.concatenate([
                    Xf[:, ci, :], Xr[:, ci, :], Xf2[:, ci, :], Xr2[:, ci, :],
                ], axis=1).astype(np.float64)
                m = Ridge(alpha=self.alpha, fit_intercept=True)
                if sample_weight is not None:
                    m.fit(X, yf[:, ci], sample_weight=sample_weight)
                else:
                    m.fit(X, yf[:, ci])
                coefs[ci] = m.coef_.astype(np.float32)
                ints[ci] = float(m.intercept_)
            self.coefs[fid] = coefs
            self.intercepts[fid] = ints
            if verbose:
                print("fitted floor", fid, "cells", C, "features", D, flush=True)
        return self

    def predict(self, P: np.ndarray, floor_id: int | None = None) -> dict[int, np.ndarray]:
        """Predict heatmaps; P: (L,K) or (N,L,K). Returns {fid: (N,rows,cols)}."""
        P = np.asarray(P, dtype=np.float32)
        single = P.ndim == 2
        if single:
            P = P[None, :, :]
        out: dict[int, np.ndarray] = {}
        fids = [int(floor_id)] if floor_id is not None else self.floor_ids
        for fid in fids:
            if fid not in self.coefs:
                continue
            N_all = P.shape[0]
            scores_all = np.zeros((N_all, self.rows * self.cols), dtype=np.float64)
            coefs = self.coefs[fid].astype(np.float64)
            ints = self.intercepts[fid].astype(np.float64)
            K = len(self.descriptor_names)
            for start in range(0, N_all, 256):
                chunk = P[start:start + 256]
                Xf, Xr, Xf2, Xr2 = self._aggregate(chunk, fid)
                # (N,C,K) x (C,K) -> (N,C)
                sc = (np.einsum("nck,ck->nc", Xf, coefs[:, :K]) +
                      np.einsum("nck,ck->nc", Xr, coefs[:, K:2 * K]) +
                      np.einsum("nck,ck->nc", Xf2, coefs[:, 2 * K:3 * K]) +
                      np.einsum("nck,ck->nc", Xr2, coefs[:, 3 * K:]) +
                      ints[None, :])
                scores_all[start:start + 256] = sc
            out[fid] = np.maximum(scores_all, 0.0).reshape(N_all, self.rows, self.cols)
        if single:
            return {fid: arr[0] for fid, arr in out.items()}
        return out

    def predict_smoothed(self, P: np.ndarray, sigma: float = 1.0) -> dict[int, np.ndarray]:
        raw = self.predict(P)
        try:
            from scipy.ndimage import gaussian_filter
        except Exception:
            return raw
        out = {}
        for fid, arr in raw.items():
            if arr.ndim == 2:
                out[fid] = gaussian_filter(arr, sigma=sigma, mode="nearest")
            else:
                out[fid] = np.stack([gaussian_filter(a, sigma=sigma, mode="nearest")
                                     for a in arr])
        return out


    @staticmethod
    def occupancy_score(heats: dict[int, np.ndarray]) -> float:
        """Frame-level geometry occupancy score: strongest smoothed heat peak."""
        vals = [float(np.max(a)) for a in heats.values() if np.asarray(a).size]
        return max(vals) if vals else 0.0


    def to_bundle(self, calibration: dict[str, Any] | None = None,
                  meta: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "model_type": MODEL_TYPE,
            "alpha": self.alpha,
            "pairs": self.pairs,
            "pair_ids": [list(p) for p in self.pairs],
            "floor_ids": list(self.floor_ids),
            "cols": self.cols, "rows": self.rows,
            "house_w": self.house_w, "house_d": self.house_d,
            "descriptor_names": list(self.descriptor_names),
            "wavelength_ft": WAVELENGTH_FT,
            "basis_fresnel": {int(f): np.asarray(self.basis["fresnel"][f], dtype=np.float32)
                              for f in self.floor_ids},
            "basis_ray": {int(f): np.asarray(self.basis["ray"][f], dtype=np.float32)
                          for f in self.floor_ids},
            "coefs": {int(f): self.coefs[f].astype(np.float32) for f in self.floor_ids},
            "intercepts": {int(f): self.intercepts[f].astype(np.float32)
                           for f in self.floor_ids},
            "calibration": calibration,
            "meta": meta or {},
        }

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> "LearnedTomographyModel":
        basis = {
            "pair_ids": [tuple(p) for p in bundle["pair_ids"]],
            "pairs": bundle["pairs"],
            "floor_ids": bundle["floor_ids"],
            "cols": bundle["cols"], "rows": bundle["rows"],
            "house_w": bundle["house_w"], "house_d": bundle["house_d"],
            "fresnel": {int(k): np.asarray(v) for k, v in bundle["basis_fresnel"].items()},
            "ray": {int(k): np.asarray(v) for k, v in bundle["basis_ray"].items()},
        }
        m = cls(basis, floor_ids=bundle["floor_ids"],
                alpha=float(bundle.get("alpha", 10.0)),
                descriptor_names=bundle.get("descriptor_names"))
        m.coefs = {int(k): np.asarray(v, dtype=np.float32)
                   for k, v in bundle["coefs"].items()}
        m.intercepts = {int(k): np.asarray(v, dtype=np.float32)
                        for k, v in bundle["intercepts"].items()}
        return m

    def save(self, path: str | Path, calibration: dict[str, Any] | None = None,
             meta: dict[str, Any] | None = None) -> None:
        joblib.dump(self.to_bundle(calibration=calibration, meta=meta), str(path))

    @classmethod
    def load(cls, path: str | Path) -> "LearnedTomographyModel":
        return cls.from_bundle(joblib.load(str(path)))


def presence_probability(score: float, threshold: float, scale: float) -> float:
    """Calibrated smooth presence probability around the learned threshold."""
    x = (float(score) - float(threshold)) / max(float(scale), 1e-4)
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def occupancy_peaks_from_heatmaps(heats: dict[int, np.ndarray],
                                  floor_defs: dict[int, dict[str, Any]],
                                  cols: int, rows: int,
                                  house_w: float, house_d: float,
                                  calibration: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Extract spatially separated occupancy peaks from geometry heatmaps."""
    cal = calibration or {}
    max_peaks = int(cal.get("max_peaks", 6))
    min_dist = float(cal.get("min_peak_distance_ft", 4.5))
    peak_fraction = float(cal.get("peak_fraction", 0.35))
    peak_scale = float(cal.get("peak_scale", 0.0) or 0.0)
    abs_thr = float(cal.get("secondary_peak_threshold", 0.0) or 0.0)
    cell_w = house_w / max(1, cols)
    cell_h = house_d / max(1, rows)
    global_max = max([float(np.max(a)) for a in heats.values() if np.asarray(a).size] or [0.0])
    if global_max <= 0.0:
        return []
    thr = max(abs_thr, global_max * peak_fraction)
    cands: list[dict[str, Any]] = []
    for fid, arr in heats.items():
        H = np.asarray(arr, dtype=np.float64)
        if H.ndim != 2:
            continue
        hh, ww = H.shape
        for gy in range(hh):
            for gx in range(ww):
                v = float(H[gy, gx])
                if v < thr or v <= 0.0:
                    continue
                y0, y1 = max(0, gy - 1), min(hh, gy + 2)
                x0, x1 = max(0, gx - 1), min(ww, gx + 2)
                if v < float(H[y0:y1, x0:x1].max()) - 1e-12:
                    continue
                ys, xs = np.mgrid[y0:y1, x0:x1]
                ww2 = np.maximum(H[y0:y1, x0:x1], 0.0)
                sw = float(ww2.sum())
                cx = float((xs * ww2).sum() / sw) if sw > 0 else gx
                cy = float((ys * ww2).sum() / sw) if sw > 0 else gy
                fd = floor_defs.get(int(fid), {})
                z = float(fd.get("slice_z", fd.get("z_base", 0.0) + 3.5))
                cands.append({
                    "floor": int(fid),
                    "x": round((cx + 0.5) * cell_w, 2),
                    "y": round((cy + 0.5) * cell_h, 2),
                    "z": round(z, 2),
                    "score": round(v, 4),
                    "strength": round(min(1.0, v / peak_scale) if peak_scale > 0 else v / max(global_max, 1e-9), 3),
                })
    cands.sort(key=lambda c: -c["score"])
    kept: list[dict[str, Any]] = []
    for c in cands:
        if any(k["floor"] == c["floor"] and
               math.hypot(k["x"] - c["x"], k["y"] - c["y"]) < min_dist
               for k in kept):
            continue
        kept.append(c)
        if len(kept) >= max_peaks:
            break
    return kept


def _selftest(floorplan_path: str = str(Path(__file__).resolve().parent / "floorplan.json")) -> int:
    fp = json.loads(Path(floorplan_path).read_text(encoding="utf-8"))
    g = FloorplanGeometry(fp)
    pairs = cf.canonical_link_pairs(fp)
    basis = g.geometry_basis(pairs, floor_ids=[2, 3], cols=10, rows=7, use_ray=True)
    rng = np.random.default_rng(7)
    L = len(pairs)
    K = len(cf.LINK_ACTIVITY_NAMES)
    N = 80
    P = rng.normal(0.0, 1.0, size=(N, L, K)).astype(np.float32)
    m = LearnedTomographyModel(basis, floor_ids=[2, 3], alpha=1.0)
    Y = {fid: np.zeros((N, 7 * 10), dtype=np.float32) for fid in [2, 3]}
    for i in range(N):
        for fid in [2, 3]:
            true_c = (i * 3 + fid) % (7 * 10)
            X = m.features_one(P[i], fid)
            Y[fid][i, true_c] = float(np.tanh(X[true_c, :K].sum() * 0.1))
    m.fit(P, Y, verbose=False)
    pred = m.predict(P)
    assert pred[2].shape == (N, 7, 10) and np.isfinite(pred[2]).all()
    print("geo_model selftest ok", {f: pred[f].shape for f in pred})
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest())


