#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""
spectre-sense-train.py - trainer for the CSI mesh (feature version 3).

Usage:
  spectre-sense-train                       # train on real sessions -> models/latest.joblib
  spectre-sense-train --sessions FILE --out DIR

Heads (each trains only if enough labeled data exists):
  presence   empty vs occupied (LightGBM + calibrated empty-baseline distance)
  floor      Floor of primary entity (LightGBM multiclass)
  location   x,y of single entity (LightGBM regressors; per session-grouped CV)
  activity   standing/sitting/laying_down/walking (single-entity only)
  identity   who is it (solo sessions) + Unknown via confidence/OOD
  occupancy  3-floor grid blobs (Ridge on standardized features, gated by CV)

Only single-entity frames train presence/floor/location/activity/identity.
Empty sessions produce the per-link calibration used by both training and live inference.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE.parent / "viewer"),
           str(Path.home() / ".local" / "share" / "spectre-sense" / "viewer"),
           str(Path.home() / ".local" / "bin"),
           str(_HERE)):
    if _p not in sys.path and Path(_p).is_dir():
        sys.path.insert(0, _p)
import spectre_paths as sp  # noqa: E402

BASE = sp.base_dir()
VIEWER_DIR = sp.viewer_dir()

import numpy as np  # noqa: E402

try:
    import joblib  # noqa: E402
    import lightgbm as lgb  # noqa: E402
    from sklearn.decomposition import PCA  # noqa: E402
    from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
    from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error  # noqa: E402
    from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402
except ImportError as exc:  # pragma: no cover
    print("Missing ML dependency: " + str(exc) + ". Run with " + str(BASE / "venv/bin/python"), flush=True)
    sys.exit(2)

import csi_features as cf  # noqa: E402
import dataset_epoch as epoch_util  # noqa: E402
import floorplan_schema as fps  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()


def log(msg: str) -> None:
    print("[" + format(time.time() - T0, "6.1f") + "s] " + msg, flush=True)


def progress(pct: int, msg: str) -> None:
    print("PROGRESS " + str(int(pct)) + " " + msg, flush=True)


# ------------------------------------------------------------------ data ----
def load_sessions(path: Path) -> tuple[list[dict[str, Any]], int]:
    by_sid: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    skipped = 0
    if not path.exists():
        return [], 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = rec.get("session_id")
            if not sid or "selftest" in str(sid).lower():
                continue
            if sid not in by_sid:
                by_sid[sid] = []
                order.append(sid)
            by_sid[sid].append(rec)
    out = []
    for sid in order:
        frames = sorted(by_sid[sid], key=lambda r: (r.get("frame_idx", 0), r.get("updated_epoch", 0.0)))
        # protocol 3 only: every frame must have at least one v3 link with amp
        has_v3 = any(
            isinstance(ld, dict) and "amp" in ld
            for r in frames for ld in (r.get("links") or {}).values()
        )
        if not has_v3:
            skipped += 1
            continue
        out.append({"session_id": sid, "frames": frames, "label": frames[0].get("label") or {}})
    return out, skipped


def grouped_splits(groups: np.ndarray, max_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    uniq = np.unique(groups)
    n = len(uniq)
    if n < 2:
        return []
    k = min(max_splits, n)
    if k == n:
        return list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def session_weights(groups: np.ndarray) -> np.ndarray:
    cnt = Counter(groups.tolist())
    w = np.array([1.0 / max(1, cnt[g]) for g in groups], dtype=np.float64)
    if w.sum() > 0:
        w *= len(w) / w.sum()
    return w


def lgb_clf(n_classes: int, n_rows: int) -> Any:
    small = n_rows < 800
    kw = dict(
        n_estimators=140 if not small else 90,
        learning_rate=0.05,
        num_leaves=15 if not small else 7,
        min_child_samples=8 if small else 20,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.40,
        reg_lambda=5.0, n_jobs=-1, verbose=-1, random_state=42,
    )
    # Let LightGBM pick binary vs multiclass from the training fold labels; forcing
    # objective=multiclass fails when a CV fold happens to contain only 2 classes.
    return lgb.LGBMClassifier(**kw)


def lgb_reg(n_rows: int) -> Any:
    small = n_rows < 800
    return lgb.LGBMRegressor(
        n_estimators=180 if not small else 110, learning_rate=0.05,
        num_leaves=15 if not small else 7, min_child_samples=8 if small else 20,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.40,
        reg_lambda=5.0, n_jobs=-1, verbose=-1, random_state=42,
    )


def encode_labels(y: np.ndarray) -> tuple[np.ndarray, list[Any]]:
    classes = list(np.unique(y))
    idx = {v: i for i, v in enumerate(classes)}
    codes = np.array([idx[v] for v in y], dtype=int)
    return codes, [c.item() if hasattr(c, "item") else c for c in classes]


def fit_clf(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[Any, list[Any]]:
    codes, classes = encode_labels(y)
    m = lgb_clf(len(classes), len(X))
    m.fit(X, codes, sample_weight=session_weights(groups))
    return m, classes


def cv_classify(X: np.ndarray, y: np.ndarray, groups: np.ndarray, name: str) -> dict[str, Any]:
    splits = grouped_splits(groups)
    res: dict[str, Any] = {"cv": "none", "accuracy": None}
    if not splits:
        res["note"] = "needs at least 2 sessions to validate"
        return res
    codes, classes = encode_labels(y)
    sw = session_weights(groups)
    preds = np.full(len(y), -1, dtype=int)
    covered = np.zeros(len(y), dtype=bool)
    folds = 0
    for tr, te in splits:
        if len(np.unique(codes[tr])) < 2:
            continue
        m = lgb_clf(len(classes), len(tr))
        m.fit(X[tr], codes[tr], sample_weight=sw[tr])
        preds[te] = m.predict(X[te])
        covered[te] = True
        folds += 1
    if folds == 0 or not covered.any():
        res["note"] = "could not validate (each training fold had a single class)"
        return res
    yt = codes[covered]
    yp = preds[covered]
    res["cv"] = "grouped by session (" + str(folds) + " folds)"
    res["accuracy"] = round(float(accuracy_score(yt, yp)), 4)
    res["validated_frames"] = int(covered.sum())
    try:
        labels = list(range(len(classes)))
        cm = confusion_matrix(yt, yp, labels=labels)
        res["confusion"] = {"labels": [str(v) for v in classes], "matrix": cm.astype(int).tolist()}
    except Exception:
        pass
    return res


def cv_regression(X: np.ndarray, yx: np.ndarray, yy: np.ndarray, yfloor: np.ndarray,
                  groups: np.ndarray, d_empty: np.ndarray | None = None) -> dict[str, Any]:
    splits = grouped_splits(groups)
    res: dict[str, Any] = {"cv": "none", "position_mae_ft": None}
    if not splits:
        res["cv"] = "none (needs >= 2 occupied sessions to validate)"
        return res
    sw = session_weights(groups)
    px = np.full(len(yx), np.nan)
    py = np.full(len(yy), np.nan)
    pf = np.full(len(yx), -1, dtype=int)
    pc = np.zeros(len(yx), dtype=float)
    folds = 0
    for tr, te in splits:
        mx = lgb_reg(len(tr)); mx.fit(X[tr], yx[tr], sample_weight=sw[tr])
        my = lgb_reg(len(tr)); my.fit(X[tr], yy[tr], sample_weight=sw[tr])
        px[te] = mx.predict(X[te])
        py[te] = my.predict(X[te])
        try:
            mf, fclasses = fit_clf(X[tr], yfloor[tr], groups[tr])
            proba = mf.predict_proba(X[te])
            cls = np.asarray(fclasses)
            pf[te] = cls[np.argmax(proba, axis=1)].astype(int)
            pc[te] = proba.max(axis=1)
        except Exception:
            pf[te] = -1
            pc[te] = 0.0
        folds += 1
    ok = ~np.isnan(px)
    err_xy = np.sqrt((px[ok] - yx[ok]) ** 2 + (py[ok] - yy[ok]) ** 2)
    err_fl = np.where(pf[ok] != yfloor[ok], 99.0, err_xy)
    res["position_mae_ft"] = round(float(np.mean(err_xy)), 2)
    res["position_median_err_ft"] = round(float(np.median(err_xy)), 2)
    res["position_p90_err_ft"] = round(float(np.percentile(err_xy, 90)), 2)
    res["position_floor_aware_median_err_ft"] = round(float(np.median(err_fl)), 2)
    res["position_floor_aware_p8_ft"] = round(float(np.mean(err_fl <= 8.0)), 3)
    res["position_cv"] = "grouped by session (" + str(folds) + " folds)"
    res["position_validated_frames"] = int(ok.sum())
    res["z_mae_ft"] = None
    # Calibrated confidence for the continuous location head: P(floor-aware error <= 8 ft).
    if int(ok.sum()) >= 20:
        TOL = 8.0
        DOT = 0.55
        TARGET = 0.62
        y = (err_fl <= TOL).astype(int)
        pxo = px[ok]; pyo = py[ok]; pfo = pf[ok]; pco = pc[ok]
        deo = np.asarray(d_empty, dtype=float)[ok] if (d_empty is not None and len(d_empty) == len(yx)) else np.zeros(len(yx))
        flocks = sorted({int(v) for v in yfloor[ok].tolist()})
        cols = [pco, pxo, pyo] + [(pfo == fl).astype(float) for fl in flocks] + [deo]
        F = np.column_stack(cols)
        names = ["floor_conf", "px", "py"] + ["is_floor_" + str(fl) for fl in flocks] + ["dist_empty"]
        groups_ok = groups[ok]
        sw_ok = session_weights(groups_ok)
        if sw_ok.sum() > 0:
            sw_ok = sw_ok / sw_ok.sum()
        fmean = F.mean(axis=0)
        fstd = F.std(axis=0) + 1e-6
        Fz = (F - fmean) / fstd
        probs = np.full(len(y), float(np.average(y, weights=sw_ok)))
        for tr, te in grouped_splits(groups_ok):
            if len(set(y[tr].tolist())) < 2:
                probs[te] = float(np.average(y[tr], weights=sw_ok[tr]))
                continue
            lr_cv = LogisticRegression(max_iter=1000).fit(Fz[tr], y[tr], sample_weight=sw_ok[tr])
            probs[te] = lr_cv.predict_proba(Fz[te])[:, 1]
        def _wprec(mask: np.ndarray) -> float:
            den = float(sw_ok[mask].sum())
            return float((sw_ok[mask] * y[mask]).sum() / den) if den > 0 else 0.0
        def _sig(z: float) -> float:
            return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
        def _logit(p: float) -> float:
            p = max(1e-6, min(1.0 - 1e-6, p))
            return math.log(p / (1.0 - p))
        t0 = None
        levels = sorted(set(float(v) for v in np.round(probs, 4)))
        for target, min_frac in ((TARGET, 0.05), (DOT, 0.01)):
            for t in levels:
                m = probs >= t
                if not m.any():
                    continue
                if _wprec(m) >= target and float(sw_ok[m].sum()) >= min_frac:
                    t0 = float(t)
                    break
            if t0 is not None:
                break
        delta = 0.0
        if t0 is None:
            delta = -20.0
            t0 = 1.0
        else:
            delta = _logit(DOT) - _logit(t0)
        adj = np.asarray([_sig(_logit(float(p)) + delta) for p in probs])
        m55 = adj >= DOT
        res["location_confidence_tol_ft"] = TOL
        res["location_cv_p8"] = round(float(np.average(y, weights=sw_ok)), 3)
        res["location_dot55_fraction"] = round(float(sw_ok[m55].sum()), 3)
        if m55.any():
            res["location_dot55_precision"] = round(_wprec(m55), 3)
        if len(set(y.tolist())) >= 2:
            lr = LogisticRegression(max_iter=1000).fit(Fz, y, sample_weight=sw_ok)
            res["confidence"] = {
                "features": names,
                "floor_flags": flocks,
                "mean": np.round(fmean, 5).tolist(),
                "std": np.round(fstd, 5).tolist(),
                "coef": np.round(lr.coef_[0], 5).tolist(),
                "intercept": round(float(lr.intercept_[0]) + delta, 5),
                "tol_ft": TOL,
                "dot_threshold": DOT,
                "target_precision": TARGET,
                "calibration_cutoff": round(float(t0), 4),
                "reliability_shift": round(float(delta), 4),
            }
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the CSI mesh local model (feature v3)")
    ap.add_argument("--sessions", default=str(BASE / "training" / "sessions.jsonl"))
    ap.add_argument("--out", default=str(BASE / "models"))
    ap.add_argument("--floorplan", default=str(VIEWER_DIR / "floorplan.json"))
    ap.add_argument("--unknown-threshold", type=float, default=None,
                    help="identity confidence below this is labeled Unknown (default 0.55)")
    args = ap.parse_args()

    sessions_path = Path(args.sessions)
    out_dir = Path(args.out)
    fp = json.loads(Path(args.floorplan).read_text(encoding="utf-8"))
    fdefs = cf.floor_defs(fp)
    dim = fp.get("dimensions", {}) or {}
    house_w = float(dim.get("width_ft", 40.0))
    house_d = float(dim.get("depth_ft", 26.0))
    pairs = cf.canonical_link_pairs(fp)
    layout_rev = fps.floorplan_rev(fp)
    names = cf.feature_names(pairs)

    progress(2, "Loading sessions")
    sessions, skipped_legacy = load_sessions(sessions_path)
    log("Loaded " + str(len(sessions)) + " v3 sessions" + (" (skipped " + str(skipped_legacy) + " legacy)" if skipped_legacy else "") + " from " + str(sessions_path))
    ep = epoch_util.filter_sessions(sessions, current_rev=layout_rev)
    epoch_cfg = ep["config"]
    sessions = ep["sessions"]
    min_cal_links = int(epoch_cfg.get("precutoff_empty_calibration_min_links") or len(pairs))
    cal_empty_sessions, cal_empty_source = epoch_util.calibration_empty_sessions(
        ep, epoch_cfg, min_links=min_cal_links)
    log("Dataset epoch " + str(epoch_cfg.get("name")) +
        " cutoff=" + str(epoch_cfg.get("fresnel_ray_unified_at")) +
        " kept=" + str(ep["kept_count"]) + " dropped=" + str(ep["dropped_count"]) +
        " fresh_empty=" + str(len(ep["empty_sessions"])) +
        " invalid_empty=" + str(len(ep.get("invalid_empty_ids") or [])) +
        " precutoff_empty=" + str(len(ep.get("precutoff_empty_ids") or [])) +
        " layout_rev=" + str(ep.get("layout_rev")) +
        " dropped_layout=" + str(len(ep.get("dropped_layout_ids") or [])) +
        " dropped_unknown_layout=" + str(len(ep.get("dropped_unknown_layout_ids") or [])))
    if ep.get("dropped_layout_ids") or ep.get("dropped_unknown_layout_ids"):
        log("Ignoring " + str(len(ep.get("dropped_layout_ids") or [])) + " session(s) from an older floorplan layout and " +
            str(len(ep.get("dropped_unknown_layout_ids") or [])) + " legacy session(s) without a layout stamp " +
            "(current layout rev " + str(ep.get("layout_rev")) + ")")
    if ep.get("invalid_empty_ids"):
        log("Ignoring Empty House session(s) with no CSI links (nodes offline?): " +
            ", ".join(ep["invalid_empty_ids"]))
    log("Empty calibration source=" + cal_empty_source +
        " sessions=" + str([s["session_id"] for s in cal_empty_sessions]) +
        " min_links=" + str(min_cal_links))
    fresh_ids = {s["session_id"] for s in ep["sessions"]}
    fallback_empty_sessions = [s for s in cal_empty_sessions if s["session_id"] not in fresh_ids]
    if fallback_empty_sessions:
        sessions = list(sessions) + fallback_empty_sessions
        log("Using pre-cutoff full-link Empty House for empty-class calibration/presence only: " +
            ", ".join(s["session_id"] for s in fallback_empty_sessions))
    if not cal_empty_sessions:
        try:
            epoch_util.require_fresh_empty(ep, epoch_cfg)
        except RuntimeError as exc:
            log(str(exc))
            print("RESULT " + json.dumps({"ok": False, "error": str(exc)}), flush=True)
            return 1
    if not sessions:
        log("No v3 training sessions found in the current epoch. Record a fresh Empty House session and occupied sessions first.")
        print("RESULT " + json.dumps({"ok": False, "error": "no v3 sessions in epoch"}), flush=True)
        return 1

    thr = 0.55
    meta_path = out_dir / "latest_meta.json"
    if meta_path.exists():
        try:
            thr = float(json.loads(meta_path.read_text()).get("unknown_threshold", 0.55))
        except Exception:
            pass
    if args.unknown_threshold is not None:
        thr = float(args.unknown_threshold)

    progress(6, "Converting frames + calibration")
    cfs_by_sid: dict[str, list[dict[str, Any]]] = {}
    for s in sessions:
        cfs_by_sid[s["session_id"]] = [cf.cframe_from_record(r) for r in s["frames"]]

    empty_sids: list[str] = []
    empty_cframes: list[dict[str, Any]] = []
    for s in cal_empty_sessions:
        sid = s["session_id"]
        if sid not in cfs_by_sid:
            cfs_by_sid[sid] = [cf.cframe_from_record(r) for r in s["frames"]]
        empty_sids.append(sid)
        empty_cframes.extend(cfs_by_sid[sid])
    calibration = cf.build_calibration(empty_cframes, pairs)
    cal_ok = sum(1 for v in calibration["links"].values() if int(v.get("n", 0)) >= 2)
    log("Empty calibration sessions: " + str(len(empty_sids)) + " frames=" + str(len(empty_cframes)) +
        " | calibrated links: " + str(cal_ok) + "/" + str(len(pairs)) +
        " | source=" + cal_empty_source)

    progress(10, "Extracting features")
    Xs: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    for s in sessions:
        sid = s["session_id"]
        cfs = cfs_by_sid[sid]
        frames = s["frames"]
        n = len(frames)
        if n == 0:
            continue
        Xsess = cf.session_feature_matrix(cfs, pairs, calibration)
        for i, rec in enumerate(frames):
            label = rec.get("label") or s["label"]
            ents = cf.entities_of_label(label, fdefs)
            present = int(label.get("present", 1 if ents else 0) or 0)
            if present and not ents:
                present = 0
            t = cf.frame_t(i, n)
            epos = []
            for e in ents:
                p = cf.entity_pos_at(e, t, fdefs)
                epos.append({**p, "name": e["name"], "species": e["species"], "activity": e["activity"]})
            prim = None
            if epos:
                hum = [p for p in epos if p["species"] == "human"]
                prim = hum[0] if hum else epos[0]
            moving = any(isinstance(e.get("end"), dict) for e in ents)
            rows.append({"sid": sid, "present": present, "entities": epos, "primary": prim,
                         "n_entities": len(epos), "single": present == 1 and len(epos) == 1,
                         "moving": moving})
            Xs.append(Xsess[i])
    X = np.vstack(Xs)
    if X.shape[1] != len(names):
        log("Feature dimension mismatch: " + str(X.shape[1]) + " vs names " + str(len(names)))
    groups = np.array([r["sid"] for r in rows])
    present = np.array([r["present"] for r in rows], dtype=int)
    single_mask = np.array([bool(r["single"]) for r in rows], dtype=bool)
    si = np.where(single_mask)[0]
    log("Frames: " + str(len(rows)) + " | features: " + str(X.shape[1]) +
        " | empty: " + str(int((present == 0).sum())) + " | occupied: " + str(int((present == 1).sum())) +
        " | single-entity: " + str(int(len(si))))

    heads: dict[str, Any] = {}
    head_status: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    tips: list[str] = []
    single_activity: str | None = None
    if len(si) == 0:
        tips.append("No single-entity frames found: record solo sessions with only ONE labeled entity at a time for floor, location, posture, identity and calibrated single-spot confidence; multi-entity sessions only train occupancy.")

    n_empty_sessions = len(empty_sids)
    n_occ_sessions = len({r["sid"] for r in rows if r["present"] == 1})
    metrics["single_entity_frames"] = int(len(si))
    metrics["multi_entity_frames"] = int(sum(1 for r in rows if r["present"] == 1 and r["n_entities"] >= 2))
    metrics["empty_frames"] = int((present == 0).sum())
    metrics["calibrated_links"] = int(cal_ok)
    metrics["total_links"] = int(len(pairs))

    # ---------------------------------------------------------- distance
    progress(14, "Building distribution / empty baseline")
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    dist_model: dict[str, Any] = {"impute": None, "mean": mean.tolist(), "std": std.tolist()}
    if (present == 0).any():
        Xe = X[present == 0]
        dist_model["empty_mean"] = Xe.mean(axis=0).tolist()
        dist_model["empty_std"] = (Xe.std(axis=0) + 1e-3).tolist()
        dist_model["empty_n"] = int(len(Xe))
    d_all = cf.dist_score(dist_model, X)
    if (present == 0).any() and (present == 1).any():
        de = d_all[present == 0]
        do = d_all[present == 1]
        a, b = float(np.percentile(de, 90)), float(np.percentile(do, 10))
        dist_model["empty_threshold"] = round(float((a + b) / 2 if a < b else (de.mean() + do.mean()) / 2), 4)
        metrics["presence_distance_accuracy"] = round(float(np.mean((d_all > dist_model["empty_threshold"]).astype(int) == present)), 4)
        if n_empty_sessions < 2:
            tips.append("Record at least 2-3 Empty House sessions at different times to validate the presence threshold.")
    dist_model["ood_threshold"] = round(float(np.percentile(cf.ood_score(dist_model, X), 99.5) * 1.25), 4)

    # ---------------------------------------------------------- presence
    progress(20, "Presence head")
    if (present == 0).any() and (present == 1).any():
        cv = cv_classify(X, present, groups, "presence")
        m, classes = fit_clf(X, present, groups)
        heads["presence"] = {"model": m, "classes": classes}
        head_status["presence"] = "trained"
        metrics["presence_accuracy"] = cv.get("accuracy")
        metrics["presence_cv"] = cv.get("cv")
        try:
            imp = m.booster_.feature_importance(importance_type="gain")
            per_link: dict[str, float] = {}
            for i, v in enumerate(imp):
                if v <= 0 or "__" not in names[i]:
                    continue
                lk = names[i].split("__")[0] + "__" + names[i].split("__")[1]
                per_link[lk] = per_link.get(lk, 0.0) + float(v)
            tot = sum(per_link.values())
            if tot > 0:
                top_share = max(per_link.values()) / tot
                metrics["presence_top_link_share"] = round(float(top_share), 3)
                if top_share > 0.6:
                    tips.append("Presence model relies on one link (%.0f%%); record more diverse Empty House / occupied sessions across times and all nodes online." % (100 * top_share))
        except Exception:
            pass
        log("Presence head trained. CV accuracy: " + str(cv.get("accuracy")))
    else:
        head_status["presence"] = "skipped"
        if not (present == 0).any():
            tips.append("Record an Empty House session (nobody home / nobody moving) to enable presence detection.")
        if not (present == 1).any():
            tips.append("Record sessions with someone present to enable presence detection.")
        log("Presence head skipped (need both Empty House and occupied sessions).")

    # ---------------------------------------------------------- floor
    progress(30, "Floor head")
    occupied_floors = sorted({int(r["primary"]["floor"]) for r in rows
                              if r["present"] == 1 and r["primary"] is not None})
    if len(si) > 0:
        yfl = np.array([int(rows[i]["primary"]["floor"]) for i in si], dtype=int)
        uniq_floors = sorted(set(yfl.tolist()))
        if len(uniq_floors) >= 2:
            cv = cv_classify(X[si], yfl, groups[si], "floor")
            m, classes = fit_clf(X[si], yfl, groups[si])
            heads["floor"] = {"model": m, "classes": classes}
            head_status["floor"] = "trained"
            metrics["floor_accuracy"] = cv.get("accuracy")
            metrics["floor_cv"] = cv.get("cv")
            metrics["floor_confusion"] = cv.get("confusion")
            log("Floor head trained on " + str(uniq_floors) + ". CV accuracy: " + str(cv.get("accuracy")))
        else:
            head_status["floor"] = "single_floor"
            log("Floor head: only Floor " + str(uniq_floors[0]) + " recorded; predictions will assume that floor.")
    else:
        head_status["floor"] = "skipped"
    missing_floors = [f for f in sorted(fdefs) if f not in occupied_floors]
    if missing_floors:
        tips.append("Record single-entity pins on " + ", ".join("Floor " + str(f) for f in missing_floors) + " so the model learns every floor.")

    # ---------------------------------------------------------- location
    progress(42, "Location head")
    if len(si) > 0:
        yx = np.array([float(rows[i]["primary"]["x_ft"]) for i in si], dtype=float)
        yy = np.array([float(rows[i]["primary"]["y_ft"]) for i in si], dtype=float)
        cvr = cv_regression(X[si], yx, yy, yfl if len(si) == len(yfl) else np.zeros(len(si)),
                            groups[si], d_all[si])
        loc_conf = cvr.pop("confidence", None)
        metrics.update(cvr)
        sw = session_weights(groups[si])
        mx = lgb_reg(len(si)); mx.fit(X[si], yx, sample_weight=sw)
        my = lgb_reg(len(si)); my.fit(X[si], yy, sample_weight=sw)
        heads["location"] = {"x": mx, "y": my, "confidence": loc_conf}
        head_status["location"] = "trained"
        n_pos = len({(round(a, 0), round(b, 0)) for a, b in zip(yx, yy)})
        metrics["distinct_positions"] = n_pos
        n_solo_sessions = len({str(g) for g in groups[si]})
        if n_solo_sessions < 2:
            tips.append("Record pins in several different sessions so location accuracy can be validated.")
        if n_pos < 6:
            tips.append("Spread single-entity pins across more spots (every ~6-8 ft on each floor) to improve location accuracy.")
        log("Location head trained. CV position MAE: " + str(metrics.get("position_mae_ft")) + " ft" +
            " | floor-aware med=" + str(metrics.get("position_floor_aware_median_err_ft")) +
            " P8=" + str(metrics.get("position_floor_aware_p8_ft")) +
            " | dot55_frac=" + str(metrics.get("location_dot55_fraction")) +
            " dot55_prec=" + str(metrics.get("location_dot55_precision")))
    else:
        head_status["location"] = "skipped"
        tips.append("Record pinned single-entity sessions with someone standing/sitting to enable location.")

    # ---------------------------------------------------------- activity
    progress(56, "Activity head")
    acts: list[str] = []
    aidx: list[int] = []
    for i in si:
        prim = rows[int(i)]["primary"]
        a = cf.norm_activity(prim.get("activity"), "standing")
        if a == "empty":
            continue
        acts.append(a)
        aidx.append(int(i))
    acts_arr = np.array(acts, dtype=object)
    aidx_arr = np.array(aidx, dtype=int)
    uniq_acts = sorted(set(acts))
    metrics["activities_recorded"] = {a: int(sum(1 for x in acts if x == a)) for a in uniq_acts}
    if len(uniq_acts) >= 2:
        cv = cv_classify(X[aidx_arr], acts_arr, groups[aidx_arr], "activity")
        m, classes = fit_clf(X[aidx_arr], acts_arr, groups[aidx_arr])
        heads["activity"] = {"model": m, "classes": classes}
        head_status["activity"] = "trained"
        metrics["activity_accuracy"] = cv.get("accuracy")
        metrics["activity_cv"] = cv.get("cv")
        metrics["activity_confusion"] = cv.get("confusion")
        log("Activity head trained on " + str(uniq_acts) + ". CV accuracy: " + str(cv.get("accuracy")))
        missing_acts = [a for a in cf.ACTIVITIES if a not in uniq_acts]
        if missing_acts:
            tips.append("Activities not recorded yet: " + ", ".join(missing_acts) + ".")
    else:
        single_activity = uniq_acts[0] if uniq_acts else None
        head_status["activity"] = "skipped"
        if acts:
            tips.append("Record at least 2 different activities (standing, sitting, laying down, walking) at the same spots to enable posture detection.")
        else:
            tips.append("Record single-entity sessions with an activity label to enable posture detection.")
        log("Activity head skipped (need >= 2 activity classes).")

    # ---------------------------------------------------------- identity
    progress(66, "Identity head")
    id_names: list[str] = []
    id_idx: list[int] = []
    for i in si:
        nm = rows[int(i)]["primary"].get("name")
        if nm and nm not in ("Person", "Unknown"):
            id_names.append(str(nm))
            id_idx.append(int(i))
    id_arr = np.array(id_names, dtype=object)
    id_idx_arr = np.array(id_idx, dtype=int)
    uniq_ids = sorted(set(id_names))
    metrics["identities_recorded"] = {k: int(sum(1 for x in id_names if x == k)) for k in uniq_ids}
    if len(uniq_ids) >= 2:
        cv = cv_classify(X[id_idx_arr], id_arr, groups[id_idx_arr], "identity")
        m, classes = fit_clf(X[id_idx_arr], id_arr, groups[id_idx_arr])
        heads["identity"] = {"model": m, "classes": classes}
        head_status["identity"] = "trained"
        metrics["identity_accuracy"] = cv.get("accuracy")
        metrics["identity_cv"] = cv.get("cv")
        metrics["identity_confusion"] = cv.get("confusion")
        log("Identity head trained on " + str(uniq_ids) + ". CV accuracy: " + str(cv.get("accuracy")))
        missing_ids = [r["name"] for r in cf.ROSTER if r["name"] not in uniq_ids]
        if missing_ids:
            tips.append("No solo sessions yet for: " + ", ".join(missing_ids) + " (identity learns best from solo sessions).")
    else:
        head_status["identity"] = "skipped"
        tips.append("Record solo sessions for at least 2 named subjects (add your own in config/roster.json) to enable who-is-it + Unknown detection.")
        log("Identity head skipped (need >= 2 named subjects).")

    # ---------------------------------------------------------- occupancy confidence (kNN)
    progress(76, "Occupancy confidence model (kNN)")
    occ_rows = [i for i, r in enumerate(rows) if r["present"] == 1 and r["entities"]]
    head_status["occupancy"] = "skipped"
    if len(occ_rows) >= 50 and len(set(groups[occ_rows].tolist())) >= 2:
        try:
            by_sid_occ: dict[str, list[int]] = defaultdict(list)
            for i in occ_rows:
                by_sid_occ[rows[i]["sid"]].append(i)
            ref_idx: list[int] = []
            for sid, idxs in by_sid_occ.items():
                moving = any(bool(rows[i].get("moving")) for i in idxs)
                cap = 60 if moving else 25
                m_ref = min(len(idxs), cap)
                if m_ref <= 0:
                    continue
                # Even spacing across the whole route/session (never truncate walking paths).
                picks = sorted(set(int(round(x)) for x in np.linspace(0, len(idxs) - 1, m_ref)))
                ref_idx.extend(idxs[p] for p in picks)
            Xo_all = X[occ_rows]
            mu_o = Xo_all.mean(axis=0)
            sd_o = Xo_all.std(axis=0) + 1e-3
            sample_step = max(1, len(Xo_all) // 2500)
            Zo = np.clip((Xo_all[::sample_step] - mu_o) / sd_o, -10.0, 10.0)
            n_comp = int(min(32, Zo.shape[0] - 1, Zo.shape[1]))
            pca = PCA(n_components=n_comp, random_state=0).fit(Zo)
            def _proj_occ(M: np.ndarray) -> np.ndarray:
                return pca.transform(np.clip((M - mu_o) / sd_o, -10.0, 10.0))
            RP = _proj_occ(X[ref_idx])
            ref_pos_list: list[list[list[float]]] = []
            ref_nent: list[int] = []
            for i in ref_idx:
                ps = [[int(e["floor"]), round(float(e["x_ft"]), 2), round(float(e["y_ft"]), 2)]
                      for e in rows[i]["entities"]]
                ref_pos_list.append(ps)
                ref_nent.append(len(ps))
            ref_sid_arr = np.asarray([rows[i]["sid"] for i in ref_idx])
            K_OCC = 5
            TAU = 1.5
            TOL_FT = 6.0
            DOT_THR = 0.55
            def _knn_for(zp: np.ndarray, mask: np.ndarray):
                ids = np.where(mask)[0]
                if ids.size == 0:
                    return None
                d = np.sqrt(np.mean((RP[ids] - zp[None, :]) ** 2, axis=1))
                kk = min(K_OCC, len(ids))
                order = np.argsort(d)[:kk]
                dd = d[order]
                w = np.exp(-(dd - float(dd[0])) / TAU)
                wn = w / max(float(w.sum()), 1e-12)
                return ids[order], dd, wn
            def _weighted_pos(refs: np.ndarray, wn: np.ndarray):
                fl_support: dict[int, float] = {}
                for rj, wi in zip(refs, wn):
                    fls = {int(pos[0]) for pos in ref_pos_list[int(rj)]}
                    for pf in fls:
                        fl_support[pf] = fl_support.get(pf, 0.0) + float(wi)
                if not fl_support:
                    return None, 0.0
                best_fl = max(fl_support, key=fl_support.get)
                agree = float(fl_support[best_fl])
                sx = sy = sw = 0.0
                for rj, wi in zip(refs, wn):
                    for pos in ref_pos_list[int(rj)]:
                        if int(pos[0]) == best_fl:
                            sx += float(wi) * float(pos[1])
                            sy += float(wi) * float(pos[2])
                            sw += float(wi)
                if sw <= 0:
                    return None, agree
                return (int(best_fl), sx / sw, sy / sw), agree
            # Build the live occupancy model structure for exact peak-estimator calibration
            occ_base = {
                "mu": mu_o, "sd": sd_o, "pca_mean": pca.mean_, "components": pca.components_,
                "refs": RP, "ref_pos": ref_pos_list, "k": K_OCC, "tau": TAU, "sigma_ft": 2.2,
                "refine_radius_ft": 4.0, "candidate_threshold": 0.08, "dot_threshold": DOT_THR,
                "max_peaks": 8, "legacy": False, "conf": None,
            }
            _ev = cf.LivePredictor.__new__(cf.LivePredictor)
            _ev.fdefs = fdefs
            _ev.house_w = house_w
            _ev.house_d = house_d
            def _meta_features(zp: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
                ids = np.where(mask)[0]
                if ids.size == 0:
                    return 99.0, 0.0, 0.0
                d = np.sqrt(np.mean((RP[ids] - zp[None, :]) ** 2, axis=1))
                kk = min(K_OCC, len(ids))
                order = np.argsort(d)[:kk]
                dd = d[order]
                w = np.exp(-(dd - float(dd[0])) / TAU)
                wn = w / max(float(w.sum()), 1e-12)
                fs: dict[int, float] = {}
                for rj, wi in zip(ids[order], wn):
                    for pf in {int(pos[0]) for pos in ref_pos_list[int(rj)]}:
                        fs[pf] = fs.get(pf, 0.0) + float(wi)
                return float(dd[0]), (max(fs.values()) if fs else 0.0), float(wn.max())
            # LOSO evaluation using the same heat/peak/refinement estimator as live inference.
            calib_rows: list[list[Any]] = []
            sid_order = list(dict.fromkeys(ref_sid_arr.tolist()))
            for sid in sid_order:
                own = ref_sid_arr == sid
                keep = ~own
                if not keep.any():
                    continue
                keep_idx = np.where(keep)[0]
                occ_held = {**occ_base, "refs": RP[keep],
                            "ref_pos": [ref_pos_list[int(j)] for j in keep_idx]}
                _ev.occ = occ_held
                for j in np.where(own)[0]:
                    i = ref_idx[j]
                    d0, agree, conc = _meta_features(RP[j], keep)
                    try:
                        _disp, _cands, top = _ev._occupancy_heat(X[i], float(d_all[i]))
                    except Exception:
                        top = None
                    true_ps = ref_pos_list[j]
                    if top is None:
                        err = 99.0
                    else:
                        same = [math.hypot(float(top["x"]) - p[1], float(top["y"]) - p[2])
                                for p in true_ps if int(p[0]) == int(top["floor"])]
                        err = min(same) if same else 99.0
                    calib_rows.append([d0, agree, conc, float(d_all[i]),
                                       1 if err <= TOL_FT else 0, rows[i]["sid"], err])
            errs = np.asarray([r[6] for r in calib_rows], dtype=float) if calib_rows else np.zeros(0)
            # Session-equal sample weights (walking sessions have denser refs, not more real time).
            sid_counts = Counter(str(r[5]) for r in calib_rows)
            sw_cal = np.asarray([1.0 / max(1, sid_counts[str(r[5])]) for r in calib_rows], dtype=float) \
                if calib_rows else np.zeros(0)
            if sw_cal.size:
                sw_cal = sw_cal / sw_cal.sum()
            if errs.size:
                metrics["occupancy_loso_median_err_ft"] = round(float(np.median(errs)), 2)
                metrics["occupancy_loso_p90_err_ft"] = round(float(np.percentile(errs, 90)), 2)
                p6 = float(np.sum(sw_cal[errs <= TOL_FT])) if sw_cal.size else float(np.mean(errs <= TOL_FT))
                metrics["occupancy_loso_p6"] = round(p6, 3)
                metrics["occupancy_reliability"] = round(p6, 3)
            conf_model = None
            if len(calib_rows) >= 20:
                F = np.asarray([r[:4] for r in calib_rows], dtype=float)
                ycal = np.asarray([int(r[4]) for r in calib_rows], dtype=int)
                sids_cal = np.asarray([str(r[5]) for r in calib_rows])
                cmean = F.mean(axis=0)
                cstd = F.std(axis=0) + 1e-6
                Fz = (F - cmean) / cstd
                def _sig(z: float) -> float:
                    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                def _logit(p: float) -> float:
                    p = max(1e-6, min(1.0 - 1e-6, p))
                    return math.log(p / (1.0 - p))
                probs = np.full(len(ycal), float(np.average(ycal, weights=sw_cal)))
                lr_cv = None
                try:
                    uniq = list(dict.fromkeys(sids_cal.tolist()))
                    if len(uniq) >= 2 and len(set(ycal.tolist())) >= 2:
                        kf = GroupKFold(n_splits=min(5, len(uniq)))
                        for tr, te in kf.split(Fz, ycal, sids_cal):
                            if len(set(ycal[tr].tolist())) < 2:
                                probs[te] = float(np.average(ycal[tr], weights=sw_cal[tr]))
                                continue
                            lr_fold = LogisticRegression(max_iter=1000).fit(Fz[tr], ycal[tr], sample_weight=sw_cal[tr])
                            probs[te] = lr_fold.predict_proba(Fz[te])[:, 1]
                except Exception:
                    pass
                def _wprec(mask: np.ndarray) -> float:
                    den = float(sw_cal[mask].sum())
                    return float((sw_cal[mask] * ycal[mask]).sum() / den) if den > 0 else 0.0
                # Conservative operating-point mapping: ensure confidence >=55% means
                # empirical precision >=55% on held-out sessions (sessions > 0.5% weight).
                t0 = None
                for t in sorted(set(float(v) for v in np.round(probs, 4))):
                    m = probs >= t
                    if not m.any():
                        continue
                    if _wprec(m) >= DOT_THR and float(sw_cal[m].sum()) >= 0.005:
                        t0 = float(t)
                        break
                delta = 0.0
                if t0 is None:
                    delta = -20.0
                    t0 = 1.0
                else:
                    delta = _logit(DOT_THR) - _logit(t0)
                if len(set(ycal.tolist())) >= 2:
                    lr = LogisticRegression(max_iter=1000).fit(Fz, ycal, sample_weight=sw_cal)
                    adj_probs = np.asarray([_sig(_logit(float(p)) + delta) for p in probs])
                    m55 = adj_probs >= DOT_THR
                    metrics["occupancy_dot55_fraction"] = round(float(sw_cal[m55].sum()), 3)
                    if m55.any():
                        metrics["occupancy_dot55_precision"] = round(_wprec(m55), 3)
                    conf_model = {
                        "features": ["d0", "agree", "conc", "dist_empty"],
                        "mean": np.round(cmean, 5).tolist(),
                        "std": np.round(cstd, 5).tolist(),
                        "coef": np.round(lr.coef_[0], 5).tolist(),
                        "intercept": round(float(lr.intercept_[0]) + delta, 5),
                        "tol_ft": TOL_FT,
                        "dot_threshold": DOT_THR,
                        "reliability_shift": round(delta, 4),
                        "calibration_cutoff": round(t0, 4),
                    }
                else:
                    # All held-out calibration refs passed (e.g. repeated multi-entity positions).
                    # Use a conservative constant confidence instead of an unidentifiable logistic fit.
                    const_p = 0.72 if float(np.average(ycal, weights=sw_cal)) >= 0.5 else 0.25
                    conf_model = {
                        "features": ["d0", "agree", "conc", "dist_empty"],
                        "mean": np.round(cmean, 5).tolist(),
                        "std": np.round(cstd, 5).tolist(),
                        "coef": [0.0, 0.0, 0.0, 0.0],
                        "intercept": round(_logit(const_p), 5),
                        "tol_ft": TOL_FT,
                        "dot_threshold": DOT_THR,
                        "constant": True,
                    }
                    metrics["occupancy_dot55_fraction"] = 1.0 if const_p >= DOT_THR else 0.0
                    if const_p >= DOT_THR:
                        metrics["occupancy_dot55_precision"] = round(float(np.average(ycal, weights=sw_cal)), 3)
            accepted_knn = {
                "type": "knn",
                "mu": mu_o.astype(np.float32),
                "sd": sd_o.astype(np.float32),
                "pca_mean": pca.mean_.astype(np.float32),
                "pca_components": pca.components_.astype(np.float32),
                "refs": RP.astype(np.float32),
                "ref_pos": ref_pos_list,
                "ref_single": ref_nent,
                "k": K_OCC,
                "tau": TAU,
                "sigma_ft": 2.2,
                "refine_radius_ft": 4.0,
                "candidate_threshold": 0.08,
                "dot_threshold": DOT_THR,
                "max_peaks": 8,
                "confidence": conf_model,
                "heat_distance_scale": round(float(max(0.5, np.median([r[0] for r in calib_rows]) if calib_rows else 4.0)), 3),
                "floors": sorted({int(p[0]) for plist in ref_pos_list for p in plist}),
            }
            heads["occupancy"] = accepted_knn
            head_status["occupancy"] = "trained_knn"
            metrics["occupancy_refs"] = len(ref_idx)
            log("Occupancy kNN head trained: refs=" + str(len(ref_idx)) +
                " calib_frames=" + str(len(calib_rows)) +
                " LOSO median err=" + str(metrics.get("occupancy_loso_median_err_ft")) +
                " P6=" + str(metrics.get("occupancy_loso_p6")) +
                " dot55_frac=" + str(metrics.get("occupancy_dot55_fraction")) +
                " dot55_prec=" + str(metrics.get("occupancy_dot55_precision")))
            if metrics.get("occupancy_dot55_precision") is not None and float(metrics.get("occupancy_dot55_precision", 0.0)) < DOT_THR:
                tips.append("Spatial confidence is below the 55% dot threshold for most matches; repeat sessions at fixed spots and add more Walking routes/Empty baselines.")
        except Exception as exc:
            log("Occupancy kNN failed: " + str(exc))
            head_status["occupancy"] = "failed"
    else:
        head_status["occupancy"] = "skipped"
        tips.append("Record more occupied sessions (including multi-entity) to enable the occupancy confidence map.")

    if n_empty_sessions == 0:
        tips.append("Record an Empty House session (2-3 min) to build per-link calibration; without it presence and distance features are uncalibrated.")
    elif cal_ok < len(pairs):
        tips.append("Calibration missing for " + str(len(pairs) - cal_ok) + " of " + str(len(pairs)) + " links; record an Empty House session with every node online.")

    # ---------------------------------------------------------- save
    progress(94, "Saving model")
    if not heads:
        log("Nothing could be trained yet.")
        print("RESULT " + json.dumps({"ok": False, "error": "not enough labeled data", "tips": tips}), flush=True)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": 3,
        "feature_version": cf.FEATURE_VERSION,
        "trained_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "links": [list(p) for p in pairs],
        "floorplan_rev": layout_rev,
        "feature_names": names,
        "window": cf.WINDOW,
        "window_s": cf.WINDOW_S,
        "num_bins": cf.NUM_BINS,
        "model_bins": cf.MODEL_BINS,
        "calibration": calibration,
        "heads": heads,
        "dist": dist_model,
        "floor_defs": {str(k): v for k, v in fdefs.items()},
        "house_w": house_w,
        "house_d": house_d,
        "occupied_floors": occupied_floors,
        "single_activity": single_activity,
        "unknown_threshold": thr,
        "roster": cf.ROSTER,
        "dataset_epoch": {
            "name": epoch_cfg.get("name"),
            "cutoff_iso": epoch_cfg.get("fresnel_ray_unified_at"),
            "cutoff_epoch": epoch_cfg.get("cutoff_epoch"),
            "kept_sessions": ep["kept_count"],
            "dropped_sessions": ep["dropped_count"],
            "fresh_empty_session_ids": ep["empty_ids"],
            "calibration_empty_source": cal_empty_source,
            "calibration_empty_session_ids": [s["session_id"] for s in cal_empty_sessions],
            "fallback_empty_session_ids": [s["session_id"] for s in fallback_empty_sessions],
            "invalid_empty_session_ids": ep.get("invalid_empty_ids") or [],
            "layout_rev": ep.get("layout_rev"),
            "dropped_layout_ids": ep.get("dropped_layout_ids") or [],
            "dropped_unknown_layout_ids": ep.get("dropped_unknown_layout_ids") or [],
        },
    }
    tmp = out_dir / "latest.joblib.tmp"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, out_dir / "latest.joblib")

    meta = {
        "trained_at": bundle["trained_at"],
        "feature_version": cf.FEATURE_VERSION,
        "floorplan_rev": layout_rev,
        "sessions_path": str(sessions_path),
        "sessions": len(sessions),
        "legacy_sessions_skipped": skipped_legacy,
        "empty_sessions": n_empty_sessions,
        "occupied_sessions": n_occ_sessions,
        "frames": len(rows),
        "features": int(X.shape[1]),
        "links": len(pairs),
        "window": cf.WINDOW,
        "window_s": cf.WINDOW_S,
        "heads": head_status,
        "active_heads": sorted(heads.keys()),
        "metrics": metrics,
        "unknown_threshold": thr,
        "tips": tips,
        "train_seconds": round(time.time() - T0, 2),
        "sessions_by_label": {
            "empty": n_empty_sessions,
            "occupied": n_occ_sessions,
        },
        "dataset_epoch": {
            "name": epoch_cfg.get("name"),
            "cutoff_iso": epoch_cfg.get("fresnel_ray_unified_at"),
            "cutoff_epoch": epoch_cfg.get("cutoff_epoch"),
            "kept_sessions": ep["kept_count"],
            "dropped_sessions": ep["dropped_count"],
            "fresh_empty_session_ids": ep["empty_ids"],
            "calibration_empty_source": cal_empty_source,
            "calibration_empty_session_ids": [s["session_id"] for s in cal_empty_sessions],
            "fallback_empty_session_ids": [s["session_id"] for s in fallback_empty_sessions],
            "invalid_empty_session_ids": ep.get("invalid_empty_ids") or [],
            "layout_rev": ep.get("layout_rev"),
            "dropped_layout_ids": ep.get("dropped_layout_ids") or [],
            "dropped_unknown_layout_ids": ep.get("dropped_unknown_layout_ids") or [],
        },
    }
    tmpm = out_dir / "latest_meta.json.tmp"
    tmpm.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmpm, meta_path)
    progress(100, "Done")
    log("Saved " + str(out_dir / "latest.joblib") + " | active heads: " + ", ".join(sorted(heads.keys())))
    for t in tips:
        log("Tip: " + t)
    print("RESULT " + json.dumps({"ok": True, "active_heads": sorted(heads.keys()), "metrics": metrics}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
