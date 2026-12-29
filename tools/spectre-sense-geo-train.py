#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Train geometry-aware learned tomography (v4 prototype) for Spectre-Sense.

Uses:
  * live sessions.jsonl (fresh recordings; empty + occupied)
  * one or more empty-baseline JSONL files (archived Empty House frames)
  * floorplan geometry + Fresnel zones + approximate image-source ray tracing
  * per-link calibrated perturbation descriptors from csi_features

Saves models/geo_latest.joblib + geo_latest_meta.json. This is independent of
the legacy v3 model bundle so it can be evaluated before replacing live heads.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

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
FLOORPLAN = sp.floorplan_path()

import csi_features as cf  # noqa: E402
import dataset_epoch as de  # noqa: E402
import floorplan_schema as fps  # noqa: E402
from geometry import FloorplanGeometry  # noqa: E402
import geo_model as gm  # noqa: E402


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_session_groups(path: Path) -> list[dict[str, Any]]:
    """Group raw JSONL frames by session_id, preserving order."""
    if not path.exists():
        return []
    groups: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or "session_id" not in rec:
                continue
            sid = str(rec["session_id"])
            if sid not in groups:
                groups[sid] = []
                order.append(sid)
            groups[sid].append(rec)
    out = []
    for sid in order:
        frames = groups[sid]
        frames.sort(key=lambda r: int(r.get("frame_idx", 0)))
        out.append({"session_id": sid, "frames": frames,
                    "label": frames[-1].get("label") or {}})
    return out


def load_empty_baseline(paths: list[Path]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for p in paths:
        if not p or not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                c = cf.cframe_from_record(rec)
                if c is not None:
                    frames.append(c)
        log("Loaded empty baseline " + str(p) + " frames=" + str(len(frames)))
    return frames


def build_positions(frames: list[dict[str, Any]], fdefs: dict[int, dict[str, float]]):
    n = len(frames)
    positions: list[list[dict[str, Any]]] = []
    rows: list[dict[str, Any]] = []
    for i, rec in enumerate(frames):
        label = rec.get("label") or {}
        ents = cf.entities_of_label(label, fdefs)
        t = cf.frame_t(i, n)
        epos: list[dict[str, Any]] = []
        for e in ents:
            p = cf.entity_pos_at(e, t, fdefs)
            epos.append({**p, "name": e["name"], "species": e["species"],
                         "activity": e["activity"]})
        present = int(label.get("present", 1 if epos else 0) or 0)
        if present and not epos:
            present = 0
        primary = None
        if epos:
            hum = [p for p in epos if p["species"] == "human"]
            primary = hum[0] if hum else epos[0]
        positions.append(epos)
        rows.append({"present": present, "entities": epos, "primary": primary,
                     "sid": rec.get("session_id")})
    return positions, rows


def extract_descriptors(cframes: list[dict[str, Any]], pairs, calibration):
    """Slide a 1-second window and compute per-link descriptors for each frame."""
    n = len(cframes)
    ts = np.asarray([float(c.get("t") or 0.0) for c in cframes], dtype=np.float64)
    out = np.zeros((n, len(pairs), len(cf.LINK_ACTIVITY_NAMES)), dtype=np.float32)
    j0 = 0
    for i in range(n):
        while j0 < i and ts[j0] < ts[i] - cf.WINDOW_S:
            j0 += 1
        out[i] = cf.window_link_descriptors(cframes[j0:i + 1], pairs, calibration)
    return out


def predict_position(heat: np.ndarray, fid: int, basis: dict[str, Any]) -> dict[str, Any] | None:
    H = np.asarray(heat, dtype=np.float64)
    if not np.isfinite(H).all() or H.size == 0:
        return None
    peak = float(H.max())
    if peak <= 1e-6:
        return None
    rows, cols = H.shape
    idx = np.unravel_index(int(np.argmax(H)), H.shape)
    thr = peak * 0.5
    mask = H >= thr
    ys, xs = np.nonzero(mask)
    w = H[mask]
    sw = float(w.sum())
    if sw <= 0:
        return None
    cw = float(basis["cell_w"])
    ch = float(basis["cell_h"])
    return {
        "floor": int(fid),
        "x": float((xs * cw + 0.5 * cw).dot(w) / sw),
        "y": float((ys * ch + 0.5 * ch).dot(w) / sw),
        "peak": peak,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train geometry-aware learned tomography (v4 prototype)")
    ap.add_argument("--sessions", default=str(BASE / "training" / "sessions.jsonl"))
    ap.add_argument("--empty-baseline", action="append", default=[])
    ap.add_argument("--baseline-policy", choices=["current", "merge", "old"], default=None,
                    help="current=epoch Empty House only (default); merge=current + explicit/default old; old=old baseline files")
    ap.add_argument("--floorplan", default=str(FLOORPLAN))
    ap.add_argument("--out", default=str(BASE / "models"))
    ap.add_argument("--floors", default="2,3")
    ap.add_argument("--cols", type=int, default=20, help="output grid columns (2 ft cells at 20)")
    ap.add_argument("--rows", type=int, default=13, help="output grid rows (2 ft cells at 13)")
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--sigma-ft", type=float, default=3.0)
    ap.add_argument("--max-frames", type=int, default=5000)
    ap.add_argument("--eval-frames", type=int, default=1500)
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    fp = json.loads(Path(args.floorplan).read_text(encoding="utf-8"))
    fdefs = cf.floor_defs(fp)
    dim = fp.get("dimensions", {}) or {}
    house_w = float(dim.get("width_ft", 40.0))
    house_d = float(dim.get("depth_ft", 26.0))
    floor_ids = [int(x) for x in str(args.floors).split(",") if x.strip()]
    pairs = cf.canonical_link_pairs(fp)
    layout_rev = fps.floorplan_rev(fp)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    log("Loading sessions from " + args.sessions)
    sessions = load_session_groups(Path(args.sessions))
    if not sessions:
        log("No sessions found in " + args.sessions + ". Record Empty House + occupied sessions first.")
        print("RESULT " + json.dumps({"ok": False, "error": "no sessions"}), flush=True)
        return 1
    log("Loaded " + str(len(sessions)) + " sessions")
    ep = de.filter_sessions(sessions, current_rev=layout_rev)
    epoch_cfg = ep["config"]
    sessions = ep["sessions"]
    min_cal_links = int(epoch_cfg.get("precutoff_empty_calibration_min_links") or len(pairs))
    cal_empty_sessions, cal_empty_source = de.calibration_empty_sessions(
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
        log("Using pre-cutoff full-link Empty House for empty calibration/threshold only: " +
            ", ".join(s["session_id"] for s in fallback_empty_sessions))
    if not cal_empty_sessions:
        try:
            de.require_fresh_empty(ep, epoch_cfg)
        except RuntimeError as exc:
            log(str(exc))
            print("RESULT " + json.dumps({"ok": False, "error": str(exc)}), flush=True)
            return 1
    if not sessions:
        log("No sessions in current epoch.")
        print("RESULT " + json.dumps({"ok": False, "error": "no sessions in epoch"}), flush=True)
        return 1

    policy = args.baseline_policy or str(epoch_cfg.get("baseline_policy", "current"))
    default_bl = BASE / "training" / "baselines" / "empty_v3_20261222.jsonl"
    explicit = [Path(p) for p in args.empty_baseline]
    baseline_paths: list[Path] = []
    if policy in ("merge", "old"):
        if default_bl.exists():
            baseline_paths.append(default_bl)
        baseline_paths.extend(explicit)
    elif explicit:
        baseline_paths.extend(explicit)
    empty_cframes = load_empty_baseline(baseline_paths) if baseline_paths else []
    for s in cal_empty_sessions:
        for rec in s["frames"]:
            c = cf.cframe_from_record(rec)
            if c is not None:
                empty_cframes.append(c)
    if not empty_cframes:
        log("No Empty House frames in current epoch/baseline; cannot calibrate.")
        print("RESULT " + json.dumps({"ok": False, "error": "no epoch empty frames"}), flush=True)
        return 1
    log("Baseline policy=" + policy + " baseline_files=" + str([str(p) for p in baseline_paths]) +
        " calibration_empty_source=" + cal_empty_source +
        " calibration_empty_sessions=" + str([s["session_id"] for s in cal_empty_sessions]))
    calibration = cf.build_calibration(empty_cframes, pairs)
    cal_ok = sum(1 for v in calibration["links"].values() if int(v.get("n", 0)) >= 2)
    log("Empty calibration frames=" + str(len(empty_cframes)) +
        " calibrated_links=" + str(cal_ok) + "/" + str(len(pairs)))
    if cal_ok < len(pairs):
        log("NOTE: " + str(len(pairs) - cal_ok) +
            " links lack baseline entries (old empty session has 36; heltec-4 links need fresh Empty House).")

    all_P: list[np.ndarray] = []
    all_positions: list[list[dict[str, Any]]] = []
    all_rows: list[dict[str, Any]] = []
    all_sids: list[str] = []
    for s in sessions:
        sid = s["session_id"]
        cframes = []
        for rec in s["frames"]:
            c = cf.cframe_from_record(rec)
            cframes.append(c if c is not None else {"t": 0.0, "links": {}})
        positions, rows = build_positions(s["frames"], fdefs)
        desc = extract_descriptors(cframes, pairs, calibration)
        for r in rows:
            r["sid"] = sid
        all_P.append(desc)
        all_positions.extend(positions)
        all_rows.extend(rows)
        all_sids.extend([sid] * len(rows))
        log("  " + sid + " frames=" + str(len(rows)) +
            " present=" + str(sum(1 for r in rows if r["present"] == 1)))
    P = np.concatenate(all_P, axis=0).astype(np.float32)
    N = P.shape[0]
    log("Total frames=" + str(N) + " descriptors shape=" + str(P.shape))



    # Evenly subsample frames for practical training time, preserving order.
    def _limit_indices(n: int, cap: int) -> np.ndarray:
        if cap <= 0 or n <= cap:
            return np.arange(n)
        return np.unique(np.linspace(0, n - 1, cap).astype(int))

    keep = _limit_indices(N, args.max_frames)
    if keep.size != N:
        P = P[keep]
        all_positions = [all_positions[i] for i in keep]
        all_rows = [all_rows[i] for i in keep]
        all_sids = [all_sids[i] for i in keep]
        N = P.shape[0]
        log("Subsampled to " + str(N) + " frames")
    log("Building occupancy targets floors=" + str(floor_ids) +
        " grid=" + str(args.cols) + "x" + str(args.rows))
    Y = gm.target_heatmaps(all_positions, floor_ids, args.cols, args.rows,
                           house_w, house_d, sigma_ft=args.sigma_ft)
    log("Building floorplan geometry basis (Fresnel + ray approximations)...")
    geo = FloorplanGeometry(fp)
    basis = geo.geometry_basis(pairs, floor_ids=floor_ids, cols=args.cols,
                               rows=args.rows, use_ray=True)
    log("Geometry basis ready: " + str(len(pairs)) + " pairs, " +
        str(sum(int((basis["fresnel"][f].max(axis=1) > 0).sum()) for f in floor_ids)) +
        " active link-floor memberships")

    counts = Counter(all_sids)
    sw = np.asarray([1.0 / max(1, counts[s]) for s in all_sids], dtype=np.float64)
    sw = sw / max(sw.mean(), 1e-9)

    # Spatial holdout by 4-ft position bins (tests interpolation to unseen spots).
    spots: list[tuple[int, int, int] | None] = []
    for r in all_rows:
        p = r.get("primary")
        if p and int(p["floor"]) in floor_ids:
            spots.append((int(p["floor"]), int(round(p["x_ft"] / 4.0)),
                          int(round(p["y_ft"] / 4.0))))
        else:
            spots.append(None)
    unique_spots = sorted({s for s in spots if s is not None})
    hold_spots = set(unique_spots[::5]) if len(unique_spots) >= 5 else set()
    eval_metrics: dict[str, Any] = {"available": False}
    if not args.no_eval and hold_spots:
        test_idx = [i for i, s in enumerate(spots) if s in hold_spots]
        train_idx = [i for i, s in enumerate(spots) if s not in hold_spots]
        if test_idx and train_idx:
            # Position scoring is only well-defined for single-entity frames:
            # primary human vs a multi-entity heat centroid is not a position metric.
            eval_idx = [i for i in test_idx if len(all_rows[i].get("entities") or []) == 1]
            multi_test_excluded = len(test_idx) - len(eval_idx)
            single_only = bool(eval_idx)
            if not eval_idx:
                eval_idx = test_idx
            if len(eval_idx) > args.eval_frames:
                eval_idx = eval_idx[::max(1, len(eval_idx) // args.eval_frames)]
            if len(train_idx) > args.eval_frames:
                train_idx = train_idx[::max(1, len(train_idx) // args.eval_frames)]
            log("Spatial holdout eval: spots=" + str(len(hold_spots)) +
                " train_frames=" + str(len(train_idx)) + " test_frames=" + str(len(eval_idx)) +
                " single_only=" + str(single_only) +
                " multi_excluded=" + str(multi_test_excluded))
            me = gm.LearnedTomographyModel(basis, floor_ids=floor_ids, alpha=args.alpha)
            me.fit(P[train_idx],
                   {fid: Y[fid][train_idx] for fid in floor_ids},
                   sample_weight=sw[train_idx], verbose=False)
            preds = me.predict_smoothed(P[eval_idx], sigma=1.0)
            errs: list[float] = []
            floor_ok = 0
            floor_n = 0
            for j, i in enumerate(eval_idx):
                tp = all_rows[i].get("primary")
                if not tp or int(tp["floor"]) not in floor_ids:
                    continue
                best = None
                for fid, heat in preds.items():
                    pos = predict_position(heat[j], fid, basis)
                    if pos and (best is None or pos["peak"] > best["peak"]):
                        best = pos
                if best is None:
                    errs.append(99.0)
                    floor_n += 1
                    continue
                floor_n += 1
                if best["floor"] == int(tp["floor"]):
                    floor_ok += 1
                    errs.append(float(np.hypot(best["x"] - float(tp["x_ft"]),
                                               best["y"] - float(tp["y_ft"]))))
                else:
                    errs.append(99.0)
            if errs:
                ea = np.asarray(errs, dtype=np.float64)
                eval_metrics = {
                    "available": True, "holdout_spots": len(hold_spots),
                    "test_frames": int(len(errs)),
                    "single_entity_test_only": single_only,
                    "multi_entity_test_frames_excluded": int(multi_test_excluded),
                    "floor_accuracy": round(float(floor_ok) / max(1, floor_n), 4),
                    "position_median_err_ft": round(float(np.median(ea)), 3),
                    "position_p90_err_ft": round(float(np.percentile(ea, 90)), 3),
                    "position_within_8ft": round(float(np.mean(ea <= 8.0)), 4),
                }
                log("Spatial holdout: " + json.dumps(eval_metrics))
    elif not args.no_eval:
        log("Spatial holdout skipped (need >=5 distinct occupied 4-ft spots).")



    log("Training final geometry tomography model on all frames...")
    model = gm.LearnedTomographyModel(basis, floor_ids=floor_ids, alpha=args.alpha)
    t0 = time.time()
    model.fit(P, Y, sample_weight=sw, verbose=True)
    train_s = round(time.time() - t0, 2)

    # Calibrate occupancy decision from geometry heatmap peak scores.
    log("Calibrating geometry occupancy threshold...")
    H = model.predict_smoothed(P, sigma=1.0)
    scores = np.zeros(len(all_rows), dtype=np.float64)
    for fid in floor_ids:
        scores = np.maximum(scores, H[fid].reshape(len(all_rows), -1).max(axis=1))
    present_arr = np.asarray([int(r.get("present", 0)) == 1 for r in all_rows], dtype=bool)
    empty_scores = scores[~present_arr]
    occ_scores = scores[present_arr]
    occ_cal: dict[str, Any] = {
        "score_type": "max_smoothed_heat_peak",
        "peak_fraction": 0.35,
        "min_peak_distance_ft": 4.5,
        "max_peaks": 6,
        "available": bool(len(empty_scores) and len(occ_scores)),
    }
    if len(empty_scores) and len(occ_scores):
        cand = np.unique(np.quantile(scores, np.linspace(0.001, 0.999, 199)))
        best_t = float(cand[0]) if len(cand) else 0.0
        best_bal = -1.0
        for t in cand:
            recall = float(np.mean(occ_scores >= t))
            specificity = float(np.mean(empty_scores < t))
            bal = 0.5 * (recall + specificity)
            if bal > best_bal + 1e-12:
                best_bal = bal
                best_t = float(t)
        e95 = float(np.percentile(empty_scores, 95))
        e99 = float(np.percentile(empty_scores, 99))
        o05 = float(np.percentile(occ_scores, 5))
        o10 = float(np.percentile(occ_scores, 10))
        o50 = float(np.percentile(occ_scores, 50))
        scale = max(0.02, (o50 - float(np.median(empty_scores))) / 4.0)
        occ_cal.update({
            "presence_threshold": round(best_t, 5),
            "presence_scale": round(scale, 5),
            "balanced_accuracy": round(best_bal, 4),
            "empty_p90": round(float(np.percentile(empty_scores, 90)), 5),
            "empty_p95": round(e95, 5),
            "empty_p99": round(e99, 5),
            "occupied_p05": round(o05, 5),
            "occupied_p10": round(o10, 5),
            "occupied_p50": round(o50, 5),
            "empty_frames": int(len(empty_scores)),
            "occupied_frames": int(len(occ_scores)),
            "peak_scale": round(max(o50, 0.05), 5),
            "secondary_peak_threshold": round(max(e95, best_t * 0.6), 5),
        })
        log("Occupancy calibration: " + json.dumps(occ_cal))
    else:
        occ_cal["presence_threshold"] = round(float(np.percentile(scores, 90)) if len(scores) else 0.1, 5)
        occ_cal["presence_scale"] = 0.05
        occ_cal["peak_scale"] = 1.0
    del H, scores
    meta = {
        "model_type": gm.MODEL_TYPE,
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "floorplan_rev": layout_rev,
        "sessions": len(sessions),
        "frames": int(len(all_rows)),
        "empty_frames": int(sum(1 for r in all_rows if int(r.get("present", 0)) == 0)),
        "occupied_frames": int(sum(1 for r in all_rows if int(r.get("present", 0)) == 1)),
        "single_entity_frames": int(sum(1 for r in all_rows if r.get("present") == 1
                                         and len(r.get("entities") or []) == 1)),
        "multi_entity_frames": int(sum(1 for r in all_rows if r.get("present") == 1
                                        and len(r.get("entities") or []) >= 2)),
        "floor_ids": floor_ids,
        "cols": args.cols, "rows": args.rows,
        "house_w": house_w, "house_d": house_d,
        "alpha": args.alpha, "sigma_ft": args.sigma_ft,
        "pairs": len(pairs), "calibrated_links": int(cal_ok),
        "empty_calibration_frames": int(len(empty_cframes)),
        "empty_calibration_source": cal_empty_source,
        "calibration_empty_session_ids": [s["session_id"] for s in cal_empty_sessions],
        "fallback_empty_session_ids": [s["session_id"] for s in fallback_empty_sessions],
        "invalid_empty_session_ids": ep.get("invalid_empty_ids") or [],
        "empty_baseline_paths": [str(p) for p in baseline_paths],
        "descriptors": list(cf.LINK_ACTIVITY_NAMES),
        "geometry": {
            "wavelength_ft": basis["wavelength_ft"],
            "fresnel_zone_scale": 2.0,
            "ray_tracing": "first_order_image_source_floorplan",
        },
        "spatial_holdout": eval_metrics,
        "occupancy_calibration": occ_cal,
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
            "baseline_policy": policy,
            "baseline_paths": [str(p) for p in baseline_paths],
        },
        "train_seconds": train_s,
    }
    model_path = out_dir / "geo_latest.joblib"
    meta_path = out_dir / "geo_latest_meta.json"
    model.save(model_path, calibration=calibration, meta=meta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log("Saved " + str(model_path) + " (" + str(round(model_path.stat().st_size / 1024, 1)) + " KB)")
    log("Saved " + str(meta_path))
    if cal_ok < len(pairs):
        log("WARNING: " + str(len(pairs) - cal_ok) +
            " links used fallback calibration; record a fresh Empty House pass for full 49-link baseline.")
    print("RESULT " + json.dumps({
        "ok": True, "model": str(model_path), "frames": int(len(all_rows)),
        "spatial_holdout": eval_metrics,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

