#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Train the PyTorch unified temporal + geometry link-attention model.

Future-ready unified trainer:
  - enforces the Fresnel/ray epoch cutoff + fresh Empty House baseline
  - caches per-session compact unified features under training/cache/unified_v1
  - consumes full per-link CSI features (40/link) + floorplan geometry + Fresnel/ray basis
  - outputs presence, floor, continuous xy, and occupancy tomography heatmap
  - evaluates spatial holdout (4-ft spot bins) and saves models/unified_latest.pt

Not yet wired into the live server; benchmark against legacy/geometry first.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
import time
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
import unified_dataset as ud  # noqa: E402
from geometry import FloorplanGeometry  # noqa: E402
import torch_unified as tu

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except Exception as exc:  # pragma: no cover
    print("PyTorch unavailable: " + str(exc) + ". Install GPU requirements first.", flush=True)
    sys.exit(2)


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class SequenceDataset(Dataset):
    def __init__(self, arrays: list[dict[str, Any]], samples: list[tuple[int, int]],
                 seq_len: int, geometry: np.ndarray, basis: np.ndarray) -> None:
        self.arrays = arrays
        self.samples = samples
        self.seq_len = int(seq_len)
        self.geometry = torch.as_tensor(geometry, dtype=torch.float32)
        self.basis = torch.as_tensor(basis, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        si, fi = self.samples[idx]
        a = self.arrays[si]
        n = len(a["X"])
        start = max(0, fi - self.seq_len + 1)
        ids = list(range(start, fi + 1))
        if len(ids) < self.seq_len:
            ids = [ids[0]] * (self.seq_len - len(ids)) + ids
        x = torch.from_numpy(a["X"][ids])              # T,L,F
        valid = x[..., 0] > 0.5
        return {
            "link_seq": x,
            "valid": valid,
            "geometry": self.geometry,
            "presence": torch.tensor(float(a["present"][fi])),
            "floor": torch.tensor(int(a["floor_idx"][fi]), dtype=torch.long),
            "xy": torch.from_numpy(a["xy_norm"][fi]),
            "xy_mask": torch.tensor(bool(a["xy_mask"][fi])),
            "occupancy": torch.from_numpy(a["occupancy"][fi]),
            "seq_index": torch.tensor(si * 1000000 + fi, dtype=torch.long),
        }


def evaluate_model(model: Any, loader: DataLoader, device: Any,
                   floor_ids: list[int], house_w: float, house_d: float) -> dict[str, Any]:
    import torch.nn.functional as Fn
    model.eval()
    pres_ok = pres_n = 0
    floor_ok = floor_n = 0
    errs: list[float] = []
    occ_sum = 0.0
    occ_n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["link_seq"].to(device)
            valid = batch["valid"].to(device)
            g = batch["geometry"].to(device)
            out = model(x, g, valid)
            pres_pred = (out["presence_logit"].sigmoid() > 0.5).float()
            pres_ok += int((pres_pred == batch["presence"].to(device)).sum().item())
            pres_n += int(pres_pred.numel())
            fl_true = batch["floor"].to(device)
            fl_mask = fl_true >= 0
            if fl_mask.any():
                pred_fl = out["floor_logits"][fl_mask].argmax(dim=-1)
                floor_ok += int((pred_fl == fl_true[fl_mask]).sum().item())
                floor_n += int(fl_mask.sum().item())
            xy_mask_cpu = batch["xy_mask"]
            xy_mask = xy_mask_cpu.to(device)
            if xy_mask.any():
                pred_xy = out["xy"][xy_mask].cpu().numpy()
                true_xy = batch["xy"][xy_mask_cpu].numpy()
                true_fl = fl_true[xy_mask].cpu().numpy()
                pred_fl = out["floor_logits"][xy_mask].argmax(dim=-1).cpu().numpy()
                for k in range(len(true_fl)):
                    if int(pred_fl[k]) != int(true_fl[k]):
                        errs.append(99.0)
                        continue
                    px = (float(pred_xy[k, 0]) + 1.0) * 0.5 * house_w
                    py = (float(pred_xy[k, 1]) + 1.0) * 0.5 * house_d
                    tx = (float(true_xy[k, 0]) + 1.0) * 0.5 * house_w
                    ty = (float(true_xy[k, 1]) + 1.0) * 0.5 * house_d
                    errs.append(math.hypot(px - tx, py - ty))
            if out["occupancy_logits"].numel() > 0:
                lo = out["occupancy_logits"]
                target = batch["occupancy"].to(device)
                if target.shape[-1] == lo.shape[-1]:
                    occ_sum += float(Fn.binary_cross_entropy_with_logits(lo, target).item()) * len(x)
                    occ_n += len(x)
    ea = np.asarray(errs, dtype=np.float64)
    return {
        "presence_accuracy": round(pres_ok / max(1, pres_n), 4),
        "floor_accuracy": round(floor_ok / max(1, floor_n), 4),
        "position_median_err_ft": round(float(np.median(ea)), 3) if len(ea) else None,
        "position_mean_err_ft": round(float(np.mean(ea)), 3) if len(ea) else None,
        "position_p90_err_ft": round(float(np.percentile(ea, 90)), 3) if len(ea) else None,
        "position_within_8ft": round(float(np.mean(ea <= 8.0)), 4) if len(ea) else None,
        "occupancy_bce": round(occ_sum / max(1, occ_n), 4) if occ_n else None,
        "frames": int(len(ea)),
    }



def main() -> int:
    ap = argparse.ArgumentParser(description="Train PyTorch unified temporal/geometry model")
    ap.add_argument("--sessions", default=str(BASE / "training" / "sessions.jsonl"))
    ap.add_argument("--floorplan", default=str(FLOORPLAN))
    ap.add_argument("--out", default=str(BASE / "models"))
    ap.add_argument("--cache-dir", default=str(BASE / "training" / "cache" / "unified_v1"))
    ap.add_argument("--floors", default="2,3")
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--rows", type=int, default=13)
    ap.add_argument("--seq", type=int, default=8)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    fp = json.loads(Path(args.floorplan).read_text(encoding="utf-8"))
    fdefs = cf.floor_defs(fp)
    dim = fp.get("dimensions", {}) or {}
    house_w = float(dim.get("width_ft", 40.0))
    house_d = float(dim.get("depth_ft", 26.0))
    floor_ids = [int(x) for x in str(args.floors).split(",") if x.strip()]
    pairs = cf.canonical_link_pairs(fp)
    layout_rev = fps.floorplan_rev(fp)

    raw_sessions = ud.load_raw_sessions(args.sessions)
    ep = de.filter_sessions(raw_sessions, current_rev=layout_rev)
    epoch_cfg = ep["config"]
    sessions = ep["sessions"]
    min_cal_links = int(epoch_cfg.get("precutoff_empty_calibration_min_links") or len(pairs))
    cal_empty_sessions, cal_empty_source = de.calibration_empty_sessions(
        ep, epoch_cfg, min_links=min_cal_links)
    log("epoch kept=" + str(ep["kept_count"]) + " dropped=" + str(ep["dropped_count"]) +
        " fresh_empty=" + str(len(ep["empty_sessions"])) +
        " invalid_empty=" + str(len(ep.get("invalid_empty_ids") or [])) +
        " precutoff_empty=" + str(len(ep.get("precutoff_empty_ids") or [])) +
        " layout_rev=" + str(ep.get("layout_rev")) +
        " dropped_layout=" + str(len(ep.get("dropped_layout_ids") or [])) +
        " dropped_unknown_layout=" + str(len(ep.get("dropped_unknown_layout_ids") or [])) +
        " calibration_source=" + cal_empty_source)
    if ep.get("dropped_layout_ids") or ep.get("dropped_unknown_layout_ids"):
        log("Ignoring " + str(len(ep.get("dropped_layout_ids") or [])) + " session(s) from an older floorplan layout and " +
            str(len(ep.get("dropped_unknown_layout_ids") or [])) + " legacy session(s) without a layout stamp " +
            "(current layout rev " + str(ep.get("layout_rev")) + ")")
    if ep.get("invalid_empty_ids"):
        log("Ignoring Empty House session(s) with no CSI links: " + ", ".join(ep["invalid_empty_ids"]))
    if not cal_empty_sessions:
        try:
            de.require_fresh_empty(ep, epoch_cfg)
        except RuntimeError as exc:
            log(str(exc))
            print("RESULT " + json.dumps({"ok": False, "error": str(exc)}), flush=True)
            return 1
    fresh_ids = {s["session_id"] for s in ep["sessions"]}
    fallback_empty_sessions = [s for s in cal_empty_sessions if s["session_id"] not in fresh_ids]
    if fallback_empty_sessions:
        sessions = list(sessions) + fallback_empty_sessions
        log("Using pre-cutoff full-link Empty House for empty-class calibration only: " +
            ", ".join(s["session_id"] for s in fallback_empty_sessions))
    if not sessions:
        log("No sessions in current epoch.")
        return 1
    empty_cframes: list[dict[str, Any]] = []
    for s in cal_empty_sessions:
        for rec in s["frames"]:
            c = cf.cframe_from_record(rec)
            if c is not None:
                empty_cframes.append(c)
    calibration = cf.build_calibration(empty_cframes, pairs)
    cal_ok = sum(1 for v in calibration["links"].values() if int(v.get("n", 0)) >= 2)
    log("calibration frames=" + str(len(empty_cframes)) + " links=" + str(cal_ok) + "/" + str(len(pairs)))
    arrays = []
    for si, s in enumerate(sessions):
        a = ud.build_session_arrays(
            s, pairs, fdefs, calibration, floor_ids, args.cols, args.rows,
            house_w, house_d, cache_dir=args.cache_dir,
        )
        arrays.append(a)
        log("session " + str(si + 1) + "/" + str(len(sessions)) +
            " " + str(s["session_id"]) + " frames=" + str(len(a["X"])))
    basis = ud.geometry_basis_flat(fp, pairs, floor_ids, args.cols, args.rows, use_ray=True)
    geometry, geom_names = tu.link_geometry_features(fp, pairs)
    return _train_loop(args, arrays, geometry, basis, floor_ids, house_w, house_d, epoch_cfg, ep, cal_ok)


def _train_loop(args: Any, arrays: list[dict[str, Any]], geometry: np.ndarray,
                basis: np.ndarray, floor_ids: list[int], house_w: float, house_d: float,
                epoch_cfg: dict[str, Any], ep: dict[str, Any], cal_ok: int) -> int:
    samples: list[tuple[int, int]] = []
    for si, a in enumerate(arrays):
        for fi in range(0, len(a["X"]), max(1, int(args.stride))):
            samples.append((si, fi))
    if not samples:
        log("No samples available.")
        return 1
    spots: list[tuple[int, int, int] | None] = []
    for si, fi in samples:
        a = arrays[si]
        if bool(a["xy_mask"][fi]):
            fid = floor_ids[int(a["floor_idx"][fi])]
            spots.append((int(fid), int(round(float(a["primary_x"][fi]) / 4.0)),
                          int(round(float(a["primary_y"][fi]) / 4.0))))
        else:
            spots.append(None)
    uniq = sorted({s for s in spots if s is not None})
    hold = set(uniq[::5]) if len(uniq) >= 5 else set()
    val_samples = [s for s, sp in zip(samples, spots) if sp in hold]
    train_samples = [s for s, sp in zip(samples, spots) if sp not in hold]
    if not val_samples or not train_samples or args.no_eval:
        train_samples = samples
        val_samples = []
    log("samples=" + str(len(samples)) + " train=" + str(len(train_samples)) +
        " val=" + str(len(val_samples)) + " holdout_spots=" + str(len(hold)))
    train_ds = SequenceDataset(arrays, train_samples, args.seq, geometry, basis)
    val_ds = SequenceDataset(arrays, val_samples, args.seq, geometry, basis) if val_samples else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds else None

    use_cuda = bool(args.device != "cpu" and torch.cuda.is_available())
    if args.device == "cuda" and not torch.cuda.is_available():
        log("CUDA requested but unavailable.")
        return 1
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        log("GPU " + torch.cuda.get_device_name(0) + " cc=" + str(torch.cuda.get_device_capability(0)))
    log("device=" + str(device))
    feat_dim = int(arrays[0]["X"].shape[2])
    geom_dim = int(geometry.shape[1])
    model = tu.UnifiedTemporalLinkModel(
        link_feat_dim=feat_dim, geom_feat_dim=geom_dim, basis=basis,
        hidden=int(args.hidden), num_floors=len(floor_ids),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    last_metrics: dict[str, Any] = {}
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        running = 0.0
        nb = 0
        for batch in train_loader:
            x = batch["link_seq"].to(device)
            valid = batch["valid"].to(device)
            g = batch["geometry"].to(device)
            out = model(x, g, valid)
            b = {
                "presence": batch["presence"].to(device),
                "floor": batch["floor"].to(device),
                "xy": batch["xy"].to(device),
                "xy_mask": batch["xy_mask"].to(device),
                "occupancy": batch["occupancy"].to(device),
            }
            loss = tu.unified_multitask_loss(out, b)
            opt.zero_grad()
            loss["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss["total"].detach().cpu())
            nb += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == int(args.epochs):
            msg = "epoch " + str(epoch) + "/" + str(args.epochs) + " loss=" + str(round(running / max(1, nb), 4))
            if val_loader is not None:
                last_metrics = evaluate_model(model, val_loader, device, floor_ids, house_w, house_d)
                msg += " val=" + json.dumps(last_metrics)
            log(msg)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "unified_latest.pt"
    meta_path = out_dir / "unified_latest_meta.json"
    meta = {
        "model_type": "unified_temporal_link_attention_v1",
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "sessions": len(arrays),
        "frames": int(sum(len(a["X"]) for a in arrays)),
        "floorplan_rev": layout_rev,
        "floor_ids": floor_ids,
        "cols": int(args.cols), "rows": int(args.rows),
        "seq": int(args.seq), "stride": int(args.stride),
        "hidden": int(args.hidden),
        "link_feat_dim": feat_dim, "geom_feat_dim": geom_dim,
        "basis_shape": list(basis.shape),
        "calibrated_links": int(cal_ok), "pairs": int(basis.shape[0]),
        "spatial_holdout": last_metrics if val_loader is not None else {"available": False},
        "dataset_epoch": {
            "name": epoch_cfg.get("name"),
            "cutoff_iso": epoch_cfg.get("fresnel_ray_unified_at"),
            "cutoff_epoch": epoch_cfg.get("cutoff_epoch"),
            "kept_sessions": ep["kept_count"],
            "dropped_sessions": ep["dropped_count"],
            "fresh_empty_session_ids": ep["empty_ids"],
            "layout_rev": ep.get("layout_rev"),
            "dropped_layout_ids": ep.get("dropped_layout_ids") or [],
            "dropped_unknown_layout_ids": ep.get("dropped_unknown_layout_ids") or [],
        },
        "cache_dir": str(args.cache_dir),
        "device": str(device),
    }
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "link_feat_dim": feat_dim, "geom_feat_dim": geom_dim,
            "hidden": int(args.hidden), "num_floors": len(floor_ids),
            "basis": basis.astype(np.float32),
        },
        "meta": meta,
    }, str(model_path))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log("Saved " + str(model_path) + " / " + str(meta_path))
    print("RESULT " + json.dumps({"ok": True, "model": str(model_path), "metrics": last_metrics}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

