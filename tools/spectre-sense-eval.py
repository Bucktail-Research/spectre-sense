#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Replay recorded v3 sessions through the live predictor path and report metrics.

Usage:
  tools/spectre-sense-eval.py --model ~/.local/share/spectre-sense/models/latest.joblib \
      --sessions ~/.local/share/spectre-sense/training/sessions.jsonl
"""
from __future__ import annotations
import argparse, json, os, sys
from collections import OrderedDict
from pathlib import Path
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
import joblib  # noqa: E402
import csi_features as cf  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=str(BASE / "training" / "sessions.jsonl"))
    ap.add_argument("--model", default=str(BASE / "models" / "latest.joblib"))
    ap.add_argument("--floorplan", default=str(VIEWER_DIR / "floorplan.json"))
    args = ap.parse_args()
    fp = json.loads(Path(args.floorplan).read_text())
    fdefs = cf.floor_defs(fp)
    bundle = joblib.load(args.model)
    pred = cf.LivePredictor(bundle)
    pred.ignore_clock = True
    pred.compute_heat = False
    by = OrderedDict()
    for line in Path(args.sessions).open():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("session_id") and any(isinstance(l, dict) and "amp" in l for l in (r.get("links") or {}).values()):
            by.setdefault(r["session_id"], []).append(r)
    if not by:
        print("No v3 sessions found")
        return 1
    tot = {"n": 0, "pres_hit": 0, "floor_n": 0, "floor_hit": 0, "err": [], "act_n": 0, "act_hit": 0,
           "id_n": 0, "id_hit": 0}
    for sid, frames in by.items():
        frames.sort(key=lambda r: (r.get("frame_idx", 0), r.get("updated_epoch", 0.0)))
        label0 = frames[0].get("label") or {}
        is_empty = int(label0.get("present", 1) or 0) == 0
        pred.reset()
        s = {"n": 0, "pres_hit": 0, "floor_n": 0, "floor_hit": 0, "err": [], "act_n": 0, "act_hit": 0,
             "id_n": 0, "id_hit": 0}
        pred.reset()
        for i, rec in enumerate(frames):
            cfr = cf.cframe_from_record(rec)
            if not pred.push(cfr):
                continue
            out = pred.predict()
            if not out.get("model_ready") or out.get("present") is None:
                continue
            truth_ents = cf.entities_of_label(rec.get("label") or label0, fdefs)
            truth_present = (not is_empty) and len(truth_ents) > 0
            s["n"] += 1
            s["pres_hit"] += int(bool(out.get("present")) == bool(truth_present))
            if truth_present and len(truth_ents) == 1:
                prim = truth_ents[0]
                t = cf.frame_t(i, len(frames))
                pp = cf.entity_pos_at(prim, t, fdefs)
                if out.get("floor") is not None:
                    s["floor_n"] += 1
                    s["floor_hit"] += int(int(out["floor"]) == int(pp["floor"]))
                if out.get("x") is not None and int(out.get("floor", -1)) == int(pp["floor"]):
                    s["err"].append(float(np.hypot(out["x"] - pp["x_ft"], out["y"] - pp["y_ft"])))
                if out.get("activity") is not None:
                    s["act_n"] += 1
                    s["act_hit"] += int(out["activity"] == prim.get("activity"))
                if out.get("identity") is not None and prim.get("name") not in ("Person", "Unknown"):
                    s["id_n"] += 1
                    s["id_hit"] += int(out["identity"] == prim.get("name"))
        print("%-28s n=%4d pres=%.2f floor=%.2f posMAE=%s act=%.2f id=%.2f" % (
            sid, s["n"], s["pres_hit"] / max(1, s["n"]),
            s["floor_hit"] / max(1, s["floor_n"]),
            ("%.2fft" % float(np.mean(s["err"]))) if s["err"] else "-",
            s["act_hit"] / max(1, s["act_n"]), s["id_hit"] / max(1, s["id_n"])))
        for k in tot:
            if k == "err": tot[k].extend(s[k])
            elif k in ("n", "pres_hit", "floor_n", "floor_hit", "act_n", "act_hit", "id_n", "id_hit"):
                tot[k] += s[k]
    print("OVERALL n=%d pres=%.2f floor=%.2f posMAE=%s act=%.2f id=%.2f" % (
        tot["n"], tot["pres_hit"] / max(1, tot["n"]), tot["floor_hit"] / max(1, tot["floor_n"]),
        ("%.2fft" % float(np.mean(tot["err"]))) if tot["err"] else "-",
        tot["act_hit"] / max(1, tot["act_n"]), tot["id_hit"] / max(1, tot["id_n"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
