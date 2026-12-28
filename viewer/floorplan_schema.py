# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Floorplan schema helpers: validation, normalisation and a revision hash.

The floorplan JSON is the contract between the viewer, the geometry model and
the trainers. Storage units are always **feet** (geometry constants, grid sizes
and model calibration are all in feet); the layout editor converts to and from
metres for display when the user prefers metric.

Schema (version 1, backwards compatible):

    {
      "version": 1, "units": "ft",
      "dimensions": {"width_ft": 30, "depth_ft": 20, "floor_height_ft": 9},
      "orientation": {...},                       # optional, free-form
      "floors": [{
          "id": 2, "name": "Floor 2", "subtitle": "Main level",
          "z_base": 9, "slice_z": 12.5,
          "width_ft": 30, "depth_ft": 20,
          "walls": [[x1, y1, x2, y2], ...],       # authoritative for geometry
          "doors": [[x1, y1, x2, y2], ...],
          "stairs": [{"x","y","w","h","treads","dir","label"}],
          "fixtures": [{"x","y","w","h","shape","label"}],
          "labels": [{"x","y","text"}],
          "rooms": [{"id","name","x","y","w","h"}]  # convenience; walls kept in sync
      }],
      "nodes": {"node-1": {"id","label","mac","kind","floor","x","y","z",
                           "z_offset_ft","link","heatmap_floors","notes"}}
    }
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

MAC_RE = re.compile(r"^[0-9a-f]{2}(:[0-9a-f]{2}){5}$")
NODE_KINDS = ("mesh", "ap")


def _num(value: Any, default: float | None = None) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return f


def floorplan_rev(fp: dict[str, Any]) -> str:
    """Stable hash of everything that affects geometry or the model link set."""
    payload = {
        "dimensions": fp.get("dimensions") or {},
        "floors": [
            {k: f.get(k) for k in ("id", "z_base", "slice_z", "width_ft", "depth_ft", "walls", "doors")}
            for f in (fp.get("floors") or [])
        ],
        "nodes": {
            nid: {k: n.get(k) for k in ("floor", "x", "y", "z", "kind", "link", "heatmap_floors")}
            for nid, n in (fp.get("nodes") or {}).items()
            if isinstance(n, dict)
        },
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def room_walls(room: dict[str, Any]) -> list[list[float]]:
    """The four wall segments of a rectangular room (normalised corner order)."""
    x, y, w, h = float(room["x"]), float(room["y"]), float(room["w"]), float(room["h"])
    x2, y2 = x + w, y + h
    return [[x, y, x2, y], [x2, y, x2, y2], [x2, y2, x, y2], [x, y2, x, y]]


def room_centre(room: dict[str, Any]) -> tuple[float, float]:
    return float(room["x"]) + float(room["w"]) / 2.0, float(room["y"]) + float(room["h"]) / 2.0


def _seg_key(seg: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(seg, (list, tuple)) or len(seg) != 4:
        return None
    vals = [_num(v) for v in seg]
    if any(v is None for v in vals):
        return None
    x1, y1, x2, y2 = (round(float(v), 3) for v in vals)  # type: ignore[arg-type]
    if (x1, y1) > (x2, y2):
        x1, y1, x2, y2 = x2, y2, x1, y1
    return x1, y1, x2, y2


def dedupe_segments(segments: list[Any]) -> list[list[float]]:
    """Drop exact duplicate segments (either direction) and degenerate ones."""
    out: list[list[float]] = []
    seen: set[tuple[float, float, float, float]] = set()
    for seg in segments:
        key = _seg_key(seg)
        if key is None or (key[0] == key[2] and key[1] == key[3]):
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(list(key))
    return out

def validate_floorplan(fp: Any) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block saving; warnings are advisory."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(fp, dict):
        return ["floorplan must be a JSON object"], []

    dim = fp.get("dimensions")
    if not isinstance(dim, dict):
        errors.append("dimensions: missing object (width_ft, depth_ft, floor_height_ft)")
        dim = {}
    for key in ("width_ft", "depth_ft", "floor_height_ft"):
        v = _num(dim.get(key))
        if v is None or v <= 0 or v > 2000:
            errors.append("dimensions.%s: must be a positive number (ft)" % key)

    floors = fp.get("floors")
    if not isinstance(floors, list) or not floors:
        errors.append("floors: at least one floor is required")
        floors = []

    floors_by_id: dict[int, dict[str, Any]] = {}
    for i, fl in enumerate(floors):
        if not isinstance(fl, dict):
            errors.append("floors[%d]: must be an object" % i)
            continue
        fid_v = _num(fl.get("id"))
        if fid_v is None or int(fid_v) != fid_v:
            errors.append("floors[%d].id: must be an integer" % i)
            continue
        fid = int(fid_v)
        if fid in floors_by_id:
            errors.append("floors[%d].id: duplicate floor id %d" % (i, fid))
        floors_by_id[fid] = fl
        for key in ("width_ft", "depth_ft"):
            if fl.get(key) is not None:
                v = _num(fl.get(key))
                if v is None or v <= 0 or v > 2000:
                    errors.append("floor %d: %s must be a positive number (ft)" % (fid, key))
        if _num(fl.get("z_base")) is None:
            errors.append("floor %d: z_base must be a number (ft above ground)" % fid)
        for key in ("walls", "doors"):
            raw = fl.get(key) or []
            if not isinstance(raw, list):
                errors.append("floor %d: %s must be a list of [x1, y1, x2, y2]" % (fid, key))
                continue
            for j, seg in enumerate(raw):
                if _seg_key(seg) is None:
                    errors.append("floor %d: %s[%d] must be four finite numbers" % (fid, key, j))
        rooms_raw = fl.get("rooms") or []
        if not isinstance(rooms_raw, list):
            errors.append("floor %d: rooms must be a list" % fid)
        else:
            seen_rooms: set[str] = set()
            for j, rm in enumerate(rooms_raw):
                if not isinstance(rm, dict):
                    errors.append("floor %d: rooms[%d] must be an object" % (fid, j))
                    continue
                rid = str(rm.get("id") or "")
                if not rid:
                    errors.append("floor %d: rooms[%d].id is required" % (fid, j))
                elif rid in seen_rooms:
                    errors.append("floor %d: duplicate room id %s" % (fid, rid))
                seen_rooms.add(rid)
                for key in ("x", "y", "w", "h"):
                    if _num(rm.get(key)) is None:
                        errors.append("floor %d: room %s: %s must be a number" % (fid, rid or j, key))
                if _num(rm.get("w")) is not None and (_num(rm.get("w")) or 0) <= 0:
                    errors.append("floor %d: room %s: width must be > 0" % (fid, rid or j))
                if _num(rm.get("h")) is not None and (_num(rm.get("h")) or 0) <= 0:
                    errors.append("floor %d: room %s: height must be > 0" % (fid, rid or j))

    nodes = fp.get("nodes")
    if not isinstance(nodes, dict):
        errors.append("nodes: missing object keyed by node id")
        nodes = {}

    mac_owner: dict[str, str] = {}
    mesh_per_floor: dict[int, int] = {}
    any_per_floor: dict[int, int] = {}
    for nid, n in nodes.items():
        if not isinstance(n, dict):
            errors.append("nodes.%s: must be an object" % nid)
            continue
        fl_v = _num(n.get("floor"))
        fl_def = floors_by_id.get(int(fl_v)) if (fl_v is not None and int(fl_v) == fl_v) else None
        if fl_def is None:
            errors.append("nodes.%s: floor %r is not a defined floor" % (nid, n.get("floor")))
        x, y = _num(n.get("x")), _num(n.get("y"))
        if x is None or y is None:
            errors.append("nodes.%s: x and y must be numbers (ft)" % nid)
        elif fl_def is not None:
            max_x = float(_num(fl_def.get("width_ft"), _num(dim.get("width_ft"), 30.0)) or 30.0)
            max_y = float(_num(fl_def.get("depth_ft"), _num(dim.get("depth_ft"), 20.0)) or 20.0)
            if x < -0.01 or y < -0.01 or x > max_x + 0.01 or y > max_y + 0.01:
                errors.append("nodes.%s: (%.1f, %.1f) is outside floor %d bounds (%.0f x %.0f ft)"
                              % (nid, x, y, int(fl_v), max_x, max_y))
        if _num(n.get("z")) is None and _num(n.get("z_offset_ft")) is None:
            errors.append("nodes.%s: need z (ft above ground) or z_offset_ft (ft above floor)" % nid)
        mac = str(n.get("mac") or "").strip().lower()
        if mac:
            if not MAC_RE.match(mac):
                errors.append("nodes.%s: mac %r is not aa:bb:cc:dd:ee:ff" % (nid, mac))
            elif mac in mac_owner:
                errors.append("nodes.%s: duplicate MAC %s (also nodes.%s)" % (nid, mac, mac_owner[mac]))
            else:
                mac_owner[mac] = nid
        else:
            warnings.append("nodes.%s: no MAC set - live telemetry cannot map to this node yet" % nid)
        kind = str(n.get("kind") or "mesh").lower()
        if kind not in NODE_KINDS:
            warnings.append("nodes.%s: unknown kind %r (expected mesh or ap)" % (nid, kind))
        if fl_def is not None:
            fid = int(fl_v) if fl_v is not None else 0
            any_per_floor[fid] = any_per_floor.get(fid, 0) + 1
            if kind == "mesh":
                mesh_per_floor[fid] = mesh_per_floor.get(fid, 0) + 1
        for hf in (n.get("heatmap_floors") or []):
            hv = _num(hf)
            if hv is None or int(hv) not in floors_by_id:
                warnings.append("nodes.%s: heatmap_floors references unknown floor %r" % (nid, hf))
        if kind == "mesh" and n.get("link") is False:
            warnings.append("nodes.%s: link=false - this node will not be used as a transmitter" % nid)

    if not any(mesh_per_floor.values()):
        warnings.append("floorplan has no mesh nodes - place at least 3 per floor before recording")
    for fid, cnt in sorted(any_per_floor.items()):
        mesh = mesh_per_floor.get(fid, 0)
        if cnt and mesh < 3:
            warnings.append("floor %d has only %d mesh node(s); localisation needs about 3+" % (fid, mesh))
    node_list = list(nodes.values())
    for i in range(len(node_list)):
        for j in range(i + 1, len(node_list)):
            a, b = node_list[i], node_list[j]
            if isinstance(a, dict) and isinstance(b, dict) and _num(a.get("floor")) == _num(b.get("floor")):
                same_kind = str(a.get("kind") or "mesh") == str(b.get("kind") or "mesh")
                if same_kind and abs((_num(a.get("x"), 0.0) or 0) - (_num(b.get("x"), 0.0) or 0)) < 0.2 \
                        and abs((_num(a.get("y"), 0.0) or 0) - (_num(b.get("y"), 0.0) or 0)) < 0.2:
                    warnings.append("nodes %s and %s are within 0.2 ft of each other" % (a.get("id"), b.get("id")))
    return errors, warnings


def normalize_floorplan(fp: dict[str, Any]) -> dict[str, Any]:
    """Coerce types, fill defaults and keep z / z_base / z_offset_ft consistent."""
    out = json.loads(json.dumps(fp))
    out.pop("rev", None)
    out.setdefault("version", 1)
    if out.get("units") not in ("ft", "m"):
        out["units"] = "ft"
    dim = out.setdefault("dimensions", {})
    dim["width_ft"] = _num(dim.get("width_ft"), 30.0)
    dim["depth_ft"] = _num(dim.get("depth_ft"), 20.0)
    dim["floor_height_ft"] = _num(dim.get("floor_height_ft"), 9.0)

    floors: list[dict[str, Any]] = []
    for fl in (out.get("floors") or []):
        if not isinstance(fl, dict):
            continue
        f = dict(fl)
        f["id"] = int(_num(f.get("id"), 0))
        f["name"] = str(f.get("name") or ("Floor %d" % f["id"]))
        f["subtitle"] = str(f.get("subtitle") or "")
        f["z_base"] = round(float(_num(f.get("z_base"), 0.0)), 3)
        f["slice_z"] = round(float(_num(f.get("slice_z"), f["z_base"] + 3.5)), 3)
        f["width_ft"] = round(float(_num(f.get("width_ft"), dim["width_ft"])), 3)
        f["depth_ft"] = round(float(_num(f.get("depth_ft"), dim["depth_ft"])), 3)
        f["walls"] = dedupe_segments([s for s in (f.get("walls") or []) if _seg_key(s) is not None])
        f["doors"] = dedupe_segments([s for s in (f.get("doors") or []) if _seg_key(s) is not None])
        for key in ("stairs", "fixtures", "labels", "rooms"):
            f[key] = [dict(x) for x in (f.get(key) or []) if isinstance(x, dict)]
        for rm in f["rooms"]:
            rm["id"] = str(rm.get("id") or "")
            rm["name"] = str(rm.get("name") or rm["id"])
            for key in ("x", "y", "w", "h"):
                rm[key] = round(float(_num(rm.get(key), 0.0)), 3)
        floors.append(f)
    floors.sort(key=lambda f: f["id"])
    out["floors"] = floors

    by_id = {f["id"]: f for f in floors}
    nodes: dict[str, dict[str, Any]] = {}
    for nid, n in (out.get("nodes") or {}).items():
        if not isinstance(n, dict):
            continue
        nn = dict(n)
        nn["id"] = str(nn.get("id") or nid)
        nn["label"] = str(nn.get("label") or nn["id"])
        nn["kind"] = str(nn.get("kind") or "mesh").lower()
        nn["mac"] = str(nn.get("mac") or "").strip().lower()
        nn["floor"] = int(_num(nn.get("floor"), 1))
        fl = by_id.get(nn["floor"])
        zb = float(fl["z_base"]) if fl else 0.0
        lim_x = float(fl["width_ft"]) if fl else float(dim["width_ft"])
        lim_y = float(fl["depth_ft"]) if fl else float(dim["depth_ft"])
        nn["x"] = round(min(max(_num(nn.get("x"), 0.0) or 0.0, 0.0), lim_x), 2)
        nn["y"] = round(min(max(_num(nn.get("y"), 0.0) or 0.0, 0.0), lim_y), 2)
        z_off = _num(nn.get("z_offset_ft"))
        if z_off is None:
            z_off = max(0.0, (_num(nn.get("z"), zb) or zb) - zb)
        nn["z_offset_ft"] = round(max(0.0, float(z_off)), 2)
        nn["z"] = round(zb + nn["z_offset_ft"], 2)
        nn["link"] = bool(nn.get("link", True))
        nn["heatmap_floors"] = sorted({int(v) for v in (nn.get("heatmap_floors") or []) if _num(v) is not None})
        nn["notes"] = str(nn.get("notes") or "")
        nodes[str(nid)] = nn
    out["nodes"] = nodes
    return out


def find_node_by_mac(fp: dict[str, Any], mac: str) -> str | None:
    """Return the floorplan node id whose MAC matches (case-insensitive)."""
    want = str(mac or "").strip().lower()
    if not want:
        return None
    for nid, n in (fp.get("nodes") or {}).items():
        if isinstance(n, dict) and str(n.get("mac") or "").strip().lower() == want:
            return str(nid)
    return None


def sanitize_node_id(name: str, existing: Any = ()) -> str:
    """Turn a discovered node name into a unique, URL-friendly floorplan node id."""
    base = re.sub(r"[^a-z0-9_-]+", "-", str(name or "").strip().lower()).strip("-_")
    base = base[:24] or "node"
    if not base[0].isalnum():
        base = "node-" + base
    used = {str(x) for x in (existing or ())}
    if base not in used:
        return base
    for i in range(2, 1000):
        cand = "%s-%d" % (base, i)
        if cand not in used:
            return cand
    return base + "-x"


def default_floor_id(fp: dict[str, Any]) -> int | None:
    """Floor with the fewest mesh nodes (ties broken by lowest floor id)."""
    floors = fp.get("floors") or []
    if not floors:
        return None
    counts: dict[int, int] = {}
    for f in floors:
        fid = _num(f.get("id"))
        if fid is not None:
            counts[int(fid)] = 0
    for n in (fp.get("nodes") or {}).values():
        if not isinstance(n, dict) or str(n.get("kind") or "mesh") != "mesh":
            continue
        fid = _num(n.get("floor"))
        if fid is not None and int(fid) in counts:
            counts[int(fid)] += 1
    return sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))[0][0]


def free_spot(fp: dict[str, Any], floor_id: int, clearance: float = 1.5) -> tuple[float, float]:
    """A sensible default (x, y) in ft for a newly paired node on this floor."""
    fl = next((f for f in (fp.get("floors") or []) if int(_num(f.get("id"), -1) or -1) == int(floor_id)), None)
    dim = fp.get("dimensions") or {}
    w = float(_num((fl or {}).get("width_ft"), _num(dim.get("width_ft"), 30.0)) or 30.0)
    d = float(_num((fl or {}).get("depth_ft"), _num(dim.get("depth_ft"), 20.0)) or 20.0)
    existing: list[tuple[float, float]] = []
    for n in (fp.get("nodes") or {}).values():
        if isinstance(n, dict) and int(_num(n.get("floor"), -1) or -1) == int(floor_id):
            existing.append((float(_num(n.get("x"), 0.0) or 0.0), float(_num(n.get("y"), 0.0) or 0.0)))
    fracs = (0.5, 0.35, 0.65, 0.25, 0.75, 0.2, 0.8, 0.15, 0.85)
    best = (round(w / 2.0, 2), round(d / 2.0, 2))
    best_d = -1.0
    for fy in fracs:
        for fx in fracs:
            x, y = w * fx, d * fy
            dist = min((math.hypot(x - ex, y - ey) for ex, ey in existing), default=999.0)
            if dist >= clearance:
                return (round(x, 2), round(y, 2))
            if dist > best_d:
                best_d = dist
                best = (round(x, 2), round(y, 2))
    return best
