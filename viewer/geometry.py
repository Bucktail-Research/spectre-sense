# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Spatial, Fresnel-zone, and approximate ray-tracing geometry for Spectre-Sense.

Hardware reality
----------------
ESP32-S3 Wi-Fi CSI here is single-antenna, 2.4 GHz HT20, amplitude/subcarrier
and temporal-variance telemetry. It has no raw phase, AoA, ToF, or MIMO array.
This module therefore does NOT claim full electromagnetic simulation. It builds
a floorplan-derived geometric prior:

* 3D link distance, height, and floor relationship
* line-of-sight wall / door crossings from the floorplan
* first-Fresnel-zone sensitivity kernels for every link x floor cell
* approximate first-order image-source ray reflections off floorplan walls
* cross-floor projection support via a node's ``heatmap_floors`` opt-in

Python/Numpy only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# 2.412 GHz (Wi-Fi channel 1) in feet; c = 983.571 Mft/s.
WAVELENGTH_FT = 299792458.0 / 2.412e9 * 3.280839895013123
WALL_TRANSMISSION = 0.45
DOOR_TRANSMISSION = 0.90
FLOOR_TRANSMISSION = 0.25
REFLECTION_COEFF = 0.35
FRESNEL_ZONE_SCALE = 2.0
MAX_FRESNEL_ZONE = 6.0
MIN_EPS = 1e-9


def _seg_intersection(p1, p2, p3, p4):
    """2D segment intersection -> (t, u, point) or None."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < MIN_EPS:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den
    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        return t, u, (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def _reflect_point_across_line(bx, by, x3, y3, x4, y4):
    dx, dy = x4 - x3, y4 - y3
    l2 = dx * dx + dy * dy
    if l2 < MIN_EPS:
        return bx, by
    t = ((bx - x3) * dx + (by - y3) * dy) / l2
    px, py = x3 + t * dx, y3 + t * dy
    return 2.0 * px - bx, 2.0 * py - by


class FloorplanGeometry:
    """Floorplan-derived geometry and propagation approximations."""

    def __init__(self, floorplan: dict[str, Any], house_width: float | None = None,
                 house_depth: float | None = None) -> None:
        self.fp = floorplan
        dim = floorplan.get("dimensions", {}) or {}
        self.house_w = float(house_width or dim.get("width_ft", 40.0))
        self.house_d = float(house_depth or dim.get("depth_ft", 26.0))
        self.floor_height = float(dim.get("floor_height_ft", 9.0))
        self.floors: dict[int, dict[str, Any]] = {}
        for f in floorplan.get("floors", []) or []:
            fid = int(f["id"])
            zb = float(f.get("z_base", (fid - 1) * self.floor_height))
            self.floors[fid] = {
                "id": fid,
                "name": f.get("name", "Floor " + str(fid)),
                "width_ft": float(f.get("width_ft", self.house_w)),
                "depth_ft": float(f.get("depth_ft", self.house_d)),
                "z_base": zb,
                "slice_z": float(f.get("slice_z", zb + 3.5)),
                "walls": [tuple(float(v) for v in w) for w in (f.get("walls") or [])],
                "doors": [tuple(float(v) for v in d) for d in (f.get("doors") or [])],
                "stairs": list(f.get("stairs") or []),
                "fixtures": list(f.get("fixtures") or []),
            }
        self.nodes: dict[str, dict[str, Any]] = {}
        for nid, n in (floorplan.get("nodes") or {}).items():
            if not isinstance(n, dict):
                continue
            self.nodes[str(nid)] = {
                "id": str(n.get("id", nid)),
                "label": str(n.get("label", nid)),
                "kind": str(n.get("kind", "mesh")),
                "mac": str(n.get("mac", "")).lower(),
                "floor": int(n.get("floor", 0)),
                "x": float(n["x"]), "y": float(n["y"]), "z": float(n["z"]),
                "z_offset_ft": float(n.get("z_offset_ft", 0.0)),
                "heatmap_floors": [int(v) for v in (n.get("heatmap_floors") or [])],
                "link": bool(n.get("link", True)),
            }

    # ------------------------------------------------------------- geometry --
    def node(self, nid: str) -> dict[str, Any] | None:
        return self.nodes.get(str(nid))

    def walls_on(self, fid: int) -> list[tuple[float, float, float, float]]:
        return self.floors.get(int(fid), {}).get("walls", [])

    def doors_on(self, fid: int) -> list[tuple[float, float, float, float]]:
        return self.floors.get(int(fid), {}).get("doors", [])

    def _is_door_point(self, fid: int, p: tuple[float, float]) -> bool:
        px, py = p
        for wx1, wy1, wx2, wy2 in self.doors_on(fid):
            if (abs(px - wx1) < 1e-5 and abs(px - wx2) < 1e-5
                    and min(wy1, wy2) - 1e-5 <= py <= max(wy1, wy2) + 1e-5):
                return True
            if (abs(py - wy1) < 1e-5 and abs(py - wy2) < 1e-5
                    and min(wx1, wx2) - 1e-5 <= px <= max(wx1, wx2) + 1e-5):
                return True
        return False

    def crossings(self, fid: int, x1: float, y1: float,
                  x2: float, y2: float) -> list[dict[str, Any]]:
        """Return wall/door crossings along a 2D line on a floor."""
        out: list[dict[str, Any]] = []
        for wi, (wx1, wy1, wx2, wy2) in enumerate(self.walls_on(fid)):
            hit = _seg_intersection((x1, y1), (x2, y2), (wx1, wy1), (wx2, wy2))
            if hit is None:
                continue
            t, _u, p = hit
            if t < 1e-5 or t > 1.0 - 1e-5:
                continue
            is_door = self._is_door_point(fid, p)
            out.append({"wall": wi, "wall_xy": (wx1, wy1, wx2, wy2),
                        "point": p, "t": t,
                        "kind": "door" if is_door else "wall"})
        return out

    def path_transmission(self, fid: int, x1: float, y1: float, x2: float, y2: float,
                          ignore_wall: int | None = None) -> tuple[float, int, int]:
        """Amplitude transmission approximation, plus (walls, doors) counts."""
        trans = 1.0
        nwall = 0
        ndoor = 0
        for c in self.crossings(fid, x1, y1, x2, y2):
            if ignore_wall is not None and c["wall"] == ignore_wall:
                continue
            if c["kind"] == "door":
                trans *= DOOR_TRANSMISSION
                ndoor += 1
            else:
                trans *= WALL_TRANSMISSION
                nwall += 1
        return trans, nwall, ndoor

    def link_geometry(self, rx_id: str, tx_id: str,
                      target_floor: int | None = None) -> dict[str, Any] | None:
        a = self.node(rx_id)
        b = self.node(tx_id)
        if a is None or b is None:
            return None
        dx, dy, dz = b["x"] - a["x"], b["y"] - a["y"], b["z"] - a["z"]
        d_xy = math.hypot(dx, dy)
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        fa, fb = int(a["floor"]), int(b["floor"])
        fid = int(target_floor) if target_floor is not None else fa
        crossing = self.crossings(fid, a["x"], a["y"], b["x"], b["y"])
        nwall = sum(1 for c in crossing if c["kind"] == "wall")
        ndoor = sum(1 for c in crossing if c["kind"] == "door")
        first_fresnel_radius = math.sqrt(WAVELENGTH_FT * max(d, 0.1) / 4.0)
        return {
            "rx": rx_id, "tx": tx_id, "target_floor": fid,
            "floor_rx": fa, "floor_tx": fb, "floor_delta": abs(fa - fb),
            "x1": a["x"], "y1": a["y"], "z1": a["z"],
            "x2": b["x"], "y2": b["y"], "z2": b["z"],
            "distance_ft": round(d, 4),
            "distance_xy_ft": round(d_xy, 4),
            "dz_ft": round(dz, 4),
            "angle_deg": round(math.degrees(math.atan2(dz, max(d_xy, 1e-9))), 3),
            "wavelength_ft": round(WAVELENGTH_FT, 5),
            "first_fresnel_radius_mid_ft": round(first_fresnel_radius, 4),
            "wall_crossings": nwall, "door_crossings": ndoor,
            "los_blocked": bool(nwall > 0),
            "transmission_est": round(
                (WALL_TRANSMISSION ** nwall) * (DOOR_TRANSMISSION ** ndoor) *
                (FLOOR_TRANSMISSION ** abs(fa - fb)), 5),
            "crossings": [
                {"point": [round(c["point"][0], 3), round(c["point"][1], 3)],
                 "t": round(c["t"], 4), "kind": c["kind"], "wall": c["wall"]}
                for c in crossing
            ],
        }


    # -------------------------------------------------------------- Fresnel ---
    @staticmethod
    def fresnel_zone_and_weight(excess_ft: np.ndarray | float,
                                zone_scale: float = FRESNEL_ZONE_SCALE,
                                max_zone: float = MAX_FRESNEL_ZONE) -> tuple[np.ndarray, np.ndarray]:
        """Return (Fresnel zone number, sensitivity weight) from path excess (ft)."""
        ex = np.maximum(np.asarray(excess_ft, dtype=np.float64), 0.0)
        zone = 2.0 * ex / WAVELENGTH_FT
        weight = np.where(zone <= max_zone,
                          np.exp(-0.5 * (zone / max(zone_scale, 1e-6)) ** 2), 0.0)
        return zone, weight

    def fresnel_weight_at_points(self, a_xyz: tuple[float, float, float],
                                 b_xyz: tuple[float, float, float],
                                 points_xyz: np.ndarray,
                                 zone_scale: float = FRESNEL_ZONE_SCALE,
                                 max_zone: float = MAX_FRESNEL_ZONE) -> tuple[np.ndarray, np.ndarray]:
        """Fresnel excess (ft) and zone sensitivity for cells between two endpoints."""
        ax, ay, az = a_xyz
        bx, by, bz = b_xyz
        P = np.asarray(points_xyz, dtype=np.float64)
        d = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
        da = np.sqrt((P[:, 0] - ax) ** 2 + (P[:, 1] - ay) ** 2 + (P[:, 2] - az) ** 2)
        db = np.sqrt((P[:, 0] - bx) ** 2 + (P[:, 1] - by) ** 2 + (P[:, 2] - bz) ** 2)
        excess = np.maximum(da + db - d, 0.0)
        _zone, weight = self.fresnel_zone_and_weight(excess, zone_scale, max_zone)
        return excess, weight

    # ----------------------------------------------------------- ray tracing --
    def ray_paths(self, rx_id: str, tx_id: str, target_floor: int | None = None,
                  max_reflections: int = 1) -> list[dict[str, Any]]:
        """Approximate direct + first-order image-source reflections."""
        a = self.node(rx_id)
        b = self.node(tx_id)
        if a is None or b is None:
            return []
        fid = int(target_floor) if target_floor is not None else int(a["floor"])
        fl = self.floors.get(fid)
        if fl is None:
            return []
        ax, ay, az = a["x"], a["y"], a["z"]
        bx, by, bz = b["x"], b["y"], b["z"]
        d_actual = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
        floor_delta = abs(int(a["floor"]) - int(b["floor"]))
        t_dir, nw, nd = self.path_transmission(fid, ax, ay, bx, by)
        t_dir *= FLOOR_TRANSMISSION ** floor_delta
        paths: list[dict[str, Any]] = [{
            "kind": "direct", "length_ft": round(d_actual, 4), "extra_ft": 0.0,
            "delay_ns": 0.0, "transmission": round(t_dir, 5),
            "reflection_coeff": 0.0, "weight": round(t_dir, 5),
            "n_walls": nw, "n_doors": nd, "wall": None,
            "reflection_point": None,
        }]
        if max_reflections <= 0:
            return paths
        for wi, (x3, y3, x4, y4) in enumerate(self.walls_on(fid)):
            wx, wy = x4 - x3, y4 - y3
            l2 = wx * wx + wy * wy
            if l2 < MIN_EPS:
                continue
            nx, ny = -wy / math.sqrt(l2), wx / math.sqrt(l2)
            sa = (ax - x3) * nx + (ay - y3) * ny
            sb = (bx - x3) * nx + (by - y3) * ny
            if sa * sb < 0:
                continue
            bpx, bpy = _reflect_point_across_line(bx, by, x3, y3, x4, y4)
            hit = _seg_intersection((ax, ay), (bpx, bpy), (x3, y3), (x4, y4))
            if hit is None:
                continue
            u, _v, (rx, ry) = hit
            rz = az + (bz - az) * u
            if rz < fl["z_base"] - 0.25 or rz > fl["z_base"] + self.floor_height + 0.25:
                continue
            leg1 = math.sqrt((rx - ax) ** 2 + (ry - ay) ** 2 + (rz - az) ** 2)
            leg2 = math.sqrt((bx - rx) ** 2 + (by - ry) ** 2 + (bz - rz) ** 2)
            extra = max(0.0, leg1 + leg2 - d_actual)
            if extra > 25.0:
                continue
            t1, w1, d1 = self.path_transmission(fid, ax, ay, rx, ry, ignore_wall=wi)
            t2, w2, d2 = self.path_transmission(fid, rx, ry, bx, by, ignore_wall=wi)
            trans = t1 * t2 * (FLOOR_TRANSMISSION ** floor_delta)
            ux = (rx - ax) / max(math.hypot(rx - ax, ry - ay), 1e-9)
            uy = (ry - ay) / max(math.hypot(rx - ax, ry - ay), 1e-9)
            cos_i = abs(ux * nx + uy * ny)
            gamma = REFLECTION_COEFF * (0.55 + 0.45 * cos_i)
            weight = trans * gamma
            if weight < 0.01:
                continue
            paths.append({
                "kind": "reflection_1", "length_ft": round(leg1 + leg2, 4),
                "extra_ft": round(extra, 4),
                "delay_ns": round(extra / 0.983571, 3),
                "transmission": round(trans, 5),
                "reflection_coeff": round(gamma, 4),
                "weight": round(weight, 5),
                "n_walls": w1 + w2, "n_doors": d1 + d2, "wall": wi,
                "reflection_point": [round(rx, 3), round(ry, 3), round(rz, 3)],
            })
        return paths


    def ray_summary(self, rx_id: str, tx_id: str, target_floor: int | None = None,
                    max_reflections: int = 1) -> dict[str, Any]:
        paths = self.ray_paths(rx_id, tx_id, target_floor, max_reflections)
        direct = next((p for p in paths if p["kind"] == "direct"), None)
        refl = sorted([p for p in paths if p["kind"] != "direct"],
                      key=lambda p: -p["weight"])
        best = refl[0] if refl else None
        weights = [p["weight"] for p in paths]
        delays = [p["delay_ns"] for p in paths]
        mean_delay = sum(delays) / max(1, len(delays))
        delay_spread = math.sqrt(
            sum((d - mean_delay) ** 2 for d in delays) / max(1, len(delays)))
        return {
            "direct": direct, "reflections": refl,
            "reflection_count": len(refl), "best_reflection": best,
            "total_energy_est": round(sum(weights), 5),
            "delay_spread_ns": round(delay_spread, 3),
            "los_blocked": bool(direct and direct["n_walls"] > 0),
            "direct_transmission": float(direct["transmission"]) if direct else 0.0,
            "max_reflection_weight": float(best["weight"]) if best else 0.0,
        }

    # -------------------------------------------------------- cell basis -----
    def cell_centers(self, fid: int, cols: int, rows: int) -> np.ndarray:
        fl = self.floors[int(fid)]
        xs = (np.arange(cols) + 0.5) * (self.house_w / cols)
        ys = (np.arange(rows) + 0.5) * (self.house_d / rows)
        gx, gy = np.meshgrid(xs, ys)
        return np.stack([gx.reshape(-1), gy.reshape(-1),
                         np.full(gx.size, fl["slice_z"])], axis=1)

    def link_contributes_to_floor(self, nid: str, fid: int) -> bool:
        n = self.node(nid)
        if n is None:
            return False
        return int(n["floor"]) == int(fid) or int(fid) in n.get("heatmap_floors", [])

    def link_cell_weights(self, rx_id: str, tx_id: str, fid: int,
                          cols: int = 40, rows: int = 26,
                          use_ray: bool = True) -> dict[str, Any] | None:
        """Fresnel and ray-aware sensitivity vectors for one link on one floor."""
        a = self.node(rx_id)
        b = self.node(tx_id)
        if a is None or b is None:
            return None
        if not (self.link_contributes_to_floor(rx_id, fid)
                or self.link_contributes_to_floor(tx_id, fid)):
            return None
        P = self.cell_centers(fid, cols, rows)
        a_xyz = (a["x"], a["y"], a["z"])
        b_xyz = (b["x"], b["y"], b["z"])
        excess, w_fres = self.fresnel_weight_at_points(a_xyz, b_xyz, P)
        direct = self.ray_paths(rx_id, tx_id, fid, max_reflections=0)
        direct_w = direct[0]["weight"] if direct else 1.0
        w_fres = w_fres * direct_w
        if not use_ray:
            return {"fresnel": w_fres, "ray": w_fres, "excess": excess}
        ray_map = w_fres.copy()
        for p in self.ray_paths(rx_id, tx_id, fid, max_reflections=1):
            if p["kind"] == "direct":
                continue
            rp = p.get("reflection_point")
            if not rp:
                continue
            R = (float(rp[0]), float(rp[1]), float(rp[2]))
            _ex1, w1 = self.fresnel_weight_at_points(a_xyz, R, P)
            _ex2, w2 = self.fresnel_weight_at_points(R, b_xyz, P)
            ray_map += np.maximum(w1, w2) * float(p["weight"])
        return {"fresnel": w_fres, "ray": ray_map, "excess": excess}

    def geometry_basis(self, pairs: Iterable[tuple[str, str]],
                       floor_ids: Iterable[int] | None = None,
                       cols: int = 40, rows: int = 26,
                       use_ray: bool = True) -> dict[str, Any]:
        pairs = [(str(a), str(b)) for a, b in pairs]
        fids = sorted(int(f) for f in
                      (floor_ids if floor_ids is not None else self.floors.keys()))
        cells = cols * rows
        fres = {fid: np.zeros((len(pairs), cells), dtype=np.float32) for fid in fids}
        ray = {fid: np.zeros((len(pairs), cells), dtype=np.float32) for fid in fids}
        geo_info: list[dict[str, Any]] = []
        ray_infos: dict[int, list[dict[str, Any]]] = {fid: [] for fid in fids}
        for li, (rx, tx) in enumerate(pairs):
            for fid in fids:
                res = self.link_cell_weights(rx, tx, fid, cols, rows, use_ray=use_ray)
                if res is None:
                    continue
                fres[fid][li, :] = res["fresnel"].astype(np.float32)
                ray[fid][li, :] = res["ray"].astype(np.float32)
                gi = self.link_geometry(rx, tx, fid)
                rs = self.ray_summary(rx, tx, fid, max_reflections=1)
                if gi is not None:
                    geo_info.append({**gi, "pair_index": li,
                                     "ray_reflection_count": rs["reflection_count"],
                                     "ray_best_reflection_weight": rs["max_reflection_weight"],
                                     "ray_delay_spread_ns": rs["delay_spread_ns"],
                                     "ray_total_energy_est": rs["total_energy_est"],
                                     "ray_los_blocked": rs["los_blocked"]})
                    ray_infos[fid].append(rs)
        return {
            "pairs": [rx + "__" + tx for rx, tx in pairs],
            "pair_ids": pairs, "floor_ids": fids,
            "cols": cols, "rows": rows,
            "cell_w": self.house_w / cols, "cell_h": self.house_d / rows,
            "house_w": self.house_w, "house_d": self.house_d,
            "wavelength_ft": WAVELENGTH_FT,
            "fresnel": fres, "ray": ray,
            "link_geometry": geo_info, "ray_summaries": ray_infos,
        }


# --------------------------------------------------------------- CLI/test ----
def _selftest(floorplan_path: str) -> int:
    fp = json.loads(Path(floorplan_path).read_text(encoding="utf-8"))
    g = FloorplanGeometry(fp)
    pairs = [(rx, tx) for rx in sorted(g.nodes) for tx in sorted(g.nodes) if rx != tx]
    print("Wavelength:", round(WAVELENGTH_FT, 5), "ft; nodes:", len(g.nodes),
          "pairs:", len(pairs))
    for rx, tx in pairs[:5]:
        gi = g.link_geometry(rx, tx, g.nodes[rx]["floor"])
        rs = g.ray_summary(rx, tx, g.nodes[rx]["floor"])
        print("%-32s d=%6.2f ft walls=%d doors=%d fresnel_r=%.2f ft refl=%d delay_spread=%.2f ns trans=%.3f" % (
            rx + "->" + tx, gi["distance_ft"], gi["wall_crossings"],
            gi["door_crossings"], gi["first_fresnel_radius_mid_ft"],
            rs["reflection_count"], rs["delay_spread_ns"], gi["transmission_est"]))
    basis = g.geometry_basis(pairs, floor_ids=[2, 3], cols=40, rows=26, use_ray=True)
    for fid in basis["floor_ids"]:
        fr = basis["fresnel"][fid]
        rw = basis["ray"][fid]
        print("floor", fid, "fresnel max", round(float(fr.max()), 3),
              "ray max", round(float(rw.max()), 3),
              "active links", int((fr.max(axis=1) > 0).sum()))
        assert np.isfinite(fr).all() and np.isfinite(rw).all()
    print("geometry selftest ok")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Spectre-Sense floorplan/Fresnel/ray geometry")
    ap.add_argument("--floorplan", default=os.environ.get("SPECTRE_FLOORPLAN", str(Path(__file__).resolve().parent / "floorplan.json")))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest(args.floorplan)
    fp = json.loads(Path(args.floorplan).read_text(encoding="utf-8"))
    g = FloorplanGeometry(fp)
    print(json.dumps({
        "wavelength_ft": WAVELENGTH_FT,
        "floors": {str(k): {"width_ft": v["width_ft"], "depth_ft": v["depth_ft"],
                            "z_base": v["z_base"]} for k, v in g.floors.items()},
        "nodes": {k: {"floor": v["floor"], "x": v["x"], "y": v["y"], "z": v["z"],
                      "heatmap_floors": v["heatmap_floors"]}
                  for k, v in g.nodes.items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

