# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Unit tests for viewer/floorplan_schema.py (stdlib unittest).

Run:  python3 -m unittest discover -s tests
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "viewer"))
import floorplan_schema as fps  # noqa: E402

EXAMPLE = ROOT / "config" / "examples" / "floorplan.example.json"


class FloorplanSchemaTest(unittest.TestCase):
    def setUp(self):
        self.fp = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_example_is_valid(self):
        errors, _warnings = fps.validate_floorplan(self.fp)
        self.assertEqual(errors, [])

    def test_rev_changes_with_node_position(self):
        base = fps.floorplan_rev(self.fp)
        moved = json.loads(json.dumps(self.fp))
        moved["nodes"]["node-2"]["x"] += 1
        self.assertNotEqual(base, fps.floorplan_rev(moved))

    def test_rev_ignores_cosmetic_labels(self):
        base = fps.floorplan_rev(self.fp)
        relabeled = json.loads(json.dumps(self.fp))
        relabeled["floors"][0]["labels"][0]["text"] = "Renamed"
        self.assertEqual(base, fps.floorplan_rev(relabeled))

    def test_out_of_bounds_node_rejected(self):
        bad = json.loads(json.dumps(self.fp))
        bad["nodes"]["node-1"]["x"] = 999
        errors, _warnings = fps.validate_floorplan(bad)
        self.assertTrue(any("outside floor" in e for e in errors))

    def test_duplicate_mac_rejected(self):
        bad = json.loads(json.dumps(self.fp))
        bad["nodes"]["node-2"]["mac"] = bad["nodes"]["node-1"]["mac"]
        errors, _warnings = fps.validate_floorplan(bad)
        self.assertTrue(any("duplicate MAC" in e for e in errors))

    def test_unknown_floor_rejected(self):
        bad = json.loads(json.dumps(self.fp))
        bad["nodes"]["node-1"]["floor"] = 42
        errors, _warnings = fps.validate_floorplan(bad)
        self.assertTrue(any("not a defined floor" in e for e in errors))

    def test_room_width_must_be_positive(self):
        bad = json.loads(json.dumps(self.fp))
        bad["floors"][0]["rooms"] = [{"id": "r1", "name": "R", "x": 0, "y": 0, "w": 0, "h": 2}]
        errors, _warnings = fps.validate_floorplan(bad)
        self.assertTrue(any("width must be > 0" in e for e in errors))

    def test_normalize_fills_z_and_clamps(self):
        fp = json.loads(json.dumps(self.fp))
        fp["nodes"]["node-1"].pop("z")
        fp["nodes"]["node-1"]["x"] = 999
        out = fps.normalize_floorplan(fp)
        node = out["nodes"]["node-1"]
        self.assertLessEqual(node["x"], out["floors"][0]["width_ft"])
        self.assertAlmostEqual(node["z"], out["floors"][0]["z_base"] + node["z_offset_ft"])

    def test_room_walls_and_dedupe(self):
        room = {"id": "r1", "name": "R", "x": 1, "y": 2, "w": 3, "h": 4}
        segs = fps.room_walls(room)
        self.assertEqual(len(segs), 4)
        self.assertEqual(len(fps.dedupe_segments(segs + segs)), 4)

    def test_find_node_by_mac(self):
        self.assertEqual(fps.find_node_by_mac(self.fp, "02:00:00:00:00:02".upper()), "node-2")
        self.assertIsNone(fps.find_node_by_mac(self.fp, "02:00:00:00:00:99"))

    def test_sanitize_node_id_unique(self):
        self.assertEqual(fps.sanitize_node_id("S3-1", []), "s3-1")
        self.assertEqual(fps.sanitize_node_id("Node 9!", ["node-9"]), "node-9-2")
        self.assertEqual(fps.sanitize_node_id("", []), "node")

    def test_default_floor_is_least_populated(self):
        fp = json.loads(json.dumps(self.fp))
        # example: floor 2 has 3 mesh nodes, floors 1 and 3 have 1 each -> lowest id wins
        self.assertEqual(fps.default_floor_id(fp), 1)
        fp["nodes"]["node-9"] = {"id": "node-9", "kind": "mesh", "floor": 1, "x": 1, "y": 1}
        fp["nodes"]["node-8"] = {"id": "node-8", "kind": "mesh", "floor": 1, "x": 2, "y": 2}
        self.assertEqual(fps.default_floor_id(fp), 3)

    def test_free_spot_avoids_existing_nodes(self):
        x, y = fps.free_spot(self.fp, 2, clearance=1.5)
        self.assertTrue(0 <= x <= 30 and 0 <= y <= 20)
        for n in self.fp["nodes"].values():
            if n["floor"] == 2:
                self.assertGreaterEqual(((n["x"] - x) ** 2 + (n["y"] - y) ** 2) ** 0.5, 1.5)


if __name__ == "__main__":
    unittest.main()
