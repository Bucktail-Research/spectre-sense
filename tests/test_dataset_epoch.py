# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Unit tests for viewer/dataset_epoch.py layout + time filtering (stdlib unittest).

Run:  python3 -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "viewer"))
import dataset_epoch as de  # noqa: E402

CUTOFF = 1000.0
CFG = {"cutoff_epoch": CUTOFF, "require_fresh_empty": True,
       "require_layout_match": True, "allow_unknown_layout": False,
       "allow_precutoff_empty_calibration": False}
REV_NEW = "rev-new-layout"
REV_OLD = "rev-old-layout"


def _session(sid, start, rev=None, empty=False):
    label = {"present": 0, "activity": "empty"} if empty else {"present": 1, "activity": "standing"}
    links = {"n1__n2": {"rx_id": "n1", "tx_id": "n2", "amp": [1.0, 2.0]}}
    rec = {"session_id": sid, "frame_idx": 0, "captured_at": "x",
           "updated_epoch": start, "label": label, "links": links}
    if rev:
        rec["floorplan_rev"] = rev
    return {"session_id": sid, "label": label, "frames": [rec]}


class DatasetEpochLayoutTest(unittest.TestCase):
    def test_layout_filter_drops_other_rev_and_keeps_current(self):
        sessions = [
            _session("old-occ", CUTOFF + 10, REV_OLD),
            _session("new-occ", CUTOFF + 20, REV_NEW),
        ]
        ep = de.filter_sessions(sessions, CFG, current_rev=REV_NEW)
        self.assertEqual([s["session_id"] for s in ep["sessions"]], ["new-occ"])
        self.assertEqual(ep["dropped_layout_ids"], ["old-occ"])
        self.assertEqual(ep["dropped_unknown_layout_ids"], [])
        self.assertEqual(ep["layout_rev"], REV_NEW)

    def test_legacy_sessions_without_rev_are_dropped_by_default(self):
        sessions = [_session("legacy", CUTOFF + 10, None)]
        ep = de.filter_sessions(sessions, CFG, current_rev=REV_NEW)
        self.assertEqual(ep["sessions"], [])
        self.assertEqual(ep["dropped_unknown_layout_ids"], ["legacy"])

    def test_allow_unknown_layout_keeps_legacy_sessions(self):
        cfg = dict(CFG, allow_unknown_layout=True)
        sessions = [_session("legacy", CUTOFF + 10, None), _session("old", CUTOFF + 10, REV_OLD)]
        ep = de.filter_sessions(sessions, cfg, current_rev=REV_NEW)
        self.assertEqual([s["session_id"] for s in ep["sessions"]], ["legacy"])
        self.assertEqual(ep["dropped_layout_ids"], ["old"])

    def test_no_current_rev_keeps_old_behaviour(self):
        sessions = [_session("legacy", CUTOFF + 10, None)]
        ep = de.filter_sessions(sessions, CFG, current_rev=None)
        self.assertEqual(ep["kept_count"], 1)
        self.assertFalse(ep["layout_filter"])

    def test_require_layout_match_off_disables_layout_filter(self):
        cfg = dict(CFG, require_layout_match=False)
        sessions = [_session("old", CUTOFF + 10, REV_OLD)]
        ep = de.filter_sessions(sessions, cfg, current_rev=REV_NEW)
        self.assertEqual(ep["kept_count"], 1)

    def test_empty_session_from_old_layout_is_not_calibration(self):
        sessions = [
            _session("old-empty", CUTOFF + 5, REV_OLD, empty=True),
            _session("old-occ", CUTOFF + 10, REV_OLD),
        ]
        ep = de.filter_sessions(sessions, CFG, current_rev=REV_NEW)
        self.assertEqual(ep["empty_sessions"], [])
        self.assertEqual(ep["precutoff_empty_sessions"], [])
        self.assertEqual(ep["layout_dropped_empty_ids"], ["old-empty"])
        with self.assertRaises(RuntimeError) as ctx:
            de.require_fresh_empty(ep, CFG)
        self.assertIn("current floorplan layout", str(ctx.exception))
        self.assertIn(REV_NEW, str(ctx.exception))
        self.assertIn("old-empty", str(ctx.exception))

    def test_current_layout_empty_is_fresh_baseline(self):
        sessions = [
            _session("new-empty", CUTOFF + 5, REV_NEW, empty=True),
            _session("new-occ", CUTOFF + 10, REV_NEW),
        ]
        ep = de.filter_sessions(sessions, CFG, current_rev=REV_NEW)
        self.assertEqual(ep["empty_ids"], ["new-empty"])
        self.assertEqual(de.require_fresh_empty(ep, CFG)[0]["session_id"], "new-empty")

    def test_precutoff_empty_fallback_must_match_layout(self):
        cfg = dict(CFG, allow_precutoff_empty_calibration=True)
        sessions = [
            _session("prec-empty-old-layout", CUTOFF - 10, REV_OLD, empty=True),
            _session("prec-empty-cur-layout", CUTOFF - 5, REV_NEW, empty=True),
        ]
        ep = de.filter_sessions(sessions, cfg, current_rev=REV_NEW)
        self.assertEqual(ep["precutoff_empty_ids"], ["prec-empty-cur-layout"])
        cal, source = de.calibration_empty_sessions(ep, cfg)
        self.assertEqual(source, "precutoff_empty_fallback")
        self.assertEqual([s["session_id"] for s in cal], ["prec-empty-cur-layout"])

    def test_session_floorplan_rev_reads_frames(self):
        s = {"session_id": "x", "frames": [{"floorplan_rev": REV_OLD}, {"floorplan_rev": REV_NEW},
                                           {"floorplan_rev": REV_NEW}]}
        self.assertEqual(de.session_floorplan_rev(s), REV_NEW)
        self.assertIsNone(de.session_floorplan_rev({"session_id": "y", "frames": [{}]}))


if __name__ == "__main__":
    unittest.main()
