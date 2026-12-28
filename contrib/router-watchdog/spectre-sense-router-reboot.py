#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Guarded Archer C7 router reboot / watchdog for Spectre-Sense.

Credentials live outside the repo in ~/.config/spectre-sense/router.env (chmod 600):
  SPECTRE_ROUTER_URL=http://192.168.50.1
  SPECTRE_ROUTER_USER=admin
  SPECTRE_ROUTER_PASS=...

Modes:
  status      read-only health report (logs into router, does not reboot)
  watchdog    reboot only if all mesh nodes are stale/offline and the viewer is
              idle (no recording/training), subject to a cooldown
  reboot      guarded manual reboot (refuses while recording/training unless
              --force); --dry-run shows the decision without rebooting

IP changes after a reboot are harmless: the collector keys nodes by MAC, the
viewer maps MAC -> floorplan node ID, sessions store node/link IDs, and the
floorplan has no node IPs. Router src_ip only appears as live diagnostic data.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

BASE = Path(os.environ.get("SPECTRE_BASE_DIR", str(Path.home() / ".local" / "share" / "spectre-sense")))
LATEST = BASE / "latest.json"
FLOORPLAN = Path(os.environ.get("SPECTRE_FLOORPLAN", str(BASE / "viewer" / "floorplan.json")))
ROUTER_ENV = Path(os.environ.get("SPECTRE_ROUTER_ENV", str(Path.home() / ".config" / "spectre-sense" / "router.env")))
STATE_PATH = BASE / "router_reboot_state.json"
LOG_PATH = BASE / "logs" / "router_reboot.log"
VIEWER = os.environ.get("SPECTRE_VIEWER_URL", "http://127.0.0.1:8090").rstrip("/")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(msg: str) -> None:
    line = now_iso() + " " + msg
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def load_router_config() -> dict[str, str]:
    cfg: dict[str, str] = {}
    if ROUTER_ENV.exists():
        for raw in ROUTER_ENV.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            cfg[k.strip()] = v
    for key in ("SPECTRE_ROUTER_URL", "SPECTRE_ROUTER_USER", "SPECTRE_ROUTER_PASS"):
        if os.environ.get(key):
            cfg[key] = os.environ[key]
    url = cfg.get("SPECTRE_ROUTER_URL", "http://192.168.50.1").rstrip("/")
    user = cfg.get("SPECTRE_ROUTER_USER", "admin")
    pw = cfg.get("SPECTRE_ROUTER_PASS", "")
    if not pw:
        raise RuntimeError("Router password missing; create " + str(ROUTER_ENV) + " with SPECTRE_ROUTER_PASS")
    return {"url": url, "user": user, "password": pw}


def _js_escape(s: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "@*_+-./") else "%%%02X" % ord(ch) for ch in s)


def _json_url(path: str, timeout: float = 3.0) -> Any:
    try:
        with urllib.request.urlopen(VIEWER + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def recorder_state() -> str | None:
    d = _json_url("/api/record/status")
    return str(d.get("state")) if isinstance(d, dict) and d.get("state") else None


def training_running() -> bool | None:
    d = _json_url("/api/model/status")
    if not isinstance(d, dict):
        return None
    return bool((d.get("training") or {}).get("running"))


def floorplan_mesh_macs() -> set[str]:
    try:
        fp = json.loads(FLOORPLAN.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out = set()
    for n in (fp.get("nodes") or {}).values():
        if isinstance(n, dict) and n.get("kind") == "mesh" and n.get("mac"):
            out.add(str(n["mac"]).lower())
    return out


def node_health() -> dict[str, Any]:
    mesh_macs = floorplan_mesh_macs()
    latest: dict[str, Any] = {}
    try:
        latest = json.loads(LATEST.read_text(encoding="utf-8"))
    except Exception:
        pass
    nodes = latest.get("nodes") or {}
    online = 0
    ages: list[float] = []
    links_online = 0
    missing = 0
    for mac in sorted(mesh_macs):
        e = nodes.get(mac)
        if not isinstance(e, dict):
            missing += 1
            ages.append(99999.0)
            continue
        age = float(e.get("age_s") if e.get("age_s") is not None else 99999.0)
        ages.append(age)
        if bool(e.get("online")) and age <= 6.0:
            online += 1
            tel = e.get("telemetry") or {}
            if tel.get("links"):
                links_online += 1
    snap_age = time.time() - float(latest.get("updated_epoch") or 0.0)
    return {
        "expected": len(mesh_macs),
        "online": online,
        "links_online": links_online,
        "missing": missing,
        "min_age_s": round(min(ages), 1) if ages else 99999.0,
        "snapshot_age_s": round(snap_age, 2),
    }


def load_state() -> dict[str, Any]:
    try:
        d = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_state(updates: dict[str, Any]) -> None:
    state = load_state()
    state.update(updates)
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        tmp.replace(STATE_PATH)
    except OSError as exc:
        log("could not write state file: " + str(exc))



class Router:
    """TP-Link Archer C7 MD5-cookie Basic auth client."""

    def __init__(self, url: str, user: str, password: str, timeout: float = 6.0) -> None:
        self.url = url.rstrip("/")
        self.user = user
        self.password = password
        self.timeout = timeout
        self.token: str | None = None
        self.cookie = self._make_cookie()

    def _make_cookie(self) -> str:
        md5 = hashlib.md5(self.password.encode("utf-8")).hexdigest()
        auth = "Basic " + base64.b64encode((self.user + ":" + md5).encode("utf-8")).decode("ascii")
        return "Authorization=" + _js_escape(auth)

    def _request(self, path: str, referer: str | None = None) -> str:
        headers = {"Cookie": self.cookie}
        if referer:
            headers["Referer"] = referer
        req = urllib.request.Request(self.url + path, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return r.read().decode("latin1", "replace")

    def login(self) -> str:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                body = self._request("/userRpm/LoginRpm.htm?Save=Save")
            except Exception as exc:
                last_err = exc
                time.sleep(1.0)
                continue
            m = re.search(r"/([A-Z0-9]{16})/userRpm/Index\.htm", body)
            if m:
                self.token = m.group(1)
                return self.token
            last_err = RuntimeError("router login failed (expected 16-char session token)")
            time.sleep(1.0)
        raise last_err or RuntimeError("router login failed")

    def page(self, page: str) -> str:
        if not self.token:
            self.login()
        ref = f"{self.url}/{self.token}/userRpm/Index.htm"
        return self._request(f"/{self.token}/userRpm/{page}", referer=ref)

    def reboot(self) -> str:
        self.token = None
        self.login()
        return self.page("SysRebootRpm.htm?Reboot=Reboot")

    def summary(self) -> dict[str, Any]:
        self.token = None
        self.login()
        status = self.page("StatusRpm.htm")
        stations = self.page("WlanStationRpm.htm")
        out: dict[str, Any] = {"authenticated": True}
        m = re.search(r"var statusPara = new Array\((.*?)\);", status, re.S)
        if m:
            vals = re.findall(r'"(?:\\.|[^"])*"|-?\d+', m.group(1))
            if len(vals) > 7:
                out["firmware"] = vals[6].strip('"')
                out["hardware"] = vals[7].strip('"')
            if len(vals) > 5:
                try:
                    out["uptime_s"] = int(vals[5])
                except ValueError:
                    pass
        m = re.search(r"var wlanPara = new Array\((.*?)\);", status, re.S)
        if m:
            vals = re.findall(r'"(?:\\.|[^"])*"|-?\d+', m.group(1))
            if len(vals) >= 4:
                out["wlan_radio_enabled"] = bool(int(vals[0]))
                out["ssid"] = vals[1].strip('"')
                out["channel"] = int(vals[2])
                out["mode"] = int(vals[3])
        m = re.search(r"var wlanHostPara = new Array\((.*?)\);", stations, re.S)
        if m:
            vals = re.findall(r"-?\d+", m.group(1))
            if vals:
                out["connected_stations"] = int(vals[0])
        return out




def cmd_status() -> int:
    cfg = load_router_config()
    health = node_health()
    rec = recorder_state()
    train = training_running()
    out: dict[str, Any] = {
        "time": now_iso(),
        "nodes": health,
        "recorder_state": rec,
        "training_running": train,
        "last_reboot": load_state().get("last_reboot_epoch"),
    }
    try:
        out["router"] = Router(cfg["url"], cfg["user"], cfg["password"]).summary()
    except Exception as exc:
        out["router_error"] = str(exc)
    log("STATUS " + json.dumps(out, sort_keys=True))
    return 0


def _viewer_safe(rec: str | None, train: bool | None) -> tuple[bool, str]:
    if rec is None:
        return False, "viewer /api/record/status unavailable"
    if rec != "idle":
        return False, "recording state=" + str(rec)
    if train is None:
        return False, "viewer /api/model/status unavailable"
    if train:
        return False, "training is running"
    return True, "viewer idle"


def cmd_watchdog(args: argparse.Namespace) -> int:
    health = node_health()
    rec = recorder_state()
    train = training_running()
    safe, why_safe = _viewer_safe(rec, train)
    if health["expected"] <= 0:
        log("WATCHDOG skip: floorplan mesh nodes unavailable")
        return 0
    if not safe:
        log("WATCHDOG skip: " + why_safe)
        return 0
    if health["online"] > 0:
        log("WATCHDOG skip: " + str(health["online"]) + "/" + str(health["expected"]) +
            " mesh nodes online; no reboot needed")
        return 0
    if health["snapshot_age_s"] > 15.0:
        log("WATCHDOG skip: collector snapshot stale (" + str(health["snapshot_age_s"]) +
            "s); issue is collector/PC, not router radio")
        return 0
    if health["min_age_s"] < float(args.stale_seconds):
        log("WATCHDOG skip: nodes offline only " + str(health["min_age_s"]) +
            "s (< " + str(args.stale_seconds) + "s)")
        return 0
    last = float(load_state().get("last_reboot_epoch") or 0.0)
    elapsed = time.time() - last
    if last > 0 and elapsed < float(args.min_interval_hours) * 3600.0:
        log("WATCHDOG skip: cooldown " + str(round(elapsed / 60.0, 1)) + "min since last reboot")
        return 0
    reason = ("all " + str(health["expected"]) + " mesh nodes offline/stale " +
              str(health["min_age_s"]) + "s; viewer idle")
    cfg = load_router_config()
    router = Router(cfg["url"], cfg["user"], cfg["password"])
    try:
        summary = router.summary()
        if summary.get("wlan_radio_enabled") is False:
            log("WATCHDOG skip: router reports wireless radio disabled while all nodes are "
                "offline; check the back-panel switch/contact or router firmware "
                "(a reboot alone may not restore this state)")
            return 0
    except Exception as exc:
        log("WATCHDOG router status check failed: " + str(exc) + "; attempting reboot anyway")
    if args.dry_run:
        log("WATCHDOG dry-run: would reboot router (" + reason + ")")
        return 0
    try:
        router.reboot()
    except Exception as exc:
        log("WATCHDOG reboot request failed: " + str(exc))
        return 1
    save_state({"last_reboot_epoch": time.time(), "last_reboot_at": now_iso(),
                "mode": "watchdog", "reason": reason, "nodes": health})
    log("WATCHDOG reboot requested: " + reason)
    return 0


def cmd_reboot(args: argparse.Namespace) -> int:
    rec = recorder_state()
    train = training_running()
    safe, why_safe = _viewer_safe(rec, train)
    if not safe and not args.force:
        log("REBOOT refused: " + why_safe + " (use --force to override)")
        return 1
    if args.dry_run:
        log("REBOOT dry-run: would request router reboot")
        return 0
    cfg = load_router_config()
    try:
        Router(cfg["url"], cfg["user"], cfg["password"]).reboot()
    except Exception as exc:
        log("REBOOT request failed: " + str(exc))
        return 1
    save_state({"last_reboot_epoch": time.time(), "last_reboot_at": now_iso(),
                "mode": "manual", "reason": "manual reboot", "nodes": node_health()})
    log("REBOOT request sent to router")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Guarded Spectre-Sense Archer C7 router reboot helper")
    ap.add_argument("mode", nargs="?", default="status", choices=["status", "watchdog", "reboot"])
    ap.add_argument("--dry-run", action="store_true", help="decide/log without rebooting")
    ap.add_argument("--force", action="store_true", help="allow manual reboot during recording/training")
    ap.add_argument("--stale-seconds", type=float, default=120.0,
                    help="nodes must be offline at least this long for watchdog")
    ap.add_argument("--min-interval-hours", type=float, default=0.25,
                    help="watchdog cooldown between automatic reboots (default 15 min)")
    args = ap.parse_args()
    try:
        if args.mode == "status":
            return cmd_status()
        if args.mode == "watchdog":
            return cmd_watchdog(args)
        return cmd_reboot(args)
    except Exception as exc:
        log("ERROR " + str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())


