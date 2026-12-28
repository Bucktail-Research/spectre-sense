#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Push firmware OTA to Spectre-Sense nodes (one at a time, verified).

Examples:
  tools/push-ota.py --list
  tools/push-ota.py node-3                   # canary
  tools/push-ota.py --all                    # remaining online nodes
  tools/push-ota.py --all --dry-run

The target version comes from firmware/version.h (single source of truth) and the
per-node build variant comes from the node's /status (`board` field), falling back
to `chip`. Override with --force-kind or an optional (git-ignored)
config/nodes.local.json: {"kinds": {"<mac>": "s3|xiao|esp32"}}.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASE = Path(os.environ.get(
    "SPECTRE_BASE_DIR", str(Path.home() / ".local" / "share" / "spectre-sense")))
LATEST = Path(os.environ.get("SPECTRE_LATEST_PATH", str(BASE / "latest.json")))


def _fw_version() -> str:
    hdr = REPO / "firmware" / "version.h"
    text = hdr.read_text(encoding="utf-8")
    parts = []
    for key in ("MAJOR", "MINOR", "PATCH"):
        m = re.search(r"#define\s+SPECTRE_FW_%s\s+(\d+)" % key, text)
        if not m:
            raise SystemExit("cannot read SPECTRE_FW_%s from %s" % (key, hdr))
        parts.append(m.group(1))
    return ".".join(parts)


FW_VERSION = os.environ.get("SPECTRE_FW_VERSION") or _fw_version()
TARGET_FW = "spectre-sense-v" + FW_VERSION
# Builds made before the project rename report the old version string.
_LEGACY_FW_PREFIX = "csi" "-mesh-"  # pre-rename builds still report this prefix
FW_ALIASES = {TARGET_FW, _LEGACY_FW_PREFIX + "v" + FW_VERSION}
BIN_DIR = Path(os.environ.get(
    "SPECTRE_FW_BIN_DIR",
    str(REPO / "firmware" / "builds" / ("v" + ".".join(FW_VERSION.split(".")[:2])))))
BIN_FILES = {
    "s3": BIN_DIR / ("spectre-sense-s3-v%s-ota.bin" % FW_VERSION),
    "xiao": BIN_DIR / ("spectre-sense-xiao-s3-v%s-ota.bin" % FW_VERSION),
    "esp32": BIN_DIR / ("spectre-sense-esp32-v%s-ota.bin" % FW_VERSION),
}


def is_target_fw(fw) -> bool:
    return str(fw or "") in FW_ALIASES


def _local_kinds() -> dict:
    """Optional per-install MAC -> build map from config/nodes.local.json."""
    for path in (REPO / "config" / "nodes.local.json",
                 Path.home() / ".config" / "spectre-sense" / "nodes.local.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict):
            data = raw.get("kinds") if isinstance(raw.get("kinds"), dict) else raw
            return {str(k).lower(): str(v) for k, v in data.items()}
    return {}


def read_latest() -> dict:
    try:
        return json.loads(LATEST.read_text(encoding="utf-8"))
    except Exception:
        return {"nodes": {}}


def load_nodes() -> list[dict]:
    snap = read_latest()
    out = []
    for mac, e in (snap.get("nodes") or {}).items():
        tel = e.get("telemetry") or {}
        out.append({"mac": str(mac).lower(), "name": tel.get("node") or str(mac),
                    "ip": e.get("src_ip") or tel.get("ip"), "online": bool(e.get("online")),
                    "age_s": e.get("age_s"), "fw": tel.get("fw"), "protocol": tel.get("protocol"),
                    "links": len(tel.get("links") or {})})
    out.sort(key=lambda n: n["name"])
    return out


def get_status(ip: str, timeout: float = 3.0) -> dict:
    with urllib.request.urlopen(f"http://{ip}:8080/status", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def choose_kind(node: dict, force: str | None) -> str:
    if force:
        return force
    local = _local_kinds().get(node["mac"])
    if local in BIN_FILES:
        return local
    try:
        st = get_status(node["ip"])
    except Exception:
        st = {}
    board = str(st.get("board") or "")
    if board in BIN_FILES:
        return board
    chip = str(st.get("chip") or "")
    if chip == "esp32":
        return "esp32"
    if chip == "esp32s3":
        return "s3"
    raise RuntimeError(f"cannot determine build for {node['name']} ({node['mac']}); pass --force-kind")


def push_bin(ip: str, path: Path) -> str:
    data = path.read_bytes()
    boundary = "----SPSN" + uuid.uuid4().hex
    b = boundary.encode()
    body = (b"--" + b + b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" +
            path.name.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" + data +
            b"\r\n--" + b + b"--\r\n")
    req = urllib.request.Request(f"http://{ip}:8080/update", data=body, method="POST",
                                 headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                                          "Content-Length": str(len(body))})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def wait_for_fw(ip: str, mac: str, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    last = None
    while time.time() < deadline:
        try:
            st = get_status(ip, timeout=3.0)
            last = st
            if is_target_fw(st.get("fw")):
                return st
        except Exception as exc:
            last_err = exc
            # IP may have changed after reboot: try the collector's latest src_ip
            for n in load_nodes():
                if n["mac"] == mac and n["online"] and n["ip"] and n["ip"] != ip:
                    try:
                        st = get_status(n["ip"], timeout=2.0)
                        if is_target_fw(st.get("fw")):
                            return st
                    except Exception:
                        pass
        time.sleep(1.0)
    raise RuntimeError(f"node did not report {TARGET_FW} within {timeout:.0f}s (last={last}, err={last_err})")


def wait_for_collector(mac: str, timeout: float = 30.0) -> dict | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        snap = read_latest()
        e = (snap.get("nodes") or {}).get(mac)
        if e:
            tel = e.get("telemetry") or {}
            if is_target_fw(tel.get("fw")) and tel.get("protocol") == 3:
                return e
        time.sleep(0.5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Push v3 firmware OTA to CSI mesh nodes")
    ap.add_argument("selectors", nargs="*", help="node names or MACs")
    ap.add_argument("--all", action="store_true", help="all nodes in latest.json")
    ap.add_argument("--list", action="store_true", help="list nodes and exit")
    ap.add_argument("--force", action="store_true", help="re-push even if already on target firmware")
    ap.add_argument("--force-kind", choices=["s3", "xiao", "esp32"], default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    args = ap.parse_args()

    nodes = load_nodes()
    if args.list or (not args.all and not args.selectors):
        print(f"{'name':10} {'mac':18} {'ip':16} {'online':7} {'fw':16} {'proto':5} {'links':5} age_s")
        for n in nodes:
            print(f"{n['name']:10} {n['mac']:18} {str(n['ip']):16} {str(n['online']):7} {str(n['fw']):16} {str(n['protocol']):5} {n['links']:5} {n['age_s']}")
        if args.list or not args.all and not args.selectors:
            return 0

    sel = []
    if args.all:
        sel = list(nodes)
    else:
        for s in args.selectors:
            s_l = s.lower()
            m = [n for n in nodes if n["name"].lower() == s_l or n["mac"] == s_l]
            if not m:
                print(f"ERROR: no node matches {s!r}")
                return 2
            sel.append(m[0])

    failures = 0
    for n in sel:
        print(f"\n=== {n['name']}  mac={n['mac']}  ip={n['ip']}  fw={n['fw']}  proto={n['protocol']}  links={n['links']} ===")
        if not n["online"] or not n["ip"]:
            print("  SKIP: node is not online in latest.json")
            failures += 1
            if not args.continue_on_error:
                break
            continue
        if is_target_fw(n["fw"]) and n["protocol"] == 3 and not args.force:
            print("  SKIP: already on target firmware")
            continue
        try:
            kind = choose_kind(n, args.force_kind)
            binf = BIN_FILES[kind]
            if not binf.exists():
                raise RuntimeError(f"missing binary {binf}")
            print(f"  plan: {kind} -> {binf.name} ({binf.stat().st_size} bytes)")
            if args.dry_run:
                continue
            pre = get_status(n["ip"])
            print(f"  pre: fw={pre.get('fw')} chip={pre.get('chip')} partition={pre.get('partition')} heap={pre.get('heap')}")
            t0 = time.time()
            resp = push_bin(n["ip"], binf)
            print(f"  upload response: {resp.strip()} ({time.time()-t0:.1f}s)")
            st = wait_for_fw(n["ip"], n["mac"], timeout=60.0)
            print(f"  rebooted: fw={st.get('fw')} node={st.get('node')} ip={st.get('ip')} heap={st.get('heap')} partition={st.get('partition')}")
            ent = wait_for_collector(n["mac"], timeout=30.0)
            if ent is None:
                raise RuntimeError("node rebooted but collector has not seen protocol-3 telemetry yet")
            tel = ent.get("telemetry") or {}
            links = tel.get("links") or {}
            sample = next(iter(links.values()), {})
            print(f"  collector: rate={ent.get('rate_hz')}Hz links={len(links)} proto={tel.get('protocol')} "
                  f"beacon={tel.get('beacon_ms')}ms ping={tel.get('ping_ms')}ms udp={tel.get('udp_ms')}ms "
                  f"amp_bins={len(sample.get('amp') or [])}")
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {exc}")
            if not args.continue_on_error:
                print("Stopping (use --continue-on-error to continue).")
                break
    print("\nDone. failures=" + str(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
