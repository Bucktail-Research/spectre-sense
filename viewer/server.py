#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""
Spectre-Sense v3 live viewer / training recorder / inference server.
Fixes: incremental session index cache, background 10 Hz inference thread, no session
re-parsing in /api/live, calibrated same-floor activity heatmaps.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import mimetypes
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

VIEWER_DIR = Path(os.environ.get("SPECTRE_VIEWER_DIR", Path(__file__).resolve().parent))
STATIC_DIR = VIEWER_DIR / "static"

sys.path.insert(0, str(VIEWER_DIR))
import spectre_paths as sp  # noqa: E402
import floorplan_schema as fps  # noqa: E402

FLOORPLAN_PATH = Path(os.environ.get("SPECTRE_FLOORPLAN", str(VIEWER_DIR / "floorplan.json")))
BASE_DIR = sp.base_dir()
LATEST_PATH = Path(os.environ.get("SPECTRE_LATEST_PATH", str(BASE_DIR / "latest.json")))
TRAINING_DIR = Path(os.environ.get("SPECTRE_TRAINING_DIR", str(BASE_DIR / "training")))
SESSIONS_JSONL = TRAINING_DIR / "sessions.jsonl"
MODELS_DIR = Path(os.environ.get("SPECTRE_MODELS_DIR", str(BASE_DIR / "models")))
MODEL_PATH = MODELS_DIR / "latest.joblib"
MODEL_META_PATH = MODELS_DIR / "latest_meta.json"
GEO_MODEL_PATH = MODELS_DIR / "geo_latest.joblib"
GEO_META_PATH = MODELS_DIR / "geo_latest_meta.json"
TRAIN_SCRIPT = Path(os.environ.get("SPECTRE_TRAIN_SCRIPT", str(sp.bin_dir() / "spectre-sense-train.py")))
GEO_TRAIN_SCRIPT = Path(os.environ.get("SPECTRE_GEO_TRAIN_SCRIPT", str(sp.bin_dir() / "spectre-sense-geo-train.py")))
TRAIN_PYTHON = os.environ.get("SPECTRE_TRAIN_PYTHON", str(BASE_DIR / "venv" / "bin" / "python"))
try:
    import csi_features as cf
except Exception as _exc:  # pragma: no cover
    cf = None
    print("csi_features unavailable:", _exc, flush=True)
try:
    import joblib  # noqa: F401
    ML_AVAILABLE = cf is not None
except Exception:
    ML_AVAILABLE = False
try:
    import geo_model as gm
except Exception as _exc:  # pragma: no cover
    gm = None
    print("geo_model unavailable:", _exc, flush=True)

HOST = os.environ.get("SPECTRE_HOST", "0.0.0.0")
PORT = int(os.environ.get("SPECTRE_PORT", "8090"))
GRID_W = 40
GRID_H = 26
NUM_BINS = cf.NUM_BINS if cf else 32
MODEL_BINS = cf.MODEL_BINS if cf else 16


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def read_latest_snapshot() -> dict[str, Any]:
    for _ in range(3):
        try:
            raw = LATEST_PATH.read_text(encoding="utf-8")
            return json.loads(raw)
        except FileNotFoundError:
            return {"updated": None, "updated_epoch": 0, "packets_total": 0, "packets_bad": 0, "nodes": {}}
        except (json.JSONDecodeError, OSError):
            time.sleep(0.01)
    return {"updated": None, "updated_epoch": 0, "packets_total": 0, "packets_bad": 0, "nodes": {}}


def unpaired_live_nodes(snapshot: dict[str, Any], fp: dict[str, Any]) -> list[dict[str, Any]]:
    """Nodes the collector currently hears that are not on the floorplan yet."""
    paired = {
        str(n.get("mac") or "").strip().lower()
        for n in (fp.get("nodes") or {}).values()
        if isinstance(n, dict) and n.get("mac")
    }
    out: list[dict[str, Any]] = []
    for mac, entry in (snapshot.get("nodes") or {}).items():
        mac_l = str(mac).lower()
        if mac_l in paired or not isinstance(entry, dict):
            continue
        tel = entry.get("telemetry") or {}
        age_s = entry.get("age_s")
        online = bool(entry.get("online")) and age_s is not None and float(age_s) <= 6.0
        out.append({
            "mac": mac_l,
            "name": str(tel.get("node") or tel.get("name") or mac_l),
            "fw": tel.get("fw"),
            "protocol": tel.get("protocol"),
            "ip": entry.get("src_ip"),
            "online": online,
            "age_s": age_s,
            "rate_hz": entry.get("rate_hz"),
            "links": len(tel.get("links") or {}),
            "ch": tel.get("ch"),
        })
    out.sort(key=lambda d: (not d["online"], str(d["name"]).lower()))
    return out


# ------------------------------------------------------------- firmware ------
_DEFAULT_FW_VARIANTS: dict[str, dict[str, str]] = {
    "esp32": {"label": "ESP32 (classic)", "chip": "ESP32", "file": "esp32"},
    "s3": {"label": "ESP32-S3 (DevKit / Heltec)", "chip": "ESP32-S3", "file": "s3"},
    "xiao": {"label": "XIAO ESP32-S3", "chip": "ESP32-S3", "file": "xiao"},
}


def fw_targets(root: Path | None = None) -> dict[str, dict[str, str]]:
    """Firmware variants: firmware/targets.json when present, else built-in defaults."""
    root = root or firmware_root()
    try:
        data = json.loads((root / "targets.json").read_text(encoding="utf-8"))
        out: dict[str, dict[str, str]] = {}
        for entry in (data.get("targets") or []):
            if not isinstance(entry, dict):
                continue
            key = str(entry.get("key") or "").strip()
            if not key:
                continue
            out[key] = {
                "label": str(entry.get("label") or key),
                "chip": str(entry.get("chip_family") or entry.get("chip") or "ESP32"),
                "file": str(entry.get("file") or key),
            }
        if out:
            return out
    except (OSError, ValueError):
        pass
    return dict(_DEFAULT_FW_VARIANTS)


def firmware_root() -> Path:
    """Directory holding version.h and builds/vX.Y/*.bin (installed copy or repo)."""
    env = os.environ.get("SPECTRE_FIRMWARE_DIR")
    if env:
        return Path(env).expanduser()
    for cand in (BASE_DIR / "firmware", Path(__file__).resolve().parent.parent / "firmware"):
        if cand.is_dir():
            return cand
    return BASE_DIR / "firmware"


def firmware_version(root: Path | None = None) -> str | None:
    root = root or firmware_root()
    try:
        text = (root / "version.h").read_text(encoding="utf-8")
    except OSError:
        return None
    parts = []
    for key in ("MAJOR", "MINOR", "PATCH"):
        m = re.search(r"#define\s+SPECTRE_FW_%s\s+(\d+)" % key, text)
        if not m:
            return None
        parts.append(m.group(1))
    return ".".join(parts)


def firmware_bin_path(variant: str, kind: str = "merged", root: Path | None = None) -> Path | None:
    root = root or firmware_root()
    meta = fw_targets(root).get(variant)
    ver = firmware_version(root)
    if not meta or not ver or kind not in ("merged", "ota"):
        return None
    path = (root / "builds" / ("v" + ".".join(ver.split(".")[:2])) /
            ("spectre-sense-%s-v%s-%s.bin" % (meta["file"], ver, kind)))
    return path if path.is_file() else None


def firmware_status() -> dict[str, Any]:
    root = firmware_root()
    ver = firmware_version(root)
    out: dict[str, Any] = {
        "version": ver,
        "target_fw": ("spectre-sense-v" + ver) if ver else None,
        "root": str(root),
        "variants": {},
    }
    for key, meta in fw_targets(root).items():
        merged = firmware_bin_path(key, "merged", root)
        ota = firmware_bin_path(key, "ota", root)
        out["variants"][key] = {
            "key": key, "label": meta["label"], "chip": meta["chip"],
            "merged": merged.name if merged else None,
            "merged_size": merged.stat().st_size if merged else 0,
            "ota": ota.name if ota else None,
            "ota_size": ota.stat().st_size if ota else 0,
        }
    return out


def firmware_manifest(variant: str) -> dict[str, Any] | None:
    """ESP Web Tools manifest: one merged image flashed at offset 0."""
    meta = fw_targets().get(variant)
    ver = firmware_version()
    if not meta or not ver or firmware_bin_path(variant, "merged") is None:
        return None
    return {
        "name": "Spectre-Sense (%s)" % meta["label"],
        "version": ver,
        "new_install_prompt_erase": True,
        "builds": [{
            "chipFamily": meta["chip"],
            "parts": [{"path": "/api/firmware/bin?variant=%s&kind=merged" % variant, "offset": 0}],
        }],
    }


def _local_ipv4s() -> list[str]:
    ips: list[str] = []
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True,
                             text=True, timeout=3).stdout
        for m in re.finditer(r"\binet (\d+\.\d+\.\d+\.\d+)/", out):
            ips.append(m.group(1))
    except Exception:  # noqa: BLE001
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))  # routing lookup only; no packet is sent
        ips.append(sock.getsockname()[0])
        sock.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.append(info[4][0])
    except OSError:
        pass
    out: list[str] = []
    for ip in ips:
        if ip.startswith("127.") or ip.startswith("169.254."):
            continue
        if ip.startswith("172.") and 16 <= int(ip.split(".")[1]) <= 31:
            continue  # docker / bridge ranges
        if ip not in out:
            out.append(ip)
    return out


def _lan_ips() -> list[str]:
    """Local IPv4 addresses, most useful first: the subnet the nodes are on."""
    ips = _local_ipv4s()
    mesh_subnets: set[str] = set()
    try:
        snap = read_latest_snapshot()
        for entry in (snap.get("nodes") or {}).values():
            parts = str((entry or {}).get("src_ip") or "").split(".")
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                mesh_subnets.add(".".join(parts[:3]))
    except Exception:  # noqa: BLE001
        pass
    return sorted(ips, key=lambda ip: 0 if ".".join(ip.split(".")[:3]) in mesh_subnets else 1)


def _http_json(url: str, timeout: float = 3.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def ota_push(node_id: str, timeout: float = 90.0) -> dict[str, Any]:
    """Push the OTA image to a paired node over the LAN and wait for its reboot."""
    fp = FLOORPLAN.get_copy()
    node = (fp.get("nodes") or {}).get(node_id)
    if not isinstance(node, dict):
        raise KeyError(node_id)
    mac = str(node.get("mac") or "").strip().lower()
    if not mac:
        raise ValueError("node %s has no MAC in the floorplan" % node_id)
    target_fw = firmware_status().get("target_fw")
    if not target_fw:
        raise ValueError("no firmware build found on the server - run tools/build-firmware.sh first")
    entry = (read_latest_snapshot().get("nodes") or {}).get(mac) or {}
    ip = entry.get("src_ip")
    if not ip:
        raise ValueError("node %s has not been heard by the collector yet" % node_id)
    base = "http://%s:%d" % (ip, int(os.environ.get("SPECTRE_NODE_HTTP_PORT", "8080")))
    try:
        st = _http_json(base + "/status")
    except Exception as exc:  # noqa: BLE001 - report any connection problem to the UI
        raise ValueError("node %s did not answer at %s/status: %s" % (node_id, base, exc))
    fw_before = st.get("fw")
    variant = _node_kind_override(mac) or str(st.get("board") or "")
    if variant not in fw_targets():
        chip = str(st.get("chip") or "")
        variant = "esp32" if chip == "esp32" else ("s3" if chip == "esp32s3" else "")
    if variant not in fw_targets():
        raise ValueError("cannot determine the board type of %s (%s)" % (node_id, st.get("chip")))
    binf = firmware_bin_path(variant, "ota")
    if binf is None:
        raise ValueError("no OTA image for %s (%s)" % (variant, target_fw))
    payload = binf.read_bytes()
    boundary = "----SpectreSense" + uuid.uuid4().hex
    b = boundary.encode()
    body = (b"--" + b + b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" +
            binf.name.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" +
            payload + b"\r\n--" + b + b"--\r\n")
    req = urllib.request.Request(
        base + "/update", data=body, method="POST",
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                 "Content-Length": str(len(body))})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            upload_response = resp.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("firmware upload to %s failed: %s" % (node_id, exc))
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        time.sleep(1.0)
        try:
            st2 = _http_json(base + "/status", timeout=2.0)
        except Exception:  # noqa: BLE001 - node is rebooting
            last = None
            continue
        last = st2.get("fw")
        if st2.get("fw") == target_fw:
            return {"node": node_id, "variant": variant, "fw_before": fw_before,
                    "fw_after": st2.get("fw"), "upload_response": upload_response.strip()[:200]}
    raise ValueError("node %s did not report %s within %ds (last=%s)" % (node_id, target_fw, int(timeout), last))


MAX_CUSTOM_OTA = 4 * 1024 * 1024


def _ota_upload(base: str, payload: bytes, filename: str) -> str:
    boundary = "----SpectreSense" + uuid.uuid4().hex
    b = boundary.encode()
    body = (b"--" + b + b"\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" +
            filename.encode() + b"\"\r\nContent-Type: application/octet-stream\r\n\r\n" +
            payload + b"\r\n--" + b + b"--\r\n")
    req = urllib.request.Request(
        base + "/update", data=body, method="POST",
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary,
                 "Content-Length": str(len(body))})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8", "replace")


def ota_push_url(node_id: str, url: str, timeout: float = 90.0) -> dict[str, Any]:
    """Push a custom OTA image downloaded from a URL (e.g. a fork's release asset)."""
    url = str(url or "").strip()
    if not re.match(r"^https?://", url):
        raise ValueError("url must start with http:// or https://")
    fp = FLOORPLAN.get_copy()
    node = (fp.get("nodes") or {}).get(node_id)
    if not isinstance(node, dict):
        raise KeyError(node_id)
    mac = str(node.get("mac") or "").strip().lower()
    if not mac:
        raise ValueError("node %s has no MAC in the floorplan" % node_id)
    entry = (read_latest_snapshot().get("nodes") or {}).get(mac) or {}
    ip = entry.get("src_ip")
    if not ip:
        raise ValueError("node %s has not been heard by the collector yet" % node_id)
    base = "http://%s:%d" % (ip, int(os.environ.get("SPECTRE_NODE_HTTP_PORT", "8080")))
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "spectre-sense"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read(MAX_CUSTOM_OTA + 1)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("download failed: %s" % exc)
    if len(payload) > MAX_CUSTOM_OTA:
        raise ValueError("image is larger than %d bytes" % MAX_CUSTOM_OTA)
    if len(payload) < 100_000:
        raise ValueError("image looks too small (%d bytes)" % len(payload))
    if payload[0] != 0xE9:
        raise ValueError("not an ESP firmware image (missing 0xE9 magic byte)")
    try:
        st = _http_json(base + "/status")
    except Exception as exc:  # noqa: BLE001
        raise ValueError("node %s did not answer at %s/status: %s" % (node_id, base, exc))
    fw_before = st.get("fw")
    fname = (url.rsplit("/", 1)[-1].split("?")[0] or "custom-ota.bin")[:60]
    try:
        upload_response = _ota_upload(base, payload, fname)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("firmware upload to %s failed: %s" % (node_id, exc))
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        time.sleep(1.0)
        try:
            st2 = _http_json(base + "/status", timeout=2.0)
        except Exception:  # noqa: BLE001 - node is rebooting
            last = None
            continue
        last = st2.get("fw")
        if last and last != fw_before:
            return {"node": node_id, "fw_before": fw_before, "fw_after": last,
                    "bytes": len(payload), "upload_response": upload_response.strip()[:200]}
    raise ValueError("node %s did not come back with a new firmware within %ds (last=%s)"
                     % (node_id, int(timeout), last))


def _node_kind_override(mac: str) -> str | None:
    """Optional per-mac board override (config/nodes.local.json: {"kinds": {"<mac>": "xiao"}})."""
    mac_l = str(mac or "").strip().lower()
    if not mac_l:
        return None
    for path in (BASE_DIR / "config" / "nodes.local.json",
                 Path.home() / ".config" / "spectre-sense" / "nodes.local.json",
                 Path(__file__).resolve().parent.parent / "config" / "nodes.local.json"):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        data = raw.get("kinds") if isinstance(raw.get("kinds"), dict) else raw
        val = data.get(mac_l)
        if isinstance(val, str) and val in fw_targets():
            return val
    return None


_FW_NODES_CACHE: dict[str, Any] = {"t": 0.0, "rows": []}
_FW_NODES_TTL = 4.0  # seconds; several browser tabs poll this every few seconds


def firmware_nodes(timeout: float = 1.5) -> list[dict[str, Any]]:
    """Ask each paired mesh node's /status for its real firmware and board (cached)."""
    now = time.time()
    if _FW_NODES_CACHE["rows"] and now - float(_FW_NODES_CACHE["t"]) < _FW_NODES_TTL:
        return json.loads(json.dumps(_FW_NODES_CACHE["rows"]))
    fp = FLOORPLAN.get_copy()
    snap = read_latest_snapshot()
    port = int(os.environ.get("SPECTRE_NODE_HTTP_PORT", "8080"))
    rows: list[dict[str, Any]] = []
    for nid, n in (fp.get("nodes") or {}).items():
        if not isinstance(n, dict) or str(n.get("kind") or "mesh") != "mesh":
            continue
        mac = str(n.get("mac") or "").strip().lower()
        entry = (snap.get("nodes") or {}).get(mac) or {}
        rows.append({"id": nid, "label": n.get("label") or nid, "mac": mac,
                     "ip": entry.get("src_ip"), "online": bool(entry.get("online")),
                     "reachable": None, "fw": None, "board": None, "chip": None, "reset": None})

    def probe(row: dict[str, Any]) -> dict[str, Any]:
        if not row.get("ip"):
            row["reachable"] = False
            return row
        try:
            st = _http_json("http://%s:%d/status" % (row["ip"], port), timeout=timeout)
            row["reachable"] = True
            row["fw"] = st.get("fw")
            row["board"] = st.get("board")
            row["chip"] = st.get("chip")
            row["reset"] = st.get("reset")
        except Exception:  # noqa: BLE001
            row["reachable"] = False
        return row

    for row in rows:
        probe(row)
    _FW_NODES_CACHE["t"] = time.time()
    _FW_NODES_CACHE["rows"] = rows
    return json.loads(json.dumps(rows))


# ----------------------------------------------------- local serial / flash --
_SERIAL_PORT_RE = re.compile(r"^/dev/(tty(ACM|USB)\d+|serial/by-id/[A-Za-z0-9_.:+~-]+)$")


def _valid_serial_port(port: str) -> bool:
    return bool(_SERIAL_PORT_RE.match(str(port or "")))


def serial_ports() -> list[dict[str, Any]]:
    """USB serial ports visible to the machine running the viewer (not the browser)."""
    import glob
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*"):
        for path in sorted(glob.glob(pattern)):
            real = os.path.realpath(path)
            if real in seen:
                continue
            seen.add(real)
            info: dict[str, Any] = {
                "port": real, "by_id": path if "by-id" in path else None,
                "accessible": os.access(real, os.R_OK | os.W_OK),
                "vendor": "", "model": "", "serial": "",
            }
            try:
                text = subprocess.run(["udevadm", "info", "-q", "property", "-n", real],
                                      capture_output=True, text=True, timeout=2).stdout
                for line in text.splitlines():
                    if line.startswith("ID_VENDOR_ID="):
                        info["vendor"] = line.split("=", 1)[1]
                    elif line.startswith("ID_MODEL="):
                        info["model"] = line.split("=", 1)[1]
                    elif line.startswith("ID_SERIAL_SHORT="):
                        info["serial"] = line.split("=", 1)[1]
            except Exception:  # noqa: BLE001
                pass
            out.append(info)
    return out


def serial_send(port: str, text: str, wait_ms: int = 1500) -> dict[str, Any]:
    """Write text to a local USB serial port at 115200 8N1 and return what came back."""
    if not _valid_serial_port(port):
        raise ValueError("serial port must be /dev/ttyACM*, /dev/ttyUSB* or /dev/serial/by-id/*")
    text = str(text or "")
    if not text or len(text) > 4096:
        raise ValueError("text to send must be 1..4096 characters")
    wait_ms = max(200, min(5000, int(wait_ms or 1500)))
    try:
        import fcntl
        import select
        import termios
    except ImportError as exc:  # Windows
        raise ValueError("local serial is only supported on Linux/macOS (%s)" % exc)
    try:
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError("cannot open %s: %s" % (port, exc))
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0  # iflag
        attrs[1] = 0  # oflag
        attrs[2] = (attrs[2] & ~termios.CSIZE) | termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0  # lflag
        attrs[4] = termios.B115200
        attrs[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        # Drop DTR/RTS so UART-bridge boards (classic ESP32) do not reset on open.
        try:
            bits = int(termios.TIOCM_DTR | termios.TIOCM_RTS)
            fcntl.ioctl(fd, termios.TIOCMBIC, bits)
        except Exception:  # noqa: BLE001
            pass
        termios.tcflush(fd, termios.TCIFLUSH)
        time.sleep(0.15)
        for line in text.splitlines(keepends=True) or [text]:
            os.write(fd, line.encode("utf-8", "replace"))
            time.sleep(0.15)
        out = b""
        deadline = time.time() + wait_ms / 1000.0
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if not ready:
                continue
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                chunk = b""
            if chunk:
                out += chunk
        return {"ok": True, "port": port, "bytes_sent": len(text),
                "output": out.decode("utf-8", "replace")}
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def esptool_bin() -> str | None:
    """Find an esptool executable (env override, PATH, or arduino-cli's ESP32 package)."""
    import shutil
    cands: list[str] = []
    env = os.environ.get("SPECTRE_ESPTOOL")
    if env:
        cands.append(env)
    for name in ("esptool", "esptool.py"):
        found = shutil.which(name)
        if found:
            cands.append(found)
    roots = [Path.home() / ".arduino15" / "packages" / "esp32" / "tools" / "esptool_py"]
    arduino_dir = os.environ.get("ARDUINO_DIRECTORIES_DATA")
    if arduino_dir:
        roots.append(Path(arduino_dir) / "packages" / "esp32" / "tools" / "esptool_py")
    for root in roots:
        try:
            versions = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)
        except OSError:
            continue
        for ver in versions:
            for name in ("esptool", "esptool.py"):
                cand = ver / name
                if cand.is_file():
                    cands.append(str(cand))
    for cand in cands:
        if cand and os.path.isfile(cand):
            return cand
    return None


def flash_serial(port: str, variant: str, dry_run: bool = False, timeout: float = 150.0) -> dict[str, Any]:
    """Flash the merged image for a target over a local USB serial port (esptool)."""
    if not _valid_serial_port(port):
        raise ValueError("serial port must be /dev/ttyACM*, /dev/ttyUSB* or /dev/serial/by-id/*")
    targets = fw_targets()
    meta = targets.get(variant)
    if meta is None:
        raise ValueError("unknown firmware variant %r" % variant)
    merged = firmware_bin_path(variant, "merged")
    if merged is None:
        raise ValueError("no merged image for %s (run tools/build-firmware.sh)" % variant)
    exe = esptool_bin()
    chip = str(meta.get("chip") or "ESP32").lower().replace("-", "")
    args = [exe or "esptool", "--chip", chip, "--port", port, "--baud", "460800",
            "--before", "default-reset", "--after", "hard-reset",
            "write-flash", "0x0", str(merged)]
    if dry_run:
        return {"dry_run": True, "command": args, "target": variant, "esptool": exe}
    if exe is None:
        raise ValueError("esptool not found - install the arduino-cli ESP32 core or set SPECTRE_ESPTOOL")
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise ValueError("esptool timed out after %ds" % int(timeout))
    log = ((proc.stdout or "") + (proc.stderr or "")).strip()
    tail = "\n".join(log.splitlines()[-20:])
    if proc.returncode != 0:
        raise ValueError("esptool failed (exit %d):\n%s" % (proc.returncode, tail))
    return {"ok": True, "target": variant, "image": merged.name, "port": port, "log": tail}


class FloorplanStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.RLock()
        self.data: dict[str, Any] = {}
        self.mac_to_id: dict[str, str] = {}
        self.weights: dict[tuple[str, str], dict[int, list[tuple[int, float]]]] = {}
        self.load()

    def load(self) -> None:
        with self.lock:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        nodes = self.data.get("nodes", {})
        self.mac_to_id = {str(n["mac"]).lower(): nid for nid, n in nodes.items() if n.get("mac")}
        self._precompute_rti_weights()

    def _precompute_rti_weights(self) -> None:
        """Fresnel weights for node pairs on the same effective RTI floor.

        Nodes are same-floor by default (avoids cross-floor smearing). A node can
        opt into extra heatmap floors with ``heatmap_floors`` (e.g. a Floor-3
        node at extra elevation projected onto Floor 2). When projected, its
        z is placed on the target floor's slice plane while its floorplan
        display/true floor stays unchanged.
        """
        nodes = self.data.get("nodes", {})
        floors = self.data.get("floors", [])
        dim = self.data.get("dimensions", {})
        width_ft = float(dim.get("width_ft", 40.0))
        depth_ft = float(dim.get("depth_ft", 26.0))
        dx = width_ft / GRID_W
        dy = depth_ft / GRID_H
        node_ids = sorted(nodes.keys())

        def _extra_rti_floors(n: dict[str, Any]) -> set[int]:
            raw = n.get("heatmap_floors", [])
            if isinstance(raw, (int, float, str)):
                raw = [raw]
            out: set[int] = set()
            for v in raw or []:
                try:
                    out.add(int(v))
                except (TypeError, ValueError):
                    pass
            return out

        weights: dict[tuple[str, str], dict[int, list[tuple[int, float]]]] = {}
        for i, a_id in enumerate(node_ids):
            a = nodes[a_id]
            ax, ay, az = float(a["x"]), float(a["y"]), float(a["z"])
            af = int(a.get("floor", 0))
            a_floors = {af} | _extra_rti_floors(a)
            for b_id in node_ids[i + 1:]:
                b = nodes[b_id]
                bx, by, bz = float(b["x"]), float(b["y"]), float(b["z"])
                bf = int(b.get("floor", 0))
                b_floors = {bf} | _extra_rti_floors(b)
                d_actual = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
                if d_actual < 0.5:
                    continue
                pair_floors: dict[int, list[tuple[int, float]]] = {}
                for fl in floors:
                    fid = int(fl["id"])
                    sparse: list[tuple[int, float]] = []
                    if fid in a_floors and fid in b_floors:
                        pz = float(fl.get("slice_z", float(fl["z_base"]) + 3.5))
                        # Project a node that is only visiting this heatmap floor
                        # onto the target slice plane.
                        az_t = az if af == fid else pz
                        bz_t = bz if bf == fid else pz
                        d_ab = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az_t - bz_t) ** 2)
                        inv_len = 1.0 / math.sqrt(max(4.0, d_ab))
                        for gy in range(GRID_H):
                            py = (gy + 0.5) * dy
                            dy_a = (py - ay) ** 2 + (pz - az_t) ** 2
                            dy_b = (py - by) ** 2 + (pz - bz_t) ** 2
                            row_off = gy * GRID_W
                            for gx in range(GRID_W):
                                px = (gx + 0.5) * dx
                                da = math.sqrt((px - ax) ** 2 + dy_a)
                                db = math.sqrt((px - bx) ** 2 + dy_b)
                                excess = da + db - d_ab
                                if excess <= 4.2:
                                    w = math.exp(-excess / 0.9) * inv_len
                                    if w >= 0.015:
                                        sparse.append((row_off + gx, w))
                    pair_floors[fid] = sparse
                weights[(a_id, b_id)] = pair_floors
                weights[(b_id, a_id)] = pair_floors
        self.weights = weights

    def get_copy(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data))

    def update_nodes(self, updates: dict[str, dict[str, Any]]) -> dict[str, Any]:
        with self.lock:
            nodes = self.data.get("nodes", {})
            floors_by_id = {int(f["id"]): f for f in self.data.get("floors", [])}
            dim = self.data.get("dimensions", {})
            max_x = float(dim.get("width_ft", 40.0))
            max_y = float(dim.get("depth_ft", 26.0))
            for nid, patch in updates.items():
                if nid not in nodes:
                    continue
                node = nodes[nid]
                if "floor" in patch:
                    fl_id = int(patch["floor"])
                    if fl_id in floors_by_id:
                        node["floor"] = fl_id
                fl_def = floors_by_id.get(int(node["floor"]), {})
                lim_x = float(fl_def.get("width_ft", max_x))
                lim_y = float(fl_def.get("depth_ft", max_y))
                if "x" in patch:
                    node["x"] = round(max(0.0, min(lim_x, float(patch["x"]))), 2)
                if "y" in patch:
                    node["y"] = round(max(0.0, min(lim_y, float(patch["y"]))), 2)
                fl_base = float(floors_by_id.get(int(node["floor"]), {}).get("z_base", 0.0))
                if "z_offset_ft" in patch:
                    z_off = round(max(0.0, min(9.0, float(patch["z_offset_ft"]))), 2)
                    node["z_offset_ft"] = z_off
                    node["z"] = round(fl_base + z_off, 2)
                elif "z" in patch:
                    z_val = round(float(patch["z"]), 2)
                    node["z"] = z_val
                    node["z_offset_ft"] = round(max(0.0, z_val - fl_base), 2)
                else:
                    z_off = float(node.get("z_offset_ft", 3.0))
                    node["z"] = round(fl_base + z_off, 2)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)
            self._rebuild_indices()
            return self.get_copy()

    def set_data(self, fp: dict[str, Any], backup_dir: Path | None = None) -> dict[str, Any]:
        """Replace the whole floorplan (validated + normalised by the caller).

        Keeps a timestamped backup of the previous file so layout edits are
        always reversible, writes atomically and rebuilds the RTI/MAC indices.
        """
        with self.lock:
            if backup_dir is not None:
                try:
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    stamp = time.strftime("%Y%m%d-%H%M%S")
                    (backup_dir / ("floorplan-%s.json" % stamp)).write_text(
                        self.path.read_text(encoding="utf-8"), encoding="utf-8")
                except OSError:
                    pass
            self.data = fp
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.path)
            self._rebuild_indices()
            return self.get_copy()

    def pair_node(self, mac: str, *, name: str | None = None, label: str | None = None,
                  node_id: str | None = None, floor: int | None = None,
                  x: float | None = None, y: float | None = None,
                  z_offset_ft: float = 3.0, kind: str = "mesh",
                  backup_dir: Path | None = None) -> dict[str, Any]:
        """Add a discovered node to the floorplan, keyed by its MAC (idempotent).

        The new node gets a unique id (from the node's reported name), the given
        floor (or the least populated one), and either the requested x/y or the
        first free spot on a coarse grid. Saving keeps the node on the map even
        when the device is unplugged or out of range; only an explicit delete
        removes it.
        """
        mac_l = str(mac or "").strip().lower()
        if not fps.MAC_RE.match(mac_l):
            raise ValueError("mac must look like aa:bb:cc:dd:ee:ff")
        with self.lock:
            fp = self.get_copy()
            fp.pop("rev", None)
            existing = fps.find_node_by_mac(fp, mac_l)
            if existing is not None:
                return {"node_id": existing, "already": True, "floorplan": fp,
                        "rev": fps.floorplan_rev(fp), "warnings": []}
            floors = fp.get("floors") or []
            if not floors:
                raise ValueError("floorplan has no floors yet - create one in the Layout editor")
            fl_ids = [int(f["id"]) for f in floors if fps._num(f.get("id")) is not None]
            if floor is None or int(floor) not in fl_ids:
                floor = fps.default_floor_id(fp)
                if floor is None:
                    raise ValueError("floorplan has no floors yet")
            floor = int(floor)
            if x is None or y is None:
                fx, fy = fps.free_spot(fp, floor)
                x = fx if x is None else float(x)
                y = fy if y is None else float(y)
            nid = fps.sanitize_node_id(node_id or name or "node", (fp.get("nodes") or {}).keys())
            fl = next(f for f in floors if int(f["id"]) == floor)
            zb = float(fps._num(fl.get("z_base"), 0.0) or 0.0)
            zoff = max(0.0, float(z_offset_ft))
            nodes = fp.setdefault("nodes", {})
            nodes[nid] = {
                "id": nid,
                "label": str(label or name or nid)[:40],
                "mac": mac_l,
                "kind": kind if kind in fps.NODE_KINDS else "mesh",
                "floor": floor,
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "z": round(zb + zoff, 2),
                "z_offset_ft": round(zoff, 2),
                "link": True,
                "heatmap_floors": [],
                "notes": "",
            }
            errors, warnings = fps.validate_floorplan(fp)
            if errors:
                raise ValueError("; ".join(errors))
            fp = fps.normalize_floorplan(fp)
            updated = self.set_data(fp, backup_dir=backup_dir)
            return {"node_id": nid, "already": False, "floorplan": updated,
                    "rev": fps.floorplan_rev(updated), "warnings": warnings}

    def unpair_node(self, node_id: str, backup_dir: Path | None = None) -> dict[str, Any]:
        """Explicitly remove a node from the floorplan (the only way one disappears)."""
        with self.lock:
            fp = self.get_copy()
            fp.pop("rev", None)
            nodes = fp.get("nodes") or {}
            if node_id not in nodes:
                raise KeyError(node_id)
            nodes.pop(node_id)
            fp["nodes"] = nodes
            updated = self.set_data(fps.normalize_floorplan(fp), backup_dir=backup_dir)
            return {"node_id": node_id, "floorplan": updated, "rev": fps.floorplan_rev(updated)}

    def canonical_link_pairs(self) -> list[tuple[str, str]]:
        with self.lock:
            nodes = self.data.get("nodes", {})
            rx_nodes = sorted(nid for nid, n in nodes.items() if n.get("kind") == "mesh")
            all_tx = sorted(nid for nid, n in nodes.items() if n.get("link", True))
            return [(rx, tx) for rx in rx_nodes for tx in all_tx if rx != tx]

    def rev(self) -> str:
        """Layout revision: changes when nodes move/resize, walls/floors change or
        the link set changes (see floorplan_schema.floorplan_rev)."""
        with self.lock:
            return fps.floorplan_rev(self.data)

    def extract_live_view(self, snapshot: dict[str, Any], calibration: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            fp_nodes = self.data.get("nodes", {})
            floors = self.data.get("floors", [])
            fp_dim = self.data.get("dimensions", {})
            mac_to_id = dict(self.mac_to_id)
            weights = self.weights
        raw_nodes = snapshot.get("nodes", {}) or {}
        now_epoch = time.time()
        snap_epoch = float(snapshot.get("updated_epoch") or 0.0)
        collector_age_s = round(max(0.0, now_epoch - snap_epoch), 2) if snap_epoch > 0 else None
        floor_ids = [int(f["id"]) for f in floors]
        num_grids = {fid: [0.0] * (GRID_W * GRID_H) for fid in floor_ids}
        den_grids = {fid: [0.0] * (GRID_W * GRID_H) for fid in floor_ids}
        cal_links = ((calibration or {}).get("links") or {}) if calibration else {}
        nodes_out: dict[str, Any] = {}
        active_links: list[dict[str, Any]] = []

        for nid, cfg in fp_nodes.items():
            mac = str(cfg.get("mac", "")).lower()
            if cfg.get("link", True) is False or cfg.get("hidden", False):
                continue
            if cfg.get("kind") == "ap":
                nodes_out[nid] = {**cfg, "online": True, "age_s": 0.0, "rate_hz": 0.0, "ip": None,
                                  "mesh_peers": None, "link_count": 0, "ap_rssi": None, "fw": "router-ap"}
                continue
            entry = raw_nodes.get(mac)
            if not entry:
                nodes_out[nid] = {**cfg, "online": False, "age_s": None, "rate_hz": 0.0, "ip": None,
                                  "mesh_peers": 0, "link_count": 0, "ap_rssi": None, "fw": None}
                continue
            age_s = (float(entry.get("age_s")) if entry.get("age_s") is not None else 9999.0)
            online = bool(entry.get("online", False)) and age_s <= 6.0
            tel = entry.get("telemetry") or {}
            links_raw = tel.get("links") or {}
            ap_rssi = None
            node_active_links = 0
            for peer_mac_raw, linfo in links_raw.items():
                if not isinstance(linfo, dict):
                    continue
                peer_mac = str(peer_mac_raw).lower()
                tx_id = mac_to_id.get(peer_mac)
                if not tx_id or tx_id == nid:
                    continue
                kind = str(linfo.get("kind", "mesh"))
                age_ms = (float(linfo.get("age_ms")) if linfo.get("age_ms") is not None else 99999.0)
                rssi = float(linfo.get("rssi", -100.0) or -100.0)
                v3 = "amp" in linfo
                motion = float(linfo.get("motion", 0.0) or 0.0) if v3 else 0.0
                motion_std = float(linfo.get("motion_std", 0.0) or 0.0) if v3 else 0.0
                frames = int(linfo.get("frames", 0) or 0) if v3 else 0
                fps = float(linfo.get("fps", 0.0) or 0.0)
                bins: list[float] = []
                if v3:
                    amp = [float(x) for x in (linfo.get("amp") or [])]
                    bins = [round(0.5 * (amp[2 * i] + amp[2 * i + 1]), 3) for i in range(min(16, len(amp) // 2))]
                    key = nid + "__" + tx_id
                    c = cal_links.get(key)
                    if c and amp:
                        ref = c.get("amp_mean") or []
                        sc = c.get("amp_scale") or []
                        n = min(len(amp), len(ref), len(sc))
                        ss = 0.0
                        for j in range(n):
                            d = (amp[j] - float(ref[j])) / max(float(sc[j]), 0.02)
                            ss += d * d
                        amp_rms = math.sqrt(ss / n) if n else 0.0
                        base_m = float(c.get("motion_mean", 0.02))
                        scale_m = max(float(c.get("motion_scale", 0.05)), 0.01)
                        motion_z = max(0.0, (motion - base_m) / scale_m)
                        norm_excess = min(6.0, 0.6 * motion_z + 0.4 * amp_rms)
                    else:
                        norm_excess = min(6.0, max(0.0, motion * 20.0))
                else:
                    score = float(linfo.get("score", 0.0) or 0.0)
                    base = float(linfo.get("base", 0.0) or 0.0)
                    delta = max(0.0, score - base)
                    norm_excess = min(6.0, delta / max(0.03, base)) if base > 0 else 0.0
                    bins = [round(float(x), 3) for x in (linfo.get("bins") or [])[:16]]
                if kind == "ap":
                    ap_rssi = rssi
                is_fresh = online and age_ms <= 2500.0 and (v3 or fps >= 1.0)
                if is_fresh:
                    node_active_links += 1
                    pair_w = weights.get((nid, tx_id))
                    if pair_w:
                        q = (1.0 / (1.0 + age_ms / 400.0)) if v3 else min(1.0, fps / 12.0)
                        contrib = norm_excess * q
                        for fid, sparse in pair_w.items():
                            ng = num_grids.get(fid)
                            dg = den_grids.get(fid)
                            if ng is None or not sparse:
                                continue
                            for idx, w in sparse:
                                ng[idx] += w * contrib
                                dg[idx] += w * q
                if online:
                    active_links.append({
                        "rx_id": nid, "tx_id": tx_id, "rx_mac": mac, "tx_mac": peer_mac, "kind": kind,
                        "fps": round(fps, 1), "rssi": round(rssi, 1), "age_ms": round(age_ms, 0),
                        "motion": round(motion, 4), "motion_std": round(motion_std, 4),
                        "frames": frames, "norm_excess": round(norm_excess, 3), "fresh": is_fresh,
                        "bins": bins, "legacy": not v3,
                    })
            nodes_out[nid] = {**cfg, "online": online, "age_s": round(age_s, 2),
                              "rate_hz": round(float(entry.get("rate_hz", 0.0) or 0.0), 2),
                              "ip": entry.get("src_ip") or tel.get("ip"),
                              "mesh_peers": tel.get("mesh_peers", 0), "link_count": node_active_links,
                              "ap_rssi": round(ap_rssi, 1) if ap_rssi is not None else None,
                              "fw": tel.get("fw"), "ch": tel.get("ch")}

        heatmaps: dict[str, Any] = {}
        overall_peak = 0.0
        fl_map = {int(f["id"]): f for f in floors}
        cell_w = float(fp_dim.get("width_ft", GRID_W)) / GRID_W
        cell_h = float(fp_dim.get("depth_ft", GRID_H)) / GRID_H
        for fid in floor_ids:
            ng = num_grids[fid]
            dg = den_grids[fid]
            vals = [0.0] * (GRID_W * GRID_H)
            f_peak = 0.0
            for idx in range(GRID_W * GRID_H):
                if dg[idx] > 0.0:
                    v = ng[idx] / (dg[idx] + 0.30)
                    if v > 0.001:
                        vals[idx] = v
            fl_def = fl_map.get(fid, {})
            fl_w = float(fl_def.get("width_ft", fp_dim.get("width_ft", GRID_W)))
            fl_d = float(fl_def.get("depth_ft", fp_dim.get("depth_ft", GRID_H)))
            for gy in range(GRID_H):
                for gx in range(GRID_W):
                    idx = gy * GRID_W + gx
                    if (gx + 0.5) * cell_w > fl_w or (gy + 0.5) * cell_h > fl_d:
                        vals[idx] = 0.0
                    elif vals[idx] > f_peak:
                        f_peak = vals[idx]
            for idx in range(GRID_W * GRID_H):
                if vals[idx] > 0.0:
                    vals[idx] = round(vals[idx], 3)
            if f_peak > overall_peak:
                overall_peak = f_peak
            heatmaps[str(fid)] = {"width": GRID_W, "height": GRID_H, "peak": round(f_peak, 3), "values": vals}

        active_links.sort(key=lambda x: (-x["norm_excess"], -x["fps"]))
        online_mesh = sum(1 for n in nodes_out.values() if n["kind"] == "mesh" and n["online"])
        total_mesh = sum(1 for n in nodes_out.values() if n["kind"] == "mesh")
        fresh_links = sum(1 for l in active_links if l["fresh"])
        return {
            "updated": snapshot.get("updated"), "updated_epoch": snap_epoch,
            "collector_age_s": collector_age_s, "packets_total": snapshot.get("packets_total", 0),
            "packets_bad": snapshot.get("packets_bad", 0),
            "online_mesh_nodes": online_mesh, "total_mesh_nodes": total_mesh,
            "fresh_links": fresh_links, "overall_peak": round(overall_peak, 3),
            "nodes": nodes_out, "links": active_links, "heatmaps": heatmaps,
            "protocol": snapshot.get("protocol", 3),
        }


class TrainingRecorder:
    def __init__(self, fp_store: FloorplanStore, jsonl_path: Path, latest_path: Path) -> None:
        self.fp_store = fp_store
        self.jsonl_path = jsonl_path
        self.latest_path = latest_path
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.file_lock = threading.RLock()
        self.state = "idle"
        self.session_id: str | None = None
        self.target: dict[str, Any] | None = None
        self.countdown_s = 0.0
        self.duration_s = 15.0
        self.started_mono = 0.0
        self.record_start_mono = 0.0
        self.frames_captured = 0
        self.stop_event = threading.Event()
        self.discard_flag = False
        self.worker: threading.Thread | None = None
        self.last_saved_session_id: str | None = None
        self.last_saved_frames = 0
        self._index: dict[str, dict[str, Any]] = {}
        self._offset = 0
        self._sig: tuple[int, int] | None = None
        self._index_version = 0

    def status(self) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            countdown_rem = 0.0
            elapsed_s = 0.0
            if self.state == "countdown":
                countdown_rem = max(0.0, self.countdown_s - (now - self.started_mono))
            elif self.state == "recording":
                elapsed_s = max(0.0, now - self.record_start_mono)
            return {"state": self.state, "session_id": self.session_id, "target": self.target,
                    "countdown_s": self.countdown_s, "countdown_rem": round(countdown_rem, 2),
                    "duration_s": self.duration_s, "elapsed_s": round(elapsed_s, 2),
                    "frames_captured": self.frames_captured,
                    "last_saved_session_id": self.last_saved_session_id,
                    "last_saved_frames": self.last_saved_frames}

    def _live_csi_link_count(self) -> int:
        try:
            snap = read_latest_snapshot()
        except Exception:
            return 0
        n = 0
        for entry in (snap.get("nodes") or {}).values():
            if not isinstance(entry, dict):
                continue
            age_s = float(entry.get("age_s") if entry.get("age_s") is not None else 9999.0)
            if not bool(entry.get("online", False)) or age_s > 6.0:
                continue
            tel = entry.get("telemetry") or {}
            for linfo in (tel.get("links") or {}).values():
                if isinstance(linfo, dict) and linfo.get("amp"):
                    n += 1
        return n

    def start(self, req: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.state != "idle":
                raise RuntimeError("A recording session is already in progress.")
            if self._live_csi_link_count() == 0:
                raise RuntimeError("No live CSI links: all mesh nodes appear offline/stale. "
                                   "Check node power/Wi-Fi before recording.")
            activity = str(req.get("activity", "standing")).strip().lower() or "standing"
            present = int(req.get("present", 0 if activity == "empty" else 1))
            if activity == "empty":
                present = 0
            fdefs = cf.floor_defs(self.fp_store.get_copy()) if cf else {}
            entities: list[dict[str, Any]] = []
            if present == 0:
                floor = x_ft = y_ft = z_ft = None
            elif isinstance(req.get("entities"), list):
                entities = cf.normalize_entities(req.get("entities"), fdefs)
                if not entities:
                    raise ValueError("Place at least one subject pin before recording (or choose Empty House).")
                prim = cf.label_from_entities(entities, 1)
                floor, x_ft, y_ft, z_ft = prim["floor"], prim["x_ft"], prim["y_ft"], prim["z_ft"]
                activity = prim["activity"]
            else:
                floor = req.get("floor"); x_ft = req.get("x_ft"); y_ft = req.get("y_ft"); z_ft = req.get("z_ft")
                if floor is None or x_ft is None or y_ft is None:
                    raise ValueError("Please place a pin on a floorplan before recording (or choose Empty House).")
                legacy = {"name": str(req.get("subject") or "Subject"), "activity": activity,
                          "floor": floor, "x_ft": x_ft, "y_ft": y_ft}
                if z_ft is not None:
                    legacy["z_ft"] = z_ft
                entities = cf.normalize_entities([legacy], fdefs)
                prim = cf.label_from_entities(entities, 1)
                floor, x_ft, y_ft, z_ft = prim["floor"], prim["x_ft"], prim["y_ft"], prim["z_ft"]
            duration_s = max(1.0, min(300.0, float(req.get("duration_s", 15.0))))
            countdown_s = max(0.0, min(10.0, float(req.get("countdown_s", 2.0))))
            self.session_id = f"sess_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            self.target = {"present": present, "activity": activity,
                           "room": str(req.get("room", "")).strip()[:80],
                           "note": str(req.get("note", "")).strip()[:200],
                           "floor": floor, "x_ft": x_ft, "y_ft": y_ft, "z_ft": z_ft,
                           "entities": entities}
            self.countdown_s = countdown_s
            self.duration_s = duration_s
            self.started_mono = time.monotonic()
            self.record_start_mono = 0.0
            self.frames_captured = 0
            self.discard_flag = False
            self.stop_event.clear()
            self.state = "countdown" if countdown_s > 0 else "recording"
            self.worker = threading.Thread(target=self._run_session, args=(self.session_id, self.target, countdown_s, duration_s), daemon=True)
            self.worker.start()
            return self.status()

    def update_target_entities(self, req: dict[str, Any]) -> dict[str, Any]:
        """Update entities for future frames of the active recording (mid-session adds)."""
        if cf is None:
            raise RuntimeError("csi_features unavailable")
        with self.lock:
            if self.state not in ("countdown", "recording") or not isinstance(self.target, dict):
                raise RuntimeError("No active recording to update.")
            fdefs = cf.floor_defs(self.fp_store.get_copy())
            entities = cf.normalize_entities(req.get("entities") if isinstance(req, dict) else [], fdefs)
            if not entities:
                raise ValueError("At least one pinned subject is required.")
            prim = cf.label_from_entities(entities, 1)
            t = self.target
            t["present"] = 1
            t["activity"] = prim.get("activity", "standing")
            t["floor"] = prim.get("floor")
            t["x_ft"] = prim.get("x_ft")
            t["y_ft"] = prim.get("y_ft")
            t["z_ft"] = prim.get("z_ft")
            t["entities"] = entities
            if isinstance(req, dict) and "room" in req:
                t["room"] = str(req.get("room") or "").strip()[:80]
            if isinstance(req, dict) and "note" in req:
                t["note"] = str(req.get("note") or "").strip()[:200]
        return self.status()

    def stop(self, discard: bool = False) -> dict[str, Any]:
        with self.lock:
            self.discard_flag = bool(discard)
            self.stop_event.set()
            worker = self.worker
            sid = self.session_id
        if worker and worker.is_alive():
            worker.join(timeout=2.0)
        if discard and sid:
            self.delete_session(sid)
        return self.status()

    def _run_session(self, sid: str, target: dict[str, Any], countdown_s: float, duration_s: float) -> None:
        try:
            if countdown_s > 0:
                end_cd = time.monotonic() + countdown_s
                while time.monotonic() < end_cd:
                    if self.stop_event.is_set():
                        return
                    time.sleep(0.05)
            with self.lock:
                self.state = "recording"
                self.record_start_mono = time.monotonic()
            rec_end = time.monotonic() + duration_s
            last_epoch = -1.0
            frame_idx = 0
            link_frames = 0
            lsig: tuple[int, int] | None = None
            while time.monotonic() < rec_end and not self.stop_event.is_set():
                try:
                    st = self.latest_path.stat()
                    sig = (st.st_mtime_ns, st.st_size)
                except OSError:
                    sig = None
                if sig is not None and sig != lsig:
                    lsig = sig
                    snap = read_latest_snapshot()
                    snap_epoch = float(snap.get("updated_epoch") or 0.0)
                    if snap_epoch > 0 and snap_epoch != last_epoch:
                        last_epoch = snap_epoch
                        record = self._build_frame_record(sid, frame_idx, dict(target), snap)
                        if record.get("links"):
                            link_frames += 1
                        with self.file_lock:
                            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
                                fh.flush()
                        frame_idx += 1
                        with self.lock:
                            self.frames_captured = frame_idx
                time.sleep(0.02)
            if self.discard_flag:
                self.delete_session(sid)
            elif frame_idx > 0 and link_frames == 0:
                self.delete_session(sid)
                print("[record] discarded " + sid + ": frames had no CSI links", flush=True)
            elif frame_idx > 0:
                with self.lock:
                    self.last_saved_session_id = sid
                    self.last_saved_frames = frame_idx
        finally:
            with self.lock:
                self.state = "idle"

    def _build_frame_record(self, sid: str, frame_idx: int, target: dict[str, Any], snap: dict[str, Any]) -> dict[str, Any]:
        with self.fp_store.lock:
            fp_nodes = self.fp_store.data.get("nodes", {})
            fp_rev = fps.floorplan_rev(self.fp_store.data)
            mac_to_id = dict(self.fp_store.mac_to_id)
        raw_nodes = snap.get("nodes", {}) or {}
        nodes_snap: dict[str, Any] = {}
        links_snap: dict[str, Any] = {}
        for nid, cfg in fp_nodes.items():
            if cfg.get("kind") != "mesh":
                continue
            mac = str(cfg.get("mac", "")).lower()
            entry = raw_nodes.get(mac)
            if not entry:
                nodes_snap[nid] = {"online": False, "age_s": None, "rate_hz": 0.0}
                continue
            tel = entry.get("telemetry") or {}
            age_s = (float(entry.get("age_s")) if entry.get("age_s") is not None else 9999.0)
            online = bool(entry.get("online", False)) and age_s <= 6.0
            nodes_snap[nid] = {"online": online, "age_s": round(age_s, 3),
                               "rate_hz": round(float(entry.get("rate_hz", 0.0) or 0.0), 2),
                               "ch": tel.get("ch"), "mesh_peers": tel.get("mesh_peers"),
                               "fw": tel.get("fw"), "protocol": tel.get("protocol")}
            if not online:
                continue
            for peer_mac_raw, linfo in (tel.get("links") or {}).items():
                if not isinstance(linfo, dict) or "amp" not in linfo:
                    continue
                tx_id = mac_to_id.get(str(peer_mac_raw).lower())
                if not tx_id or tx_id == nid:
                    continue
                amp = [float(x) for x in (linfo.get("amp") or [])]
                astd = [float(x) for x in (linfo.get("astd") or [])]
                if not amp:
                    continue
                if len(amp) == NUM_BINS and MODEL_BINS * 2 == NUM_BINS:
                    amp_s = [round(0.5 * (amp[2 * i] + amp[2 * i + 1]), 3) for i in range(MODEL_BINS)]
                    astd_s = [round(0.5 * (astd[2 * i] + astd[2 * i + 1]), 3) for i in range(MODEL_BINS)] if len(astd) == NUM_BINS else [0.0] * MODEL_BINS
                else:
                    amp_s = [round(x, 3) for x in amp[:MODEL_BINS]]
                    astd_s = [round(x, 3) for x in astd[:MODEL_BINS]]
                    while len(amp_s) < MODEL_BINS:
                        amp_s.append(amp_s[-1] if amp_s else 1.0)
                    while len(astd_s) < MODEL_BINS:
                        astd_s.append(0.0)
                links_snap[nid + "__" + tx_id] = {
                    "rx_id": nid, "tx_id": tx_id, "kind": str(linfo.get("kind", "mesh")),
                    "csi_len": int(linfo.get("csi_len", 0) or 0),
                    "frames": int(linfo.get("frames", 0) or 0),
                    "age_ms": round(float(linfo.get("age_ms", 0.0) or 0.0), 1),
                    "rssi": round(float(linfo.get("rssi", -100.0) or -100.0), 2),
                    "rssi_std": round(float(linfo.get("rssi_std", 0.0) or 0.0), 2),
                    "motion": round(float(linfo.get("motion", 0.0) or 0.0), 4),
                    "motion_std": round(float(linfo.get("motion_std", 0.0) or 0.0), 4),
                    "amp": amp_s, "astd": astd_s,
                }
        return {"session_id": sid, "frame_idx": frame_idx, "captured_at": utc_now_iso(),
                "updated_epoch": float(snap.get("updated_epoch") or 0.0), "protocol": 3,
                "floorplan_rev": fp_rev,
                "label": target, "nodes": nodes_snap, "links": links_snap}

    # ---- incremental session index (no full-file reparse in live path) ----
    def _reset_index(self) -> None:
        self._index = {}
        self._offset = 0
        self._sig = None
        self._index_version += 1

    def _ingest(self, rec: dict[str, Any]) -> None:
        sid = rec.get("session_id")
        if not sid:
            return
        s = self._index.get(sid)
        lbl = rec.get("label") or {}
        if s is None:
            s = {"session_id": sid, "started_at": rec.get("captured_at"), "ended_at": rec.get("captured_at"),
                 "present": lbl.get("present", 1), "activity": lbl.get("activity", ""),
                 "room": lbl.get("room", ""), "note": lbl.get("note", ""),
                 "floor": lbl.get("floor"), "x_ft": lbl.get("x_ft"), "y_ft": lbl.get("y_ft"),
                 "z_ft": lbl.get("z_ft"),
                 "entities": lbl.get("entities") if isinstance(lbl.get("entities"), list) else None,
                 "floorplan_rev": rec.get("floorplan_rev"),
                 "frame_count": 0, "first_epoch": rec.get("updated_epoch", 0.0),
                 "last_epoch": rec.get("updated_epoch", 0.0), "protocol": rec.get("protocol", 3)}
            self._index[sid] = s
        if not s.get("floorplan_rev") and rec.get("floorplan_rev"):
            s["floorplan_rev"] = rec.get("floorplan_rev")
        s["frame_count"] += 1
        s["ended_at"] = rec.get("captured_at")
        s["last_epoch"] = rec.get("updated_epoch", s["last_epoch"])
        # Keep the session summary in sync with live entity additions/changes.
        ents = lbl.get("entities")
        if isinstance(ents, list) and ents:
            s["entities"] = ents
            for key in ("present", "activity", "floor", "x_ft", "y_ft", "z_ft"):
                if key in lbl:
                    s[key] = lbl.get(key)

    def _refresh_index(self) -> None:
        try:
            st = self.jsonl_path.stat()
        except OSError:
            if self._index:
                self._reset_index()
            return
        size, mtime = st.st_size, st.st_mtime_ns
        if self._sig is not None and size == self._sig[0] and mtime == self._sig[1]:
            return
        if self._sig is not None and size < self._sig[0]:
            self._reset_index()
        try:
            with self.jsonl_path.open("rb") as fh:
                fh.seek(self._offset)
                while True:
                    line = fh.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    self._offset = fh.tell()
                    try:
                        rec = json.loads(line.decode("utf-8", "replace"))
                    except Exception:
                        continue
                    self._ingest(rec)
            self._sig = (size, mtime)
            self._index_version += 1
        except OSError:
            pass

    def session_count(self) -> int:
        with self.file_lock:
            self._refresh_index()
            return len(self._index)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self.file_lock:
            self._refresh_index()
            fdefs = cf.floor_defs(self.fp_store.get_copy()) if cf else {}
            out = []
            for s in self._index.values():
                d = dict(s)
                d["duration_s"] = round(max(0.0, float(d.get("last_epoch") or 0.0) - float(d.get("first_epoch") or 0.0)), 1)
                if cf:
                    ents = cf.entities_of_label({"present": d["present"], "activity": d["activity"],
                                                 "floor": d["floor"], "x_ft": d["x_ft"], "y_ft": d["y_ft"],
                                                 "z_ft": d["z_ft"], "entities": d.get("entities")}, fdefs)
                    d["entities"] = ents
                    d.update(cf.entity_counts(ents))
                out.append(d)
            out.sort(key=lambda x: x["started_at"] or "", reverse=True)
            return out

    def delete_session(self, sid: str) -> int:
        removed = 0
        with self.file_lock:
            if not self.jsonl_path.exists():
                return 0
            tmp = self.jsonl_path.with_suffix(".jsonl.tmp")
            with self.jsonl_path.open("r", encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
                for line in src:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        rec = json.loads(stripped)
                    except json.JSONDecodeError:
                        continue
                    if rec.get("session_id") == sid:
                        removed += 1
                        continue
                    dst.write(stripped + "\n")
            os.replace(tmp, self.jsonl_path)
            self._reset_index()
        return removed

    def iter_records(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with self.file_lock:
            if not self.jsonl_path.exists():
                return records
            with self.jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def update_entities(self, sid: str, entities_raw: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        if cf is None:
            raise RuntimeError("csi_features unavailable")
        fdefs = cf.floor_defs(self.fp_store.get_copy())
        extra = extra or {}
        found = 0
        with self.file_lock:
            if not self.jsonl_path.exists():
                raise KeyError(sid)
            records = []
            with self.jsonl_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            sess_recs = [r for r in records if r.get("session_id") == sid]
            if not sess_recs:
                raise KeyError(sid)
            was_empty = int((sess_recs[0].get("label") or {}).get("present", 1) or 0) == 0
            make_empty = bool(extra.get("empty"))
            entities = [] if make_empty else cf.normalize_entities(entities_raw, fdefs)
            if not entities and not make_empty and not (was_empty and entities_raw == []):
                if not was_empty:
                    raise ValueError("Add at least one subject pin, or mark the session as Empty House.")
            present = 0 if (make_empty or not entities) else 1
            prim = cf.label_from_entities(entities, present)
            for r in records:
                if r.get("session_id") != sid:
                    continue
                lbl = dict(r.get("label") or {})
                lbl.update(prim)
                lbl["entities"] = entities
                if "room" in extra:
                    lbl["room"] = str(extra.get("room") or "").strip()[:80]
                if "note" in extra:
                    lbl["note"] = str(extra.get("note") or "").strip()[:200]
                r["label"] = lbl
                found += 1
            tmp = self.jsonl_path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as dst:
                for r in records:
                    dst.write(json.dumps(r, separators=(",", ":")) + "\n")
            os.replace(tmp, self.jsonl_path)
            self._reset_index()
        for s_ in self.list_sessions():
            if s_["session_id"] == sid:
                return s_
        return {"session_id": sid, "updated_frames": found}

    def build_flat_csv(self) -> str:
        pairs = self.fp_store.canonical_link_pairs()
        link_keys = [rx + "__" + tx for rx, tx in pairs]
        header = ["session_id", "frame_idx", "captured_at", "updated_epoch", "present", "activity", "room", "note",
                  "floor", "x_ft", "y_ft", "z_ft", "entity_count", "human_count", "adult_count", "child_count",
                  "dog_count", "cat_count", "entity_names", "entity_age_groups", "entities_json",
                  "primary_name", "primary_species", "t_norm"]
        for lk in link_keys:
            header.extend([f"{lk}__kind", f"{lk}__rssi", f"{lk}__rssi_std", f"{lk}__motion", f"{lk}__motion_std",
                           f"{lk}__age_ms", f"{lk}__frames", f"{lk}__csi_len"])
            header.extend(f"{lk}__amp_{i}" for i in range(MODEL_BINS))
            header.extend(f"{lk}__astd_{i}" for i in range(MODEL_BINS))
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        records = self.iter_records()
        fdefs = cf.floor_defs(self.fp_store.get_copy()) if cf else {}
        sess_frames: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            sess_frames.setdefault(rec.get("session_id", ""), []).append(idx)
        pos_in_sess: dict[int, tuple[int, int]] = {}
        for sid_, idxs in sess_frames.items():
            idxs_sorted = sorted(idxs, key=lambda k: (records[k].get("frame_idx", 0), k))
            for j, k in enumerate(idxs_sorted):
                pos_in_sess[k] = (j, len(idxs_sorted))
        for rec_i, rec in enumerate(records):
            lbl = rec.get("label") or {}
            present = lbl.get("present", "")
            activity = lbl.get("activity", "")
            floor_v = lbl.get("floor"); x_v, y_v, z_v = lbl.get("x_ft"), lbl.get("y_ft"), lbl.get("z_ft")
            extra: list[Any] = [""] * 12
            if cf:
                ents = cf.entities_of_label(lbl, fdefs)
                j, n = pos_in_sess.get(rec_i, (0, 1))
                t = cf.frame_t(j, n)
                ents_t = []
                for e in ents:
                    pe = cf.entity_pos_at(e, t, fdefs)
                    ents_t.append({"name": e["name"], "species": e["species"],
                                   "age_group": e.get("age_group") if e.get("species") == "human" else None,
                                   "size": e.get("size") if e.get("species") == "dog" else None,
                                   "activity": e["activity"],
                                   "floor": pe["floor"], "x_ft": round(pe["x_ft"], 2), "y_ft": round(pe["y_ft"], 2),
                                   "z_ft": round(pe["z_ft"], 2), "start": e["start"], "end": e.get("end")})
                counts = cf.entity_counts(ents)
                prim = cf.primary_entity(ents_t) if int(lbl.get("present", 1) or 0) == 1 else None
                if prim is not None:
                    floor_v, x_v, y_v, z_v = prim["floor"], prim["x_ft"], prim["y_ft"], prim["z_ft"]
                    activity = prim["activity"]
                extra = [counts["entity_count"], counts["human_count"], counts["adult_count"], counts["child_count"],
                         counts["dog_count"], counts["cat_count"], counts["entity_names"], counts["entity_age_groups"],
                         json.dumps(ents_t, separators=(",", ":")),
                         prim["name"] if prim else "", prim["species"] if prim else "", round(t, 4)]
            row: list[Any] = [rec.get("session_id", ""), rec.get("frame_idx", 0), rec.get("captured_at", ""),
                              rec.get("updated_epoch", ""), present, activity, lbl.get("room", ""), lbl.get("note", ""),
                              "" if floor_v is None else floor_v, "" if x_v is None else x_v,
                              "" if y_v is None else y_v, "" if z_v is None else z_v]
            row.extend(extra)
            links = rec.get("links") or {}
            for lk in link_keys:
                ld = links.get(lk)
                if not isinstance(ld, dict) or "amp" not in ld:
                    row.extend([""] * (8 + 2 * MODEL_BINS))
                    continue
                row.extend([ld.get("kind", ""), ld.get("rssi", ""), ld.get("rssi_std", ""), ld.get("motion", ""),
                            ld.get("motion_std", ""), ld.get("age_ms", ""), ld.get("frames", ""), ld.get("csi_len", "")])
                amp = ld.get("amp") or []
                astd = ld.get("astd") or []
                row.extend(amp[i] if i < len(amp) else "" for i in range(MODEL_BINS))
                row.extend(astd[i] if i < len(astd) else "" for i in range(MODEL_BINS))
            writer.writerow(row)
        return buf.getvalue()

    def build_export_jsonl(self) -> str:
        records = self.iter_records()
        if not cf:
            return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        fdefs = cf.floor_defs(self.fp_store.get_copy())
        by_sid: dict[str, list[int]] = {}
        for i, r in enumerate(records):
            by_sid.setdefault(r.get("session_id", ""), []).append(i)
        info: dict[int, tuple[int, int]] = {}
        for idxs in by_sid.values():
            srt = sorted(idxs, key=lambda k: (records[k].get("frame_idx", 0), k))
            for j, k in enumerate(srt):
                info[k] = (j, len(srt))
        out = []
        for i, r in enumerate(records):
            lbl = r.get("label") or {}
            ents = cf.entities_of_label(lbl, fdefs)
            j, n = info.get(i, (0, 1))
            t = cf.frame_t(j, n)
            ents_t = []
            for e in ents:
                pe = cf.entity_pos_at(e, t, fdefs)
                ents_t.append({"name": e["name"], "species": e["species"], "activity": e["activity"],
                               "floor": pe["floor"], "x_ft": round(pe["x_ft"], 2), "y_ft": round(pe["y_ft"], 2),
                               "z_ft": round(pe["z_ft"], 2)})
            r2 = dict(r)
            r2["t_norm"] = round(t, 4)
            r2["entities_at_t"] = ents_t
            r2.update(cf.entity_counts(ents))
            out.append(json.dumps(r2, separators=(",", ":")))
        return "\n".join(out) + ("\n" if out else "")

    def build_readme(self) -> str:
        pairs = self.fp_store.canonical_link_pairs()
        sessions = self.list_sessions()
        total_frames = sum(s["frame_count"] for s in sessions)
        return (
            "# Spectre-Sense v3 Labeled Training Dataset\n\n"
            f"Exported: {utc_now_iso()}\nSessions: {len(sessions)}\nTotal frames: {total_frames}\n"
            f"Protocol: CSM3 (firmware v3). Canonical links: {len(pairs)}\n"
            f"Per-link fields: 8 scalars + {MODEL_BINS} amplitude bins + {MODEL_BINS} temporal-std bins.\n\n"
            "## Notes\n"
            "- `updated_epoch` is the snapshot time; features use 1.0 s time windows.\n"
            "- `amp` is the AGC-normalized magnitude profile (mean 1.0); `astd` is temporal std per bin.\n"
            "- Empty-house sessions (`present=0`) are used to calibrate per-link baselines.\n"
            "- Train single-entity heads only on sessions with one subject.\n"
        )

    def build_bundle_zip(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("floorplan.json", json.dumps(self.fp_store.get_copy(), indent=2) + "\n")
            zf.writestr("dataset.jsonl", self.build_export_jsonl())
            zf.writestr("dataset_flat.csv", self.build_flat_csv())
            zf.writestr("README.md", self.build_readme())
        return buf.getvalue()


# ============================================================ ML model ====
class ModelManager:
    """Loads latest.joblib, runs live inference in a background 10 Hz thread, trains in background."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.pred_lock = threading.RLock()
        self.bundle: dict[str, Any] | None = None
        self.predictor = None
        self.model_mtime = 0.0
        self.load_error: str | None = None
        self.loaded_at: str | None = None
        self.training = False
        self.train_progress = 0
        self.train_stage = ""
        self.train_log: list[str] = []
        self.train_started: str | None = None
        self.train_finished: str | None = None
        self.train_ok: bool | None = None
        self.train_error: str | None = None
        self.last_pred: dict[str, Any] | None = None
        self.last_inference_ms: float | None = None
        self._infer_thread: threading.Thread | None = None
        self._infer_stop = threading.Event()
        self._latest_sig: tuple[int, int] | None = None
        self.reload()

    def start_inference(self) -> None:
        if self._infer_thread is not None and self._infer_thread.is_alive():
            return
        self._infer_stop.clear()
        self._infer_thread = threading.Thread(target=self._infer_loop, name="csi-infer", daemon=True)
        self._infer_thread.start()

    def _infer_loop(self) -> None:
        while not self._infer_stop.is_set():
            try:
                st = LATEST_PATH.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                time.sleep(0.05)
                continue
            if sig == self._latest_sig:
                time.sleep(0.015)
                continue
            self._latest_sig = sig
            snap = read_latest_snapshot()
            with self.pred_lock:
                pred = self.predictor
            if pred is None:
                with self.lock:
                    self.last_pred = {"model_ready": False, "ml_available": ML_AVAILABLE, "training": self.training}
                time.sleep(0.01)
                continue
            try:
                with FLOORPLAN.lock:
                    nodes = FLOORPLAN.data.get("nodes", {})
                    fp_lite = {"nodes": {nid: {"mac": n.get("mac"), "kind": n.get("kind")} for nid, n in nodes.items()}}
                cframe = cf.cframe_from_snapshot(snap, fp_lite)
                out = None
                with self.pred_lock:
                    if pred.push(cframe):
                        out = pred.predict()
                if out is not None:
                    with self.lock:
                        self.last_pred = out
                        self.last_inference_ms = out.get("inference_ms")
            except Exception as exc:
                with self.lock:
                    self.last_pred = {"model_ready": True, "error": str(exc)}
            time.sleep(0.01)

    def reload(self) -> bool:
        if not ML_AVAILABLE:
            with self.lock:
                self.bundle = None
                self.load_error = "ML libraries not available (viewer must run with the spectre-sense venv python)"
            with self.pred_lock:
                self.predictor = None
            return False
        if not MODEL_PATH.exists():
            with self.lock:
                self.bundle = None
                self.model_mtime = 0.0
                self.load_error = None
                self.last_pred = None
            with self.pred_lock:
                self.predictor = None
            return False
        try:
            b = joblib.load(MODEL_PATH)
            if not isinstance(b, dict) or "heads" not in b:
                raise ValueError("unexpected model file format")
            if int(b.get("feature_version", 0)) != cf.FEATURE_VERSION:
                raise ValueError("model feature version " + str(b.get("feature_version")) + " != " + str(cf.FEATURE_VERSION) + " \u2014 retrain required")
            rev_now = FLOORPLAN.rev()
            got_rev = b.get("floorplan_rev")
            if got_rev and str(got_rev) != rev_now:
                raise ValueError("model trained for a different floorplan layout (rev " + str(got_rev) + " -> " + rev_now + ") \u2014 retrain required")
            cur = [[str(x), str(y)] for x, y in FLOORPLAN.canonical_link_pairs()]
            got = [[str(x), str(y)] for x, y in (b.get("links") or [])]
            if got != cur:
                raise ValueError("model trained for a different floorplan/node set \u2014 retrain required")
            pred = cf.LivePredictor(b)
            with self.pred_lock:
                self.predictor = pred
            with self.lock:
                self.bundle = b
                self.model_mtime = MODEL_PATH.stat().st_mtime
                self.load_error = None
                self.loaded_at = utc_now_iso()
                self.last_pred = None
            print("Loaded model " + str(MODEL_PATH) + " heads=" + ",".join(sorted(b["heads"].keys())), flush=True)
            return True
        except Exception as exc:
            with self.pred_lock:
                self.predictor = None
            with self.lock:
                self.bundle = None
                self.load_error = "Could not load model: " + str(exc)
                self.last_pred = None
            print(self.load_error, flush=True)
            return False

    def current_calibration(self) -> dict[str, Any] | None:
        with self.pred_lock:
            b = self.predictor.bundle if self.predictor is not None else self.bundle
            return (b or {}).get("calibration") if isinstance(b, dict) else None

    def meta(self) -> dict[str, Any] | None:
        try:
            if MODEL_META_PATH.exists():
                return json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
        return None

    def data_summary(self) -> dict[str, Any]:
        sessions = RECORDER.list_sessions()
        rev_now = FLOORPLAN.rev()
        summ: dict[str, Any] = {"sessions": len(sessions), "empty_sessions": 0, "occupied_sessions": 0,
                                "floors": {}, "activities": {}, "identities_solo": {},
                                "multi_entity_sessions": 0,
                                "species": {"human": 0, "dog": 0, "cat": 0}, "walking_paths": 0,
                                "layout_rev": rev_now, "layout_sessions": 0,
                                "stale_layout_sessions": 0, "unknown_layout_sessions": 0}
        for s_ in sessions:
            s_rev = s_.get("floorplan_rev")
            if not s_rev:
                summ["unknown_layout_sessions"] += 1
            elif str(s_rev) != rev_now:
                summ["stale_layout_sessions"] += 1
            else:
                summ["layout_sessions"] += 1
            if int(s_.get("present", 1) or 0) == 0:
                summ["empty_sessions"] += 1
                continue
            summ["occupied_sessions"] += 1
            ents = s_.get("entities") or []
            if len(ents) >= 2:
                summ["multi_entity_sessions"] += 1
            for e in ents:
                fl = "Floor " + str((e.get("start") or {}).get("floor"))
                summ["floors"][fl] = summ["floors"].get(fl, 0) + 1
                a = e.get("activity", "standing")
                summ["activities"][a] = summ["activities"].get(a, 0) + 1
                sp = e.get("species", "human")
                summ["species"][sp] = summ["species"].get(sp, 0) + 1
                if e.get("end"):
                    summ["walking_paths"] += 1
            if len(ents) == 1:
                nm = ents[0].get("name", "")
                summ["identities_solo"][nm] = summ["identities_solo"].get(nm, 0) + 1
        return summ

    def tips(self, summ: dict[str, Any]) -> list[str]:
        meta = self.meta()
        if self.bundle is not None and meta and meta.get("tips") is not None:
            return list(meta.get("tips") or [])
        tips: list[str] = []
        if summ["sessions"] == 0:
            return ["Start with a 2-3 minute Empty House recording, then solo standing sessions across each floor."]
        if summ["empty_sessions"] == 0:
            tips.append("Record an Empty House session to build per-link calibration and enable presence detection.")
        if summ["occupied_sessions"] == 0:
            tips.append("Record a few single-entity sessions to enable location/posture.")
        if len(summ["identities_solo"]) < 2:
            tips.append("Record solo sessions for at least 2 subjects to enable who-is-it + Unknown detection.")
        if len(summ["activities"]) < 2:
            tips.append("Record standing, sitting, laying down and walking at the same spots to enable posture detection.")
        stale = int(summ.get("stale_layout_sessions") or 0) + int(summ.get("unknown_layout_sessions") or 0)
        if stale:
            tips.append(str(stale) + " session(s) were recorded under a different floorplan layout and are ignored by "
                        "training (layout rev " + str(summ.get("layout_rev")) + "). Record a fresh Empty House and new "
                        "sessions under the current layout, then retrain.")
        return tips

    def status(self) -> dict[str, Any]:
        with self.lock:
            bundle = self.bundle
            active_heads = sorted(bundle["heads"].keys()) if bundle else []
            unknown_thr = (bundle or {}).get("unknown_threshold")
            last_infer = self.last_inference_ms
            training = {"running": self.training, "progress": self.train_progress, "stage": self.train_stage,
                        "started_at": self.train_started, "finished_at": self.train_finished,
                        "ok": self.train_ok, "error": self.train_error, "log": self.train_log[-40:]}
        summ = self.data_summary()
        meta = self.meta()
        rev_now = FLOORPLAN.rev()
        model_rev = (meta or {}).get("floorplan_rev")
        return {
            "ml_available": ML_AVAILABLE,
            "model_ready": bundle is not None,
            "model_path": str(MODEL_PATH),
            "loaded_at": self.loaded_at,
            "load_error": self.load_error,
            "floorplan_rev": rev_now,
            "model_floorplan_rev": model_rev,
            "layout_stale": bool(model_rev and str(model_rev) != rev_now),
            "active_heads": active_heads,
            "meta": meta,
            "unknown_threshold": unknown_thr,
            "training": training,
            "data": summ,
            "tips": self.tips(summ),
            "last_inference_ms": last_infer,
            "feature_version": cf.FEATURE_VERSION if cf else None,
            "roster": cf.ROSTER if cf else [],
        }

    def start_training(self) -> dict[str, Any]:
        with self.lock:
            if self.training:
                raise RuntimeError("Training is already running.")
            if not ML_AVAILABLE:
                raise RuntimeError("ML libraries are not available in the viewer's Python.")
            if not TRAIN_SCRIPT.exists():
                raise RuntimeError("Training script not found: " + str(TRAIN_SCRIPT))
            if not GEO_TRAIN_SCRIPT.exists():
                raise RuntimeError("Geometry training script not found: " + str(GEO_TRAIN_SCRIPT))
            self.training = True
            self.train_progress = 0
            self.train_stage = "Starting"
            self.train_log = []
            self.train_ok = None
            self.train_error = None
            self.train_started = utc_now_iso()
            self.train_finished = None
        threading.Thread(target=self._run_training, daemon=True).start()
        return self.status()

    def _run_training(self) -> None:
        py = TRAIN_PYTHON if Path(TRAIN_PYTHON).exists() else sys.executable
        ok = False
        err = None
        try:
            env = dict(os.environ)
            env["SPECTRE_BASE_DIR"] = str(BASE_DIR)
            env["SPECTRE_VIEWER_DIR"] = str(VIEWER_DIR)
            common = ["--sessions", str(SESSIONS_JSONL), "--out", str(MODELS_DIR),
                      "--floorplan", str(FLOORPLAN_PATH)]
            # One Train Model click refreshes both model families in order:
            # legacy v3 heads (presence/floor/location/occupancy) -> geometry v4.
            steps = [
                ("Legacy v3 model", TRAIN_SCRIPT, common, 0, 55),
                ("Geometry v4 (Fresnel + ray)", GEO_TRAIN_SCRIPT,
                 common + ["--max-frames", "0"], 55, 100),
            ]
            for label, script, args, p0, p1 in steps:
                with self.lock:
                    self.train_stage = label
                    self.train_progress = p0
                proc = subprocess.Popen([py, str(script)] + args,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, bufsize=1, env=env)
                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    if not line:
                        continue
                    with self.lock:
                        self.train_log.append(line)
                        self.train_log = self.train_log[-200:]
                        if line.startswith("PROGRESS "):
                            parts = line.split(" ", 2)
                            try:
                                raw = max(0, min(100, int(parts[1])))
                                self.train_progress = p0 + int(raw * (p1 - p0) / 100)
                            except (ValueError, IndexError):
                                pass
                            sub = parts[2] if len(parts) > 2 else ""
                            self.train_stage = label + (" · " + sub if sub else "")
                    print("[train] " + line, flush=True)
                rc = proc.wait()
                if rc != 0:
                    with self.lock:
                        tail = [l for l in self.train_log if not l.startswith("PROGRESS ")]
                    err = label + " failed: " + (tail[-1] if tail else ("exit code " + str(rc)))
                    break
                if label.startswith("Legacy"):
                    self.reload()
                else:
                    GEO.reload()
            else:
                ok = True
        except Exception as exc:
            err = str(exc)
        if ok:
            self.reload()
            GEO.reload()
        with self.lock:
            self.training = False
            self.train_ok = ok
            self.train_error = err
            self.train_finished = utc_now_iso()
            if ok:
                self.train_progress = 100
                self.train_stage = "Done"

    def set_unknown_threshold(self, thr: float) -> dict[str, Any]:
        thr = max(0.0, min(0.99, float(thr)))
        with self.pred_lock:
            pr = self.predictor
            if pr is not None and isinstance(pr.bundle, dict):
                pr.bundle["unknown_threshold"] = thr
            if isinstance(self.bundle, dict):
                self.bundle["unknown_threshold"] = thr
            if MODELS_DIR.exists() and MODEL_PATH.exists() and isinstance(self.bundle, dict):
                tmp = MODEL_PATH.with_suffix(".joblib.tmp")
                joblib.dump(self.bundle, tmp, compress=3)
                os.replace(tmp, MODEL_PATH)
                self.model_mtime = MODEL_PATH.stat().st_mtime
        meta = self.meta() or {}
        meta["unknown_threshold"] = thr
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_META_PATH.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return self.status()

    def live_prediction(self, snap: dict[str, Any] | None = None) -> dict[str, Any]:
        with self.lock:
            if self.last_pred is not None:
                p = dict(self.last_pred)
            else:
                p = {"model_ready": self.bundle is not None, "present": None, "reason": "waiting for live frames"}
            p["training"] = self.training
        return _clean_json(p)


def _bilinear_heat(arr: Any, out_h: int, out_w: int) -> Any:
    """Resize a model heatmap to the viewer grid (numpy only)."""
    import numpy as np
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2:
        a = a.reshape(1, -1)
    h, w = a.shape
    if (h, w) == (out_h, out_w):
        return a
    if h == 1:
        a = np.repeat(a, out_h, axis=0)
        h = out_h
    if w == 1:
        a = np.repeat(a, out_w, axis=1)
        w = out_w
    yy = (np.arange(out_h) + 0.5) * h / out_h - 0.5
    xx = (np.arange(out_w) + 0.5) * w / out_w - 0.5
    y0 = np.clip(np.floor(yy).astype(int), 0, h - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(np.floor(xx).astype(int), 0, w - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(yy - y0, 0.0, 1.0)[:, None]
    wx = np.clip(xx - x0, 0.0, 1.0)[None, :]
    top = a[y0][:, x0] * (1.0 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1.0 - wx) + a[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


class GeometryManager:
    """Loads models/geo_latest.joblib and maintains live Fresnel/ray heatmaps."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.model = None
        self.calibration: dict[str, Any] | None = None
        self.meta: dict[str, Any] | None = None
        self.model_mtime = 0.0
        self.load_error: str | None = None
        self.loaded_at: str | None = None
        self.last_heatmaps: dict[str, Any] | None = None
        self.last_prediction: dict[str, Any] | None = None
        self.occupancy_calibration: dict[str, Any] | None = None
        self.trail: list[dict[str, Any]] = []
        self.last_inference_ms: float | None = None
        self.window: deque = deque()
        self._latest_sig: tuple[int, int] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.reload()

    def reload(self) -> bool:
        if gm is None:
            self.load_error = "geo_model unavailable"
            return False
        if not GEO_MODEL_PATH.exists():
            with self.lock:
                self.model = None
                self.calibration = None
                self.meta = None
                self.load_error = None
                self.loaded_at = None
                self.last_heatmaps = None
                self.last_prediction = None
                self.occupancy_calibration = None
                self.trail = []
                self.window.clear()
            return False
        try:
            raw = joblib.load(GEO_MODEL_PATH)
            model = gm.LearnedTomographyModel.from_bundle(raw)
            rev_now = FLOORPLAN.rev()
            got_rev = raw.get("floorplan_rev") or (raw.get("meta") or {}).get("floorplan_rev")
            if got_rev and str(got_rev) != rev_now:
                raise ValueError("geometry model trained for a different floorplan layout (rev " + str(got_rev) + " -> " + rev_now + ")")
            cur = [[str(x), str(y)] for x, y in FLOORPLAN.canonical_link_pairs()]
            got = [[str(x), str(y)] for x, y in model.pairs]
            if got != cur:
                raise ValueError("geometry model trained for a different floorplan/node set")
            with self.lock:
                self.model = model
                self.calibration = raw.get("calibration")
                self.meta = raw.get("meta") or {}
                self.model_mtime = GEO_MODEL_PATH.stat().st_mtime
                self.load_error = None
                self.loaded_at = utc_now_iso()
                self.last_heatmaps = None
                self.last_prediction = None
                self.occupancy_calibration = ((raw.get("meta") or {}).get("occupancy_calibration") or {})
                self.trail = []
                self.window.clear()
            print("Loaded geometry model " + str(GEO_MODEL_PATH) +
                  " floors=" + str(model.floor_ids) + " grid=" +
                  str(model.cols) + "x" + str(model.rows), flush=True)
            return True
        except Exception as exc:
            with self.lock:
                self.model = None
                self.load_error = "Could not load geometry model: " + str(exc)
                self.last_heatmaps = None
                self.last_prediction = None
            print(self.load_error, flush=True)
            return False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="geo-infer", daemon=True)
        self._thread.start()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "model_ready": self.model is not None,
                "model_path": str(GEO_MODEL_PATH),
                "load_error": self.load_error,
                "loaded_at": self.loaded_at,
                "meta": self.meta,
                "occupancy_calibration": self.occupancy_calibration,
                "last_inference_ms": self.last_inference_ms,
                "heatmap_ready": self.last_heatmaps is not None,
                "occupancy_ready": self.last_prediction is not None,
            }

    def live_heatmaps(self) -> dict[str, Any] | None:
        with self.lock:
            return json.loads(json.dumps(self.last_heatmaps)) if self.last_heatmaps else None

    def live_prediction(self) -> dict[str, Any] | None:
        with self.lock:
            return json.loads(json.dumps(self.last_prediction)) if self.last_prediction else None

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        import numpy as np
        while not self._stop.is_set():
            try:
                gst = GEO_MODEL_PATH.stat()
                if gst.st_mtime != self.model_mtime:
                    self.reload()
            except OSError:
                pass
            try:
                st = LATEST_PATH.stat()
                sig = (st.st_mtime_ns, st.st_size)
            except OSError:
                time.sleep(0.05)
                continue
            if sig == self._latest_sig:
                time.sleep(0.015)
                continue
            self._latest_sig = sig
            snap = read_latest_snapshot()
            with self.lock:
                model = self.model
                cal = self.calibration
                occ_cal = dict(self.occupancy_calibration or {})
            if model is None:
                time.sleep(0.02)
                continue
            try:
                with FLOORPLAN.lock:
                    nodes = FLOORPLAN.data.get("nodes", {})
                    fp_lite = {"nodes": {nid: {"mac": n.get("mac"), "kind": n.get("kind")}
                                         for nid, n in nodes.items()}}
                    floor_defs = {}
                    for f in FLOORPLAN.data.get("floors", []):
                        fid = int(f["id"])
                        zb = float(f.get("z_base", 0.0))
                        floor_defs[fid] = {
                            "width_ft": float(f.get("width_ft", 40.0)),
                            "depth_ft": float(f.get("depth_ft", 26.0)),
                            "z_base": zb,
                            "slice_z": float(f.get("slice_z", zb + 3.5)),
                        }
                    dim = FLOORPLAN.data.get("dimensions", {}) or {}
                    house_w = float(dim.get("width_ft", 40.0))
                    house_d = float(dim.get("depth_ft", 26.0))
                cframe = cf.cframe_from_snapshot(snap, fp_lite)
                if cframe is None:
                    time.sleep(0.02)
                    continue
                now_t = float(cframe.get("t") or time.time())
                with self.lock:
                    self.window.append(cframe)
                    while (self.window and
                           float(self.window[0].get("t") or 0.0) < now_t - cf.WINDOW_S):
                        self.window.popleft()
                    win = list(self.window)
                t0 = time.perf_counter()
                P = cf.window_link_descriptors(win, model.pairs, cal)
                heats = model.predict_smoothed(P, sigma=1.0)
                xs = (np.arange(GRID_W) + 0.5) * (house_w / GRID_W)
                ys = (np.arange(GRID_H) + 0.5) * (house_d / GRID_H)
                gx, gy = np.meshgrid(xs, ys)
                out: dict[str, Any] = {}
                for fid in model.floor_ids:
                    if fid not in heats:
                        continue
                    up = np.maximum(_bilinear_heat(heats[fid], GRID_H, GRID_W), 0.0)
                    fl_w = floor_defs.get(int(fid), {}).get("width_ft", house_w)
                    fl_d = floor_defs.get(int(fid), {}).get("depth_ft", house_d)
                    up[(gx > fl_w) | (gy > fl_d)] = 0.0
                    vals = [round(float(v), 4) for v in up.reshape(-1)]
                    out[str(fid)] = {
                        "width": GRID_W, "height": GRID_H,
                        "peak": round(float(up.max()), 3), "values": vals,
                    }
                # Geometry/Fresnel/ray occupancy decision + peak extraction.
                threshold = float(occ_cal.get("presence_threshold", 0.10) or 0.10)
                scale = float(occ_cal.get("presence_scale", 0.05) or 0.05)
                score = gm.LearnedTomographyModel.occupancy_score(heats)
                prob = gm.presence_probability(score, threshold, scale)
                present = bool(score >= threshold)
                pred: dict[str, Any] = {
                    "model_ready": True, "present": present,
                    "confidence": round(prob if present else max(0.0, 1.0 - prob), 3),
                    "presence_prob": round(prob, 3),
                    "floor": None, "x": None, "y": None, "z": None,
                    "raw_x": None, "raw_y": None,
                    "location_confidence": None,
                    "location_source": "geometry_tomography",
                    "location_tol_ft": None,
                    "peaks": [], "trail": [],
                    "species": None, "identity": None, "is_unknown": False,
                    "activity": None, "activity_confidence": None,
                    "heads": {"occupancy": "geometry_tomography_ridge_v1"},
                    "presence_source": "geometry_tomography_ridge_v1",
                }
                if present:
                    peaks = gm.occupancy_peaks_from_heatmaps(
                        heats, floor_defs, model.cols, model.rows,
                        house_w, house_d, occ_cal)
                    if peaks:
                        primary = peaks[0]
                        pred.update({
                            "floor": primary["floor"],
                            "x": primary["x"], "y": primary["y"], "z": primary["z"],
                            "raw_x": primary["x"], "raw_y": primary["y"],
                            "location_confidence": round(min(1.0, prob), 3),
                            "peaks": [
                                {"floor": p["floor"], "x": p["x"], "y": p["y"],
                                 "z": p["z"], "strength": p.get("strength", 0.5),
                                 "score": p.get("score")}
                                for p in peaks[1:]
                            ],
                        })
                        with self.lock:
                            self.trail = [p for p in self.trail
                                          if float(p.get("t", 0.0)) >= now_t - 2.0]
                            self.trail.append({
                                "t": round(now_t, 3), "floor": primary["floor"],
                                "x": primary["x"], "y": primary["y"], "z": primary["z"],
                            })
                            self.trail = self.trail[-25:]
                            pred["trail"] = list(self.trail)
                    else:
                        present = False
                        with self.lock:
                            self.trail = []
                else:
                    with self.lock:
                        self.trail = []
                pred["present"] = bool(present)
                pred["confidence"] = round(prob if present else max(0.0, 1.0 - prob), 3)
                ms = round((time.perf_counter() - t0) * 1000.0, 2)
                pred["inference_ms"] = ms
                pred["stale"] = False
                with self.lock:
                    self.last_heatmaps = out
                    self.last_prediction = pred
                    self.last_inference_ms = ms
                    self.load_error = None
            except Exception as exc:
                with self.lock:
                    self.load_error = "geometry inference error: " + str(exc)
                    self.last_heatmaps = None
                    self.last_prediction = None
            time.sleep(0.005)


def _clean_json(o: Any) -> Any:
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            return _clean_json(o.item())
        except Exception:
            return str(o)
    return o


FLOORPLAN = FloorplanStore(FLOORPLAN_PATH)
RECORDER = TrainingRecorder(FLOORPLAN, SESSIONS_JSONL, LATEST_PATH)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
MODEL = ModelManager()
GEO = GeometryManager()


class ViewerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        if args and isinstance(args[0], str) and "/api/live" in args[0]:
            return
        super().log_message(fmt, *args)

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK,
                    extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 2_000_000:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path == "/api/live":
            snap = read_latest_snapshot()
            live = FLOORPLAN.extract_live_view(snap, calibration=MODEL.current_calibration())
            pr = MODEL.live_prediction(snap)
            live["prediction"] = pr
            model_ready = MODEL.bundle is not None
            if model_ready:
                hm = pr.get("heatmaps") if isinstance(pr, dict) else None
                if isinstance(hm, dict) and hm:
                    live["heatmaps"] = hm
                else:
                    # model loaded but no occupancy confidence map this frame -> dark (no misleading RF signal heat)
                    for _fid, h in (live.get("heatmaps") or {}).items():
                        if isinstance(h, dict):
                            vals = h.get("values") or []
                            h["values"] = [0.0] * len(vals)
                            h["peak"] = 0.0
            geom_hm = GEO.live_heatmaps()
            geo_pred = GEO.live_prediction()
            live["geometry"] = GEO.status()
            if geom_hm:
                live["heatmaps"] = geom_hm
                live["heatmap_source"] = "geometry_tomography_ridge_v1"
            elif model_ready:
                live["heatmap_source"] = "v3_model"
            else:
                live["heatmap_source"] = "rti"
            if geo_pred is not None:
                live["prediction"] = geo_pred
                live["prediction_source"] = "geometry_tomography_ridge_v1"
            else:
                live["prediction_source"] = "v3_model" if model_ready else "none"
            live["legacy_prediction_ready"] = bool(model_ready)
            live["recorder"] = RECORDER.status()
            live["session_count"] = RECORDER.session_count()
            self._send_json(live)
            return
        if path == "/api/floorplan":
            fp = FLOORPLAN.get_copy()
            fp["rev"] = fps.floorplan_rev(fp)
            self._send_json(fp)
            return
        if path == "/api/firmware/status":
            self._send_json(firmware_status())
            return
        if path == "/api/firmware/manifest":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            man = firmware_manifest((q.get("variant") or [""])[0])
            if man is None:
                self._send_json({"error": "no merged firmware build for that variant - run tools/build-firmware.sh"},
                                status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(man)
            return
        if path == "/api/firmware/bin":
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            binf = firmware_bin_path((q.get("variant") or [""])[0], (q.get("kind") or ["merged"])[0])
            if binf is None:
                self._send_json({"error": "firmware binary not found"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(binf.read_bytes(), "application/octet-stream",
                             extra_headers={"Content-Disposition": 'attachment; filename="%s"' % binf.name})
            return
        if path == "/api/serial/ports":
            self._send_json({"ports": serial_ports(), "esptool": bool(esptool_bin())})
            return
        if path == "/api/firmware/nodes":
            self._send_json({"nodes": firmware_nodes(), "target_fw": firmware_status().get("target_fw")})
            return
        if path == "/api/info":
            self._send_json({"hostname": socket.gethostname(), "lan_ips": _lan_ips(), "port": PORT})
            return
        if path == "/api/discovery":
            snap = read_latest_snapshot()
            fp = FLOORPLAN.get_copy()
            unpaired = unpaired_live_nodes(snap, fp)
            self._send_json({
                "unpaired": unpaired,
                "unpaired_count": len(unpaired),
                "floorplan_nodes": sorted((fp.get("nodes") or {}).keys()),
                "floors": [{"id": f.get("id"), "name": f.get("name")} for f in (fp.get("floors") or [])],
            })
            return
        if path == "/api/record/status":
            self._send_json(RECORDER.status())
            return
        if path == "/api/sessions":
            self._send_json({"sessions": RECORDER.list_sessions()})
            return
        if path == "/api/model/status":
            st = MODEL.status()
            st["geometry"] = GEO.status()
            self._send_json(st)
            return
        if path == "/api/roster":
            self._send_json({"roster": cf.ROSTER if cf else [], "activities": cf.ACTIVITIES if cf else []})
            return
        if path == "/api/export/jsonl":
            text = RECORDER.build_export_jsonl()
            self._send_bytes(text.encode("utf-8"), "application/x-ndjson; charset=utf-8",
                             extra_headers={"Content-Disposition": 'attachment; filename="dataset.jsonl"'})
            return
        if path == "/api/export/csv":
            csv_text = RECORDER.build_flat_csv()
            self._send_bytes(csv_text.encode("utf-8"), "text/csv; charset=utf-8",
                             extra_headers={"Content-Disposition": 'attachment; filename="dataset_flat.csv"'})
            return
        if path == "/api/export/bundle.zip":
            zbytes = RECORDER.build_bundle_zip()
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            self._send_bytes(zbytes, "application/zip",
                             extra_headers={"Content-Disposition": f'attachment; filename="spectre_sense_dataset_{stamp}.zip"'})
            return
        if path == "/" or path == "":
            rel = "index.html"
        else:
            rel = path.lstrip("/")
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(target))
        self._send_bytes(target.read_bytes(), mime or "application/octet-stream")

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/serial/send":
                body = self._read_json_body()
                res = serial_send(str(body.get("port") or ""), str(body.get("text") or ""),
                                   int(body.get("wait_ms", 1500) or 1500))
                self._send_json(res)
                return
            if path == "/api/firmware/flash":
                body = self._read_json_body()
                res = flash_serial(str(body.get("port") or ""), str(body.get("variant") or ""),
                                   dry_run=bool(body.get("dry_run")))
                self._send_json(res)
                return
            if path == "/api/firmware/ota":
                body = self._read_json_body()
                node_id = str(body.get("node") or body.get("id") or "")
                if not node_id:
                    self._send_json({"error": "node is required"}, status=HTTPStatus.BAD_REQUEST)
                    return
                url = str(body.get("url") or "").strip()
                try:
                    res = ota_push_url(node_id, url) if url else ota_push(node_id)
                except KeyError:
                    self._send_json({"error": "unknown node " + node_id}, status=HTTPStatus.NOT_FOUND)
                    return
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(dict({"ok": True}, **res))
                return
            if path == "/api/floorplan/pair":
                body = self._read_json_body()
                rev_before = FLOORPLAN.rev()
                try:
                    res = FLOORPLAN.pair_node(
                        str(body.get("mac") or ""),
                        name=body.get("name"),
                        label=body.get("label"),
                        node_id=body.get("node_id") or body.get("id"),
                        floor=body.get("floor"),
                        x=body.get("x"),
                        y=body.get("y"),
                        z_offset_ft=float(body.get("z_offset_ft", 3.0) or 3.0),
                        kind=str(body.get("kind") or "mesh"),
                        backup_dir=BASE_DIR / "backups",
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({
                    "ok": True,
                    "node_id": res["node_id"],
                    "already": res["already"],
                    "floorplan": res["floorplan"],
                    "rev": res["rev"],
                    "warnings": res["warnings"],
                    "models_stale": rev_before != str(res["rev"]),
                })
                return
            if path == "/api/floorplan/unpair":
                body = self._read_json_body()
                node_id = str(body.get("id") or body.get("node_id") or "")
                if not node_id:
                    self._send_json({"error": "id is required"}, status=HTTPStatus.BAD_REQUEST)
                    return
                rev_before = FLOORPLAN.rev()
                try:
                    res = FLOORPLAN.unpair_node(node_id, backup_dir=BASE_DIR / "backups")
                except KeyError:
                    self._send_json({"error": "unknown node id " + node_id}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "node_id": node_id,
                                 "floorplan": res["floorplan"], "rev": res["rev"],
                                 "models_stale": rev_before != str(res["rev"])})
                return
            if path == "/api/floorplan/validate":
                body = self._read_json_body()
                raw = body.get("floorplan") if isinstance(body.get("floorplan"), dict) else body
                errors, warnings = fps.validate_floorplan(raw)
                self._send_json({"ok": not errors, "errors": errors, "warnings": warnings})
                return
            if path == "/api/floorplan/nodes":
                body = self._read_json_body()
                updates = body.get("nodes") if "nodes" in body else body
                if not isinstance(updates, dict):
                    self._send_json({"error": "Expected object of node updates"}, status=HTTPStatus.BAD_REQUEST)
                    return
                rev_before = FLOORPLAN.rev()
                updated = FLOORPLAN.update_nodes(updates)
                rev_after = FLOORPLAN.rev()
                self._send_json({"ok": True, "floorplan": updated, "rev": rev_after,
                                 "models_stale": rev_before != rev_after})
                return
            if path == "/api/record/start":
                body = self._read_json_body()
                st = RECORDER.start(body)
                self._send_json({"ok": True, "recorder": st})
                return
            if path == "/api/record/entities":
                body = self._read_json_body()
                st = RECORDER.update_target_entities(body)
                self._send_json({"ok": True, "recorder": st})
                return
            if path == "/api/model/train":
                self._send_json({"ok": True, "model": MODEL.start_training()})
                return
            if path == "/api/model/reload":
                ok = MODEL.reload()
                self._send_json({"ok": ok, "model": MODEL.status()})
                return
            if path == "/api/model/settings":
                body = self._read_json_body()
                if "unknown_threshold" not in body:
                    raise ValueError("unknown_threshold is required")
                self._send_json({"ok": True, "model": MODEL.set_unknown_threshold(float(body["unknown_threshold"]))})
                return
            if path == "/api/record/stop":
                body = self._read_json_body()
                st = RECORDER.stop(discard=bool(body.get("discard", False)))
                self._send_json({"ok": True, "recorder": st})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
        except Exception as exc:
            self._send_json({"error": f"Internal error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_PUT(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            if path.startswith("/api/sessions/") and path.rstrip("/").endswith("/entities"):
                sid = urllib.parse.unquote(path[len("/api/sessions/"):]).rstrip("/")
                sid = sid[: -len("/entities")].strip("/")
                if not sid:
                    self._send_json({"error": "Missing session_id"}, status=HTTPStatus.BAD_REQUEST)
                    return
                body = self._read_json_body()
                try:
                    sess = RECORDER.update_entities(sid, body.get("entities", []), body)
                except KeyError:
                    self._send_json({"error": "Session not found: " + sid}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"ok": True, "session": sess})
                return
            if path == "/api/floorplan":
                body = self._read_json_body()
                raw = body.get("floorplan") if isinstance(body.get("floorplan"), dict) else body
                fp = json.loads(json.dumps(raw))
                client_rev = body.get("rev") or fp.pop("rev", None)
                fp.pop("rev", None)
                current = FLOORPLAN.get_copy()
                cur_rev = fps.floorplan_rev(current)
                if client_rev and str(client_rev) != cur_rev:
                    self._send_json(
                        {"error": "This floorplan was changed elsewhere (reload before saving).",
                         "rev": cur_rev},
                        status=HTTPStatus.CONFLICT)
                    return
                errors, warnings = fps.validate_floorplan(fp)
                if errors:
                    self._send_json(
                        {"error": "Floorplan validation failed.", "errors": errors, "warnings": warnings},
                        status=HTTPStatus.BAD_REQUEST)
                    return
                fp = fps.normalize_floorplan(fp)
                rev_before = FLOORPLAN.rev()
                updated = FLOORPLAN.set_data(fp, backup_dir=BASE_DIR / "backups")
                rev_after = FLOORPLAN.rev()
                self._send_json({
                    "ok": True,
                    "floorplan": updated,
                    "rev": rev_after,
                    "warnings": warnings,
                    "models_stale": rev_before != rev_after,
                    "node_count": len(updated.get("nodes") or {}),
                    "floor_count": len(updated.get("floors") or []),
                })
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": "Internal error: " + str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/api/sessions/"):
            sid = urllib.parse.unquote(path[len("/api/sessions/"):]).strip("/")
            if not sid:
                self._send_json({"error": "Missing session_id"}, status=HTTPStatus.BAD_REQUEST)
                return
            removed = RECORDER.delete_session(sid)
            self._send_json({"ok": True, "session_id": sid, "removed_frames": removed})
            return
        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def main() -> None:
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    MODEL.start_inference()
    GEO.start()
    server = ThreadingHTTPServer((HOST, PORT), ViewerHandler)
    print(f"Spectre-Sense Viewer v3 listening on http://{HOST}:{PORT} (latest={LATEST_PATH})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MODEL._infer_stop.set()
        GEO.stop()
        server.server_close()


if __name__ == "__main__":
    main()
