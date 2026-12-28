#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""Spectre-Sense UDP collector.

Accepts protocol CSM3 binary packets (firmware v3) and legacy v2.2 JSON telemetry during
rolling upgrades. Writes live per-node state to <SPECTRE_BASE_DIR>/latest.json at 10 Hz
(default ~/.local/share/spectre-sense/latest.json).
"""
import collections
import json
import os
import socket
import struct
import time
import tempfile

PORT = int(os.environ.get("SPECTRE_COLLECTOR_PORT", "41235"))
STATE_DIR = os.environ.get("SPECTRE_BASE_DIR") or os.path.expanduser("~/.local/share/spectre-sense")
LATEST = os.path.join(STATE_DIR, "latest.json")
STALE_S = 10.0
WRITE_INTERVAL_S = 0.10  # 10 Hz latest.json snapshots

BINS = 32
AMP_SCALE = 64.0
ASTD_SCALE = 256.0
MOTION_SCALE = 1000.0
HDR_FMT = "<4sBBH I 6s BBBB HHH IIII BBBB"
HDR_LEN = struct.calcsize(HDR_FMT)
LINK_FMT = "<6sBHHHhBHHB32B32B"
LINK_LEN = struct.calcsize(LINK_FMT)
KINDS = {0: "other", 1: "ap", 2: "mesh"}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def mac_str(b):
    return ":".join("%02x" % x for x in b)


def atomic_write(path, obj):
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".latest.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, separators=(",", ":"))
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_csm3(data):
    if len(data) < HDR_LEN:
        return None
    (magic, ver, hdr_len, seq, ts_ms, mac_b, channel, name_len, n_links, mesh_peers,
     beacon_ms, ping_ms, udp_ms, cb_total, cb_drop, espnow_tx, espnow_rx,
     fmaj, fmin, fpatch, flags) = struct.unpack_from(HDR_FMT, data, 0)
    if magic != b"CSM3" or ver != 3:
        return None
    if len(data) < HDR_LEN + name_len:
        return None
    name = data[HDR_LEN:HDR_LEN + name_len].decode("utf-8", "replace")
    off = HDR_LEN + name_len
    links = {}
    for _ in range(n_links):
        if off + LINK_LEN > len(data):
            break
        vals = struct.unpack_from(LINK_FMT, data, off)
        off += LINK_LEN
        (pm, kind, csi_len, frames, age_ms, rssi_x10, rssi_std_x10,
         motion, motion_std, lflags) = vals[:10]
        amp_b = vals[10:10 + 32]
        astd_b = vals[10 + 32:10 + 64]
        peer = mac_str(pm)
        links[peer] = {
            "kind": KINDS.get(kind, "other"),
            "csi_len": int(csi_len),
            "frames": int(frames),
            "age_ms": float(age_ms),
            "rssi": round(rssi_x10 / 10.0, 2),
            "rssi_std": round(rssi_std_x10 / 10.0, 2),
            "motion": round(motion / MOTION_SCALE, 4),
            "motion_std": round(motion_std / MOTION_SCALE, 4),
            "amp": [round(b / AMP_SCALE, 4) for b in amp_b],
            "astd": [round(b / ASTD_SCALE, 4) for b in astd_b],
            "valid": bool(lflags & 1),
        }
    return {
        "protocol": 3,
        "node": name,
        "mac": mac_str(mac_b),
        "fw": "spectre-sense-v%d.%d.%d" % (fmaj, fmin, fpatch),
        "ch": int(channel),
        "ts_ms": int(ts_ms),
        "seq": int(seq),
        "mesh_peers": int(mesh_peers),
        "beacon_ms": int(beacon_ms),
        "ping_ms": int(ping_ms),
        "udp_ms": int(udp_ms),
        "cb_total": int(cb_total),
        "cb_drop": int(cb_drop),
        "espnow_tx": int(espnow_tx),
        "espnow_rx": int(espnow_rx),
        "links": links,
        "_hdr_ok": hdr_len == HDR_LEN + name_len,
        "_trailing": len(data) - off,
    }


def parse_legacy(data):
    try:
        d = json.loads(data.decode("utf-8", "replace"))
    except Exception:
        return None
    if not isinstance(d, dict) or "node" not in d:
        return None
    d["protocol"] = 2
    d["legacy"] = True
    return d


def summarize_node(n, now):
    d = n["data"]
    links = d.get("links", {}) or {}
    parts = []
    for mac, l in links.items():
        if d.get("legacy"):
            parts.append("%s:%s fps=%s rssi=%s score=%s" % (l.get("kind", "?"), mac, l.get("fps"), l.get("rssi"), l.get("score")))
        else:
            parts.append("%s:%s f=%s rssi=%s mo=%.3f age=%sms" % (
                l.get("kind", "?"), mac[:8], l.get("frames"), l.get("rssi"), l.get("motion", 0.0), l.get("age_ms")))
    return "%s(%s @ %s) proto=%s pkts=%d rate=%.1fHz age=%.1fs mesh=%s links=[%s]" % (
        d.get("node"), d.get("mac"), n["src"], d.get("protocol"), n["packets"], n.get("rate_hz", 0.0),
        now - n["last_rx"], d.get("mesh_peers"), "; ".join(parts))


def main():
    os.makedirs(STATE_DIR, exist_ok=True)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    except OSError:
        pass
    s.bind(("0.0.0.0", PORT))
    s.settimeout(0.02)
    log("spectre-sense-collector listening on UDP 0.0.0.0:%d (CSM3 + legacy JSON)" % PORT)

    nodes = {}
    bad = 0
    total = 0
    last_write = 0.0
    last_summary = time.time()
    dirty = True
    bad_logged = 0

    while True:
        try:
            data, addr = s.recvfrom(65535)
        except socket.timeout:
            data = None
        except OSError as e:
            log("socket error:", e)
            time.sleep(1)
            continue
        now = time.time()
        mono = time.monotonic()
        if data:
            d = None
            if data[:4] == b"CSM3":
                d = parse_csm3(data)
            elif data[:1] == b"{":
                d = parse_legacy(data)
            if d is None:
                bad += 1
                if bad <= 3 or bad_logged < 5:
                    bad_logged += 1
                    log("BAD PACKET", len(data), repr(data[:24]))
            else:
                total += 1
                key = d.get("mac") or d.get("node")
                n = nodes.get(key)
                if n is None:
                    n = {"packets": 0, "rx_times": collections.deque(maxlen=30), "first_rx": now,
                         "last_mono": None, "rate_hz": 0.0}
                    nodes[key] = n
                    n.update({"data": d, "src": addr[0], "last_rx": now, "packets": 1})
                    n["rx_times"].append(now)
                    n["last_mono"] = mono
                    log("NEW NODE", summarize_node(n, now))
                else:
                    if n["data"].get("node") != d.get("node") or n["src"] != addr[0]:
                        log("NODE CHANGED", key, n["data"].get("node"), n["src"], "->", d.get("node"), addr[0])
                    prev_mono = n.get("last_mono")
                    dt = (mono - prev_mono) if prev_mono is not None else 0.0
                    if d.get("protocol") == 3 and dt > 0.005:
                        for l in (d.get("links") or {}).values():
                            l["fps"] = round(float(l.get("frames", 0)) / dt, 2)
                    n["data"] = d
                    n["src"] = addr[0]
                    n["last_rx"] = now
                    n["last_mono"] = mono
                    n["packets"] += 1
                    n["rx_times"].append(now)
                    rt = n["rx_times"]
                    if len(rt) >= 2 and rt[-1] > rt[0]:
                        n["rate_hz"] = round((len(rt) - 1) / (rt[-1] - rt[0]), 2)
                dirty = True

        if now - last_write >= WRITE_INTERVAL_S:
            last_write = now
            if dirty or nodes:
                out = {"updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "updated_epoch": round(now, 3), "listen_port": PORT, "protocol": 3,
                       "packets_total": total, "packets_bad": bad, "nodes": {}}
                for key, n in nodes.items():
                    age = now - n["last_rx"]
                    out["nodes"][key] = {
                        "src_ip": n["src"], "last_rx_epoch": round(n["last_rx"], 3),
                        "age_s": round(age, 2), "online": age < STALE_S,
                        "packets": n["packets"], "rate_hz": n.get("rate_hz", 0.0),
                        "telemetry": n["data"],
                    }
                try:
                    atomic_write(LATEST, out)
                    dirty = False
                except Exception as e:
                    log("write error:", e)

        if now - last_summary >= 30.0:
            last_summary = now
            if nodes:
                log("SUMMARY nodes=%d total_pkts=%d bad=%d :: %s" % (
                    len(nodes), total, bad, " || ".join(summarize_node(n, now) for n in nodes.values())))
            else:
                log("SUMMARY no nodes seen yet (total_pkts=%d bad=%d)" % (total, bad))


if __name__ == "__main__":
    main()
