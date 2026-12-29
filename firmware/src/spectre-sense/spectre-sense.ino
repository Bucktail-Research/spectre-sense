// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Spectre-Sense contributors.
// License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
// CSI mesh node v3.1.2
// Windowed, fps-independent per-link CSI statistics over a compact binary UDP protocol.
// Unified build: classic ESP32, ESP32-S3 (Heltec V3 / DevKitC-1), XIAO ESP32-S3.
// v3.1.2: LEDs off once at boot; no periodic RGB or serial TX writes (TX LED quiet).
// Wi-Fi credentials are NEVER compiled in; provision over serial (115200): WIFI <ssid>\t<pass>
//
// Protocol CSM3 (little-endian): see firmware/PROTOCOL.md
#include <Arduino.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <Update.h>
#include <esp_ota_ops.h>
#include <esp_system.h>
#include <esp_attr.h>
#include <freertos/task.h>
#include <esp_wifi.h>
#include <esp_now.h>
#include <esp_mac.h>
#include "ping/ping_sock.h"
#include "lwip/ip_addr.h"
#include <math.h>
#include <string.h>

#define SPECTRE_STR2(x) #x
#define SPECTRE_STR(x) SPECTRE_STR2(x)
#include "../../version.h"  // SPECTRE_FW_MAJOR / MINOR / PATCH (also parsed by tools/push-ota.py)
static constexpr uint8_t FW_VER_MAJOR = SPECTRE_FW_MAJOR;
static constexpr uint8_t FW_VER_MINOR = SPECTRE_FW_MINOR;
static constexpr uint8_t FW_VER_PATCH = SPECTRE_FW_PATCH;
static constexpr const char *FW_VERSION =
    "spectre-sense-v" SPECTRE_STR(SPECTRE_FW_MAJOR) "." SPECTRE_STR(SPECTRE_FW_MINOR) "." SPECTRE_STR(SPECTRE_FW_PATCH);
#if CONFIG_IDF_TARGET_ESP32S3
#include "esp32-hal-rgb-led.h"
#endif

static constexpr int MAX_LEN = 512;
static constexpr int MAX_SC = 256;
static constexpr int BINS = 32;
static constexpr int RING = 24;
static constexpr int MAX_PEERS = 16;
static constexpr int MAX_BUCKETS = 3;
static constexpr uint32_t PEER_STALE_MS = 60000;
static constexpr float EMA_TAU_MS = 600.0f;
static constexpr uint32_t RESET_GAP_MS = 3000;

// Telemetry destination. Empty by default: provision with `DEST <ip> <port>` over serial
// or POST /config. Override at build time with -DDEFAULT_DEST_IP="\"10.0.0.50\"".
#ifndef DEFAULT_DEST_IP
#define DEFAULT_DEST_IP ""
#endif
#ifndef DEFAULT_DEST_PORT
#define DEFAULT_DEST_PORT 41235
#endif

static constexpr uint16_t DEFAULT_BEACON_MS = 40;   // 25 Hz ESP-NOW probes
static constexpr uint16_t DEFAULT_PING_MS = 50;     // 20 Hz gateway ping -> AP CSI
static constexpr uint16_t DEFAULT_UDP_MS = 100;     // 10 Hz telemetry snapshots
// 0 disables periodic serial summaries (they flash the onboard UART TX LED).
// Set to e.g. 1000 only while actively debugging over serial.
static constexpr uint32_t PERIODIC_SUMMARY_MS = 0;

static constexpr uint8_t PROTO_VER = 3;
static constexpr size_t HDR_LEN = 48;
static constexpr size_t LINK_REC_LEN = 85;
static constexpr size_t PKT_MAX = 2048;

struct CsiFrame {
  int16_t len;
  int8_t rssi;
  uint8_t mac[6];
  bool fw_invalid;
  uint32_t t_ms;
  int8_t buf[MAX_LEN];
};

static CsiFrame g_ring[RING];
static volatile uint8_t g_head = 0, g_tail = 0;
static portMUX_TYPE g_mux = portMUX_INITIALIZER_UNLOCKED;
static volatile uint32_t g_cb_total = 0, g_cb_drop = 0, g_cb_ignored = 0;
static float g_mag[MAX_SC];

struct Bucket {
  bool used;
  uint16_t len;
  uint16_t nsc;
  uint16_t win_frames;
  uint32_t frames_total;
  uint32_t last_ms;
  bool have;
  float mean[BINS];
  float var[BINS];
  float prev[BINS];
  float motion_mean;
  float motion_var;
  float rssi_mean;
  float rssi_var;
};

struct Peer {
  bool used;
  bool is_ap;
  bool is_mesh;
  uint8_t mac[6];
  uint32_t last_seen;
  Bucket b[MAX_BUCKETS];
};

static Peer g_peers[MAX_PEERS];
static uint8_t g_mesh_macs[MAX_PEERS][6];
static volatile int g_nmesh = 0;
static uint8_t g_bssid[6] = {0};
static volatile bool g_have_bssid = false;
static uint8_t g_self[6] = {0};
static uint8_t g_udp[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// ESP-NOW beacon: 16 bytes (compatible with v2.x peers)
struct __attribute__((packed)) Beacon {
  char magic[4];
  uint8_t mac[6];
  uint32_t seq;
  uint16_t slot;
};
static_assert(sizeof(Beacon) == 16, "beacon must be 16 bytes");

Preferences prefs;
String g_ssid, g_pass, g_name, g_dest_ip;
uint16_t g_dest_port = 41235;
uint16_t g_beacon_ms = DEFAULT_BEACON_MS;
uint16_t g_ping_ms = DEFAULT_PING_MS;
uint16_t g_udp_ms = DEFAULT_UDP_MS;

static bool g_promisc = true;
static bool g_csi_on = false;
static bool g_espnow_on = false;
static esp_ping_handle_t g_ping = nullptr;
static WiFiUDP g_udp_port;
static uint32_t g_espnow_tx = 0, g_espnow_tx_fail = 0, g_espnow_rx = 0, g_udp_tx = 0, g_udp_fail = 0;
static uint32_t g_beacon_seq = 0;
static uint16_t g_slot = 0;
static uint16_t g_pkt_seq = 0;
static int32_t g_last_beacon = 0, g_last_udp = 0, g_last_print = 0, g_last_fps = 0, g_last_conn_try = 0;
static bool g_reported_conn = false;

static String mac_str(const uint8_t *m) {
  char s[18];
  snprintf(s, sizeof(s), "%02x:%02x:%02x:%02x:%02x:%02x", m[0], m[1], m[2], m[3], m[4], m[5]);
  return String(s);
}

static void save_str(const char *k, const String &v);
static void save_u16(const char *k, uint16_t v);

// NVS namespace (NVS limits namespaces to 15 characters).
static const char *NVS_NS = "spectresense";
// Pre-rename namespace, migrated once so already-provisioned nodes keep Wi-Fi/settings over OTA.
static const char *NVS_NS_LEGACY = "csimesh";

static void load_prefs() {
  char def[16];
  snprintf(def, sizeof(def), "spx-%02x%02x", g_self[4], g_self[5]);
  prefs.begin(NVS_NS, true);
  g_ssid = prefs.getString("ssid", "");
  g_pass = prefs.getString("pass", "");
  g_name = prefs.getString("name", def);
  g_dest_ip = prefs.getString("dest_ip", DEFAULT_DEST_IP);
  g_dest_port = prefs.getUShort("dest_port", DEFAULT_DEST_PORT);
  g_beacon_ms = prefs.getUShort("beacon_ms", DEFAULT_BEACON_MS);
  g_ping_ms = prefs.getUShort("ping_ms", DEFAULT_PING_MS);
  g_udp_ms = prefs.getUShort("udp_ms", DEFAULT_UDP_MS);
  prefs.end();

  if (g_ssid.length() == 0) {           // first boot after the namespace rename?
    prefs.begin(NVS_NS_LEGACY, true);
    String old_ssid = prefs.getString("ssid", "");
    if (old_ssid.length()) {
      g_ssid = old_ssid;
      g_pass = prefs.getString("pass", "");
      g_name = prefs.getString("name", def);
      g_dest_ip = prefs.getString("dest_ip", DEFAULT_DEST_IP);
      g_dest_port = prefs.getUShort("dest_port", DEFAULT_DEST_PORT);
      g_beacon_ms = prefs.getUShort("beacon_ms", DEFAULT_BEACON_MS);
      g_ping_ms = prefs.getUShort("ping_ms", DEFAULT_PING_MS);
      g_udp_ms = prefs.getUShort("udp_ms", DEFAULT_UDP_MS);
      prefs.end();
      save_str("ssid", g_ssid);
      save_str("pass", g_pass);
      save_str("name", g_name);
      save_str("dest_ip", g_dest_ip);
      save_u16("dest_port", g_dest_port);
      save_u16("beacon_ms", g_beacon_ms);
      save_u16("ping_ms", g_ping_ms);
      save_u16("udp_ms", g_udp_ms);
      Serial.println("{\"event\":\"nvs_migrated\",\"from\":\"csimesh\",\"to\":\"spectresense\"}");
    } else {
      prefs.end();
    }
  }

  if (g_beacon_ms < 10) g_beacon_ms = DEFAULT_BEACON_MS;
  if (g_ping_ms < 5) g_ping_ms = DEFAULT_PING_MS;
  if (g_udp_ms < 50) g_udp_ms = DEFAULT_UDP_MS;
}

static void save_str(const char *k, const String &v) { prefs.begin(NVS_NS, false); prefs.putString(k, v); prefs.end(); }
static void save_u16(const char *k, uint16_t v) { prefs.begin(NVS_NS, false); prefs.putUShort(k, v); prefs.end(); }

// ---------------- CSI callback: copy only, no printing / heavy math ----------------
static bool IRAM_ATTR allowed_mac(const uint8_t *m) {
  if (g_have_bssid && memcmp(m, g_bssid, 6) == 0) return true;
  int n = g_nmesh;
  for (int i = 0; i < n; i++) if (memcmp(m, g_mesh_macs[i], 6) == 0) return true;
  return false;
}

static void csi_cb(void *ctx, wifi_csi_info_t *info) {
  if (!info || !info->buf || info->len <= 0) return;
  g_cb_total++;
  if (!allowed_mac(info->mac)) { g_cb_ignored++; return; }
  portENTER_CRITICAL(&g_mux);
  uint8_t next = (g_head + 1) % RING;
  if (next == g_tail) {
    g_cb_drop++;
  } else {
    CsiFrame &f = g_ring[g_head];
    int n = info->len > MAX_LEN ? MAX_LEN : info->len;
    f.len = n;
    f.rssi = info->rx_ctrl.rssi;
    f.fw_invalid = info->first_word_invalid;
    f.t_ms = millis();
    memcpy(f.mac, info->mac, 6);
    memcpy(f.buf, info->buf, n);
    g_head = next;
  }
  portEXIT_CRITICAL(&g_mux);
}

static bool pop_frame(CsiFrame &out) {
  bool ok = false;
  portENTER_CRITICAL(&g_mux);
  if (g_tail != g_head) {
    memcpy(&out, &g_ring[g_tail], sizeof(CsiFrame));
    g_tail = (g_tail + 1) % RING;
    ok = true;
  }
  portEXIT_CRITICAL(&g_mux);
  return ok;
}

// ---------------- ESP-NOW receive: auto-discover CSIM mesh peers ----------------
static void add_mesh_mac(const uint8_t *m) {
  if (memcmp(m, g_self, 6) == 0) return;
  int n = g_nmesh;
  for (int i = 0; i < n; i++) if (memcmp(m, g_mesh_macs[i], 6) == 0) return;
  if (n >= MAX_PEERS) return;
  memcpy(g_mesh_macs[n], m, 6);
  g_nmesh = n + 1;
}

static void espnow_recv_cb(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (!info || !data || len < (int)sizeof(Beacon)) return;
  if (memcmp(data, "CSIM", 4) != 0) return;
  g_espnow_rx++;
  add_mesh_mac(info->src_addr);
}

static bool is_mesh_mac(const uint8_t *m) {
  int n = g_nmesh;
  for (int i = 0; i < n; i++) if (memcmp(m, g_mesh_macs[i], 6) == 0) return true;
  return false;
}

// ---------------- per-peer / per-bucket state ----------------
static Peer *peer_for(const uint8_t *mac, uint32_t now) {
  for (int i = 0; i < MAX_PEERS; i++)
    if (g_peers[i].used && memcmp(g_peers[i].mac, mac, 6) == 0) return &g_peers[i];
  int idx = -1;
  for (int i = 0; i < MAX_PEERS; i++) if (!g_peers[i].used) { idx = i; break; }
  if (idx < 0) {
    uint32_t oldest = 0;
    for (int i = 0; i < MAX_PEERS; i++) {
      uint32_t age = now - g_peers[i].last_seen;
      if (age >= oldest) { oldest = age; idx = i; }
    }
    if (oldest < PEER_STALE_MS) return nullptr;
  }
  Peer *p = &g_peers[idx];
  memset(p, 0, sizeof(Peer));
  p->used = true;
  memcpy(p->mac, mac, 6);
  p->last_seen = now;
  return p;
}

static Bucket *bucket_for(Peer *p, uint16_t len) {
  for (int i = 0; i < MAX_BUCKETS; i++)
    if (p->b[i].used && p->b[i].len == len) return &p->b[i];
  int idx = -1;
  for (int i = 0; i < MAX_BUCKETS; i++) if (!p->b[i].used) { idx = i; break; }
  if (idx < 0) {
    idx = 0;
    for (int i = 1; i < MAX_BUCKETS; i++)
      if (p->b[i].last_ms < p->b[idx].last_ms) idx = i;
  }
  Bucket *nb = &p->b[idx];
  memset(nb, 0, sizeof(Bucket));
  nb->used = true;
  nb->len = len;
  return nb;
}

static inline void ema_update(float &mean, float &var, float x, float a) {
  float d = x - mean;
  mean += a * d;
  var = (1.0f - a) * (var + a * d * d);
}

static void process_frame(const CsiFrame &f) {
  uint32_t now = f.t_ms;
  Peer *p = peer_for(f.mac, now);
  if (!p) return;
  p->is_ap = g_have_bssid && memcmp(f.mac, g_bssid, 6) == 0;
  p->is_mesh = is_mesh_mac(f.mac);
  p->last_seen = now;

  int start = f.fw_invalid ? 4 : 0;
  int pairs = (f.len - start) / 2;
  if (pairs < 8) return;
  if (pairs > MAX_SC) pairs = MAX_SC;
  Bucket *st = bucket_for(p, (uint16_t)f.len);
  if (!st) return;

  float sum = 0;
  for (int i = 0; i < pairs; i++) {
    float im = (float)f.buf[start + 2 * i];
    float re = (float)f.buf[start + 2 * i + 1];
    float m = sqrtf(im * im + re * re);
    g_mag[i] = m;
    sum += m;
  }
  if (sum <= 0) return;
  float fmean = sum / pairs;

  float xb[BINS];
  float cnt[BINS];
  for (int b = 0; b < BINS; b++) { xb[b] = 0.0f; cnt[b] = 0.0f; }
  for (int i = 0; i < pairs; i++) {
    int b = (i * BINS) / pairs;
    if (b >= BINS) b = BINS - 1;
    xb[b] += g_mag[i] / fmean;
    cnt[b] += 1.0f;
  }
  for (int b = 0; b < BINS; b++) {
    if (cnt[b] > 0.0f) xb[b] /= cnt[b]; else xb[b] = 1.0f;
  }

  uint32_t dt = st->have ? (now - st->last_ms) : 0;
  if (!st->have || dt > RESET_GAP_MS) {
    for (int b = 0; b < BINS; b++) {
      st->mean[b] = xb[b];
      st->var[b] = 0.0f;
      st->prev[b] = xb[b];
    }
    st->motion_mean = 0.0f;
    st->motion_var = 0.0f;
    st->rssi_mean = (float)f.rssi;
    st->rssi_var = 0.0f;
    st->have = true;
  } else {
    if (dt < 1) dt = 1;
    float a = 1.0f - expf(-(float)dt / EMA_TAU_MS);
    if (a > 0.9f) a = 0.9f;
    float md = 0.0f;
    for (int b = 0; b < BINS; b++) md += fabsf(xb[b] - st->prev[b]);
    md /= (float)BINS;
    ema_update(st->motion_mean, st->motion_var, md, a);
    ema_update(st->rssi_mean, st->rssi_var, (float)f.rssi, a);
    for (int b = 0; b < BINS; b++) {
      ema_update(st->mean[b], st->var[b], xb[b], a);
      st->prev[b] = xb[b];
    }
  }
  st->last_ms = now;
  st->frames_total++;
  st->win_frames++;
  st->nsc = (uint16_t)pairs;
}

// ---------------- network / radio lifecycle ----------------
static void stop_ping() {
  if (g_ping) {
    esp_ping_stop(g_ping);
    esp_ping_delete_session(g_ping);
    g_ping = nullptr;
  }
}

static void start_ping() {
  if (g_ping) return;
  IPAddress gw = WiFi.gatewayIP();
  if (gw[0] == 0 && gw[1] == 0 && gw[2] == 0 && gw[3] == 0) return;
  esp_ping_config_t cfg = ESP_PING_DEFAULT_CONFIG();
  cfg.count = ESP_PING_COUNT_INFINITE;
  cfg.interval_ms = g_ping_ms;
  cfg.timeout_ms = 1000;
  cfg.data_size = 32;
  ip_addr_t target;
  IP_ADDR4(&target, gw[0], gw[1], gw[2], gw[3]);
  cfg.target_addr = target;
  esp_ping_callbacks_t cbs = {};
  esp_err_t e = esp_ping_new_session(&cfg, &cbs, &g_ping);
  esp_err_t s = (e == ESP_OK) ? esp_ping_start(g_ping) : e;
  Serial.printf("{\"event\":\"ping_start\",\"gw\":\"%s\",\"interval_ms\":%u,\"new\":%d,\"start\":%d}\n",
                gw.toString().c_str(), (unsigned)g_ping_ms, (int)e, (int)s);
}

static void stop_radio_features() {
  stop_ping();
  if (g_csi_on) { esp_wifi_set_csi(false); g_csi_on = false; }
  if (g_espnow_on) {
    esp_now_unregister_recv_cb();
    esp_now_deinit();
    g_espnow_on = false;
  }
  g_have_bssid = false;
  g_nmesh = 0;
}

static void enable_csi() {
  if (g_csi_on) return;
  const uint8_t *b = WiFi.BSSID();
  if (b) memcpy(g_bssid, b, 6); else memset(g_bssid, 0, 6);
  g_have_bssid = (b != nullptr);

  esp_wifi_set_promiscuous(g_promisc);
  wifi_promiscuous_filter_t filt = {};
  filt.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA;
  esp_wifi_set_promiscuous_filter(&filt);

  wifi_csi_config_t c = {};
  c.lltf_en = true;
  c.htltf_en = true;
  c.stbc_htltf2_en = true;
  c.ltf_merge_en = true;
  c.channel_filter_en = false;
  c.manu_scale = false;
  c.shift = 0;
  c.dump_ack_en = false;
  esp_err_t e1 = esp_wifi_set_csi_config(&c);
  esp_err_t e2 = esp_wifi_set_csi_rx_cb(csi_cb, nullptr);
  esp_err_t e3 = esp_wifi_set_csi(true);
  g_csi_on = (e3 == ESP_OK);

  esp_err_t n1 = 0, n2 = 0, n3 = 0;
  if (!g_espnow_on) {
    n1 = esp_now_init();
    n2 = esp_now_register_recv_cb(espnow_recv_cb);
    esp_now_peer_info_t peer = {};
    memcpy(peer.peer_addr, g_udp, 6);
    peer.channel = 0;
    peer.encrypt = false;
    peer.ifidx = WIFI_IF_STA;
    n3 = esp_now_add_peer(&peer);
    {
      esp_now_rate_config_t rc = {};
      rc.phymode = WIFI_PHY_MODE_HT20;
      rc.rate = WIFI_PHY_RATE_MCS0_LGI;
      rc.ersu = false;
      rc.dcm = false;
      esp_err_t er = esp_now_set_peer_rate_config(g_udp, &rc);
      if (er != ESP_OK) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        esp_err_t er2 = esp_wifi_config_espnow_rate(WIFI_IF_STA, WIFI_PHY_RATE_MCS0_LGI);
#pragma GCC diagnostic pop
        Serial.printf("{\"event\":\"espnow_rate\",\"peer_rate\":%d,\"fallback\":%d}\n", (int)er, (int)er2);
      }
    }
    g_espnow_on = (n1 == ESP_OK);
  }
  Serial.printf("{\"event\":\"csi_enable\",\"set_config\":%d,\"set_cb\":%d,\"set_csi\":%d,\"espnow_init\":%d,\"espnow_cb\":%d,\"espnow_peer\":%d,\"bssid\":\"%s\",\"channel\":%d}\n",
                (int)e1, (int)e2, (int)e3, (int)n1, (int)n2, (int)n3, mac_str(g_bssid).c_str(), WiFi.channel());
  start_ping();
  int32_t now = (int32_t)millis();
  int32_t phase = (int32_t)(g_slot % g_beacon_ms);
  g_last_beacon = now - phase;
  g_last_udp = now;
}

static void connect_wifi() {
  if (!g_ssid.length()) return;
  stop_radio_features();
  WiFi.disconnect();
  WiFi.begin(g_ssid.c_str(), g_pass.c_str());
  g_last_conn_try = millis();
  g_reported_conn = false;
}

static int count_used_peers() {
  int n = 0;
  for (int i = 0; i < MAX_PEERS; i++) if (g_peers[i].used) n++;
  return n;
}

static void print_status() {
  Serial.printf("{\"event\":\"status\",\"fw\":\"%s\",\"name\":\"%s\",\"mac\":\"%s\",\"ssid\":\"%s\",\"wifi\":%s,\"ip\":\"%s\",\"ch\":%d,\"dest\":\"%s:%u\",\"csi\":%s,\"espnow\":%s,\"peers\":%d,\"mesh_peers\":%d,\"beacon_ms\":%u,\"ping_ms\":%u,\"udp_ms\":%u,\"espnow_tx\":%lu,\"espnow_rx\":%lu,\"udp_tx\":%lu,\"udp_fail\":%lu,\"cb_total\":%lu,\"cb_ignored\":%lu,\"drop\":%lu,\"heap\":%lu}\n",
                FW_VERSION, g_name.c_str(), mac_str(g_self).c_str(), g_ssid.c_str(),
                WiFi.status() == WL_CONNECTED ? "true" : "false", WiFi.localIP().toString().c_str(), WiFi.channel(),
                g_dest_ip.c_str(), g_dest_port, g_csi_on ? "true" : "false", g_espnow_on ? "true" : "false",
                count_used_peers(), g_nmesh, g_beacon_ms, g_ping_ms, g_udp_ms,
                (unsigned long)g_espnow_tx, (unsigned long)g_espnow_rx, (unsigned long)g_udp_tx, (unsigned long)g_udp_fail,
                (unsigned long)g_cb_total, (unsigned long)g_cb_ignored, (unsigned long)g_cb_drop, (unsigned long)ESP.getFreeHeap());
}

static void handle_serial() {
  static String line;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (line.startsWith("WIFI ")) {
        String rest = line.substring(5);
        int tab = rest.indexOf('\t');
        String ssid = tab >= 0 ? rest.substring(0, tab) : rest;
        String pass = tab >= 0 ? rest.substring(tab + 1) : String("");
        ssid.trim();
        if (ssid.length()) {
          g_ssid = ssid; g_pass = pass;
          save_str("ssid", g_ssid); save_str("pass", g_pass);
          Serial.printf("{\"event\":\"wifi_saved\",\"ssid\":\"%s\",\"pass_len\":%d}\n", g_ssid.c_str(), g_pass.length());
          connect_wifi();
        } else Serial.println("{\"event\":\"err\",\"msg\":\"empty ssid\"}");
      } else if (line.startsWith("NAME ")) {
        String nm = line.substring(5); nm.trim();
        if (nm.length() && nm.length() <= 31) { g_name = nm; save_str("name", g_name); }
        Serial.printf("{\"event\":\"name\",\"name\":\"%s\"}\n", g_name.c_str());
      } else if (line.startsWith("DEST ")) {
        String rest = line.substring(5); rest.trim();
        int sp = rest.indexOf(' ');
        String ip = sp >= 0 ? rest.substring(0, sp) : rest;
        int port = sp >= 0 ? rest.substring(sp + 1).toInt() : 41235;
        IPAddress tmp;
        if (tmp.fromString(ip) && port > 0 && port < 65536) {
          g_dest_ip = ip; g_dest_port = (uint16_t)port;
          save_str("dest_ip", g_dest_ip);
          prefs.begin(NVS_NS, false); prefs.putUShort("dest_port", g_dest_port); prefs.end();
        }
        Serial.printf("{\"event\":\"dest\",\"dest\":\"%s:%u\"}\n", g_dest_ip.c_str(), g_dest_port);
      } else if (line.startsWith("PING ")) {
        int v = line.substring(5).toInt();
        if (v >= 5 && v <= 2000) { g_ping_ms = (uint16_t)v; save_u16("ping_ms", g_ping_ms); stop_ping(); if (WiFi.status() == WL_CONNECTED) start_ping(); }
        Serial.printf("{\"event\":\"ping_ms\",\"ms\":%u}\n", g_ping_ms);
      } else if (line.startsWith("BEACON ")) {
        int v = line.substring(7).toInt();
        if (v >= 10 && v <= 2000) { g_beacon_ms = (uint16_t)v; save_u16("beacon_ms", g_beacon_ms); }
        Serial.printf("{\"event\":\"beacon_ms\",\"ms\":%u}\n", g_beacon_ms);
      } else if (line.startsWith("UDP ")) {
        int v = line.substring(4).toInt();
        if (v >= 50 && v <= 2000) { g_udp_ms = (uint16_t)v; save_u16("udp_ms", g_udp_ms); }
        Serial.printf("{\"event\":\"udp_ms\",\"ms\":%u}\n", g_udp_ms);
      } else if (line.startsWith("PROMISC ")) {
        g_promisc = line.substring(8).toInt() != 0;
        esp_wifi_set_promiscuous(g_promisc);
        Serial.printf("{\"event\":\"promisc\",\"on\":%d}\n", g_promisc ? 1 : 0);
      } else if (line == "STATUS") {
        print_status();
      } else if (line == "REBOOT") {
        Serial.println("{\"event\":\"reboot\"}");
        Serial.flush();
        ESP.restart();
      } else if (line.length()) {
        Serial.println("{\"event\":\"help\",\"cmds\":[\"WIFI <ssid>\\t<pass>\",\"NAME <label>\",\"DEST <ip> <port>\",\"PING <ms>\",\"BEACON <ms>\",\"UDP <ms>\",\"PROMISC <0|1>\",\"STATUS\",\"REBOOT\"]}");
      }
      line = "";
    } else if (line.length() < 180) {
      line += ch;
    }
  }
}

static void send_beacon() {
  if (!g_espnow_on) return;
  Beacon b;
  memcpy(b.magic, "CSIM", 4);
  memcpy(b.mac, g_self, 6);
  b.seq = ++g_beacon_seq;
  b.slot = g_slot;
  esp_err_t e = esp_now_send(g_udp, (const uint8_t *)&b, sizeof(b));
  if (e == ESP_OK) g_espnow_tx++; else g_espnow_tx_fail++;
}

// ---------------- compact binary telemetry (CSM3) ----------------
static uint8_t g_pkt[PKT_MAX];
static size_t g_plen = 0;

static inline void pk_u8(uint8_t v) { if (g_plen < PKT_MAX) g_pkt[g_plen++] = v; }
static inline void pk_u16(uint16_t v) { pk_u8((uint8_t)(v & 0xFF)); pk_u8((uint8_t)((v >> 8) & 0xFF)); }
static inline void pk_u32(uint32_t v) { pk_u8((uint8_t)(v & 0xFF)); pk_u8((uint8_t)((v >> 8) & 0xFF)); pk_u8((uint8_t)((v >> 16) & 0xFF)); pk_u8((uint8_t)((v >> 24) & 0xFF)); }
static inline void pk_i16(int16_t v) { pk_u16((uint16_t)v); }
static inline void pk_bytes(const void *p, size_t n) {
  if (g_plen + n <= PKT_MAX) { memcpy(g_pkt + g_plen, p, n); g_plen += n; }
  else g_plen = PKT_MAX;
}
static inline uint8_t q_amp(float v) {
  if (!(v > 0.0f)) return 0;
  float x = v * 64.0f + 0.5f;
  if (x > 255.0f) x = 255.0f;
  return (uint8_t)x;
}
static inline uint8_t q_astd(float v) {
  if (!(v > 0.0f)) return 0;
  float x = v * 256.0f + 0.5f;
  if (x > 255.0f) x = 255.0f;
  return (uint8_t)x;
}
static inline uint8_t q_rssi_std(float v) {
  if (!(v > 0.0f)) return 0;
  float x = v * 10.0f + 0.5f;
  if (x > 255.0f) x = 255.0f;
  return (uint8_t)x;
}
static inline uint16_t q_milli(float v) {
  if (!(v > 0.0f)) return 0;
  float x = v * 1000.0f + 0.5f;
  if (x > 65535.0f) x = 65535.0f;
  return (uint16_t)x;
}

static Bucket *pick_bucket(Peer *p, uint32_t now, uint32_t *age_out) {
  Bucket *best = nullptr;
  uint32_t best_age = 0;
  for (int i = 0; i < MAX_BUCKETS; i++) {
    Bucket *b = &p->b[i];
    if (!b->used || !b->have) continue;
    uint32_t age = now - b->last_ms;
    if (age > PEER_STALE_MS) continue;
    if (!best) { best = b; best_age = age; continue; }
    if (b->win_frames > best->win_frames ||
        (b->win_frames == best->win_frames && age < best_age)) {
      best = b; best_age = age;
    }
  }
  if (best && age_out) *age_out = best_age;
  return best;
}

static void send_udp() {
  if (WiFi.status() != WL_CONNECTED) return;
  IPAddress dst;
  if (!dst.fromString(g_dest_ip)) return;
  uint32_t now = millis();
  size_t name_len = g_name.length();
  if (name_len > 24) name_len = 24;

  g_plen = 0;
  pk_bytes("CSM3", 4);
  pk_u8(PROTO_VER);
  pk_u8((uint8_t)(HDR_LEN + name_len));
  pk_u16(++g_pkt_seq);
  pk_u32(now);
  pk_bytes(g_self, 6);
  pk_u8((uint8_t)WiFi.channel());
  pk_u8((uint8_t)name_len);
  pk_u8(0); // n_links placeholder
  pk_u8((uint8_t)g_nmesh);
  pk_u16(g_beacon_ms);
  pk_u16(g_ping_ms);
  pk_u16(g_udp_ms);
  pk_u32(g_cb_total);
  pk_u32(g_cb_drop);
  pk_u32(g_espnow_tx);
  pk_u32(g_espnow_rx);
  pk_u8(FW_VER_MAJOR); pk_u8(FW_VER_MINOR); pk_u8(FW_VER_PATCH);  // CSM3 firmware version
  pk_u8(0);
  if (name_len) pk_bytes(g_name.c_str(), name_len);

  int nlinks = 0;
  for (int i = 0; i < MAX_PEERS; i++) {
    Peer &p = g_peers[i];
    if (!p.used) continue;
    if (now - p.last_seen > PEER_STALE_MS) continue;
    uint32_t age = 0;
    Bucket *b = pick_bucket(&p, now, &age);
    if (!b) continue;
    if (g_plen + LINK_REC_LEN > PKT_MAX) break;

    pk_bytes(p.mac, 6);
    pk_u8(p.is_ap ? 1 : (p.is_mesh ? 2 : 0));
    pk_u16(b->len);
    pk_u16(b->win_frames);
    uint32_t age_c = age > 65535 ? 65535 : age;
    pk_u16((uint16_t)age_c);
    float rssi10 = b->rssi_mean * 10.0f;
    if (rssi10 > 32767.0f) rssi10 = 32767.0f;
    if (rssi10 < -32768.0f) rssi10 = -32768.0f;
    pk_i16((int16_t)lroundf(rssi10));
    pk_u8(q_rssi_std(sqrtf(b->rssi_var)));
    pk_u16(q_milli(b->motion_mean));
    pk_u16(q_milli(sqrtf(b->motion_var)));
    pk_u8(1); // valid
    for (int k = 0; k < BINS; k++) pk_u8(q_amp(b->mean[k]));
    for (int k = 0; k < BINS; k++) pk_u8(q_astd(sqrtf(b->var[k])));
    nlinks++;
  }
  if (g_plen < HDR_LEN + name_len + 1) return; // should never happen
  g_pkt[20] = (uint8_t)nlinks;

  for (int i = 0; i < MAX_PEERS; i++)
    for (int j = 0; j < MAX_BUCKETS; j++)
      g_peers[i].b[j].win_frames = 0;

  if (g_udp_port.beginPacket(dst, g_dest_port)) {
    g_udp_port.write(g_pkt, g_plen);
    int ep = g_udp_port.endPacket();
    if (ep) g_udp_tx++; else g_udp_fail++;
  } else {
    g_udp_fail++;
  }
}

static void print_summary() {
  int peers = count_used_peers();
  Serial.printf("[spectre-sense] %s %s ip=%s ch=%d wifi=%d peers=%d mesh=%d tx=%lu rx=%lu udp=%lu/%lu cb=%lu drop=%lu heap=%lu\n",
                FW_VERSION, g_name.c_str(), WiFi.localIP().toString().c_str(), WiFi.channel(),
                WiFi.status() == WL_CONNECTED ? 1 : 0, peers, g_nmesh,
                (unsigned long)g_espnow_tx, (unsigned long)g_espnow_rx,
                (unsigned long)g_udp_tx, (unsigned long)g_udp_fail,
                (unsigned long)g_cb_total, (unsigned long)g_cb_drop, (unsigned long)ESP.getFreeHeap());
}

// ---------------- HTTP OTA (port 8080) ----------------
static WebServer g_http(8080);
static bool g_http_on = false;
static bool g_ota_ok = false;
static bool g_ota_active = false;
static bool g_ota_reboot = false;
static uint32_t g_ota_reboot_at = 0;
static uint32_t g_ota_last_ms = 0;
static String g_ota_err;
static size_t g_ota_bytes = 0;

static void ota_pause_radio() {
  if (g_csi_on) esp_wifi_set_csi(false);
  esp_wifi_set_promiscuous(false);
}

static void ota_resume_radio() {
  if (g_csi_on) {
    esp_wifi_set_promiscuous(g_promisc);
    esp_wifi_set_csi(true);
  }
}

// Last loop step (survives a watchdog/panic reset in RTC memory): 1 serial, 2 http,
// 3 wifi check, 4 frame processing, 5 beacon/udp, 6 ota, 0 end-of-loop.
RTC_NOINIT_ATTR uint32_t g_rtc_step;
RTC_NOINIT_ATTR uint32_t g_rtc_loops;
RTC_NOINIT_ATTR uint32_t g_rtc_ms;
static uint32_t g_prev_step = 0, g_prev_loops = 0, g_prev_ms = 0;

static const char *chip_name() {
#if CONFIG_IDF_TARGET_ESP32S3
  return "esp32s3";
#elif CONFIG_IDF_TARGET_ESP32
  return "esp32";
#else
  return "unknown";
#endif
}

// Why the chip last reset: poweron / sw (ESP.restart, OTA) / task_wdt / panic / brownout ...
static const char *reset_reason_str() {
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON: return "poweron";
    case ESP_RST_EXT: return "ext";
    case ESP_RST_SW: return "sw";
    case ESP_RST_PANIC: return "panic";
    case ESP_RST_INT_WDT: return "int_wdt";
    case ESP_RST_TASK_WDT: return "task_wdt";
    case ESP_RST_WDT: return "wdt";
    case ESP_RST_DEEPSLEEP: return "deepsleep";
    case ESP_RST_BROWNOUT: return "brownout";
    case ESP_RST_SDIO: return "sdio";
    default: return "unknown";
  }
}

// Build variant, used by tools/push-ota.py to pick the matching binary.
static const char *board_name() {
#if defined(ARDUINO_XIAO_ESP32S3)
  return "xiao";
#elif CONFIG_IDF_TARGET_ESP32S3
  return "s3";
#elif CONFIG_IDF_TARGET_ESP32
  return "esp32";
#else
  return "unknown";
#endif
}

static void http_status() {
  const esp_partition_t *run = esp_ota_get_running_partition();
  static char buf[900];  // static: keep ~900 bytes off the loop-task stack
  snprintf(buf, sizeof(buf),
           "{\"node\":\"%s\",\"fw\":\"%s\",\"chip\":\"%s\",\"board\":\"%s\",\"reset\":\"%s\",\"mac\":\"%s\",\"ip\":\"%s\",\"ch\":%d,\"heap\":%lu,\"peers\":%d,\"mesh_peers\":%d,\"uptime_ms\":%lu,\"wifi\":%s,\"csi\":%s,\"partition\":\"%s\",\"beacon_ms\":%u,\"ping_ms\":%u,\"udp_ms\":%u,\"espnow_tx\":%lu,\"espnow_rx\":%lu,\"udp_tx\":%lu,\"udp_fail\":%lu,\"cb_total\":%lu,\"drop\":%lu,\"stack\":%u,\"prev_step\":%u,\"prev_loops\":%lu,\"prev_ms\":%lu}",
           g_name.c_str(), FW_VERSION, chip_name(), board_name(), reset_reason_str(), mac_str(g_self).c_str(), WiFi.localIP().toString().c_str(), WiFi.channel(),
           (unsigned long)ESP.getFreeHeap(), count_used_peers(), g_nmesh, (unsigned long)millis(),
           WiFi.status() == WL_CONNECTED ? "true" : "false", g_csi_on ? "true" : "false",
           run ? run->label : "?", g_beacon_ms, g_ping_ms, g_udp_ms,
           (unsigned long)g_espnow_tx, (unsigned long)g_espnow_rx, (unsigned long)g_udp_tx, (unsigned long)g_udp_fail,
           (unsigned long)g_cb_total, (unsigned long)g_cb_drop,
           (unsigned)uxTaskGetStackHighWaterMark(NULL),
           (unsigned)g_prev_step, (unsigned long)g_prev_loops, (unsigned long)g_prev_ms);
  g_http.send(200, "application/json", buf);
}

static void http_config() {
  String ssid = g_http.arg("ssid");
  String pass = g_http.arg("pass");
  String dest_ip = g_http.arg("dest_ip");
  String port_s = g_http.arg("dest_port");
  ssid.trim(); dest_ip.trim();
  int port = port_s.length() ? port_s.toInt() : (int)g_dest_port;
  IPAddress tmp;
  if (!ssid.length() || ssid.length() > 31) {
    g_http.send(400, "application/json", "{\"ok\":false,\"error\":\"bad ssid\"}");
    return;
  }
  if (pass.length() > 63) {
    g_http.send(400, "application/json", "{\"ok\":false,\"error\":\"bad password\"}");
    return;
  }
  if (!dest_ip.length()) dest_ip = g_dest_ip;
  if (!tmp.fromString(dest_ip)) {
    g_http.send(400, "application/json", "{\"ok\":false,\"error\":\"bad dest_ip\"}");
    return;
  }
  if (port < 1 || port > 65535) {
    g_http.send(400, "application/json", "{\"ok\":false,\"error\":\"bad dest_port\"}");
    return;
  }
  g_ssid = ssid;
  g_pass = pass;
  g_dest_ip = dest_ip;
  g_dest_port = (uint16_t)port;
  save_str("ssid", g_ssid);
  save_str("pass", g_pass);
  save_str("dest_ip", g_dest_ip);
  save_u16("dest_port", g_dest_port);
  g_http.send(200, "application/json", "{\"ok\":true,\"rebooting\":true}");
  Serial.println("{\"event\":\"config_saved\",\"rebooting\":true}");
  g_ota_reboot = true;
  g_ota_reboot_at = millis() + 800;
}

static void http_setup() {
  g_http.on("/status", HTTP_GET, http_status);
  g_http.on("/", HTTP_GET, http_status);
  g_http.on("/config", HTTP_POST, http_config);
  g_http.on("/update", HTTP_POST, []() {
    g_ota_active = false;
    if (g_ota_ok) {
      g_http.send(200, "application/json", "{\"ok\":true,\"rebooting\":true}");
      g_ota_reboot = true;
      g_ota_reboot_at = millis() + 800;
    } else {
      ota_resume_radio();
      String m = String("{\"ok\":false,\"error\":\"") + (g_ota_err.length() ? g_ota_err : String(Update.errorString())) + "\"}";
      g_http.send(500, "application/json", m);
    }
  }, []() {
    HTTPUpload &up = g_http.upload();
    if (up.status == UPLOAD_FILE_START) {
      g_ota_ok = false; g_ota_err = ""; g_ota_bytes = 0;
      g_ota_active = true;
      g_ota_last_ms = millis();
      ota_pause_radio();
      Serial.printf("{\"event\":\"ota_start\",\"file\":\"%s\"}\n", up.filename.c_str());
      if (!Update.begin(UPDATE_SIZE_UNKNOWN, U_FLASH)) {
        g_ota_err = Update.errorString();
        Serial.printf("{\"event\":\"ota_begin_fail\",\"err\":\"%s\"}\n", g_ota_err.c_str());
      }
    } else if (up.status == UPLOAD_FILE_WRITE) {
      if (g_ota_err.length()) return;
      g_ota_last_ms = millis();
      if (Update.write(up.buf, up.currentSize) != up.currentSize) {
        g_ota_err = Update.errorString();
        Update.abort();
      } else {
        g_ota_bytes += up.currentSize;
      }
    } else if (up.status == UPLOAD_FILE_END) {
      g_ota_last_ms = millis();
      if (!g_ota_err.length() && Update.end(true)) {
        g_ota_ok = true;
        Serial.printf("{\"event\":\"ota_done\",\"bytes\":%u}\n", (unsigned)g_ota_bytes);
      } else {
        if (!g_ota_err.length()) g_ota_err = Update.errorString();
        Serial.printf("{\"event\":\"ota_fail\",\"err\":\"%s\"}\n", g_ota_err.c_str());
      }
    } else if (up.status == UPLOAD_FILE_ABORTED) {
      Update.abort();
      g_ota_err = "aborted";
      g_ota_active = false;
      ota_resume_radio();
    }
  });
  g_http.onNotFound([]() { g_http.send(404, "application/json", "{\"ok\":false,\"error\":\"not found\"}"); });
}

static void http_loop() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (!g_http_on) {
    http_setup();
    g_http.begin();
    g_http_on = true;
    Serial.printf("{\"event\":\"http_start\",\"port\":8080,\"fw\":\"%s\"}\n", FW_VERSION);
  }
  g_http.handleClient();
  if (g_ota_reboot && (int32_t)(millis() - g_ota_reboot_at) >= 0) {
    Serial.println("{\"event\":\"ota_reboot\"}");
    Serial.flush();
    ESP.restart();
  }
}

// Force every controllable status LED off exactly once at boot.
// Never call RGB/RMT writes from loop(): re-initializing the RMT driver every
// second can make S3 WS2812 LEDs flash. After clearing the latched RGB frame,
// park the data pin low so the LED stays off indefinitely.
static inline void leds_init_off() {
#if defined(ARDUINO_XIAO_ESP32S3)
  // XIAO user LED is active-low on GPIO21.
  pinMode(21, OUTPUT);
  digitalWrite(21, HIGH);
#elif CONFIG_IDF_TARGET_ESP32S3
  // Heltec V3 white LED (active-high) and Vext (high = off).
  pinMode(35, OUTPUT);
  digitalWrite(35, LOW);
  pinMode(36, OUTPUT);
  digitalWrite(36, HIGH);
  // Common S3 boards expose a plain LED on GPIO2.
  pinMode(2, OUTPUT);
  digitalWrite(2, LOW);
  // Generic ESP32-S3 DevKitC RGB WS2812: clear any latched color once, then park low.
#if defined(PIN_RGB_LED)
  rgbLedWrite(PIN_RGB_LED, 0, 0, 0);
  pinMode(PIN_RGB_LED, OUTPUT);
  digitalWrite(PIN_RGB_LED, LOW);
#else
  rgbLedWrite(48, 0, 0, 0);
  pinMode(48, OUTPUT);
  digitalWrite(48, LOW);
#endif
#else
  // Classic ESP32 DevKit onboard LED (active-high on GPIO2).
  pinMode(2, OUTPUT);
  digitalWrite(2, LOW);
#endif
}

void setup() {
  leds_init_off();
  Serial.begin(115200);
#if CONFIG_IDF_TARGET_ESP32S3 && ARDUINO_USB_CDC_ON_BOOT
  Serial.setTxTimeoutMs(0);
#endif
  delay(300);
  g_prev_step = g_rtc_step; g_prev_loops = g_rtc_loops; g_prev_ms = g_rtc_ms;
  g_rtc_loops = 0; g_rtc_step = 0xFFFFFFFFu; g_rtc_ms = 0;
  esp_read_mac(g_self, ESP_MAC_WIFI_STA);
  g_slot = ((uint16_t)g_self[4] << 8) | g_self[5];
  Serial.printf("{\"event\":\"boot\",\"app\":\"spectre-sense\",\"fw\":\"%s\",\"mac\":\"%s\"}\n", FW_VERSION, mac_str(g_self).c_str());
  load_prefs();
  Serial.printf("{\"event\":\"nvs\",\"name\":\"%s\",\"ssid_len\":%d,\"pass_len\":%d,\"dest\":\"%s:%u\",\"beacon_ms\":%u,\"ping_ms\":%u,\"udp_ms\":%u}\n",
                g_name.c_str(), g_ssid.length(), g_pass.length(), g_dest_ip.c_str(), g_dest_port,
                g_beacon_ms, g_ping_ms, g_udp_ms);

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
  if (g_ssid.length()) WiFi.begin(g_ssid.c_str(), g_pass.c_str());
  g_udp_port.begin(0);
  uint32_t now = millis();
  g_last_beacon = (int32_t)now;
  g_last_udp = (int32_t)now;
  g_last_print = (int32_t)now;
  g_last_conn_try = now;
}

void loop() {
  g_rtc_loops++;
  g_rtc_ms = millis();
  g_rtc_step = 1; handle_serial();
  g_rtc_step = 2; http_loop();
  uint32_t now = millis();

  if (g_ota_active) {
    g_rtc_step = 6;
    if ((int32_t)(now - g_ota_last_ms) > 20000) {
      Update.abort();
      g_ota_err = "timeout";
      g_ota_active = false;
      ota_resume_radio();
      Serial.println("{\"event\":\"ota_timeout\"}");
    }
    delay(1);
    return;
  }

  g_rtc_step = 3;
  if (WiFi.status() != WL_CONNECTED) {
    if (g_csi_on || g_espnow_on || g_ping) stop_radio_features();
    g_reported_conn = false;
    if (now - (uint32_t)g_last_conn_try > 10000 && g_ssid.length()) {
      g_last_conn_try = (int32_t)now;
      WiFi.disconnect();
      WiFi.begin(g_ssid.c_str(), g_pass.c_str());
      Serial.println("{\"event\":\"wifi_retry\"}");
    }
  } else if (!g_csi_on) {
    if (!g_reported_conn) {
      g_reported_conn = true;
      Serial.printf("{\"event\":\"wifi_connected\",\"ssid\":\"%s\",\"ip\":\"%s\",\"rssi\":%d,\"ch\":%d}\n",
                    WiFi.SSID().c_str(), WiFi.localIP().toString().c_str(), WiFi.RSSI(), WiFi.channel());
    }
    enable_csi();
  }

  g_rtc_step = 4;
  static CsiFrame f;
  int budget = 32;
  while (budget-- > 0 && pop_frame(f)) process_frame(f);

  g_rtc_step = 5;
  if (g_csi_on) {
    int32_t nowi = (int32_t)now;
    if ((int32_t)(nowi - g_last_beacon) >= (int32_t)g_beacon_ms) {
      g_last_beacon = nowi;
      send_beacon();
    }
    if ((int32_t)(nowi - g_last_udp) >= (int32_t)g_udp_ms) {
      g_last_udp = nowi;
      send_udp();
    }
  }

  if (PERIODIC_SUMMARY_MS > 0 && (int32_t)((int32_t)now - g_last_print) >= (int32_t)PERIODIC_SUMMARY_MS) {
    g_last_print = (int32_t)now;
    print_summary();
  }

  // No LED writes here: LEDs are held off from leds_init_off() at boot.

  g_rtc_step = 0;
  delay(1);
}
