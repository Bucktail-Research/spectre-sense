# CSM3 UDP protocol (firmware v3.0.0)

Little-endian, one UDP datagram per snapshot, default every 100 ms (10 Hz) to port 41235.

## Header (48 bytes, fixed)

| Offset | Type | Field |
|---|---|---|
| 0 | char[4] | magic `CSM3` |
| 4 | u8 | version = 3 |
| 5 | u8 | hdr_len = 48 + name_len |
| 6 | u16 | packet seq |
| 8 | u32 | node uptime ms (`millis()`) |
| 12 | u8[6] | node STA MAC |
| 18 | u8 | Wi-Fi channel |
| 19 | u8 | name_len (<= 24) |
| 20 | u8 | n_links |
| 21 | u8 | mesh_peers |
| 22 | u16 | beacon period ms |
| 24 | u16 | ping period ms |
| 26 | u16 | UDP period ms |
| 28 | u32 | cb_total (CSI callbacks) |
| 32 | u32 | cb_drop (ring drops) |
| 36 | u32 | espnow_tx |
| 40 | u32 | espnow_rx |
| 44 | u8 | fw major (3) |
| 45 | u8 | fw minor (0) |
| 46 | u8 | fw patch (0) |
| 47 | u8 | flags (0) |
| 48 | u8[name_len] | node name (UTF-8, not NUL-terminated) |

## Link records (85 bytes each, n_links records follow the name)

| Offset | Type | Field | Scale |
|---|---|---|---|
| 0 | u8[6] | peer MAC | |
| 6 | u8 | kind (0 other, 1 AP, 2 mesh) | |
| 7 | u16 | csi_len (bytes) | |
| 9 | u16 | frames since last snapshot | |
| 11 | u16 | age_ms since last CSI frame (clamped 65535) | |
| 13 | i16 | rssi mean x10 | dBm = v/10 |
| 15 | u8 | rssi std x10 | dB = v/10 |
| 16 | u16 | motion mean x1000 | abs-units = v/1000 |
| 18 | u16 | motion std x1000 | abs-units = v/1000 |
| 20 | u8 | flags (bit0 = valid) | |
| 21 | u8[32] | amp_mean bins x64 | normalized amp = v/64 (clip 3.98) |
| 53 | u8[32] | amp_std bins x256 | temporal std = v/256 (clip 1.0) |

Per-link window statistics are time-based EMAs over the last CSI frames (tau = 600 ms):
`amp_mean[32]` is the AGC-normalized magnitude profile; `amp_std[32]` is per-bin temporal
std; `motion` is the mean frame-to-frame L1 change of the normalized profile.

Legacy v2.2 JSON telemetry is still accepted by the collector during rolling upgrades and is
stored with `legacy: true`; it is ignored by the v3 feature pipeline.
