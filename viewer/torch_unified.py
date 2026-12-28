# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Spectre-Sense contributors.
# License: GNU GPL v3 or later (see LICENSE). NO WARRANTY. Attribution: NOTICE.md.
"""PyTorch GPU-capable unified temporal + link-attention model scaffold.

Designed for future unified datasets:
  link_seq: (B, T, L, F)  calibrated per-link CSI/temporal features
  geometry: (L, G)        static per-link floorplan geometry features
  basis:    (L, C)        Fresnel + ray cell sensitivity basis (optional)

Outputs:
  presence_logit, floor_logits, xy (normalized), occupancy_logits,
  link_attention.

The module is optional: the live viewer does not import PyTorch.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as _torch_exc:  # pragma: no cover
    torch = None
    nn = None
    F = None
    _TORCH_IMPORT_ERROR = str(_torch_exc)
else:
    _TORCH_IMPORT_ERROR = None


def require_torch() -> Any:
    if torch is None:
        raise RuntimeError(
            "PyTorch is not installed in this Python environment: " +
            str(_TORCH_IMPORT_ERROR))
    return torch


if torch is not None:
    class UnifiedTemporalLinkModel(nn.Module):
        """Per-link temporal encoder + geometry attention + tomography head.

        The occupancy head multiplies learned per-link activation weights by
        the static Fresnel/ray basis: a neural, geometry-conditioned tomography
        decoder. The location/presence/floor heads use attention-pooled link
        and geometry features.
        """

        def __init__(self, link_feat_dim: int, geom_feat_dim: int,
                     basis: np.ndarray | Any | None = None,
                     hidden: int = 64, num_floors: int = 2,
                     temporal_layers: int = 1, dropout: float = 0.15) -> None:
            super().__init__()
            require_torch()
            self.link_feat_dim = int(link_feat_dim)
            self.geom_feat_dim = int(geom_feat_dim)
            self.hidden = int(hidden)
            self.num_floors = int(num_floors)
            if basis is not None:
                b = torch.as_tensor(basis, dtype=torch.float32)
                if b.ndim != 2:
                    raise ValueError("basis must be (L, C)")
                self.register_buffer("basis", b)
                self.num_cells = int(b.shape[1])
            else:
                self.register_buffer("basis", torch.zeros((0, 0), dtype=torch.float32))
                self.num_cells = 0

            self.link_encoder = nn.Sequential(
                nn.Linear(self.link_feat_dim, hidden), nn.LayerNorm(hidden),
                nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            )
            self.geom_encoder = nn.Sequential(
                nn.Linear(self.geom_feat_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            )
            self.temporal = nn.GRU(
                hidden, hidden, num_layers=max(1, int(temporal_layers)),
                batch_first=True,
                dropout=float(dropout) if int(temporal_layers) > 1 else 0.0,
            )
            self.attn = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1),
            )
            self.presence_head = nn.Linear(2 * hidden, 1)
            self.floor_head = nn.Linear(2 * hidden, self.num_floors)
            self.xy_head = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 2),
            )
            self.link_occ_head = nn.Sequential(
                nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1),
            )
            self.occupancy_bias = nn.Parameter(torch.zeros(self.num_cells)) if self.num_cells else None

        def forward(self, link_seq: Any, geometry: Any,
                    valid: Any | None = None) -> dict[str, Any]:
            require_torch()
            if link_seq.ndim != 4:
                raise ValueError("link_seq must be (B, T, L, F)")
            B, T, L, Fdim = link_seq.shape
            if valid is None:
                valid = torch.ones((B, T, L), device=link_seq.device, dtype=link_seq.dtype)
            else:
                valid = valid.to(device=link_seq.device, dtype=link_seq.dtype)
            x = link_seq * valid.unsqueeze(-1)
            h = self.link_encoder(x)                         # B,T,L,H
            h = h.permute(0, 2, 1, 3).reshape(B * L, T, self.hidden)
            out, _ = self.temporal(h)                        # B*L,T,H
            hh = out[:, -1, :].reshape(B, L, self.hidden)   # final frame
            if geometry.ndim == 2:
                g = geometry.unsqueeze(0).expand(B, -1, -1)
            else:
                g = geometry
            g = self.geom_encoder(g)                         # B,L,H
            z = torch.cat([hh, g], dim=-1)                   # B,L,2H
            mask_last = valid[:, -1, :].bool()
            logits = self.attn(z).squeeze(-1)                # B,L
            logits = logits.masked_fill(~mask_last, -1e9)
            attn = torch.softmax(logits, dim=1)
            ctx = torch.sum(attn.unsqueeze(-1) * z, dim=1)   # B,2H
            presence_logit = self.presence_head(ctx).squeeze(-1)
            floor_logits = self.floor_head(ctx)
            xy = torch.tanh(self.xy_head(ctx))               # normalized [-1,1]
            link_occ = F.softplus(self.link_occ_head(z).squeeze(-1))  # B,L
            if self.num_cells and self.basis.shape[0] == L:
                occ_logits = torch.einsum("bl,lc->bc", link_occ, self.basis)
                if self.occupancy_bias is not None:
                    occ_logits = occ_logits + self.occupancy_bias.unsqueeze(0)
            else:
                occ_logits = torch.zeros((B, 0), device=link_seq.device)
            return {
                "presence_logit": presence_logit,
                "floor_logits": floor_logits,
                "xy": xy,
                "occupancy_logits": occ_logits,
                "link_attention": attn,
            }


def unified_multitask_loss(out: dict[str, Any], batch: dict[str, Any],
                           weights: dict[str, float] | None = None) -> dict[str, Any]:
    """Multi-task loss with explicit masks (single-entity xy, floor, occupancy)."""
    require_torch()
    w = {"presence": 1.0, "floor": 1.0, "xy": 1.0, "occupancy": 1.0}
    if weights:
        w.update({k: float(v) for k, v in weights.items() if k in w})
    parts: dict[str, Any] = {}
    total = None

    if "presence" in batch:
        lp = F.binary_cross_entropy_with_logits(out["presence_logit"], batch["presence"].float())
        parts["presence"] = lp.detach().item()
        total = w["presence"] * lp if total is None else total + w["presence"] * lp

    if "floor" in batch:
        fl = batch["floor"].long()
        mask = fl >= 0
        if mask.any():
            lf = F.cross_entropy(out["floor_logits"][mask], fl[mask])
            parts["floor"] = lf.detach().item()
            total = w["floor"] * lf if total is None else total + w["floor"] * lf

    if "xy" in batch:
        mask = batch.get("xy_mask")
        if mask is not None and mask.any():
            lxy = F.smooth_l1_loss(out["xy"][mask], batch["xy"][mask])
            parts["xy"] = lxy.detach().item()
            total = w["xy"] * lxy if total is None else total + w["xy"] * lxy

    if "occupancy" in batch and out["occupancy_logits"].numel() > 0:
        target = batch["occupancy"].float()
        if target.shape[-1] == out["occupancy_logits"].shape[-1]:
            lo = F.binary_cross_entropy_with_logits(out["occupancy_logits"], target)
            parts["occupancy"] = lo.detach().item()
            total = w["occupancy"] * lo if total is None else total + w["occupancy"] * lo

    if total is None:
        total = out["presence_logit"].sum() * 0.0
    return {"total": total, "parts": parts}


def link_geometry_features(floorplan: dict[str, Any],
                           pairs: list[tuple[str, str]]) -> tuple[np.ndarray, list[str]]:
    """Static per-link geometry feature matrix for the PyTorch model."""
    from geometry import FloorplanGeometry
    geo = FloorplanGeometry(floorplan)
    names = [
        "distance_ft", "distance_xy_ft", "dz_ft", "floor_rx", "floor_tx",
        "floor_delta", "wall_crossings", "door_crossings",
        "fresnel_radius_mid_ft", "transmission_est", "ray_reflections",
        "ray_best_reflection", "ray_delay_spread", "ray_los_blocked",
    ]
    rows = []
    for rx, tx in pairs:
        a = geo.node(rx)
        fid = int(a["floor"]) if a else 2
        gi = geo.link_geometry(rx, tx, fid)
        rs = geo.ray_summary(rx, tx, fid, max_reflections=1)
        if gi is None:
            rows.append([0.0] * len(names))
            continue
        rows.append([
            float(gi["distance_ft"]) / 40.0,
            float(gi["distance_xy_ft"]) / 40.0,
            float(gi["dz_ft"]) / 9.0,
            float(gi["floor_rx"]) / 3.0,
            float(gi["floor_tx"]) / 3.0,
            float(gi["floor_delta"]) / 2.0,
            float(gi["wall_crossings"]) / 3.0,
            float(gi["door_crossings"]) / 2.0,
            float(gi["first_fresnel_radius_mid_ft"]) / 3.0,
            float(gi["transmission_est"]),
            float(rs["reflection_count"]) / 6.0,
            float(rs["max_reflection_weight"]),
            float(rs["delay_spread_ns"]) / 10.0,
            1.0 if rs["los_blocked"] else 0.0,
        ])
    return np.asarray(rows, dtype=np.float32), names


def _smoke_test() -> int:
    t = require_torch()
    print("torch", t.__version__, "cuda_available", t.cuda.is_available())
    if t.cuda.is_available():
        print("device", t.cuda.get_device_name(0),
              "capability", t.cuda.get_device_capability(0))
        try:
            print("arch_list", t.cuda.get_arch_list())
        except Exception:
            pass
    device = t.device("cuda" if t.cuda.is_available() else "cpu")
    B, T, L, Fdim, G, C = 4, 8, 49, 40, 14, 260
    basis = np.random.default_rng(0).normal(size=(L, C)).astype("float32") * 0.1
    model = UnifiedTemporalLinkModel(Fdim, G, basis=basis, hidden=32, num_floors=2).to(device)
    x = t.randn(B, T, L, Fdim, device=device)
    g = t.randn(L, G, device=device)
    valid = t.ones(B, T, L, device=device)
    out = model(x, g, valid)
    batch = {
        "presence": t.tensor([1, 1, 0, 0], dtype=t.float32, device=device),
        "floor": t.tensor([0, 1, -1, 0], dtype=t.long, device=device),
        "xy": t.tensor([[0.1, 0.2], [-0.1, 0.1], [0.0, 0.0], [0.0, 0.0]],
                       dtype=t.float32, device=device),
        "xy_mask": t.tensor([True, True, False, False], device=device),
        "occupancy": t.zeros(B, C, device=device),
    }
    loss = unified_multitask_loss(out, batch)
    loss["total"].backward()
    print("model params", sum(p.numel() for p in model.parameters()))
    print("smoke ok on", device, "loss", round(float(loss["total"].detach().cpu()), 4))
    if t.cuda.is_available():
        # force a real CUDA kernel beyond conv/linear path
        a = t.randn(512, 512, device=device)
        b = (a @ a).sum().item()
        print("cuda matmul ok", round(float(b), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(_smoke_test())

