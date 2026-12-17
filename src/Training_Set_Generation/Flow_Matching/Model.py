"""
Model.py — das Netz v_theta(x_t, t, c): sagt die Richtung von Rauschen zu Weg voraus.

Einfachste Form (Stufe 1):

    LiDAR [2*bins] --> MLP --> lidar_features ─┐
    Ziel, v0, omega0 [cond_dim] ───────────────┤
    t --> Sinus/Cosinus-Einbettung [time_emb] ─┼──> MLP (n_layers x hidden) --> Richtung [40]
    x_t [40] ──────────────────────────────────┘
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .Config import TrainConfig


def time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t in [0, 1] -> [B, dim] Sinus/Cosinus mit Frequenzen von 1 bis 1000."""
    half = dim // 2
    freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), half, device=t.device))
    ang = t[:, None] * freqs[None, :] * 2 * math.pi
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class FlowMLP(nn.Module):
    def __init__(self, cfg: TrainConfig, lidar_dim: int, cond_dim: int, out_dim: int = 40):
        super().__init__()
        self.cfg, self.lidar_dim, self.cond_dim, self.out_dim = cfg, lidar_dim, cond_dim, out_dim
        if lidar_dim > 0:
            self.lidar_enc = nn.Sequential(
                nn.Linear(lidar_dim, cfg.lidar_hidden), nn.SiLU(),
                nn.Linear(cfg.lidar_hidden, cfg.lidar_features), nn.SiLU())
            n_lidar = cfg.lidar_features
        else:
            self.lidar_enc, n_lidar = None, 0
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_emb, cfg.time_emb), nn.SiLU())
        layers, n_in = [], out_dim + cfg.time_emb + cond_dim + n_lidar
        for _ in range(cfg.n_layers):
            layers += [nn.Linear(n_in, cfg.hidden), nn.SiLU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            n_in = cfg.hidden
        layers.append(nn.Linear(n_in, out_dim))
        self.trunk = nn.Sequential(*layers)

    def forward(self, x_t, t, lidar, cond):
        parts = [x_t, self.time_mlp(time_embedding(t, self.cfg.time_emb)), cond]
        if self.lidar_enc is not None:
            parts.append(self.lidar_enc(lidar))
        return self.trunk(torch.cat(parts, dim=-1))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(cfg: TrainConfig, lidar_dim: int, cond_dim: int) -> FlowMLP:
    return FlowMLP(cfg, lidar_dim, cond_dim)


def input_dims(cfg: TrainConfig) -> tuple[int, int]:
    """Eingabegrößen allein aus der Config (z. B. für die Parameterzahl vor dem Laden der Daten)."""
    per_bin = 3 if cfg.lidar_encoding == "cartesian" else 2
    return (per_bin * cfg.lidar_bins if cfg.use_lidar else 0), (2 if cfg.use_goal else 0) + (2 if cfg.use_speed else 0)
