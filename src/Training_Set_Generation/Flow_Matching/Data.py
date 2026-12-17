"""
Data.py — Datensätze in Tensoren fürs Netz umwandeln.

Pro Sample:
    lidar  [2 * lidar_bins]   pro Sektor: Abstandsmerkmal und Anteil Strahlen mit Echo
    cond   [0 .. 4]           Ziel (x, y) / goal_scale, v0 / v_max, omega0 / omega_max (je nach Config)
    x1     [40]               die 20 Wegpunkte nach dem Start (0, 0), / traj_scale, als (x1, y1, x2, y2, ...)
    mask   [20]               True = Punkt gehört zum Weg
    weight                    Anteil des Wegs an seiner Pose (Summe pro Pose = 1)

Spiegeln (cfg.mirror): an der Fahrzeugachse (y -> -y) ist jede Szene wieder eine gültige Szene. Gespiegelt
werden Strahl k -> Strahl -k, Ziel-y, alle Weg-y und omega0. Die vom Roboter verdeckten Strahlen (immer ohne
Echo) liegen nur auf einer Seite; sie werden nach dem Spiegeln wieder auf "kein Echo" gesetzt, damit das Netz
den blinden Fleck immer an der echten Stelle sieht.

Training und Validierung werden nach SZENEN getrennt: Das Netz soll fremde Räume können,
nicht bekannte auswendig.
"""

from __future__ import annotations

import os

import numpy as np

from Dataset_Format import dataset_files, load_dataset

from .Config import TrainConfig


LIDAR_MOUNT_X = 0.074     # m, Sensor vor der Fahrzeugmitte (Sensors/Lidar.py, mount_x)


def lidar_features(scans: np.ndarray, cfg: TrainConfig, max_range: float, min_range: float) -> np.ndarray:
    """[M, n_beams] Abstände (inf = kein Echo) -> [M, 2 * bins] ("inverse", "linear") bzw. [M, 3 * bins] ("cartesian").

    "cartesian": pro Sektor der nächste Treffer als Punkt (x, y) im Fahrzeugframe (x vorne, y links, Ursprung =
    Fahrzeugmitte), geteilt durch cartesian_range. Weiter entfernte Treffer und Sektoren ohne Echo liegen auf dem
    Kreis mit Radius cartesian_range in Strahlrichtung. Reihenfolge: alle x, alle y, alle Echo-Anteile."""
    M, n = scans.shape
    hit = np.isfinite(scans)
    r = np.where(hit, scans, max_range).astype(np.float32)
    starts = (np.arange(cfg.lidar_bins) * n) // cfg.lidar_bins          # Sektorgrenzen (Strahl 0 = vorne)
    r_min = np.minimum.reduceat(r, starts, axis=1)                       # nächstes Hindernis im Sektor
    counts = np.diff(np.append(starts, n))
    hit_share = np.add.reduceat(hit.astype(np.float32), starts, axis=1) / counts
    if cfg.lidar_encoding == "cartesian":
        # Strahl des nächsten Treffers je Sektor: nach (Sektor, Abstand) sortieren, erster Eintrag je Sektor
        sector = np.repeat(np.arange(cfg.lidar_bins), counts)
        order = np.argsort(sector[None, :] * 1000.0 + r, axis=1, kind="stable")
        beam = order[:, starts]                                          # [M, bins] Strahlindex
        ang = beam * (2 * np.pi / n)
        D = cfg.cartesian_range
        rr = np.minimum(r_min, D)
        x = (LIDAR_MOUNT_X + rr * np.cos(ang)) / D
        y = (rr * np.sin(ang)) / D
        return np.concatenate([x, y, hit_share], axis=1).astype(np.float32)
    if cfg.lidar_encoding == "inverse":
        f = np.clip(min_range / np.maximum(r_min, 1e-3), 0.0, 1.0)
    elif cfg.lidar_encoding == "linear":
        f = np.clip(r_min / max_range, 0.0, 1.0)
    else:
        raise ValueError(f"lidar_encoding unbekannt: {cfg.lidar_encoding}")
    return np.concatenate([f, hit_share], axis=1).astype(np.float32)


def mirror_scans(scans: np.ndarray) -> np.ndarray:
    """[M, n] Scans links/rechts spiegeln. Strahl 0 zeigt nach vorne, Winkel k * 360° / n.
    Strahlen, die in ALLEN Scans kein Echo haben (Verdeckung durch den Roboter), bleiben ohne Echo."""
    n = scans.shape[1]
    m = scans[:, (-np.arange(n)) % n]
    blind = ~np.isfinite(scans).any(axis=0)
    m[:, blind] = np.inf
    return m


def _lidar_params(meta: dict) -> tuple[float, float]:
    for s in meta.get("sensors", []):
        p = s.get("params", {})
        if s.get("name") == "lidar" or "n_beams" in p:
            return float(p.get("max_range", 12.0)), float(p.get("min_range", 0.15))
    return 12.0, 0.15


def _vehicle_limits(meta: dict) -> tuple[float, float]:
    v = meta.get("vehicle") or {}
    return float(v.get("v_max", 0.8)), float(v.get("omega_max", 1.5))


def encode(data: dict, cfg: TrainConfig, idx: np.ndarray | None = None) -> dict:
    """Eingaben und Ziele für die Samples idx (Default: alle) eines geladenen Datensatzes."""
    idx = np.arange(len(data["weight"])) if idx is None else np.asarray(idx)
    meta = data["meta"]
    out = {}
    if cfg.use_lidar:
        max_range, min_range = _lidar_params(meta)
        scans = data["obs/lidar"][idx].astype(np.float64)
        out["lidar"] = lidar_features(scans, cfg, max_range, min_range)
        if cfg.mirror:
            out["lidar_mirror"] = lidar_features(mirror_scans(scans), cfg, max_range, min_range)
    else:
        out["lidar"] = np.zeros((len(idx), 0), dtype=np.float32)
        if cfg.mirror:
            out["lidar_mirror"] = out["lidar"]
    cond = []
    if cfg.use_goal:
        cond.append(data["goal_rel"][idx, :2] / cfg.goal_scale)
    if cfg.use_speed:
        v_max, w_max = _vehicle_limits(meta)
        v_max = cfg.v_norm if cfg.v_norm is not None else v_max
        w_max = cfg.omega_norm if cfg.omega_norm is not None else w_max
        cond.append(np.stack([data["v0"][idx] / v_max, data["omega0"][idx] / w_max], -1))
    out["cond"] = (np.concatenate(cond, -1) if cond else np.zeros((len(idx), 0))).astype(np.float32)
    out["x1"] = (data["traj"][idx, 1:, :] / cfg.traj_scale).reshape(len(idx), -1).astype(np.float32)
    out["mask"] = data["mask"][idx, 1:].astype(bool)
    out["weight"] = data["weight"][idx].astype(np.float32)
    return out


class TrainingData:
    """Alle Datensätze aus cfg.datasets, kodiert und nach Szenen in Training/Validierung geteilt."""

    def __init__(self, cfg: TrainConfig):
        if not cfg.datasets:
            raise ValueError("Keine Datensätze in der Config")
        self.cfg = cfg
        self.raw: list[dict] = []
        self.files = [f for p in cfg.datasets for f in dataset_files(p)]   # Ordner -> ihre Teile
        parts, keys = [], []
        for k, path in enumerate(self.files):
            d = load_dataset(path)
            self.raw.append(d)
            parts.append(encode(d, cfg))
            M = len(d["weight"])
            keys.append(np.stack([np.full(M, k), d["scene_id"], d["pair_id"], np.arange(M)], -1))
        self.arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        self.keys = np.concatenate(keys)                                   # [N, 4]: Datensatz, Szene, Pose, Sample

        # Szenen (Datensatz, Szene) zufällig, aber reproduzierbar auf Training/Validierung verteilen
        scenes = np.unique(self.keys[:, :2], axis=0)
        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(len(scenes))
        n_val = max(1, int(round(cfg.val_fraction * len(scenes)))) if len(scenes) > 1 else 0
        val_scenes = {tuple(s) for s in scenes[order[:n_val]]}
        is_val = np.array([(a, b) in val_scenes for a, b in self.keys[:, :2]])
        self.train_idx = np.flatnonzero(~is_val)
        self.val_idx = np.flatnonzero(is_val)
        self.n_scenes = (len(scenes) - n_val, n_val)
        # Vorzeichen der Bedingung beim Spiegeln: Ziel (x, +y -> -y), v0 bleibt, omega0 dreht um
        self.cond_mirror_sign = np.array(([1.0, -1.0] if cfg.use_goal else []) +
                                         ([1.0, -1.0] if cfg.use_speed else []), dtype=np.float32)

    @property
    def lidar_dim(self) -> int:
        return self.arrays["lidar"].shape[1]

    @property
    def cond_dim(self) -> int:
        return self.arrays["cond"].shape[1]

    def val_poses(self) -> np.ndarray:
        """Eine Zeile pro Validierungs-Pose: (Datensatz, Pose); in fester Reihenfolge."""
        return np.unique(self.keys[self.val_idx][:, [0, 2]], axis=0)

    def samples_of_pose(self, ds: int, pair: int) -> np.ndarray:
        """Globale Indizes aller Wege einer Pose."""
        return np.flatnonzero((self.keys[:, 0] == ds) & (self.keys[:, 2] == pair))

    def describe(self) -> dict:
        return {
            "datasets": [os.path.basename(p) for p in self.cfg.datasets],
            "files": len(self.files),
            "samples": {"train": int(len(self.train_idx)), "val": int(len(self.val_idx))},
            "scenes": {"train": int(self.n_scenes[0]), "val": int(self.n_scenes[1])},
            "lidar_dim": self.lidar_dim, "cond_dim": self.cond_dim,
        }
