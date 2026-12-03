"""
Lidar.py — 2D-LiDAR (horizontaler Scan in einer Ebene).

Die Defaults bilden den echten Sensor nach: RPLIDAR A2M12 auf dem Scout Mini,
im Normalbetrieb (rplidar_ros mit interpolated_rays, 1450 Strahlen). Alle Werte
sind aus den Aufnahmen in data/ gemessen (lidar_processed_driving/_short,
lidar_raw_static, tf_static), siehe Kommentare an den Parametern.

Messung: Abstand zum ersten Hindernis für jeden Strahl.
    Shape:   (n_beams,)
    Einheit: m
    Frame:   Sensorframe. Index 0 zeigt in Fahrtrichtung, die Indizes laufen
             gegen den Uhrzeigersinn (mathematisch positiv, wie yaw).
             Beim echten Roboter genauso (aus den Daten geprüft).
    Kein Echo:  no_return_value, Default inf (wie der echte Sensor). Das gilt für
                - kein Hindernis in Reichweite (> max_range)
                - Hindernis zu nah (< min_range)
                - simulierte Messausfälle (siehe unten)

Messkette:
    Raycast (ideal) -> Rauschen (wächst mit dem Abstand) -> Messbereich -> Ausfälle

Ausfälle (nur wenn dropouts=True), so wie sie im echten Sensor auftreten:
    1. Kanten:    An Tiefensprüngen (> edge_jump) fällt mit edge_dropout_prob ein
                  Stück von ca. 3 cm Breite aus, unabhängig vom Abstand. Sonst
                  entsteht mit edge_mixed_prob ein Mischpunkt zwischen Vorder-
                  und Hintergrund.
    2. Flächen:   Pro Strahl beginnt ein Ausfall mit Wahrscheinlichkeit
                  (surface_dropout_base + surface_dropout_per_m * r) / cos(Auftreffwinkel),
                  höchstens surface_dropout_max. Länge geometrisch verteilt.
                  Streifende Treffer fallen also deutlich häufiger aus.
    3. Verdeckt:  Sektoren, in denen der Roboter selbst den Strahl verdeckt
                  (blocked_sectors_deg), plus erster und letzter Strahl
                  (Artefakt der Interpolation im Treiber).

Benötigt von der Szene:
    scene.raycast_2d(origin, angles, max_range, height) -> distances
        origin:  [2]  Sensorposition (x, y) im Weltframe
        angles:  [N]  Strahlrichtungen im Weltframe (rad)
        height:  Höhe der Scanebene; niedrigere Hindernisse werden nicht getroffen
        return:  [N]  Abstand zum ersten Treffer, max_range ohne Treffer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from Car_Model import VehicleState

from .Base_Sensor import BaseSensor, SensorConfig, SensorSpec


@dataclass
class LidarConfig(SensorConfig):
    """Parameter des LiDARs. Defaults = gemessener echter Sensor (RPLIDAR A2M12, Scout Mini)."""

    # ── Geometrie ───────────────────────────────────────────────────────────
    n_beams: int = 1450               # Treiber: computed_ray_count = 1450 (0,248° Raster)
    fov: float = 2 * np.pi            # Öffnungswinkel in rad (2*pi = Rundumsicht)
    max_range: float = 12.0           # range_max des Treibers
    min_range: float = 0.15           # kleinster gemessener Wert in den Daten: 0,166 m
    mount_x: float = 0.074            # tf_static base_link -> laser_frame: x = 0,074 m, yaw = 0

    # Wert für "kein Echo". None = inf (wie der echte Sensor).
    # Für Netze, die kein inf vertragen, z. B. max_range eintragen.
    no_return_value: Optional[float] = None

    # ── Rauschen: std = noise_std + noise_std_per_m * r ─────────────────────
    # Gemessen als Streuung um lokale Geraden: 0,5 mm (<1 m), 0,9 mm (1–2 m),
    # 1,8 mm (2–3 m), 2,9 mm (3–4 m), 3,4 mm (4–6 m).
    noise_std: float = 0.0002         # m
    noise_std_per_m: float = 0.0009   # m pro m Abstand
    resolution: float = 0.0           # interpolierte Werte sind nicht quantisiert

    # ── Ausfälle ────────────────────────────────────────────────────────────
    dropouts: bool = True             # Hauptschalter für alle Ausfälle unten
    edge_jump: float = 0.3            # Tiefensprung (m), ab dem eine Kante zählt
    edge_dropout_prob: float = 0.72   # Anteil der Kanten mit Ausfall
    edge_dropout_width: float = 0.025  # Median der Ausfallbreite (m, am näheren Objekt; gemessen 3,0 cm nach Rundung)
    edge_dropout_width_sigma: float = 0.76  # Streuung der Breite (log-normal)
    edge_mixed_prob: float = 0.6      # Kanten ohne Ausfall: Anteil mit Mischpunkt
    surface_dropout_base: float = 0.006     # Startwahrscheinlichkeit pro Strahl ...
    surface_dropout_per_m: float = 0.003    # ... + diesem Wert pro m Abstand, geteilt durch cos(Einfall)
    surface_dropout_max: float = 0.12       # Obergrenze bei sehr streifendem Einfall
    surface_dropout_run_p: float = 0.4      # Länge ~ geometrisch(p): 1 Strahl 43 %, 2: 23 %, 3: 13 % ...
    blocked_sectors_deg: tuple = ((152.0, 154.8), (165.2, 168.7))  # vom Roboter verdeckt (Sensorframe, °)
    drop_first_last_beam: bool = True  # Strahl 0 und n-1 im echten Scan immer inf

    def __post_init__(self):
        if self.n_beams < 1:
            raise ValueError("n_beams muss mindestens 1 sein")
        if not 0 < self.fov <= 2 * np.pi + 1e-9:
            raise ValueError("fov muss im Bereich (0, 2*pi] liegen")
        if not 0 <= self.min_range < self.max_range:
            raise ValueError("Es muss gelten: 0 <= min_range < max_range")
        for name in ("edge_dropout_prob", "edge_mixed_prob", "surface_dropout_max"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} muss zwischen 0 und 1 liegen")
        if not 0 < self.surface_dropout_run_p <= 1:
            raise ValueError("surface_dropout_run_p muss in (0, 1] liegen")

        # Messbereich an die Reichweite koppeln, damit niemand die Werte doppelt
        # eintragen muss. Außerhalb davon gibt es kein Echo (siehe _saturate).
        if self.min_value is None:
            self.min_value = self.min_range
        if self.max_value is None:
            self.max_value = self.max_range


class Lidar(BaseSensor):
    """2D-LiDAR mit gleichmäßig verteilten Strahlen."""

    Config = LidarConfig
    name = "lidar"

    def __init__(self, cfg: LidarConfig | None = None, **overrides):
        super().__init__(cfg, **overrides)
        self.beam_angles = self._compute_beam_angles()   # einmalig, im Sensorframe
        self.full_circle = bool(np.isclose(self.cfg.fov, 2 * np.pi))
        self.beam_step = self.cfg.fov / self.cfg.n_beams if self.full_circle \
            else self.cfg.fov / max(self.cfg.n_beams - 1, 1)
        self.blocked = self._compute_blocked()

    @property
    def no_return(self) -> float:
        v = self.cfg.no_return_value
        return np.inf if v is None else float(v)

    def _compute_beam_angles(self) -> np.ndarray:
        """Strahlrichtungen im Sensorframe.

        Rundumsicht (fov = 2*pi):  theta_i = i * fov / N,  i = 0 .. N-1
            -> Strahl 0 zeigt nach vorne, der letzte Strahl fällt NICHT auf den ersten.
        Teilsicht (fov < 2*pi):    gleichmäßig von -fov/2 bis +fov/2
            -> symmetrisch um die Fahrtrichtung.
        """
        n, fov = self.cfg.n_beams, self.cfg.fov
        if np.isclose(fov, 2 * np.pi):
            return np.arange(n) * (fov / n)
        if n == 1:
            return np.zeros(1)
        return np.linspace(-fov / 2, fov / 2, n)

    def _compute_blocked(self) -> np.ndarray:
        """Maske der Strahlen, die immer ausfallen (Verdeckung durch den Roboter, Treiber)."""
        blocked = np.zeros(self.cfg.n_beams, dtype=bool)
        if not self.cfg.dropouts:
            return blocked
        deg = np.degrees(self.beam_angles) % 360
        for lo, hi in self.cfg.blocked_sectors_deg:
            lo, hi = lo % 360, hi % 360
            blocked |= (deg >= lo) & (deg <= hi) if lo <= hi else (deg >= lo) | (deg <= hi)
        if self.cfg.drop_first_last_beam:
            blocked[[0, -1]] = True
        return blocked

    def spec(self) -> SensorSpec:
        if self.full_circle:
            layout = "Index 0 = vorne, gegen den Uhrzeigersinn, Rundumsicht"
        else:
            layout = "Index 0 = rechter Rand (-fov/2), letzter Index = linker Rand (+fov/2)"
        return SensorSpec(
            shape=(self.cfg.n_beams,),
            unit="m",
            description=f"2D-LiDAR Abstände. {layout}. Kein Echo = {self.no_return}.",
        )

    def _measure(self, scene, state: VehicleState) -> np.ndarray:
        # 1. Sensorpose aus der Fahrzeugpose (berücksichtigt den Einbauort)
        sensor_pose = self.mount_pose(state.pose)

        # 2. Strahlwinkel vom Sensorframe in den Weltframe drehen
        world_angles = sensor_pose[2] + self.beam_angles

        # 3. Szene abfragen; ohne Treffer -> inf (wird in _saturate zu no_return)
        r = scene.raycast_2d(
            origin=sensor_pose[:2],
            angles=world_angles,
            max_range=self.cfg.max_range,
            height=self.cfg.mount_height,
        )
        return np.where(r >= self.cfg.max_range, np.inf, r)

    # ── Messkette ───────────────────────────────────────────────────────────
    def _add_noise(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Normalverteiltes Rauschen, Standardabweichung wächst linear mit dem Abstand."""
        hit = np.isfinite(z)
        std = self.cfg.noise_std + self.cfg.noise_std_per_m * np.where(hit, z, 0.0)
        noise = rng.normal(0.0, 1.0, z.shape) * std
        return np.where(hit, z + noise, z)

    def _saturate(self, z: np.ndarray) -> np.ndarray:
        """Außerhalb des Messbereichs kommt kein Echo zurück (statt den Wert zu begrenzen)."""
        valid = np.isfinite(z) & (z >= self.cfg.min_value) & (z <= self.cfg.max_value)
        return np.where(valid, z, self.no_return)

    def _artifacts(self, z: np.ndarray, ideal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if not self.cfg.dropouts:
            return z
        cfg, n = self.cfg, len(z)
        z = z.copy()
        drop = np.zeros(n, dtype=bool)
        hit = np.isfinite(ideal)
        r = np.where(hit, ideal, cfg.max_range)          # für die Kantensuche: "nichts" = weit weg

        # Nachbarn (bei Rundumsicht zyklisch)
        nxt = np.arange(1, n + 1) % n
        has_next = np.ones(n, dtype=bool) if self.full_circle else np.arange(n) < n - 1
        jump = has_next & (np.abs(r[nxt] - r) > cfg.edge_jump)   # Kante zwischen i und i+1

        # 1. Kanten
        for i in np.flatnonzero(jump):
            j = nxt[i]
            near, far = (i, j) if r[i] < r[j] else (j, i)
            step_far = 1 if far == j else -1              # Richtung vom Kantenrand weg
            if rng.random() < cfg.edge_dropout_prob:
                width = cfg.edge_dropout_width * np.exp(cfg.edge_dropout_width_sigma * rng.normal())
                k = max(1, int(round(width / (r[near] * self.beam_step))))
                k_near = rng.binomial(k, 0.5)
                idx_near = near - step_far * np.arange(k_near)
                idx_far = far + step_far * np.arange(k - k_near)
                idx = np.r_[idx_near, idx_far]
                idx = idx % n if self.full_circle else idx[(idx >= 0) & (idx < n)]
                drop[idx] = True
            elif hit[far] and rng.random() < cfg.edge_mixed_prob:
                z[far] = r[near] + rng.random() * (r[far] - r[near])

        # 2. Flächen: Auftreffwinkel aus der Steigung zu den Nachbarn auf derselben Fläche
        prv = np.arange(-1, n - 1) % n
        has_prev = np.ones(n, dtype=bool) if self.full_circle else np.arange(n) > 0
        d_prev = np.where(has_prev & hit & hit[prv], np.abs(r - r[prv]), np.inf)
        d_next = np.where(has_next & hit & hit[nxt], np.abs(r[nxt] - r), np.inf)
        d_prev[d_prev > cfg.edge_jump] = np.inf
        d_next[d_next > cfg.edge_jump] = np.inf
        slope = np.minimum(d_prev, d_next) / self.beam_step
        slope[~np.isfinite(slope)] = 0.0
        cos_inc = np.cos(np.arctan(slope / np.maximum(r, 1e-6)))
        p = (cfg.surface_dropout_base + cfg.surface_dropout_per_m * r) / np.maximum(cos_inc, 1e-3)
        p = np.where(hit, np.minimum(p, cfg.surface_dropout_max), 0.0)
        for i in np.flatnonzero(rng.random(n) < p):
            idx = i + np.arange(rng.geometric(cfg.surface_dropout_run_p))
            idx = idx % n if self.full_circle else idx[idx < n]
            drop[idx] = True

        # 3. Verdeckung durch den Roboter, Treiber-Artefakt
        drop |= self.blocked

        z[drop] = self.no_return
        return z

    def beam_endpoints(self, ranges: np.ndarray, vehicle_pose: np.ndarray) -> np.ndarray:
        """Hilfsfunktion zum Plotten: gemessene Abstände -> Trefferpunkte im Weltframe, [N, 2]."""
        sensor_pose = self.mount_pose(vehicle_pose)
        angles = sensor_pose[2] + self.beam_angles
        return sensor_pose[:2] + np.stack([np.cos(angles), np.sin(angles)], -1) * ranges[:, None]
