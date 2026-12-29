"""
Observed_Scene.py — die Welt so, wie der Roboter sie am Start mit dem LiDAR sieht.

Idee: Der Experte (Solver) soll nur das wissen, was auch das Netz sieht.
Eine ObservedScene kennt deshalb nur die Trefferpunkte des Start-Scans.
Alles andere (verdeckt oder außer Reichweite) gilt als frei ("optimistisch"),
so wie ein Roboter, der losfährt und neu plant, sobald er mehr sieht.

Sie beantwortet dieselben Abfragen wie Scene, die der Solver braucht:
    clearance(points)        Abstand zum nächsten gesehenen Trefferpunkt
    in_bounds(points, m)     wie in der echten Szene (der Raum ist bekannt)

Zusätzlich:
    visible(points)                   liegt der Punkt im gesehenen Freiraum?
    disk_visible(centers, radius)     liegt der ganze Fahrzeugkreis darin?

Benutzt wird der IDEALE Scan (ohne Rauschen und Messausfälle): Ausfälle sind
Sensorfehler, kein "dort ist nichts". Das Netz bekommt den verrauschten Scan
und soll lernen, damit umzugehen.
"""

from __future__ import annotations

import numpy as np

from Car_Model import VehicleState

POINT_SPACING = 0.02     # m, Trefferpunkte werden auf dieses Raster ausgedünnt (nur für Tempo)


class ObservedScene:
    def __init__(self, origin, angles, ranges, max_range: float, bounds, full_circle: bool = True):
        """
        origin:  [2]  Sensorposition im Weltframe
        angles:  [R]  Strahlrichtungen im Weltframe, gleichmäßig, aufsteigend
        ranges:  [R]  ideale Abstände, inf = kein Treffer
        """
        self.origin = np.asarray(origin, dtype=np.float64)
        self.angles = np.asarray(angles, dtype=np.float64)
        self.ranges = np.asarray(ranges, dtype=np.float64)
        self.max_range = float(max_range)
        self.bounds = tuple(float(b) for b in bounds)
        self.full_circle = full_circle
        self.step = (self.angles[-1] - self.angles[0]) / max(len(self.angles) - 1, 1)

        hit = np.isfinite(self.ranges)
        pts = self.origin + self.ranges[hit, None] * np.stack(
            [np.cos(self.angles[hit]), np.sin(self.angles[hit])], -1)
        if len(pts):
            _, keep = np.unique(np.round(pts / POINT_SPACING).astype(np.int64), axis=0, return_index=True)
            pts = pts[np.sort(keep)]
        self.points = pts                                   # [P, 2] gesehene Hindernisoberflächen
        self._p = pts - self.origin                         # relativ zum Sensor: kleinere Zahlen, genauer
        self._p2 = (self._p ** 2).sum(1)
        self.free_ranges = np.where(hit, self.ranges, self.max_range)

    @classmethod
    def from_lidar(cls, scene, lidar, pose) -> "ObservedScene":
        """Idealer Scan des LiDARs an der Fahrzeugpose (x, y, yaw) in der echten Szene."""
        state = VehicleState.standing(np.asarray(pose, dtype=np.float64))
        ranges = lidar._measure(scene, state)               # ideal: ohne Rauschen und Ausfälle
        sensor_pose = lidar.mount_pose(state.pose)
        return cls(sensor_pose[:2], sensor_pose[2] + lidar.beam_angles, ranges,
                   lidar.cfg.max_range, scene.bounds, lidar.full_circle)

    def remember(self, memory_points: np.ndarray | None) -> np.ndarray:
        """Gedächtnis: Trefferpunkte früherer Scans derselben Fahrt dazunehmen. Was einmal als Hindernis
        gesehen wurde, bleibt eins, auch wenn es jetzt verdeckt ist. Betrifft nur clearance (Planung);
        visible/disk_visible bleiben beim aktuellen Scan (der gespeicherte Weg endet an dessen Sichtgrenze).
        Rückgabe: alle Punkte (für den nächsten Scan)."""
        if memory_points is not None and len(memory_points):
            pts = np.vstack([memory_points, self.points]) if len(self.points) else np.asarray(memory_points)
            _, keep = np.unique(np.round(pts / POINT_SPACING).astype(np.int64), axis=0, return_index=True)
            self.points = pts[np.sort(keep)]
            self._p = self.points - self.origin
            self._p2 = (self._p ** 2).sum(1)
        return self.points

    # ── Abfragen für den Solver ─────────────────────────────────────────────
    def clearance(self, points) -> np.ndarray | float:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        pts = pts.reshape(-1, 2)
        out = np.full(len(pts), np.inf)
        if len(self.points):
            # |q - p|^2 = |q|^2 + |p|^2 - 2 q·p  (Matrixprodukt, deutlich schneller als Broadcasting)
            q = pts - self.origin
            n = 64                                          # kleine Blöcke bleiben im Cache: ca. 3-mal schneller
            for i in range(0, len(q), n):
                c = q[i:i + n]
                d2 = (c ** 2).sum(1)[:, None] + self._p2[None, :]
                qp = c @ self._p.T
                qp *= 2.0
                d2 -= qp
                out[i:i + n] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
        return float(out[0]) if single else out

    def in_bounds(self, points, margin: float = 0.0) -> np.ndarray | bool:
        pts = np.asarray(points, dtype=np.float64)
        single = pts.ndim == 1
        pts = pts.reshape(-1, 2)
        xmin, xmax, ymin, ymax = self.bounds
        ok = ((pts[:, 0] >= xmin + margin) & (pts[:, 0] <= xmax - margin)
              & (pts[:, 1] >= ymin + margin) & (pts[:, 1] <= ymax - margin))
        return bool(ok[0]) if single else ok

    # ── Sichtbarkeit ────────────────────────────────────────────────────────
    def visible(self, points) -> np.ndarray:
        """True, wenn der Punkt zwischen Sensor und erstem Treffer liegt (gesehener Freiraum)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        d = pts - self.origin
        dist = np.hypot(d[:, 0], d[:, 1])
        rel = np.arctan2(d[:, 1], d[:, 0]) - self.angles[0]
        n = len(self.angles)
        if self.full_circle:
            k = (rel % (2 * np.pi)) / self.step
            lo = np.floor(k).astype(int) % n
            hi = (lo + 1) % n
            inside = np.ones(len(pts), dtype=bool)
        else:
            rel = (rel + np.pi) % (2 * np.pi) - np.pi
            k = rel / self.step
            inside = (k >= 0) & (k <= n - 1)
            lo = np.clip(np.floor(k).astype(int), 0, n - 1)
            hi = np.clip(lo + 1, 0, n - 1)
        # beide Nachbarstrahlen müssen weiter reichen (konservativ)
        reach = np.minimum(self.free_ranges[lo], self.free_ranges[hi])
        return inside & ((dist <= reach) | (dist < 1e-9))

    def disk_visible(self, centers, radius: float, n_rim: int = 16) -> np.ndarray:
        """True, wenn der Kreis (Mittelpunkt + Rand) komplett im gesehenen Freiraum liegt."""
        c = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
        a = np.linspace(0, 2 * np.pi, n_rim, endpoint=False)
        rim = np.stack([np.cos(a), np.sin(a)], -1) * radius
        pts = np.concatenate([c[:, None, :], c[:, None, :] + rim[None]], axis=1)   # [K, 1+n_rim, 2]
        return self.visible(pts.reshape(-1, 2)).reshape(len(c), -1).all(axis=1)

    def visible_polygon(self) -> np.ndarray:
        """Rand des gesehenen Freiraums im Weltframe [R, 2], z. B. zum Plotten."""
        return self.origin + self.free_ranges[:, None] * np.stack([np.cos(self.angles), np.sin(self.angles)], -1)
