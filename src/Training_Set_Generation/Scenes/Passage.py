"""
Passage.py — Engstelle mit Querwand (T-Kreuzung), nach Skizze:

         Raumwand ──────────────────────────────────────────── Raumwand
                   1  ┌──────── Querwand ────────┐  3
                      └──────────────────────────┘
                                   2
         ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓          ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
         ▓▓▓▓▓▓▓ Kistenwand ▓▓▓▓    Gang  ▓▓▓▓ Kistenwand ▓▓▓▓▓▓
         ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓          ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
                                   A  (Roboter, fährt nach oben)
         Raumwand ──────────────────────────────────────────── Raumwand

Eine Kistenwand quer durch den ganzen Raum hat eine Lücke (den Gang). Der Gang ist der einzige Weg auf
die andere Seite. Dahinter steht eine Querwand. Der Roboter fährt durch den Gang (soll mittig bleiben) und dann
    Ziel um 1: links um das Wandende,   Ziel um 2: vor der Wand anhalten,   Ziel um 3: rechts herum.
Das Ziel liegt zufällig in einem Kreis (goal_radius) um den Punkt.

Variiert werden: Gangbreite, Ganglänge (Kistenreihen), Lage des Gangs im Raum, Abstand Gang -> Querwand,
Wandlänge, Startposition, -richtung und (über rollout.start_v) Startgeschwindigkeit. Der Aufbau liegt
achsparallel im Raum, in einer von vier Richtungen (0, 90, 180, 270 Grad).
Start und Ziel gibt die Szene vor (pairs.from_scene = true).

Lokaler Frame beim Bauen: Raummitte im Ursprung, Fahrtrichtung +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .Base_Scene import Scene
from .Parcours import Parcours, ParcoursConfig, _outline_points

GOALS = ("1", "2", "3")


@dataclass
class PassageConfig(ParcoursConfig):
    """Alle Längen in m. Kistenmaße wie im Parcours (Euro-Boxen, 0,6 x 0,4 m)."""

    board_prob: float = 0.0                   # nur Kisten
    gang_width: tuple = (0.8, 1.3)            # lichte Breite der Engstelle
    gang_rows: tuple = (1, 4)                 # Kistenreihen der Kistenwand = Ganglänge (je 0,4 m)
    gang_lateral: float = 0.4                 # Gangmitte seitlich zur Raummitte (+-)
    gap_to_wall: tuple = (0.8, 1.3)           # Gangende bis Vorderseite der Querwand
    wall_extra: tuple = (0.2, 1.0)            # Querwand ist so viel länger als der Gang breit
    wall_offset: float = 0.2                  # Querwand seitlich zur Gangmitte verschoben (+-)
    start_dist: tuple = (0.45, 1.0)           # Start vor dem Gangeingang
    start_lateral: float = 0.15               # Start seitlich zur Gangmitte (+-)
    start_yaw_deg: float = 10.0               # Startrichtung (+-)
    goal_weights: dict = field(default_factory=lambda: {"1": 1.0, "2": 1.0, "3": 1.0})
    goal_side_clear: float = 0.55             # Punkt 1/3: so weit neben dem Wandende (Mitte)
    goal_radius: float = 0.25                 # Ziel zufällig im Kreis um den Punkt


class Passage(Parcours):
    Config = PassageConfig
    name = "engstelle"

    def _sample_once(self, rng: np.random.Generator) -> Scene | None:
        cfg = self.cfg
        u = lambda r: rng.uniform(*r)
        xmin, xmax, ymin, ymax = cfg.bounds
        k = int(rng.integers(4))                                # Richtung im Raum: k * 90 Grad
        X, Y = (xmax - xmin, ymax - ymin) if k % 2 == 0 else (ymax - ymin, xmax - xmin)
        m = cfg.min_clearance
        bl, bw = float(np.mean(cfg.box_length)), float(np.mean(cfg.box_width))

        w = u(cfg.gang_width)
        rows = int(rng.integers(cfg.gang_rows[0], cfg.gang_rows[1], endpoint=True))
        Lg = rows * bw                                          # Ganglänge
        G = u(cfg.gap_to_wall)
        yg = rng.uniform(-1, 1) * cfg.gang_lateral              # Gangmitte
        Lw = w + u(cfg.wall_extra)                              # Querwand
        yc = yg + rng.uniform(-1, 1) * cfg.wall_offset
        d0 = u(cfg.start_dist)
        # in Fahrtrichtung: Start, Kistenwand, Lücke, Querwand. Passt es in den Raum?
        depth = m + d0 + Lg + G + 2 * bw + m
        if depth > X:
            return None
        x0 = -X / 2 + m + d0 + rng.uniform(0, X - depth)       # Vorderseite der Kistenwand

        boxes = []
        for r in range(rows):                                   # Kistenwand mit Lücke, bis an die Raumwände
            x = x0 + bw / 2 + r * bw
            for side in (1.0, -1.0):
                y = yg + side * w / 2                           # Gangkante, von dort nach außen
                while side * y < Y / 2:
                    L = rng.uniform(*cfg.box_length)
                    boxes.append(np.array([x, y + side * L / 2, np.pi / 2
                                           + rng.uniform(-1, 1) * cfg.box_jitter_yaw * 0.3,
                                           L, rng.uniform(*cfg.box_width), rng.uniform(*cfg.box_height)]))
                    y += side * (L + rng.uniform(*cfg.box_gap))
        xw = x0 + Lg + G + bw / 2                               # Mittellinie der Querwand
        boxes += self._wall(rng, (xw, yc - Lw / 2), (xw, yc + Lw / 2))

        kinds = list(cfg.goal_weights)
        p = np.array([cfg.goal_weights[n] for n in kinds], float)
        kind = kinds[rng.choice(len(kinds), p=p / p.sum())]
        if kind == "2":
            centre, gyaw = np.array([x0 + Lg + G / 2, (yg + yc) / 2]), 0.0
        else:
            side = 1.0 if kind == "1" else -1.0
            centre, gyaw = np.array([xw, yc + side * (Lw / 2 + cfg.goal_side_clear)]), side * np.pi / 2
        a, r = rng.uniform(0, 2 * np.pi), cfg.goal_radius * np.sqrt(rng.random())
        goal = np.array([*(centre + r * np.array([np.cos(a), np.sin(a)])), gyaw])
        start = np.array([x0 - d0, yg + rng.uniform(-1, 1) * cfg.start_lateral,
                          np.radians(rng.uniform(-1, 1) * cfg.start_yaw_deg)])
        if abs(goal[1]) > Y / 2 - m:
            return None

        # in den Raum drehen (Raummitte bleibt Raummitte)
        yaw = k * np.pi / 2
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        centre_w = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
        placed = np.array(boxes)
        placed[:, :2] = placed[:, :2] @ R.T + centre_w
        placed[:, 2] += yaw
        s_w = np.array([*(R @ start[:2] + centre_w), start[2] + yaw])
        g_w = np.array([*(R @ goal[:2] + centre_w), goal[2] + yaw])
        return self.make_scene(placed, s_w, g_w)


def goal_point(scene: dict) -> str:
    """Zu welchem Punkt (1, 2, 3) gehört das Ziel einer gespeicherten Szene? Über die Lage im Startframe:
    seitlich weiter weg als die halbe Querwand -> 1 (links) / 3 (rechts), sonst 2.
    Die Querwand = die Kisten mit dem größten Abstand nach vorne."""
    s, g = np.asarray(scene["start"]), np.asarray(scene["goal"])
    c, si = np.cos(-s[2]), np.sin(-s[2])
    to_local = lambda x, y: (c * (x - s[0]) - si * (y - s[1]), si * (x - s[0]) + c * (y - s[1]))
    gx, gy = to_local(g[0], g[1])
    boxes = np.asarray(scene["boxes"]).reshape(-1, 6)
    bx, by = to_local(boxes[:, 0], boxes[:, 1])
    wall = by[bx > bx.max() - 0.45]
    if gy > wall.max():
        return "1"
    if gy < wall.min():
        return "3"
    return "2"
