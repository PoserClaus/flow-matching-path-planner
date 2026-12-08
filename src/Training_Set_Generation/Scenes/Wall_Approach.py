"""
Wall_Approach.py — ein einzelnes Manöver: geradeaus auf eine Wand zufahren.

Der Roboter steht oder fährt (Startgeschwindigkeit: rollout.start_v) genau auf eine Wand zu
(Euro-Boxen in einer Reihe oder ein Brett, quer zur Fahrtrichtung). Das Ziel ist eins von:
    stop     vor der Wand auf der Fahrlinie -> abbremsen und anhalten
    links    neben dem linken Wandende      -> erst auf die Wand zu, dann links herum
    rechts   neben dem rechten Wandende     -> erst auf die Wand zu, dann rechts herum

Die Szene gibt Start und Ziel vor (pairs.from_scene = true in der Config). Lage und Drehung des
ganzen Aufbaus im Raum sind zufällig, damit die Raumwände im Scan nicht immer gleich aussehen.

Lokaler Frame beim Bauen: Roboter im Ursprung, Fahrtrichtung +x, Wandvorderseite bei x = D.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .Base_Scene import Scene
from .Parcours import Parcours, ParcoursConfig, _outline_points

KINDS = ("stop", "links", "rechts")


@dataclass
class WallApproachConfig(ParcoursConfig):
    """Alle Längen in m. Kistenmaße, Bretter usw. wie im Parcours."""

    wall_length: tuple = (1.2, 2.4)           # Länge der Wand
    approach_dist: tuple = (1.5, 3.0)         # Start bis Wandvorderseite
    start_offset: float = 0.6                 # seitlicher Versatz Start <-> Wandmitte, Anteil der halben Wandlänge
    goal_weights: dict = field(default_factory=lambda: {"stop": 1.0, "links": 1.0, "rechts": 1.0})
    stop_dist: tuple = (0.45, 1.0)            # stop: Zielmitte bis Wandvorderseite
    stop_lateral: float = 0.1                 # stop: seitlicher Versatz des Ziels zur Fahrlinie (+-)
    side_clear: tuple = (0.5, 0.9)            # links/rechts: Zielmitte seitlich neben dem Wandende
    side_depth: tuple = (0.2, 1.2)            # links/rechts: Ziel längs, relativ zur Wandmitte (+ = dahinter)


class WallApproach(Parcours):
    Config = WallApproachConfig
    name = "wand"

    def _sample_once(self, rng: np.random.Generator) -> Scene | None:
        cfg = self.cfg
        u = lambda r: rng.uniform(*r)
        L, D = u(cfg.wall_length), u(cfg.approach_dist)
        t = 0.5 * np.mean(cfg.box_width)                     # halbe Wanddicke
        c = rng.uniform(-1, 1) * cfg.start_offset * L / 2     # Wandmitte seitlich zur Fahrlinie
        wall = self._wall(rng, (D + t, c - L / 2), (D + t, c + L / 2))

        names = list(cfg.goal_weights)
        p = np.array([cfg.goal_weights[n] for n in names], float)
        kind = names[rng.choice(len(names), p=p / p.sum())]
        if kind == "stop":
            goal = np.array([D - u(cfg.stop_dist), rng.uniform(-1, 1) * cfg.stop_lateral, 0.0])
        else:
            side = 1.0 if kind == "links" else -1.0
            y = c + side * (L / 2 + u(cfg.side_clear))
            goal = np.array([D + t + u(cfg.side_depth), y, side * np.pi / 2])
        start = np.zeros(3)

        # ganzen Aufbau zufällig drehen und in den Raum schieben
        xmin, xmax, ymin, ymax = cfg.bounds
        m = cfg.min_clearance
        for _ in range(cfg.place_tries):
            yaw = rng.uniform(-np.pi, np.pi)
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            shift = rng.uniform([xmin, ymin], [xmax, ymax]) - R @ np.array([D / 2, c])
            boxes = []
            for b in wall:
                b = b.copy()
                b[:2] = R @ b[:2] + shift
                b[2] += yaw
                boxes.append(b)
            boxes = np.array(boxes)
            s_w = np.array([*(R @ start[:2] + shift), yaw])
            g_w = np.array([*(R @ goal[:2] + shift), yaw + goal[2]])
            pts = np.vstack([_outline_points(boxes), s_w[None, :2], g_w[None, :2]])
            inner = (pts[:, 0] >= xmin + m) & (pts[:, 0] <= xmax - m) & (pts[:, 1] >= ymin + m) & (pts[:, 1] <= ymax - m)
            if inner.all():
                return self.make_scene(boxes, s_w, g_w)
        return None


def maneuver_kind(scene: dict) -> str:
    """Art des Manövers aus einer gespeicherten Szene: Ziel im Startframe seitlich neben der Wand oder davor."""
    s, g = np.asarray(scene["start"]), np.asarray(scene["goal"])
    c, si = np.cos(-s[2]), np.sin(-s[2])
    gx, gy = c * (g[0] - s[0]) - si * (g[1] - s[1]), si * (g[0] - s[0]) + c * (g[1] - s[1])
    boxes = np.asarray(scene["boxes"]).reshape(-1, 6)
    by = [si * (b[0] - s[0]) + c * (b[1] - s[1]) for b in boxes]       # Kistenmitten seitlich im Startframe
    half = 0.5 * max(b[3] for b in boxes)
    if gy > max(by) + half:
        return "links"
    if gy < min(by) - half:
        return "rechts"
    return "stop"
