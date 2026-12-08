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
    # Varianten zum Testen der Übertragbarkeit (Standard aus = alte Datensätze bleiben reproduzierbar):
    l_prob: float = 0.0                       # L statt T: Querwand auf einer Seite bis an die Raumwand
    extra_boxes: tuple = (0, 0)               # zusätzlich so viele einzelne Kisten zufällig im Raum
    extra_box_free: float = 0.7               # Mindestabstand der Zusatzkisten zu Start, Ziel und Gangachse
    path_boxes: tuple = (0, 0)                # so viele Kisten IN DEN WEG: in den Vorraum zwischen Gang und Querwand
    path_box_lateral: float = 0.5             # seitlich zur Gangmitte (+-)
    path_box_goal_free: float = 0.55          # Mindestabstand der Wegkisten zum Ziel
    # Tasche: Seitenwände schließen den Vorraum zwischen Kistenwand und Querwand (vom Start aus verdeckt).
    #   "zu":        beide Seiten zu -> kein Weg zum Ziel, der Roboter soll stehen bleiben
    #   "einseitig": die Zielseite zu -> Umweg um das andere Wandende und hinter der Querwand entlang
    # Wahrscheinlichkeiten je Szene; sonst (Rest) Wegkisten wie path_boxes. Statt Wegkisten, nicht zusätzlich.
    pocket: dict = field(default_factory=lambda: {"zu": 0.0, "einseitig": 0.0})
    pocket_behind: float = 0.8                # "einseitig": so viel Platz muss hinter der Querwand sein
    pocket_extra: tuple = (0.4, 1.0)          # Seitenwand so weit außerhalb des Querwandendes (vom Start verdeckt)
    pocket_goal_clear: float = 0.6            # Ziel so weit außerhalb der Seitenwand (neben der Querwand)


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
        open_side = None                                        # L: nur diese Seite ist offen (+1 links, -1 rechts)
        if cfg.l_prob > 0 and rng.random() < cfg.l_prob:
            open_side = float(rng.choice([1.0, -1.0]))
            boxes += self._wall(rng, (xw, yc + open_side * Lw / 2), (xw, -open_side * Y / 2))
        else:
            boxes += self._wall(rng, (xw, yc - Lw / 2), (xw, yc + Lw / 2))
        pocket = None
        if sum(cfg.pocket.values()) > 0:
            names = list(cfg.pocket)
            pp = np.array([cfg.pocket[n] for n in names] + [max(0.0, 1.0 - sum(cfg.pocket.values()))])
            j = int(rng.choice(len(pp), p=pp / pp.sum()))
            pocket = names[j] if j < len(names) else None
            if pocket == "einseitig" and X / 2 - (xw + bw / 2) < cfg.pocket_behind:
                return None                                     # kein Platz für den Umweg hinter der Querwand

        kinds = list(cfg.goal_weights)
        p = np.array([cfg.goal_weights[n] for n in kinds], float)
        kind = kinds[rng.choice(len(kinds), p=p / p.sum())]
        if pocket is not None and kind == "2":
            kind = "1" if rng.random() < 0.5 else "3"           # Ziel neben der Querwand, auf der geschlossenen Seite
        if kind == "2":
            centre, gyaw = np.array([x0 + Lg + G / 2, (yg + yc) / 2]), 0.0
        else:
            side = 1.0 if kind == "1" else -1.0
            if open_side is not None:
                side = open_side                                # geschlossene Seite gibt es nicht
            centre, gyaw = np.array([xw, yc + side * (Lw / 2 + cfg.goal_side_clear)]), side * np.pi / 2
        a, r = rng.uniform(0, 2 * np.pi), cfg.goal_radius * np.sqrt(rng.random())
        goal = np.array([*(centre + r * np.array([np.cos(a), np.sin(a)])), gyaw])
        start = np.array([x0 - d0, yg + rng.uniform(-1, 1) * cfg.start_lateral,
                          np.radians(rng.uniform(-1, 1) * cfg.start_yaw_deg)])
        if abs(goal[1]) > Y / 2 - m:
            return None
        if cfg.extra_boxes[1] > 0:
            n = int(rng.integers(cfg.extra_boxes[0], cfg.extra_boxes[1], endpoint=True))
            boxes += self._extra_boxes(rng, boxes, n, X, Y, start, goal, x0, Lg, yg)
        n_path = 0
        if pocket is not None:
            goal_side = 1.0 if kind == "1" else -1.0
            sides = (1.0, -1.0) if pocket == "zu" else (goal_side,)
            walls = []
            for sd in sides:
                # Seitenwand außerhalb des Querwandendes (mindestens 0,3 m neben der Gangkante), von der
                # Kistenwand bis zur Rückseite der Querwand
                ys = yg + sd * (max(sd * (yc + sd * Lw / 2 - yg), w / 2 + 0.3) + u(cfg.pocket_extra))
                walls += self._wall(rng, (x0 + Lg - 0.05, ys), (xw + bw / 2, ys))
                walls += self._wall(rng, (xw, yc + sd * Lw / 2), (xw, ys))     # Querwand bis an die Seitenwand
                if sd == goal_side:                             # Ziel außerhalb der Tasche, neben der Querwand
                    a, r = rng.uniform(0, 2 * np.pi), cfg.goal_radius * np.sqrt(rng.random())
                    goal = np.array([xw + r * np.cos(a), ys + sd * cfg.pocket_goal_clear + r * np.sin(a), sd * np.pi / 2])
            if abs(goal[1]) > Y / 2 - m:
                return None
            from .Base_Scene import Scene as _S
            wscene = _S(np.array(walls).reshape(-1, 6), np.zeros(3), np.zeros(3), (-50, 50, -50, 50), walls=False)
            if wscene.clearance(goal[None, :2]).min() < 0.45:
                return None                                     # Ziel steckt in der Seitenwand
            boxes += walls
            n_path = len(walls)
        elif cfg.path_boxes[1] > 0:
            n = int(rng.integers(cfg.path_boxes[0], cfg.path_boxes[1], endpoint=True))
            found = self._path_boxes(rng, boxes, n, goal, x0 + Lg, xw - bw / 2, yg)
            if len(found) < n:
                return None
            boxes += found
            n_path = len(found)

        # in den Raum drehen (Raummitte bleibt Raummitte)
        yaw = k * np.pi / 2
        R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        centre_w = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
        placed = np.array(boxes)
        placed[:, :2] = placed[:, :2] @ R.T + centre_w
        placed[:, 2] += yaw
        s_w = np.array([*(R @ start[:2] + centre_w), start[2] + yaw])
        g_w = np.array([*(R @ goal[:2] + centre_w), goal[2] + yaw])
        scene = self.make_scene(placed, s_w, g_w)
        scene._n_path_boxes = n_path                            # die letzten n_path Kisten sind Wegkisten
        scene._pocket = pocket
        return scene

    def sample(self, rng):
        scene = super().sample(rng)
        if scene is not None and getattr(scene, "_n_path_boxes", 0):
            scene.name = f"{self.name}|wegkisten={scene._n_path_boxes}" + (f"|{scene._pocket}" if scene._pocket else "")
        return scene

    def _path_boxes(self, rng, boxes, n, goal, x_exit, x_wall, yg) -> list[np.ndarray]:
        """n Kisten in den Vorraum (zwischen Gangausgang x_exit und Vorderseite der Querwand x_wall).
        Sie halten min_gap zu den anderen Kisten und Abstand zum Ziel. Ob man vorbeikommt, entscheidet der
        Experte: findet er keinen Weg, fällt die Szene im Generator heraus."""
        cfg = self.cfg
        lo, hi = x_exit + 0.45, x_wall - 0.45
        if hi <= lo:
            return []
        out = []
        for _ in range(n):
            for _ in range(cfg.place_tries):
                b = self._euro_box(rng, rng.uniform(lo, hi), yg + rng.uniform(-1, 1) * cfg.path_box_lateral,
                                   rng.uniform(-np.pi, np.pi))
                outline = _outline_points(b[None])
                big = 100.0
                others = Scene(np.array(boxes + out).reshape(-1, 6), np.zeros(3), np.zeros(3),
                               (-big, big, -big, big), walls=False)
                if others.clearance(outline).min() < cfg.min_gap:
                    continue
                single = Scene(b[None], np.zeros(3), np.zeros(3), (-big, big, -big, big), walls=False)
                if single.clearance(goal[None, :2]).min() < cfg.path_box_goal_free:
                    continue
                out.append(b)
                break
        return out

    def _extra_boxes(self, rng, boxes, n, X, Y, start, goal, x0, Lg, yg) -> list[np.ndarray]:
        """n einzelne Kisten mit zufälliger Lage und Drehung (lokaler Frame). Sie halten Abstand zu den
        anderen Kisten, zu Start und Ziel und zur Gangachse; den Weg dürfen sie trotzdem einengen."""
        cfg = self.cfg
        free = cfg.extra_box_free
        axis = np.stack([np.linspace(x0 - 0.3, x0 + Lg + 0.3, 12), np.full(12, yg)], 1)
        keep = [start[:2], goal[:2], *axis]
        out = []
        for _ in range(n):
            for _ in range(cfg.place_tries):
                b = self._euro_box(rng, rng.uniform(-X / 2, X / 2), rng.uniform(-Y / 2, Y / 2),
                                   rng.uniform(-np.pi, np.pi))
                outline = _outline_points(b[None])
                if (np.abs(outline[:, 0]) > X / 2 - cfg.wall_margin).any() or \
                        (np.abs(outline[:, 1]) > Y / 2 - cfg.wall_margin).any():
                    continue
                others = Scene(np.array(boxes + out).reshape(-1, 6), np.zeros(3), np.zeros(3),
                               (-X / 2, X / 2, -Y / 2, Y / 2), walls=False)
                if others.clearance(outline).min() < cfg.min_gap:
                    continue
                single = Scene(b[None], np.zeros(3), np.zeros(3), (-X / 2, X / 2, -Y / 2, Y / 2), walls=False)
                if single.clearance(np.array(keep)).min() < free:
                    continue
                out.append(b)
                break
        return out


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
