"""
Open_Room.py — offener Raum mit einzelnen Kisten, Start in beliebiger Richtung.

Gebaut nach den ersten Fahrten auf dem echten Roboter. Dort fehlten diese Situationen in den Trainingsdaten:
  - Das Ziel liegt neben oder hinter dem Roboter. Die Startrichtung ist hier gleichverteilt über 360°.
  - Eine Kiste steht genau zwischen Roboter und Ziel. line_boxes Kisten liegen auf der Linie Start -> Ziel,
    seitlich nur wenig verschoben (auch genau mittig).
Dazu kommen free_boxes Kisten irgendwo im Raum. Mit empty_prob gibt es gar keine Kiste (nur Drehen und Fahren).

Start und Ziel gibt die Szene vor (pairs.from_scene = true).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .Base_Scene import Scene, SceneConfig, SceneGenerator


@dataclass
class OpenRoomConfig(SceneConfig):
    """Alle Längen in m. Kisten wie im Labor: Euro-Boxen."""

    box_length: tuple = (0.55, 0.65)
    box_width: tuple = (0.35, 0.45)
    box_height: tuple = (0.3, 0.45)
    start_goal_dist: tuple = (1.8, 4.2)       # Abstand Start -> Ziel
    empty_prob: float = 0.1                   # Szene ganz ohne Kisten
    line_boxes: tuple = (1, 2)                # Kisten auf der Linie Start -> Ziel
    line_pos: tuple = (0.3, 0.7)              # Lage auf der Linie (Anteil der Strecke)
    line_lateral: float = 0.3                 # seitlich zur Linie (+-, gleichverteilt, auch 0)
    line_box_free: float = 0.45               # Mindestabstand Kistenrand -> Start bzw. Ziel
    free_boxes: tuple = (0, 2)                # weitere Kisten irgendwo im Raum
    min_clearance: float = 0.45               # Start und Ziel frei (Fahrzeugradius 0,3 + Reserve)


class OpenRoom(SceneGenerator):
    Config = OpenRoomConfig
    name = "offener_raum"

    def _box(self, rng, x, y, yaw) -> np.ndarray:
        c = self.cfg
        return np.array([x, y, yaw, rng.uniform(*c.box_length), rng.uniform(*c.box_width), rng.uniform(*c.box_height)])

    def _sample_once(self, rng: np.random.Generator) -> Scene | None:
        c = self.cfg
        xmin, xmax, ymin, ymax = c.bounds
        m = c.min_clearance
        start = np.array([rng.uniform(xmin + m, xmax - m), rng.uniform(ymin + m, ymax - m)])
        goal = None
        for _ in range(50):
            d, a = rng.uniform(*c.start_goal_dist), rng.uniform(-np.pi, np.pi)
            g = start + d * np.array([np.cos(a), np.sin(a)])
            if xmin + m <= g[0] <= xmax - m and ymin + m <= g[1] <= ymax - m:
                goal = g
                break
        if goal is None:
            return None

        boxes = []
        if rng.random() >= c.empty_prob:
            u = (goal - start) / np.linalg.norm(goal - start)
            n = np.array([-u[1], u[0]])
            L = np.linalg.norm(goal - start)
            for _ in range(int(rng.integers(c.line_boxes[0], c.line_boxes[1] + 1))):
                p = start + rng.uniform(*c.line_pos) * L * u + rng.uniform(-1, 1) * c.line_lateral * n
                boxes.append(self._box(rng, *p, rng.uniform(0, np.pi)))
            for _ in range(int(rng.integers(c.free_boxes[0], c.free_boxes[1] + 1))):
                boxes.append(self._box(rng, rng.uniform(xmin, xmax), rng.uniform(ymin, ymax), rng.uniform(0, np.pi)))
        boxes = np.array(boxes).reshape(-1, 6)

        yaw = rng.uniform(-np.pi, np.pi)
        scene = self.make_scene(boxes, np.array([*start, yaw]), np.array([*goal, 0.0]))
        if len(boxes):
            only = Scene(boxes, np.zeros(3), np.zeros(3), c.bounds, walls=False)
            if min(only.clearance(start), only.clearance(goal)) < c.line_box_free + 0.3:
                return None
        return scene
