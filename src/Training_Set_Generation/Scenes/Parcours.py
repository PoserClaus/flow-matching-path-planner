"""
Parcours.py — Szenen mit Strukturen statt nur einzelner Kisten.

Pro Szene werden einige Strukturen und ein paar einzelne Kisten verteilt:
    engpass    zwei Wandstücke in einer Linie mit einer Lücke dazwischen
    schlauch   zwei parallele Wände: langer, schmaler Gang
    u          drei Wände: Sackgasse, offen zu einer Seite
    l          zwei Wände im rechten Winkel: Ecke
    reihe      eine gerade Wand: lange Barriere

Eine Wand besteht aus Euro-Boxen, die mit der langen Seite aneinandergereiht sind
(wie man im Labor einen Parcours aus Kisten aufbaut). Mit Wahrscheinlichkeit board_prob
ist sie stattdessen ein dünnes Brett. Die Lage jeder Struktur (Ort, Drehung, Maße) ist
zufällig. Strukturen und Kisten halten min_gap Abstand zueinander, damit keine
unbeabsichtigten Engstellen entstehen. Ob eine Fahraufgabe lösbar ist, prüft der Solver.

Mit trap_prob > 0 beginnt dieser Anteil der Szenen in einer Sackgasse: Das Fahrzeug steht in
einer U-Form und schaut hinein, das Ziel liegt hinter ihrer Rückwand. Es muss also wenden,
herausfahren und außen herum (nur mit pairs.from_scene).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .Base_Scene import Scene, SceneConfig, SceneGenerator

STRUCTURES = ("engpass", "schlauch", "u", "l", "reihe")


@dataclass
class ParcoursConfig(SceneConfig):
    """Alle Längen in m."""

    n_structures: tuple = (2, 4)              # Strukturen pro Szene (min, max)
    structure_weights: dict = field(default_factory=lambda: {
        "engpass": 1.0, "schlauch": 1.0, "u": 1.0, "l": 1.0, "reihe": 0.5})
    n_boxes: tuple = (0, 3)                   # zusätzliche einzelne Kisten
    # Euro-Box (Labor: 60 x 40 cm)
    box_length: tuple = (0.55, 0.65)
    box_width: tuple = (0.35, 0.45)
    box_height: tuple = (0.3, 0.8)
    box_gap: tuple = (0.0, 0.04)              # Spalt zwischen aufgereihten Kisten
    box_jitter_yaw: float = 0.05              # rad, aufgereihte Kisten stehen nicht perfekt
    board_prob: float = 0.15                  # Anteil Wände aus einem dünnen Brett
    board_thickness: tuple = (0.02, 0.05)
    # Maße der Strukturen
    passage_width: tuple = (0.8, 1.3)         # Lücke im Engpass, Breite des Schlauchs
    wall_length: tuple = (1.0, 2.2)           # Wandstück im Engpass, Schenkel im L, Reihe
    corridor_length: tuple = (1.8, 3.2)       # Länge des Schlauchs
    u_width: tuple = (1.0, 1.6)               # Innenbreite der U-Form
    u_depth: tuple = (1.0, 1.8)               # Tiefe der U-Form
    # Platzierung
    min_gap: float = 0.75                     # Abstand zwischen Strukturen/Kisten (> Fahrzeugdurchmesser)
    wall_margin: float = 0.0                  # Abstand der Strukturen zur Raumwand (0 = dürfen anstoßen)
    place_tries: int = 60
    # Sackgasse
    trap_prob: float = 0.0                    # Anteil Szenen mit Start in einer U-Form und Ziel dahinter
    trap_yaw_spread: float = 1.0              # rad, Blickrichtung am Start: in die U-Form hinein ± diesem Wert
    reachable_radius: float = 0.0             # > 0: Ziel muss für einen Kreis mit diesem Radius erreichbar sein (m)


class Parcours(SceneGenerator):
    Config = ParcoursConfig
    name = "parcours"

    def _sample_once(self, rng: np.random.Generator) -> Scene | None:
        cfg = self.cfg
        boxes: list[np.ndarray] = []
        names = list(cfg.structure_weights)
        p = np.array([cfg.structure_weights[n] for n in names], dtype=float)
        p /= p.sum()
        trap = None                                           # (Mitte, Drehung) der U-Form, in der es losgeht
        if cfg.trap_prob > 0 and rng.random() < cfg.trap_prob:
            trap = self._place(rng, boxes, lambda: self._structure("u", rng))
            if not trap:
                return None
        n_placed = 1 if trap else 0
        for _ in range(rng.integers(cfg.n_structures[0], cfg.n_structures[1], endpoint=True) - n_placed):
            kind = names[rng.choice(len(names), p=p)]
            self._place(rng, boxes, lambda: self._structure(kind, rng))
        for _ in range(rng.integers(cfg.n_boxes[0], cfg.n_boxes[1], endpoint=True)):
            self._place(rng, boxes, lambda: [self._euro_box(rng, 0.0, 0.0, 0.0)])

        boxes_arr = np.array(boxes).reshape(-1, 6)
        if trap:
            start, goal = self._trap_poses(rng, boxes_arr, *trap)
        else:
            start = self._free_pose(rng, boxes_arr)
            goal = self._free_pose(rng, boxes_arr)
        if start is None or goal is None:
            return None
        return self.make_scene(boxes_arr, start, goal)

    def is_valid(self, scene: Scene) -> bool:
        r = self.cfg.reachable_radius
        return super().is_valid(scene) and (r <= 0 or self.goal_reachable(scene, r))

    def _trap_poses(self, rng, boxes: np.ndarray, centre: np.ndarray, yaw: float):
        """Start in der U-Form (Öffnung bei lokal -y, Rückwand bei +y), Ziel hinter der Rückwand."""
        cfg = self.cfg
        c, s = np.cos(yaw), np.sin(yaw)
        scene = Scene(boxes, np.zeros(3), np.zeros(3), cfg.bounds, walls=cfg.walls)
        back = cfg.u_depth[1] / 2 + 2 * cfg.box_width[1]      # sicher hinter der Rückwand

        def draw(x, y):
            for _ in range(200):
                q = np.array([rng.uniform(*x), rng.uniform(*y)])
                p = centre + np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]])
                if scene.in_bounds(p, margin=cfg.min_clearance) and scene.clearance(p) >= cfg.min_clearance:
                    return p
            return None

        start = draw((-cfg.u_width[1] / 2, cfg.u_width[1] / 2), (0.0, cfg.u_depth[1] / 2))
        goal = draw((-1.5, 1.5), (back, back + 3.0))
        if start is None or goal is None:
            return None, None
        look = yaw + np.pi / 2 + rng.uniform(-cfg.trap_yaw_spread, cfg.trap_yaw_spread)
        look = (look + np.pi) % (2 * np.pi) - np.pi
        return np.array([*start, look]), np.array([*goal, rng.uniform(-np.pi, np.pi)])

    # ── Strukturen im lokalen Frame (Ursprung = Mitte der Struktur) ──────────
    def _structure(self, kind: str, rng) -> list[np.ndarray]:
        cfg = self.cfg
        u = lambda r: rng.uniform(*r)
        if kind == "engpass":
            gap, a, b = u(cfg.passage_width), u(cfg.wall_length), u(cfg.wall_length)
            return (self._wall(rng, (-gap / 2 - a, 0.0), (-gap / 2, 0.0))
                    + self._wall(rng, (gap / 2, 0.0), (gap / 2 + b, 0.0)))
        if kind == "schlauch":
            w, L = u(cfg.passage_width), u(cfg.corridor_length)
            t = 0.5 * np.mean(cfg.box_width)                  # Wandmitte liegt eine halbe Kistenbreite außen
            return (self._wall(rng, (-L / 2, w / 2 + t), (L / 2, w / 2 + t))
                    + self._wall(rng, (-L / 2, -w / 2 - t), (L / 2, -w / 2 - t)))
        if kind == "u":
            w, d = u(cfg.u_width), u(cfg.u_depth)
            t = 0.5 * np.mean(cfg.box_width)
            return (self._wall(rng, (-w / 2 - t, -d / 2), (-w / 2 - t, d / 2))
                    + self._wall(rng, (w / 2 + t, -d / 2), (w / 2 + t, d / 2))
                    + self._wall(rng, (-w / 2 - 2 * t, d / 2 + t), (w / 2 + 2 * t, d / 2 + t)))
        if kind == "l":
            a, b = u(cfg.wall_length), u(cfg.wall_length)
            t = 0.5 * np.mean(cfg.box_width)
            return (self._wall(rng, (0.0, 0.0), (a, 0.0))
                    + self._wall(rng, (-t, t), (-t, b)))
        if kind == "reihe":
            L = u(cfg.wall_length) + u(cfg.wall_length)
            return self._wall(rng, (-L / 2, 0.0), (L / 2, 0.0))
        raise ValueError(f"Unbekannte Struktur: {kind}")

    def _wall(self, rng, p0, p1) -> list[np.ndarray]:
        """Wand von p0 nach p1: Euro-Boxen der Länge nach aufgereiht oder ein Brett."""
        cfg = self.cfg
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        L = float(np.hypot(*d))
        yaw = float(np.arctan2(d[1], d[0]))
        if rng.random() < cfg.board_prob:
            c = 0.5 * (p0 + p1)
            return [np.array([c[0], c[1], yaw, L, rng.uniform(*cfg.board_thickness), rng.uniform(*cfg.box_height)])]
        # so viele ganze Kisten, wie in die Wandlänge passen, mittig aufgereiht
        # (Ecken bekommen höchstens eine schmale Lücke, keine Überlappung)
        n = max(1, int((L + 0.1) // np.mean(cfg.box_length)))
        boxes = [self._euro_box(rng, 0.0, 0.0, 0.0) for _ in range(n)]
        gaps = [rng.uniform(*cfg.box_gap) for _ in range(n - 1)]
        total = sum(b[3] for b in boxes) + sum(gaps)
        direction = d / max(L, 1e-9)
        s = 0.5 * (L - total)
        for k, box in enumerate(boxes):
            box[0], box[1] = p0 + (s + box[3] / 2) * direction
            box[2] = yaw + rng.uniform(-cfg.box_jitter_yaw, cfg.box_jitter_yaw)
            s += box[3] + (gaps[k] if k < n - 1 else 0.0)
        return boxes

    def _euro_box(self, rng, x, y, yaw) -> np.ndarray:
        cfg = self.cfg
        return np.array([x, y, yaw, rng.uniform(*cfg.box_length), rng.uniform(*cfg.box_width),
                         rng.uniform(*cfg.box_height)])

    # ── Platzieren ──────────────────────────────────────────────────────────
    def _place(self, rng, boxes: list, make):
        """Struktur mit zufälliger Lage einsetzen, wenn sie in den Raum passt und Abstand hält.
        Rückgabe: (Mitte, Drehung), None wenn kein Platz gefunden wurde."""
        cfg = self.cfg
        xmin, xmax, ymin, ymax = cfg.bounds
        existing = Scene(np.array(boxes).reshape(-1, 6), np.zeros(3), np.zeros(3), cfg.bounds, walls=False) \
            if boxes else None
        for _ in range(cfg.place_tries):
            local = make()
            if not local:
                return None
            yaw = rng.uniform(-np.pi, np.pi)
            c, s = np.cos(yaw), np.sin(yaw)
            centre = rng.uniform([xmin, ymin], [xmax, ymax])
            placed = []
            for b in local:
                b = b.copy()
                b[0], b[1] = centre + np.array([c * b[0] - s * b[1], s * b[0] + c * b[1]])
                b[2] += yaw
                placed.append(b)
            outline = _outline_points(np.array(placed))
            m = cfg.wall_margin
            if not ((outline[:, 0] >= xmin + m).all() and (outline[:, 0] <= xmax - m).all()
                    and (outline[:, 1] >= ymin + m).all() and (outline[:, 1] <= ymax - m).all()):
                continue
            if existing is not None and existing.clearance(outline).min() < cfg.min_gap:
                continue
            boxes.extend(placed)
            return centre, yaw
        return None

    def _free_pose(self, rng, boxes: np.ndarray):
        xmin, xmax, ymin, ymax = self.cfg.bounds
        m = self.cfg.min_clearance
        scene = Scene(boxes, np.zeros(3), np.zeros(3), self.cfg.bounds, walls=self.cfg.walls)
        for _ in range(200):
            p = rng.uniform([xmin + m, ymin + m], [xmax - m, ymax - m])
            if scene.clearance(p) >= m:
                return np.array([*p, rng.uniform(-np.pi, np.pi)])
        return None


def _outline_points(boxes: np.ndarray, per_edge: int = 4) -> np.ndarray:
    """Punkte auf dem Rand jeder Box (Ecken + Zwischenpunkte), für die Abstandsprüfung."""
    pts = []
    t = np.linspace(0.0, 1.0, per_edge, endpoint=False)
    for x, y, yaw, L, W, _ in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        corners = np.array([[L, W], [-L, W], [-L, -W], [L, -W]]) / 2
        corners = corners @ np.array([[c, s], [-s, c]]) + [x, y]
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            pts.append(a + t[:, None] * (b - a))
    return np.concatenate(pts)
