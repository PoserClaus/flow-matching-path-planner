"""
fahrzeug.py — Maße des Scout Mini und Kollisionsprüfung gegen Hindernispunkte.

Braucht nur numpy, damit die Datei unverändert auch im Roboter-Repo laufen kann.
Hindernisse sind Punkte: LiDAR-Echos oder abgetastete Ränder der Szenen-Boxen.

Einstellbar sind nur die Maße und der Puffer (Klasse Fahrzeug), der Rest folgt daraus
(Werte in Klammern für 5 cm Puffer):
    innenradius      kleinere Seite / 2 + puffer            (0,340 m)
    aussenradius     Mittelpunkt bis Ecke + puffer          (0,472 m)
    halbe_laenge     laenge / 2 + puffer                    (0,356 m)
    halbe_breite     breite / 2 + puffer                    (0,340 m)

Prüfung einer Pose, vom Billigen zum Genauen:
    1. Hindernis näher am Mittelpunkt als innenradius  -> Kollision
    2. kein Hindernis näher als aussenradius           -> frei
    3. dazwischen: Kollision, wenn ein Hindernis im vergrößerten Rechteck liegt

Die Ecken des vergrößerten Rechtecks ragen 2 cm über den Außenkreis hinaus. Dort
gilt Stufe 2 (frei): Der Abstand zum echten Roboter ist auch da mindestens puffer.

Konventionen wie in Car_Model.py: SI-Einheiten, Pose = (x, y, yaw),
Ursprung im Fahrzeugmittelpunkt, x = Fahrtrichtung, y = links.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Fahrzeug:
    laenge: float = 0.612        # m, in Fahrtrichtung
    breite: float = 0.580        # m
    puffer: float = 0.05         # m, auf jeder Seite. Harte Grenze; mehr Abstand über clearance_weight (Config)

    def __post_init__(self):
        if min(self.laenge, self.breite) <= 0 or self.puffer < 0:
            raise ValueError("Maße müssen > 0 sein, der Puffer >= 0")

    @property
    def innenradius(self) -> float:
        """Hindernis näher als das: Kollision bei jeder Ausrichtung."""
        return min(self.laenge, self.breite) / 2 + self.puffer

    @property
    def aussenradius(self) -> float:
        """Hindernis weiter weg als das: frei bei jeder Ausrichtung."""
        return float(np.hypot(self.laenge, self.breite)) / 2 + self.puffer

    @property
    def halbe_laenge(self) -> float:
        return self.laenge / 2 + self.puffer

    @property
    def halbe_breite(self) -> float:
        return self.breite / 2 + self.puffer


def rechteck_frei(fahrzeug: Fahrzeug, posen, punkte) -> np.ndarray:
    """True je Pose [K], wenn kein Punkt im um den Puffer vergrößerten Rechteck liegt."""
    posen = np.asarray(posen, dtype=np.float64).reshape(-1, 3)
    punkte = np.asarray(punkte, dtype=np.float64).reshape(-1, 2)
    d = punkte[None] - posen[:, None, :2]                       # [K, P, 2]
    c, s = np.cos(posen[:, 2])[:, None], np.sin(posen[:, 2])[:, None]
    laengs = np.abs(c * d[..., 0] + s * d[..., 1])              # Punkt im Fahrzeugframe
    quer = np.abs(-s * d[..., 0] + c * d[..., 1])
    return ~np.any((laengs < fahrzeug.halbe_laenge) & (quer < fahrzeug.halbe_breite), axis=1)


def freiraum(fahrzeug: Fahrzeug, pose, punkte) -> float:
    """Größter Puffer, mit dem an der Pose kein Punkt im Rechteck liegt. Negativ = Punkt im Roboter."""
    x, y, yaw = pose
    d = np.asarray(punkte, dtype=np.float64).reshape(-1, 2) - np.array([x, y])
    if len(d) == 0:
        return float("inf")
    c, s = np.cos(yaw), np.sin(yaw)
    laengs = np.abs(c * d[:, 0] + s * d[:, 1]) - fahrzeug.laenge / 2
    quer = np.abs(-s * d[:, 0] + c * d[:, 1]) - fahrzeug.breite / 2
    return float(np.maximum(laengs, quer).min())


def posen_frei(fahrzeug: Fahrzeug, posen, punkte) -> np.ndarray:
    """True je Pose [K], wenn der Roboter samt Puffer keinen Punkt berührt."""
    posen = np.asarray(posen, dtype=np.float64).reshape(-1, 3)
    punkte = np.asarray(punkte, dtype=np.float64).reshape(-1, 2)
    if len(posen) == 0:
        return np.ones(0, dtype=bool)
    # Punkte, die keine Pose erreichen kann, vorab weglassen
    lo = posen[:, :2].min(axis=0) - fahrzeug.aussenradius
    hi = posen[:, :2].max(axis=0) + fahrzeug.aussenradius
    punkte = punkte[np.all((punkte >= lo) & (punkte <= hi), axis=1)]
    if len(punkte) == 0:
        return np.ones(len(posen), dtype=bool)
    abstand = np.linalg.norm(punkte[None] - posen[:, None, :2], axis=-1).min(axis=1)
    frei = abstand >= fahrzeug.aussenradius                     # Stufe 2
    unklar = ~frei & (abstand >= fahrzeug.innenradius)          # Stufe 1: näher = Kollision
    if unklar.any():
        frei[unklar] = rechteck_frei(fahrzeug, posen[unklar], punkte)
    return frei


def posen_entlang(pfad, yaw_start: float | None = None, schritt: float = 0.02,
                  winkelschritt: float = np.deg2rad(2.0), min_segment: float = 0.04) -> np.ndarray:
    """Posen [K, 3] entlang des Wegs, Ausrichtung = Fahrtrichtung.

    An Knicken dreht der Roboter auf der Stelle, die Zwischenwinkel sind enthalten.
    yaw_start:    Ausrichtung am Start, die Drehung in die erste Fahrtrichtung zählt
                  dann mit. None = Roboter steht schon in Fahrtrichtung.
    min_segment:  Punkte, die näher am vorigen liegen, werden übersprungen: aufgefüllte
                  Endpunkte und Rauschen am Pfadende haben keine sinnvolle Richtung.
    """
    pfad = np.asarray(pfad, dtype=np.float64).reshape(-1, 2)
    if len(pfad) == 0:
        raise ValueError("Der Pfad hat keine Punkte")
    punkte = [pfad[0]]
    for p in pfad[1:]:
        if np.hypot(*(p - punkte[-1])) >= min_segment:
            punkte.append(p)

    yaw = yaw_start
    posen = [] if yaw is None else [np.array([[*punkte[0], yaw]])]
    for a, b in zip(punkte[:-1], punkte[1:]):
        richtung = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        if yaw is not None:
            drehung = (richtung - yaw + np.pi) % (2 * np.pi) - np.pi     # kürzester Weg
            n = int(np.ceil(abs(drehung) / winkelschritt))
            winkel = yaw + drehung * np.arange(1, n + 1) / max(n, 1)
            posen.append(np.column_stack([np.tile(a, (n, 1)), winkel]))
        n = int(np.ceil(np.hypot(*(b - a)) / schritt))
        xy = a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a)
        posen.append(np.column_stack([xy, np.full(n + 1, richtung)]))
        yaw = richtung
    if not posen:                                               # nur ein Punkt, keine Richtung bekannt
        return np.array([[*punkte[0], 0.0]])
    return np.vstack(posen)


def pfad_frei(fahrzeug: Fahrzeug, pfad, punkte, yaw_start: float | None = None) -> bool:
    """True, wenn der Roboter den ganzen Weg fahren kann, ohne dass posen_frei eine Kollision meldet.
    Pfad und Punkte im selben Frame."""
    return bool(posen_frei(fahrzeug, posen_entlang(pfad, yaw_start), punkte).all())


def drehung_frei(fahrzeug: Fahrzeug, pose, yaw_ziel: float, punkte, winkelschritt: float = np.deg2rad(2.0)) -> bool:
    """True, wenn sich der Roboter an der Pose auf kürzestem Weg nach yaw_ziel drehen kann, ohne einen
    Punkt zu berühren. Ohne Puffer: gedreht wird langsam und nur dort, wo der Roboter schon steht."""
    x, y, yaw = pose
    drehung = (yaw_ziel - yaw + np.pi) % (2 * np.pi) - np.pi
    winkel = yaw + np.linspace(0.0, drehung, int(np.ceil(abs(drehung) / winkelschritt)) + 1)
    posen = np.column_stack([np.full(len(winkel), x), np.full(len(winkel), y), winkel])
    return bool(posen_frei(replace(fahrzeug, puffer=0.0), posen, punkte).all())


def rand_punkte(ecken, abstand: float = 0.02) -> np.ndarray:
    """Ränder von Vielecken [N, E, 2] als Punkte [P, 2], z. B. von Scene.box_corners()."""
    ecken = np.asarray(ecken, dtype=np.float64)
    teile = [np.zeros((0, 2))]
    for vieleck in ecken:
        for a, b in zip(vieleck, np.roll(vieleck, -1, axis=0)):
            n = max(int(np.ceil(np.hypot(*(b - a)) / abstand)), 1)
            teile.append(a + np.arange(n)[:, None] / n * (b - a))
    return np.vstack(teile)
