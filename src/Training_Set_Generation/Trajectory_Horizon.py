"""
Trajectory_Horizon.py — Expertenwege auf das kürzen, was das Netz am Start sehen kann.

Ein Weg wird an der ersten dieser Stellen abgeschnitten:
    visibility   der Fahrzeugkreis verlässt den gesehenen Freiraum des Start-Scans
    horizon      die maximale Länge (n_points - 1) * spacing ist erreicht
    goal         das Ziel ist erreicht

Danach wird er mit festem Punktabstand abgetastet. Punkte hinter dem Schnitt
werden mit dem letzten gültigen Punkt aufgefüllt und in der Maske auf False gesetzt.
"""

from __future__ import annotations

import numpy as np

from Solvers.Base_Solver import polyline_length

END_HORIZON, END_GOAL, END_VISIBILITY, END_STOP = 0, 1, 2, 3
END_NAMES = {END_HORIZON: "Horizont", END_GOAL: "Ziel", END_VISIBILITY: "Sichtgrenze", END_STOP: "Stopp"}
# END_STOP: der Experte findet keinen Weg und bleibt stehen (alle Punkte auf (0, 0), rollout.stop_label)


def points_at(path: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Punkte der Polylinie an den Bogenlängen s (geklemmt auf [0, Länge])."""
    path = np.asarray(path, dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s = np.clip(s, 0.0, cum[-1])
    return np.stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])], -1)


def visibility_cut(path: np.ndarray, observed, radius: float, step: float = 0.05) -> float:
    """Bogenlänge, ab der der Fahrzeugkreis nicht mehr komplett im gesehenen Freiraum liegt.
    Liegt der ganze Weg im Sichtbaren: seine Länge."""
    length = polyline_length(path)
    s = np.arange(0.0, length + step, step)
    s[-1] = min(s[-1], length)
    ok = observed.disk_visible(points_at(path, s), radius)
    if ok.all():
        return length
    first_bad = int(np.argmin(ok))
    return float(s[max(first_bad - 1, 0)])


def cut_and_sample(path: np.ndarray, n_points: int, spacing: float, s_visible: float | None = None):
    """Weg kürzen und mit festem Abstand abtasten.

    return: points [n_points, 2], mask [n_points] bool, Länge des gültigen Teils, Endgrund
    """
    length = polyline_length(path)
    horizon = (n_points - 1) * spacing
    candidates = [(horizon, END_HORIZON), (length, END_GOAL)]
    if s_visible is not None:
        candidates.append((s_visible, END_VISIBILITY))
    priority = {END_GOAL: 0, END_VISIBILITY: 1, END_HORIZON: 2}     # bei Gleichstand: Ziel vor Sicht vor Horizont
    s_cut, reason = min(candidates, key=lambda c: (c[0] - 1e-6 * (c[1] == END_GOAL), priority[c[1]]))

    s = np.arange(n_points) * spacing
    mask = s <= s_cut + 1e-9
    pts = points_at(path, np.minimum(s, s_cut))
    return pts, mask, float(s_cut), reason


def merge_similar(trajs: list[np.ndarray], masks: list[np.ndarray], weights: list[float], tol: float):
    """Gekürzte Wege zusammenführen, die sich auf ihrem gemeinsamen Stück kaum unterscheiden.
    Verschiedene Umwege HINTER der Sichtgrenze sehen nach dem Kürzen oft gleich aus.
    Der Weg mit dem höchsten Gewicht bleibt, die Gewichte werden addiert.

    return: Liste der behaltenen Indizes, neue Gewichte (Summe 1),
            pro behaltenem Weg die Liste der Indizes, die in ihm aufgegangen sind
    """
    order = np.argsort(weights, kind="stable")[::-1]
    kept: list[int] = []
    new_w: dict[int, float] = {}
    groups: dict[int, list[int]] = {}
    for i in order:
        i = int(i)
        for k in kept:
            m = int(min(masks[i].sum(), masks[k].sum()))
            if np.linalg.norm(trajs[i][:m] - trajs[k][:m], axis=1).max() < tol:
                new_w[k] += weights[i]
                groups[k].append(i)
                break
        else:
            kept.append(i)
            new_w[i] = weights[i]
            groups[i] = [i]
    total = sum(new_w.values())
    return kept, [new_w[k] / total for k in kept], [groups[k] for k in kept]


def divergence(path_a: np.ndarray, path_b: np.ndarray, tol: float, step: float = 0.05) -> float:
    """Bogenlänge entlang a, ab der a mehr als tol von b abweicht. Länge von a, wenn nie."""
    length = polyline_length(path_a)
    s = np.arange(0.0, length + step, step)
    s[-1] = min(s[-1], length)
    pa = points_at(path_a, s)
    d = _dist_to_polyline(pa, np.asarray(path_b, dtype=np.float64))
    bad = d > tol
    return length if not bad.any() else float(s[int(np.argmax(bad))])


def _dist_to_polyline(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    a, b = poly[:-1], poly[1:]
    ab = b - a
    t = ((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12)[None]
    t = np.clip(t, 0.0, 1.0)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - proj, axis=-1).min(axis=1)
