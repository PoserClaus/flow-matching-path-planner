"""
Trajectory_Profile.py — Wege glätten und ein Geschwindigkeitsprofil daraus machen.

Nicht Teil der Trainingsdaten: so würde die Ausgabe des Netzes im Betrieb aufbereitet,
bevor der Regler sie bekommt. Hier läuft es auf den Expertenwegen eines Datensatzes.

Pro Weg (gültige Punkte, Fahrzeugframe der Pose):
    1. Glätten   kubischer B-Spline per bestrafter Ausgleichsrechnung (P-Spline):
                     min  sum |B c - p|^2  +  lambda * sum |c[i+1] - 2 c[i] + c[i-1]|^2
                 Start- und Endpunkt bleiben fest. Danach nach Bogenlänge alle ds Meter
                 abgetastet: Richtung theta(s), Krümmung kappa(s).
    2. Grenze    v_lim(s) = min(v_max, omega_max / |kappa|, sqrt(a_quer / |kappa|))
    3. Vorwärts  ab v_start: v[i+1] <= sqrt(v[i]^2 + 2 a_max ds)          (Beschleunigen)
    4. Rückwärts bis v_end:   v[i]   <= sqrt(v[i+1]^2 + 2 d_max ds)        (Bremsen)
    5. Zeit      dt = 2 ds / (v[i] + v[i+1]), omega = kappa * v, a = dv/dt
    6. Drehen    zeigt der Weg am Anfang mehr als turn_in_place_deg von der Fahrzeugrichtung
                 weg, dreht das Fahrzeug vorher auf der Stelle (v = 0, Trapezprofil mit
                 omega_max und alpha_max). Diese Punkte haben phase = 0.

Speichern: ein .npz mit allen Wegen hintereinander (unterschiedlich lang) und offsets:
    Weg i = Zeilen offsets[i] : offsets[i+1] von t, s, x, y, theta, kappa, v, omega, a, phase
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace

import numpy as np

from Trajectory_Horizon import _dist_to_polyline

PROFILE_KEYS = ("t", "s", "x", "y", "theta", "kappa", "v", "omega", "a", "phase")
PHASE_TURN, PHASE_DRIVE = 0, 1
FORMAT_VERSION = 1


@dataclass
class ProfileConfig:
    # Glätten
    smoothing: float = 1.0          # lambda: 0 = Spline durch die Punkte, größer = glatter (schneidet Ecken)
    knot_spacing: float = 0.2       # m, Abstand der Spline-Abschnitte
    ds: float = 0.02                # m, Abtastabstand der geglätteten Kurve
    # Grenzen des Fahrzeugs
    v_max: float = 0.8              # m/s
    a_max: float = 0.5              # m/s^2, Beschleunigen
    d_max: float = 0.8              # m/s^2, Bremsen
    omega_max: float = 1.5          # rad/s, Drehrate
    a_lat_max: float = 0.6          # m/s^2, Querbeschleunigung in Kurven
    alpha_max: float = 2.0          # rad/s^2, Drehbeschleunigung beim Drehen auf der Stelle
    # Randbedingungen
    v_start: float = 0.0            # m/s, Geschwindigkeit an der Pose
    v_end: float = 0.0              # m/s, am Ende des Wegs (0 = dort anhalten können)
    turn_in_place_deg: float = 45.0  # Grad, ab diesem Anfangswinkel erst auf der Stelle drehen
    turn_dt: float = 0.05           # s, Zeitschritt der Punkte beim Drehen
    use_dataset_v0: bool = True     # process_dataset: v_start = v0 des Samples (falls vorhanden); fährt das
                                    # Fahrzeug, beginnt die Kurve in Fahrtrichtung, kein Drehen auf der Stelle


# ─────────────────────────────────────────────────────────────────────────────
# Glätten
# ─────────────────────────────────────────────────────────────────────────────
def bspline_basis(u: np.ndarray, knots: np.ndarray, degree: int = 3) -> np.ndarray:
    """B-Spline-Basis (Cox-de Boor) an den Stellen u. Rückgabe [len(u), len(knots) - degree - 1]."""
    u = np.asarray(u, dtype=np.float64)
    n_int = len(knots) - 1
    B = np.zeros((len(u), n_int))
    for i in range(n_int):
        B[:, i] = (knots[i] <= u) & (u < knots[i + 1])
    last = int(np.flatnonzero(knots[:-1] < knots[-1]).max())    # rechter Rand gehört zum letzten Intervall
    B[u >= knots[-1], last] = 1.0
    for d in range(1, degree + 1):
        Bn = np.zeros((len(u), n_int - d))
        for i in range(n_int - d):
            den1, den2 = knots[i + d] - knots[i], knots[i + d + 1] - knots[i + 1]
            if den1 > 0:
                Bn[:, i] += (u - knots[i]) / den1 * B[:, i]
            if den2 > 0:
                Bn[:, i] += (knots[i + d + 1] - u) / den2 * B[:, i + 1]
        B = Bn
    return B


def smooth_path(points: np.ndarray, cfg: ProfileConfig, align_start: bool = False):
    """Geglättete Kurve, nach Bogenlänge abgetastet: s, xy [K, 2], theta, kappa.

    align_start: die Kurve beginnt in Fahrtrichtung (+x im Fahrzeugframe, bzw. genau
    rückwärts, wenn der Weg nach hinten geht). Für ein fahrendes Fahrzeug, das seine
    Richtung nicht sprunghaft ändern kann. Beim kubischen B-Spline zeigt die Tangente
    am Anfang in Richtung c1 - c0, also wird c1_y = c0_y erzwungen."""
    p = np.asarray(points, dtype=np.float64)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    p = p[keep]
    if len(p) < 2:
        return np.zeros(1), p[:1], np.zeros(1), np.zeros(1)
    u = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    L = u[-1]

    # Zahl der Abschnitte über die Punktzahl (nicht über round(L / knot_spacing): bei Punkten im festen
    # Abstand liegt L oft genau auf der Rundungsgrenze, dann kippt die Kurve bei kleinsten Rundungsfehlern)
    pts_per_seg = max(1, int(round(cfg.knot_spacing / np.median(np.diff(u)))))
    n_seg = max(1, int(np.ceil((len(p) - 1) / pts_per_seg)))
    knots = np.concatenate([[0.0] * 3, np.linspace(0.0, L, n_seg + 1), [L] * 3])
    B = bspline_basis(u, knots)
    n = B.shape[1]
    w = np.ones(len(p))
    w[[0, -1]] = 1e4                                         # Start und Ende bleiben (praktisch) fest
    D = np.diff(np.eye(n), 2, axis=0)
    lam = cfg.smoothing * len(p) / n                         # unabhängig von der Zahl der Abschnitte
    A = B.T @ (w[:, None] * B) + lam * D.T @ D + 1e-9 * np.eye(n)
    rhs = B.T @ (w[:, None] * p)
    cx = np.linalg.solve(A, rhs[:, 0])
    if align_start and n >= 3:
        # Starttangente exakt in x-Richtung: c1_y = c0_y, durch Elimination (c = T z)
        T = np.zeros((n, n - 1))
        T[0, 0] = T[1, 0] = 1.0
        T[np.arange(2, n), np.arange(1, n - 1)] = 1.0
        cy = T @ np.linalg.solve(T.T @ A @ T, T.T @ rhs[:, 1])
    else:
        cy = np.linalg.solve(A, rhs[:, 1])
    c = np.stack([cx, cy], -1)

    # Ableitungen analytisch (B-Spline-Ableitung = Spline niedrigeren Grades)
    d1 = 3.0 * (c[1:] - c[:-1]) / (knots[4:n + 3] - knots[1:n])[:, None]
    k1 = knots[1:-1]
    d2 = 2.0 * (d1[1:] - d1[:-1]) / (k1[3:n + 1] - k1[1:n - 1])[:, None]
    k2 = k1[1:-1]

    # fein auswerten, dann gleichmäßig nach Bogenlänge abtasten
    uf = np.linspace(0.0, L, max(200, int(L / 0.004)))
    xy = bspline_basis(uf, knots) @ c
    r1 = bspline_basis(uf, k1, 2) @ d1
    r2 = bspline_basis(uf, k2, 1) @ d2
    sf = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    thf = np.unwrap(np.arctan2(r1[:, 1], r1[:, 0]))
    speed = np.maximum(np.linalg.norm(r1, axis=1), 1e-9)
    kf = (r1[:, 0] * r2[:, 1] - r1[:, 1] * r2[:, 0]) / speed ** 3
    s = np.arange(0.0, sf[-1], cfg.ds)
    s = np.append(s, sf[-1]) if sf[-1] - s[-1] > 1e-6 else s
    out_xy = np.stack([np.interp(s, sf, xy[:, 0]), np.interp(s, sf, xy[:, 1])], -1)
    return s, out_xy, np.interp(s, sf, thf), np.interp(s, sf, kf)


# ─────────────────────────────────────────────────────────────────────────────
# Geschwindigkeitsprofil
# ─────────────────────────────────────────────────────────────────────────────
def speed_profile(s: np.ndarray, kappa: np.ndarray, cfg: ProfileConfig) -> np.ndarray:
    """Schnellstes v(s), das alle Grenzen einhält (Vorwärts- und Rückwärtsdurchlauf)."""
    k = np.abs(kappa)
    with np.errstate(divide="ignore"):
        v_lim = np.minimum.reduce([np.full_like(k, cfg.v_max),
                                   np.where(k > 1e-9, cfg.omega_max / k, np.inf),
                                   np.where(k > 1e-9, np.sqrt(cfg.a_lat_max / np.maximum(k, 1e-9)), np.inf)])
    v = v_lim.copy()
    ds = np.diff(s)
    v[0] = min(v[0], cfg.v_start)
    for i in range(len(v) - 1):                              # Beschleunigen
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * cfg.a_max * ds[i]))
    v[-1] = min(v[-1], cfg.v_end)
    for i in range(len(v) - 2, -1, -1):                      # Bremsen
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * cfg.d_max * ds[i]))
    return v


def turn_in_place(delta: float, cfg: ProfileConfig):
    """Drehung um delta auf der Stelle (Trapezprofil). Rückgabe: t, theta, omega."""
    a, wmax = cfg.alpha_max, cfg.omega_max
    d = abs(delta)
    if d < 1e-9:
        return np.zeros(1), np.zeros(1), np.zeros(1)
    if d >= wmax ** 2 / a:                                   # erreicht omega_max
        t_acc, w_peak = wmax / a, wmax
        T = d / wmax + t_acc
    else:                                                    # Dreieck
        t_acc = np.sqrt(d / a)
        w_peak, T = a * t_acc, 2 * t_acc
    t = np.append(np.arange(0.0, T, cfg.turn_dt), T)
    w = np.minimum.reduce([a * t, np.full_like(t, w_peak), a * (T - t)])
    ang = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t))])
    ang *= d / ang[-1]                                       # Rundungsfehler der Integration
    sign = np.sign(delta)
    return t, sign * ang, sign * w


def profile_path(points: np.ndarray, cfg: ProfileConfig, align_start: bool = False) -> tuple[dict, dict]:
    """Ein Weg (gültige Punkte, Fahrzeugframe) -> Profil (Arrays PROFILE_KEYS) und Kennzahlen.
    align_start: Kurve beginnt in Fahrtrichtung, kein Drehen auf der Stelle (fahrendes Fahrzeug)."""
    s, xy, th, kap = smooth_path(points, cfg, align_start)
    if len(s) < 2:
        z = np.zeros(1)
        prof = dict(t=z, s=z, x=xy[:1, 0], y=xy[:1, 1], theta=z, kappa=z, v=z, omega=z, a=z,
                    phase=np.full(1, PHASE_DRIVE))
        return prof, dict(duration=0.0, t_turn=0.0, turn_deg=0.0, max_dev=0.0, v_peak=0.0, kappa_max=0.0, length=0.0)

    v = speed_profile(s, kap, cfg)
    ds = np.diff(s)
    vm = v[1:] + v[:-1]
    dt = np.where(vm > 1e-9, 2 * ds / np.maximum(vm, 1e-9), 0.0)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    acc = np.where(dt > 0, np.diff(v) / np.maximum(dt, 1e-9), 0.0)
    acc = np.append(acc, 0.0)

    prof = dict(t=t, s=s, x=xy[:, 0], y=xy[:, 1], theta=th, kappa=kap, v=v, omega=kap * v, a=acc,
                phase=np.full(len(s), PHASE_DRIVE))

    # Erst auf der Stelle drehen, wenn der Weg stark von der Fahrzeugrichtung (theta = 0) wegzeigt
    delta = float(np.arctan2(np.sin(th[0]), np.cos(th[0])))
    t_turn = 0.0
    if not align_start and abs(delta) > np.deg2rad(cfg.turn_in_place_deg):
        tt, ang, w = turn_in_place(delta, cfg)
        t_turn = float(tt[-1])
        n = len(tt) - 1                                      # letzter Drehpunkt = erster Fahrpunkt
        turn = dict(t=tt[:n], s=np.zeros(n), x=np.full(n, xy[0, 0]), y=np.full(n, xy[0, 1]),
                    theta=ang[:n], kappa=np.zeros(n), v=np.zeros(n), omega=w[:n],
                    a=np.zeros(n), phase=np.full(n, PHASE_TURN))
        prof = {k: np.concatenate([turn[k], prof[k] + (t_turn if k == "t" else 0)]) for k in PROFILE_KEYS}
        prof["theta"][n:] = th - (th[0] - delta)             # Winkel stetig an die Drehung anschließen

    stats = dict(
        duration=float(prof["t"][-1]),
        t_turn=t_turn,
        turn_deg=float(np.degrees(abs(delta))) if t_turn > 0 else 0.0,
        max_dev=float(_dist_to_polyline(xy, np.asarray(points, dtype=np.float64)).max()),
        v_peak=float(v.max()),
        kappa_max=float(np.abs(kap).max()),
        length=float(s[-1]),
    )
    return prof, stats


# ─────────────────────────────────────────────────────────────────────────────
# Fahrendes Fahrzeug: welche Wege gehen aus der aktuellen Geschwindigkeit heraus?
# ─────────────────────────────────────────────────────────────────────────────
def start_feasible(points: np.ndarray, cfg: ProfileConfig, v0: float, max_dev: float = 0.1) -> tuple[bool, str, float]:
    """Kann ein Fahrzeug, das mit v0 in +x-Richtung fährt, diesem Weg folgen?

    Die Kurve muss in Fahrtrichtung beginnen (keine Richtungssprünge), darf dabei höchstens
    max_dev vom Weg abweichen und muss mit den Grenzen (Kurven, Bremsen bis v = 0 am Ende)
    aus v0 heraus fahrbar sein. Wer umdrehen will, muss erst anhalten.
    Rückgabe: (ok, Grund, v_erlaubt) — v_erlaubt = höchste Startgeschwindigkeit, mit der der Weg
    fahrbar wäre (0, wenn nur aus dem Stand)."""
    p = np.asarray(points, dtype=np.float64)
    s, xy, th, kap = smooth_path(p, cfg, align_start=True)
    if len(s) < 2:
        return False, "zu kurz", 0.0
    if np.cos(th[0]) < 0:
        return False, "gegen die Fahrtrichtung", 0.0
    if _dist_to_polyline(xy, p).max() > max_dev:
        return False, "Richtungswechsel zu scharf", 0.0
    v_allow = float(speed_profile(s, kap, replace(cfg, v_start=np.inf, v_end=0.0))[0])
    if v_allow < v0 - 0.02:
        return False, "zu schnell für diesen Weg", v_allow
    return True, "ok", v_allow


def drive_along(points: np.ndarray, cfg: ProfileConfig, v0: float, s_query: float, moving: bool):
    """Fahrzeug fährt den geglätteten Weg mit seinem Profil ab (Start mit v0).
    Rückgabe am Bogenlängenpunkt s_query (Fahrzeugframe): x, y, theta, v, omega, und die Fahrkurve
    (s, x, y, theta, v) für spätere Abfragen, z. B. den Bremspunkt."""
    prof, _ = profile_path(points, replace(cfg, v_start=v0), align_start=moving)
    drive = prof["phase"] == PHASE_DRIVE
    curve = {k: prof[k][drive] for k in ("s", "x", "y", "theta", "v", "omega")}
    return state_at(curve, s_query), curve


def state_at(curve: dict, s_query: float):
    """x, y, theta, v, omega auf der Fahrkurve an der Bogenlänge s_query (geklemmt)."""
    sq = float(np.clip(s_query, curve["s"][0], curve["s"][-1]))
    return tuple(float(np.interp(sq, curve["s"], curve[k])) for k in ("x", "y", "theta", "v", "omega"))


# ─────────────────────────────────────────────────────────────────────────────
# Ganzer Datensatz, Speichern, Laden
# ─────────────────────────────────────────────────────────────────────────────
STAT_KEYS = ("duration", "t_turn", "turn_deg", "max_dev", "v_peak", "kappa_max", "length")


def process_dataset(data: dict, cfg: ProfileConfig, on_progress=None) -> dict:
    """Alle Samples glätten und profilieren. on_progress(i, n) optional."""
    parts = {k: [] for k in PROFILE_KEYS}
    stats = {k: [] for k in STAT_KEYS}
    offsets = [0]
    M = len(data["weight"])
    v0 = data.get("v0") if cfg.use_dataset_v0 else None
    for i in range(M):
        if v0 is not None:
            vi = float(v0[i])
            prof, st = profile_path(data["traj"][i][data["mask"][i]], replace(cfg, v_start=vi), align_start=vi > 0.05)
        else:
            prof, st = profile_path(data["traj"][i][data["mask"][i]], cfg)
        for k in PROFILE_KEYS:
            parts[k].append(prof[k])
        for k in STAT_KEYS:
            stats[k].append(st[k])
        offsets.append(offsets[-1] + len(prof["t"]))
        if on_progress is not None and (i % 50 == 0 or i == M - 1):
            on_progress(i + 1, M)
    out = {k: np.concatenate(v).astype(np.float32) for k, v in parts.items()}
    out["phase"] = out["phase"].astype(np.int8)
    out["offsets"] = np.array(offsets, dtype=np.int64)
    out.update({f"stat_{k}": np.array(v, dtype=np.float32) for k, v in stats.items()})
    return out


def sample_profile(prof: dict, i: int) -> dict:
    """Profil von Sample i aus den aneinandergehängten Arrays."""
    a, b = prof["offsets"][i], prof["offsets"][i + 1]
    return {k: prof[k][a:b] for k in PROFILE_KEYS}


def save_profiles(path: str, prof: dict, cfg: ProfileConfig, source: str) -> None:
    meta = {"format_version": FORMAT_VERSION, "source_dataset": os.path.basename(source),
            "config": asdict(cfg), "frame": "Fahrzeugframe der Pose (wie traj im Datensatz)",
            "keys": list(PROFILE_KEYS), "phase": {"0": "Drehen auf der Stelle", "1": "Fahren"}}
    np.savez_compressed(path, **prof, meta=np.array(json.dumps(meta)))


def load_profiles(path: str) -> dict:
    with np.load(path, allow_pickle=False) as f:
        out = {k: f[k] for k in f.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out
