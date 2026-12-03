"""
Compare_Lidar_Real.py — simulierten LiDAR mit echten Aufnahmen vergleichen.

Berechnet dieselben Kennzahlen für echte Scans (data/<aufnahme>/scans.npz) und für
simulierte Scans aus zufälligen Szenen und zeigt sie nebeneinander, dazu ein Bild
mit Beispielscans. So lässt sich prüfen, ob die Parameter in Sensors/Lidar.py passen.

    cd src/Training_Set_Generation
    python Compare_Lidar_Real.py                         # data/ im Repo-Root, 300 Sim-Scans
    python Compare_Lidar_Real.py --n-sim 1000 --png vergleich.png

Die Kennzahlen hängen teils von der Umgebung ab (Raumgröße, Anzahl Kanten).
Gut vergleichbar sind: Rauschen, Länge der Flächenausfälle, Kantenbreite,
Anteil Kanten mit Ausfall, Ausfall-Startrate je Abstand, verdeckte Strahlen.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from Car_Model import VehicleState
from Generate_Testset import HERE
from Scenes import SCENES
from Sensors import Lidar

REAL_SETS = ("lidar_processed_driving", "lidar_processed_short")
EDGE = 0.3          # Tiefensprung (m), ab dem eine Kante zählt
RANGE_BINS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 7)]


# ─────────────────────────────────────────────────────────────────────────────
# Daten
# ─────────────────────────────────────────────────────────────────────────────
def load_real(data_dir: str) -> np.ndarray:
    scans = []
    for name in REAL_SETS:
        d = np.load(os.path.join(data_dir, name, "scans.npz"))
        scans.append(d["ranges"].astype(np.float64))
    return np.concatenate(scans)


def simulate(n: int, seed: int = 0, **lidar_params) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gen = SCENES["random_boxes_random_start"](require_blocking=False)
    lidar = Lidar(**lidar_params)
    out = []
    while len(out) < n:
        scene = gen.sample(rng)
        if scene is None:
            continue
        for _ in range(10):
            xmin, xmax, ymin, ymax = scene.bounds
            p = rng.uniform([xmin + .4, ymin + .4], [xmax - .4, ymax - .4])
            if scene.clearance(p) < 0.4:
                continue
            state = VehicleState.standing([p[0], p[1], rng.uniform(-np.pi, np.pi)])
            out.append(lidar.observe(scene, state, rng).astype(np.float64))
    return np.array(out[:n])


# ─────────────────────────────────────────────────────────────────────────────
# Kennzahlen
# ─────────────────────────────────────────────────────────────────────────────
def stats(R: np.ndarray) -> dict:
    S, N = R.shape
    dth = 2 * np.pi / N
    inf = ~np.isfinite(R)
    fixed = inf.mean(0) > 0.6                         # fast immer aus = verdeckt
    Rf = np.where(inf, np.nan, R)
    s = {"Scans": S, "Strahlen": N, "verdeckte Strahlen (>60 % inf)": int(fixed.sum()),
         "inf-Anteil außerhalb verdeckt": inf[:, ~fixed].mean()}

    edge_len, edge_w, surf_len, surf_r = [], [], [], []
    for row in R:
        f = np.isfinite(row)
        i = 1
        while i < N - 1:
            if f[i] or not f[i - 1]:
                i += 1
                continue
            j = i
            while j < N and not f[j]:
                j += 1
            if j < N and not fixed[i:j].any():
                a, b = row[i - 1], row[j]
                if abs(a - b) > EDGE:
                    edge_len.append(j - i); edge_w.append((j - i) * dth * min(a, b))
                else:
                    surf_len.append(j - i); surf_r.append((a + b) / 2)
            i = j
    surf_len, surf_r, edge_w = map(np.asarray, (surf_len, surf_r, edge_w))
    direct = (np.abs(np.diff(Rf, axis=1)) > EDGE).sum()
    s["Kantenausfälle pro Scan"] = len(edge_len) / S
    s["Anteil Kanten mit Ausfall"] = len(edge_len) / max(len(edge_len) + direct, 1)
    s["Kantenausfall Breite Median (cm)"] = 100 * np.median(edge_w) if len(edge_w) else np.nan
    s["Flächenausfälle pro Scan"] = len(surf_len) / S
    for k in (1, 2, 3):
        s[f"Flächenausfall Länge = {k}"] = (surf_len == k).mean() if len(surf_len) else np.nan

    valid = np.isfinite(Rf) & ~fixed
    for a, b in RANGE_BINS:
        m = valid & (Rf >= a) & (Rf < b)
        k = ((surf_r >= a) & (surf_r < b)).sum()
        s[f"Ausfall-Start je Strahl r in [{a},{b}) m"] = k / m.sum() if m.sum() else np.nan

    # Rauschen: Streuung um eine Gerade über 7 Strahlen derselben Fläche
    th = np.arange(N) * dth
    res, rr = [], []
    np.seterr(invalid="ignore")
    for row in R[:: max(1, S // 300)]:
        x, y = row * np.cos(th), row * np.sin(th)
        for i in range(0, N - 7, 7):
            seg = row[i:i + 7]
            if not np.isfinite(seg).all() or np.ptp(seg) > 0.15:
                continue
            P = np.c_[x[i:i + 7], y[i:i + 7]]
            res.append(np.linalg.svd(P - P.mean(0), compute_uv=False)[1] / np.sqrt(7))
            rr.append(seg.mean())
    res, rr = np.asarray(res), np.asarray(rr)
    for a, b in RANGE_BINS:
        m = (rr >= a) & (rr < b)
        s[f"Rauschen r in [{a},{b}) m (mm)"] = 1000 * np.median(res[m]) if m.sum() > 20 else np.nan
    return s


def print_table(real: dict, sim: dict) -> None:
    print(f"\n{'Kennzahl':42s} {'echt':>10s} {'simuliert':>10s}")
    print("-" * 64)
    for k in real:
        fmt = lambda v: f"{v:10.4f}" if isinstance(v, float) else f"{v:10d}"
        print(f"{k:42s} {fmt(real[k])} {fmt(sim[k])}")


def plot_examples(real: np.ndarray, sim: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = real.shape[1]
    th = np.arange(N) * 2 * np.pi / N
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    rng = np.random.default_rng(1)
    for row, (R, label) in zip(axs, [(real, "echt"), (sim, "simuliert")]):
        for ax, k in zip(row, rng.choice(len(R), 3, replace=False)):
            r = R[k]
            ok = np.isfinite(r)
            for a in th[~ok][::2]:
                ax.plot([0, 5 * np.cos(a)], [0, 5 * np.sin(a)], color="#ffb0b0", lw=0.3, zorder=0)
            ax.scatter(r[ok] * np.cos(th[ok]), r[ok] * np.sin(th[ok]), s=2, c="k")
            ax.arrow(0, 0, 0.5, 0, width=0.03, color="tab:blue")
            ax.set_aspect("equal"); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.grid(alpha=.3)
            ax.set_title(f"{label}, Scan {k}, inf = {np.mean(~ok):.0%}")
    fig.suptitle("Schwarz = Messung, rot = kein Echo, blau = vorne (Strahl 0)")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    print(f"\nBild gespeichert: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=os.path.join(HERE, "..", "..", "data"), help="Ordner mit den Aufnahmen")
    parser.add_argument("--n-sim", type=int, default=300, help="Anzahl simulierter Scans")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--png", default=None, help="Beispielscans als Bild speichern")
    args = parser.parse_args()

    real = load_real(args.data)
    sim = simulate(args.n_sim, args.seed)
    print_table(stats(real[::2]), stats(sim))
    if args.png:
        plot_examples(real, sim, args.png)
