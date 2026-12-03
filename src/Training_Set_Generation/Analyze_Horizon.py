"""
Analyze_Horizon.py — wie lang darf ein Expertenweg sein, damit er zum Start-Scan passt?

Für viele zufällige Start/Ziel-Paare wird zweimal geplant:
    voll   A* kennt die ganze Szene (bisheriger Experte)
    Scan   A* kennt nur die Trefferpunkte des Start-Scans, Unbekanntes gilt als frei

Gemessen wird pro Weg des vollen Experten:
    Informationshorizont  ab welcher Bogenlänge er von JEDEM Scan-Weg um mehr als
                          --tol abweicht. Bis dahin lässt er sich allein aus dem
                          Scan erklären, danach braucht er Wissen, das das Netz nicht hat.
    Sichtgrenze           ab welcher Bogenlänge der Fahrzeugkreis den gesehenen
                          Freiraum verlässt.

Ausgabe: Verteilungen und für verschiedene Horizonte H der Anteil der Wege, die
bis min(H, Weglänge) erklärbar bzw. sichtbar sind.

    cd src/Training_Set_Generation
    python Analyze_Horizon.py                       # 60 Paare aus configs/default.json
    python Analyze_Horizon.py --pairs 200 --png horizont.png
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from Generate_Testset import HERE, build, sample_pair
from Scenes.Observed_Scene import ObservedScene
from Trajectory_Horizon import divergence, visibility_cut


def analyze(config: dict, n_pairs: int, tol: float, seed: int):
    car, scene_gen, solver, sensors = build(config)
    lidar = next(s for s in sensors if s.name == "lidar")
    rng = np.random.default_rng(seed)
    pc = config["pairs"]
    rows = []          # pro Weg des vollen Experten: Länge, Gewicht, Informationshorizont, Sichtgrenze
    n_done = 0
    while n_done < n_pairs:
        scene = scene_gen.sample(rng)
        if scene is None:
            continue
        for _ in range(pc["per_scene"]):
            pair = sample_pair(scene, rng, pc["min_dist"], pc["min_clearance"])
            if pair is None:
                continue
            start, goal = pair
            full = solver.solve(scene, start, goal)
            observed = ObservedScene.from_lidar(scene, lidar, start)
            scan = solver.solve(observed, start, goal)
            if not full or not scan:
                continue
            for f in full:
                s_div = max(divergence(f.waypoints, o.waypoints, tol) for o in scan)
                s_vis = visibility_cut(f.waypoints, observed, car.radius)
                rows.append((f.length, f.weight, s_div, s_vis))
            n_done += 1
            print(f"\r  {n_done}/{n_pairs} Paare", end="", flush=True)
            if n_done >= n_pairs:
                break
    print()
    return np.array(rows)


def report(rows: np.ndarray, tol: float) -> None:
    L, w, div, vis = rows.T
    q = [10, 25, 50, 75, 90]
    print(f"\n{len(rows)} Wege des vollen Experten, Abweichungstoleranz {tol} m\n")
    print(f"{'Perzentil':24s}" + "".join(f"{p:>7d} %" for p in q))
    for name, v in [("Weglänge (m)", L), ("Informationshorizont (m)", div), ("Sichtgrenze (m)", vis)]:
        print(f"{name:24s}" + "".join(f"{x:9.2f}" for x in np.percentile(v, q)))
    print(f"\nKomplett aus dem Scan erklärbar: {np.mean(div >= L - 1e-6):.0%} der Wege, "
          f"komplett sichtbar: {np.mean(vis >= L - 1e-6):.0%}")

    print(f"\n{'H (m)':>6s} {'erklärbar bis H':>16s} {'sichtbar bis H':>15s} {'beides':>8s} {'Ziel vor H':>11s}")
    for H in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        need = np.minimum(H, L) - 1e-6
        ok_div, ok_vis = div >= need, vis >= need
        print(f"{H:6.1f} {np.mean(ok_div):16.0%} {np.mean(ok_vis):15.0%} "
              f"{np.mean(ok_div & ok_vis):8.0%} {np.mean(L <= H):11.0%}")
    print("\nGewichtet nach Wegegewicht (wichtige Wege zählen mehr):")
    for H in [1.0, 2.0, 3.0]:
        need = np.minimum(H, L) - 1e-6
        print(f"  H = {H:.1f} m: erklärbar {np.average(div >= need, weights=w):.0%}")


def plot(rows: np.ndarray, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    L, w, div, vis = rows.T
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.linspace(0, max(L.max(), 1), 40)
    axs[0].hist(L, bins, alpha=.4, label="Weglänge")
    axs[0].hist(div, bins, alpha=.6, label="Informationshorizont")
    axs[0].hist(vis, bins, alpha=.6, label="Sichtgrenze")
    axs[0].set_xlabel("Bogenlänge (m)"); axs[0].set_ylabel("Anzahl Wege"); axs[0].legend()
    axs[0].set_title("Wie weit passt der volle Expertenweg zum Start-Scan?")
    H = np.linspace(0.1, 6, 60)
    for v, lab in [(div, "erklärbar"), (vis, "sichtbar"), (np.minimum(div, vis), "beides")]:
        axs[1].plot(H, [np.mean(v >= np.minimum(h, L) - 1e-6) for h in H], label=lab)
    axs[1].set_xlabel("Horizont H (m)"); axs[1].set_ylabel("Anteil Wege, die bis min(H, Länge) passen")
    axs[1].grid(alpha=.3); axs[1].legend(); axs[1].set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    print(f"\nBild gespeichert: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=os.path.join(HERE, "configs", "default.json"))
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--tol", type=float, default=0.2, help="Abweichung in m, ab der zwei Wege verschieden sind")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--png", default=None)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)
    rows = analyze(cfg, args.pairs, args.tol, args.seed)
    report(rows, args.tol)
    if args.png:
        plot(rows, args.png)
