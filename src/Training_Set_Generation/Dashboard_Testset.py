"""
Dashboard_Testset.py — Überblick über einen erzeugten Datensatz in einem Fenster.

    links         Config, mit der der Datensatz erzeugt wurde
    Mitte oben    Inhalt: Anzahl Szenen/Paare/Samples, jedes Array mit Form und erstem Wert
    Mitte unten   Wie viele verschiedene Wege der Solver pro Paar gefunden hat
    rechts        Beispiel-Trajektorien aus verschiedenen Szenen

Bedienung (rechts):
    Klick auf ein Bild          nächste Pose dieser Szene (Rechtsklick: vorherige)
    Knöpfe "Szenen"             die vorherigen / nächsten Szenen
    Knopf "Zufällig"            zufällige Szenen und Posen

Mit Rechteckprüfung erzeugte Datensätze zeigen die Fahrzeugkontur: grün am Start, grau alle
0,5 m auf dem Weg und an dessen Ende. Gestrichelt = Kontur mit Puffer.

Aufruf (aus dem Ordner Training_Set_Generation):
    python Dashboard_Testset.py                              # neuester Datensatz in Test_Sets/
    python Dashboard_Testset.py Test_Sets/2026-11-17_14-32-05.npz
    python Dashboard_Testset.py --save dashboard.png
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from Car_Model import vehicle_to_world
from Dataset_Format import load_dataset, newest_dataset
from fahrzeug import Fahrzeug, posen_entlang
from Scenes import Scene
from Scenes.Plot_Scene import COLOR_START, draw_footprint, plot_scene
from Solvers import Solution


def config_text(data: dict) -> str:
    return json.dumps(data["meta"]["config"], indent=2)


def data_text(data: dict) -> str:
    meta = data["meta"]
    n_pairs = len(np.unique(data["pair_id"]))
    lines = [
        f"Szenen:  {len(data['scenes'])}",
        f"Paare:   {n_pairs}   (ohne Lösung: {meta['n_pairs_failed']})",
        f"Samples: {len(data['weight'])}   (1 Sample = 1 Weg)",
        "",
        "Arrays (Form · erstes Sample):",
    ]
    for key, v in data.items():
        if not isinstance(v, np.ndarray):
            continue
        first = np.round(v[0].reshape(-1)[:3].astype(float), 2).tolist()
        more = " …" if v[0].size > 3 else ""
        lines.append(f"  {key:10s} {str(v.shape):14s} {first}{more}")
    return "\n".join(lines)


def plot_example(ax, data: dict, pair: int, info: str = ""):
    """Ein Start/Ziel-Paar mit allen Wegen in der Weltansicht."""
    idx = np.flatnonzero(data["pair_id"] == pair)
    i0 = idx[0]
    scene = Scene.from_dict(data["scenes"][data["scene_id"][i0]])
    start = data["start"][i0].astype(float)
    scene.start, scene.goal = start, data["goal"][i0].astype(float)
    sols = [Solution(vehicle_to_world(data["traj"][i][data["mask"][i]], start), float(data["length"][i]),
                     float(data["weight"][i])) for i in idx]
    fz = data["meta"].get("fahrzeug")                      # None: Datensatz nur mit Kreis geprüft
    plot_scene(ax, scene, solutions=sols, robot_radius=None if fz else data["meta"]["car"]["radius"],
               title=f"Szene {data['scene_id'][i0]}{info} · {len(idx)} {'Weg' if len(idx) == 1 else 'Wege'}")
    if fz:
        fz = Fahrzeug(**fz)
        for sol in sols:
            poses = posen_entlang(sol.waypoints)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))])
            marks = np.arange(0.5, s[-1] - 0.25, 0.5)
            for k in [*np.searchsorted(s, marks), len(poses) - 1]:
                draw_footprint(ax, poses[k], fz, "#37474f", alpha=0.6)
        draw_footprint(ax, start, fz, COLOR_START)


class ExampleBrowser:
    """Beispielbilder, die sich per Klick und Knopf wechseln lassen."""

    def __init__(self, fig, axes, data: dict):
        self.fig, self.axes, self.data = fig, axes, data
        pairs, first = np.unique(data["pair_id"], return_index=True)
        pair_scene = data["scene_id"][first]
        self.scenes = np.unique(pair_scene)
        self.pairs_of = {s: pairs[pair_scene == s] for s in self.scenes}
        self.rng = np.random.default_rng()
        self.page = 0
        self.shown = []                                     # pro Bild: [Szene, Nummer der Pose]
        self.show_page(0)

    def add_controls(self):
        """Knöpfe und Mausklicks einschalten (nur im Fenster, nicht beim Speichern als Bild)."""
        self.buttons = []                                   # Referenz halten, sonst reagieren sie nicht
        for x, w, label, action in ((0.50, 0.09, "< Szenen", lambda _: self.show_page(-1)),
                                    (0.60, 0.09, "Szenen >", lambda _: self.show_page(1)),
                                    (0.70, 0.09, "Zufällig", lambda _: self.show_random())):
            b = Button(self.fig.add_axes([x, 0.015, w, 0.035]), label)
            b.on_clicked(action)
            self.buttons.append(b)
        self.fig.text(0.80, 0.032, "Klick auf ein Bild: nächste Pose\nRechtsklick: vorherige Pose",
                      fontsize=8, va="center")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

    def show_page(self, step: int):
        n = len(self.axes)
        n_pages = -(-len(self.scenes) // n)
        self.page = (self.page + step) % n_pages
        self.shown = [[s, 0] for s in self.scenes[self.page * n:(self.page + 1) * n]]
        self.draw()

    def show_random(self):
        chosen = self.rng.choice(self.scenes, min(len(self.axes), len(self.scenes)), replace=False)
        self.shown = [[s, int(self.rng.integers(len(self.pairs_of[s])))] for s in chosen]
        self.draw()

    def on_click(self, event):
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and toolbar.mode:            # Zoom oder Verschieben ist aktiv
            return
        step = {1: 1, 3: -1}.get(event.button)
        if step is None or event.inaxes not in self.axes:
            return
        k = self.axes.index(event.inaxes)
        if k < len(self.shown):
            scene, pose = self.shown[k]
            self.shown[k][1] = (pose + step) % len(self.pairs_of[scene])
            self.draw(only=k)

    def draw(self, only: int | None = None):
        for k, ax in enumerate(self.axes):
            if only is not None and k != only:
                continue
            ax.clear()
            ax.set_visible(k < len(self.shown))
            if k < len(self.shown):
                scene, pose = self.shown[k]
                pairs = self.pairs_of[scene]
                plot_example(ax, self.data, int(pairs[pose]), f" · Pose {pose + 1}/{len(pairs)}")
        self.fig.canvas.draw_idle()


def dashboard(data: dict, title: str, n_examples: int = 4, interactive: bool = False):
    fig = plt.figure(figsize=(18, 9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.3, 1.5, 1.5])

    # Config
    ax = fig.add_subplot(gs[:, 0])
    ax.axis("off")
    ax.set_title("Config", loc="left", fontweight="bold")
    ax.text(0, 1, config_text(data), va="top", family="monospace", fontsize=7, transform=ax.transAxes,
            in_layout=False)    # lange Zeilen sollen die Bilder nicht verkleinern

    # Inhalt
    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_title("Inhalt", loc="left", fontweight="bold")
    ax.text(0, 1, data_text(data), va="top", family="monospace", fontsize=7.5, transform=ax.transAxes)

    # Wege pro Paar
    ax = fig.add_subplot(gs[1, 1])
    _, paths_per_pair = np.unique(data["pair_id"], return_counts=True)
    values, counts = np.unique(paths_per_pair, return_counts=True)
    ax.bar(values, counts, color="#1f77b4")
    ax.set_xticks(values)
    ax.set_xlabel("verschiedene Wege pro Paar")
    ax.set_ylabel("Anzahl Paare")
    ax.set_title("Wege pro Paar", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Beispiele aus verschiedenen Szenen
    axes = [fig.add_subplot(gs[k // 2, 2 + k % 2]) for k in range(n_examples)]
    browser = ExampleBrowser(fig, axes, data)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.06 if interactive else 0, 1, 1))
    if interactive:
        browser.add_controls()
        fig.example_browser = browser                       # Referenz halten, solange das Fenster lebt
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dashboard für einen Datensatz.")
    parser.add_argument("path", nargs="?", help="Datensatz (Default: neuester in Test_Sets/)")
    parser.add_argument("--save", help="Als Bild speichern statt Fenster öffnen")
    args = parser.parse_args()

    path = args.path or newest_dataset()
    data = load_dataset(path)
    meta = data["meta"]
    fig = dashboard(data, f"{path}   ·   erzeugt {meta.get('created', '?')} mit {meta.get('config_file', '?')}",
                    interactive=not args.save)
    if args.save:
        fig.savefig(args.save, dpi=110, bbox_inches="tight")
        print(f"Gespeichert: {args.save}")
    else:
        plt.show()
