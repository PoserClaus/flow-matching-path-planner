"""Zeigt, wie die Startverteilungen x0 aussehen (line, bend, gaussian).

Das Skript ruft die echten Funktionen aus fm/source.py auf (training_source bzw.
candidate_sources) und zeichnet die Ergebnisse in eine echte Welt aus deinem
Datensatz: Hindernisse, Ziel, das Auto und der Experten-Pfad (gruen), den das
Modell am Ende erzeugen soll. Alles relativ zum Auto, y zeigt nach unten (wie auf
dem Bildschirm).

Beispiele (aus src/ starten):
  python plot_sources.py                          # zufaellige Welt, Auto am Start
  python plot_sources.py --episode 12 --s0 150    # Welt 12, Auto 150 px auf dem Pfad
  python plot_sources.py --mode candidates        # so wie bei der Generierung (7 Kandidaten)
  python plot_sources.py --kinds line gaussian --samples 10
  python plot_sources.py --set source.gaussian_std=0.3 --set source.jitter_std=0.05
  python plot_sources.py --run gaussian           # Einstellungen eines trainierten Runs
  python plot_sources.py --same-scale --show      # gleicher Massstab, Fenster oeffnen

--mode training    x0 so, wie es beim Training pro Sample gezogen wird (zufaellig)
--mode candidates  x0 so, wie es bei der Generierung benutzt wird (bend: Biegungen
                   gleichmaessig von -cand_bend_max_px bis +cand_bend_max_px)
"""

import os

# Windows + Anaconda: torch and numpy/matplotlib can each load their own copy of
# the OpenMP runtime (libiomp5md.dll), which aborts with "OMP: Error #15".
# Intel's documented workaround, harmless for a plotting script. It must be set
# before numpy and torch are imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import torch

from fm import runs
from fm.data import build_condition, crop_path, load_episodes
from fm.settings import SOURCE_KINDS, Settings
from fm.source import candidate_sources, training_source

TITLES = {
    "line": "Gerade + Jitter  (kind=line)",
    "bend": "Gerade + Bend + Jitter  (kind=bend)",
    "gaussian": "Gauß-Rauschen  (kind=gaussian)",
}
COLORS = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf"]


def sample_x0(kind, mode, goal_rel, rep, settings, n):
  """n start trajectories from fm/source.py, in px relative to the car: [n, N, 2]."""
  src = dataclasses.replace(settings.source, kind=kind)
  g = torch.from_numpy(goal_rel).unsqueeze(0).repeat(n, 1)
  x0 = training_source(g, rep, src) if mode == "training" else candidate_sources(g, rep, src)
  x0 = x0.detach().cpu().numpy().reshape(n, rep.n_points, 2)
  return x0 * rep.coord_scale


def mean_step(paths):
  """Mean distance between neighbouring points of a path, averaged over paths."""
  return float(np.hypot(*np.diff(paths, axis=1).transpose(2, 0, 1)).mean())


def parse_args():
  p = argparse.ArgumentParser(description="Plot the source distributions x0.")
  p.add_argument("--kinds", nargs="+", default=["line", "bend", "gaussian"],
                 choices=SOURCE_KINDS, help="which sources to show (one panel each)")
  p.add_argument("--mode", choices=["training", "candidates"], default="training")
  p.add_argument("--samples", type=int, default=6, help="start trajectories per panel")
  p.add_argument("--episode", type=int, default=None, help="world index in the dataset")
  p.add_argument("--s0", type=float, default=0.0,
                 help="position of the car on the expert path (px along the path)")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--run", default=None, help="use the settings of this run (runs/<name>)")
  p.add_argument("--set", action="append", default=[], dest="overrides",
                 metavar="group.key=value", help="override a setting, can be repeated")
  p.add_argument("--same-scale", action="store_true",
                 help="same axis range in all panels (shows how big gaussian is)")
  p.add_argument("--out", default=None, help="PNG path (default: ../screenshots/sources.png)")
  p.add_argument("--show", action="store_true", help="open a window")
  return p.parse_args()


def main():
  args = parse_args()

  import matplotlib
  if not args.show:
    matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.patches import Rectangle

  settings = (
      Settings.load(runs.run_dir(args.run) / runs.SETTINGS_FILE)
      if args.run else Settings()
  )
  settings.override(args.overrides)
  rep = settings.representation
  torch.manual_seed(args.seed)

  # --- a real world and the expert path the model should reproduce ---
  episodes = load_episodes(runs.DATASET_PATH)
  idx = args.episode if args.episode is not None else int(
      np.random.default_rng(args.seed).integers(len(episodes)))
  ep = episodes[idx]
  s0 = min(args.s0, float(ep["cum"][-1]))
  expert = crop_path(ep, s0, rep)  # [N, 2] in world px
  agent = expert[0]
  goal_rel, _ = build_condition(agent, ep["goal"], ep["obs"], rep)
  expert_rel = expert - agent
  obstacles = [(x - agent[0], y - agent[1], w, h) for x, y, w, h in ep["obs"]]
  goal_px = goal_rel * rep.coord_scale
  print(f"world {idx}, car at {s0:.0f} px on the path, goal {np.linalg.norm(goal_px):.0f} px away, "
        f"{len(obstacles)} obstacles | mode: {args.mode}")

  # --- sample x0 for every kind with the real functions ---
  panels = []
  for kind in args.kinds:
    paths = sample_x0(kind, args.mode, goal_rel, rep, settings, args.samples)
    stat = mean_step(sample_x0(kind, args.mode, goal_rel, rep, settings, 200))
    panels.append((kind, paths, stat))
    print(f"  {kind:9s} mean distance between neighbouring points: {stat:7.1f} px")
  expert_step = mean_step(expert_rel[None])
  print(f"  expert    mean distance between neighbouring points: {expert_step:7.1f} px")

  def extent(paths):
    pts = np.concatenate([paths.reshape(-1, 2), expert_rel, [[0.0, 0.0]]])
    lo, hi = pts.min(0), pts.max(0)
    # also show obstacles that are close to the paths (they explain the expert path)
    near = 100.0
    corners = []
    for x, y, w, h in obstacles:
      if x < hi[0] + near and x + w > lo[0] - near and y < hi[1] + near and y + h > lo[1] - near:
        corners += [[x, y], [x + w, y + h]]
    if corners:
      lo, hi = np.minimum(lo, np.min(corners, 0)), np.maximum(hi, np.max(corners, 0))
    span = np.maximum(hi - lo, 50.0)
    return lo - 0.08 * span, hi + 0.08 * span

  extents = [extent(p) for _, p, _ in panels]
  if args.same_scale:
    lo = np.min([e[0] for e in extents], axis=0)
    hi = np.max([e[1] for e in extents], axis=0)
    extents = [(lo, hi)] * len(panels)

  fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 6.6), squeeze=False)
  for ax, (kind, paths, stat), (lo, hi) in zip(axes[0], panels, extents):
    for x, y, w, h in obstacles:
      ax.add_patch(Rectangle((x, y), w, h, color="#555555", zorder=1))
    ax.plot(*goal_px, "o", color="#2ecc71", ms=14, zorder=2)
    ax.plot(*expert_rel.T, "-", color="#2a9d4a", lw=3, zorder=3, label="Ziel x1 (Experten-Pfad)")
    for i, path in enumerate(paths):
      ax.plot(*path.T, "-o", color=COLORS[i % len(COLORS)], lw=0.9, ms=2.5, alpha=0.8,
              zorder=4, label="x0 (Startkurve)" if i == 0 else None)
      ax.plot(*path[0], "s", color=COLORS[i % len(COLORS)], ms=6, zorder=4)
    ax.plot(0, 0, "o", color="#d62728", ms=9, zorder=5, label="Auto")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])  # y down like on the screen
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_xlabel("x relativ zum Auto (px)")
    ax.set_ylabel("y relativ zum Auto (px)")
    ax.set_title(f"{TITLES[kind]}\nØ Abstand benachbarter Punkte: {stat:.0f} px "
                 f"(Ziel: {expert_step:.0f} px)", fontsize=10)
    ax.legend(loc="best", fontsize=8)
  fig.suptitle(f"Startverteilungen x0 ({args.mode}) – Welt {idx}, Quadrate = erster Punkt",
               fontsize=11)
  fig.tight_layout(rect=(0, 0, 1, 0.95))

  out = Path(args.out) if args.out else Path(__file__).resolve().parent.parent / "screenshots" / "sources.png"
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out, dpi=140)
  print(f"saved: {out}")
  if args.show:
    plt.show()


if __name__ == "__main__":
  main()