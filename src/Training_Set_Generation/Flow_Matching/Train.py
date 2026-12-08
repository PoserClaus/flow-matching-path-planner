"""
Train.py — Flow Matching trainieren, Wege ziehen, bewerten.

Ein Trainingsschritt (train_step):
    1. Batch: Wege x1 [B, 40] und Bedingungen (LiDAR, Ziel, v0)
    2. Start x0 = Rauschen ~ N(0, sigma^2), bei source="line" um eine Gerade nach vorne   [B, 40]
    3. Zeit t ~ gleichverteilt [0, 1]   [B]
    4. Mischen: x_t = (1 - t) x0 + t x1
    5. Netz: v = v_theta(x_t, t, c)
    6. Loss = | v - (x1 - x0) |^2       (optional nur gültige Punkte)
    7. Rückpropagation, Optimizer-Schritt

Ziehen (sample): x = Rauschen, dann ode_steps Euler-Schritte x += dt * v_theta(x, t, c).

Bewertung (evaluate) auf Validierungs-Posen, je K gezogene Wege:
    min_ade     m, mittlerer Punktabstand des besten gezogenen Wegs zum nächsten Expertenweg
    coverage    Anteil der Expertenwege (nach Gewicht), die ein gezogener Weg bis auf 0,2 m trifft
    collision   Anteil gezogener Wege, die ein Hindernis berühren (Kreis r = Fahrzeugradius)

Gespeichert wird unter Flow_Matching/Runs/<Zeit>/: config.json, history.json, model.pt

    cd src/Training_Set_Generation
    python -m Flow_Matching.Train Test_Sets/<datensatz>.npz --epochs 300
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from Car_Model import vehicle_to_world
from Scenes.Base_Scene import Scene
from Solvers.Base_Solver import resample_polyline

from .Config import TrainConfig
from .Data import TrainingData
from .Model import build_model, count_parameters

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Runs")
COVER_TOL = 0.2          # m, ein Expertenweg gilt als getroffen, wenn ein gezogener Weg im Mittel so nah ist


def pick_device(cfg: TrainConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


# ─────────────────────────────────────────────────────────────────────────────
# Loss und Ziehen
# ─────────────────────────────────────────────────────────────────────────────
def source_sample(cfg: TrainConfig, B: int, device, generator=None) -> torch.Tensor:
    """Startpunkte x0 [B, 40] (skaliert). "noise": reines Rauschen. "line": die 20 Punkte einer Geraden
    nach vorne (Abstand line_spacing) plus Rauschen; das Netz lernt dann nur noch, wie weit jeder Punkt
    von der Geraden weg muss, nicht mehr, wo welcher Punkt hingehört."""
    x = torch.randn((B, 40), device=device, generator=generator) * cfg.source_sigma
    if cfg.source == "line":
        k = torch.arange(1, 21, device=device, dtype=x.dtype)
        line = torch.stack([k * cfg.line_spacing / cfg.traj_scale, torch.zeros_like(k)], -1).reshape(-1)
        x = x + line
    elif cfg.source != "noise":
        raise ValueError(f"source unbekannt: {cfg.source}")
    return x


def flow_matching_loss(model, x1, lidar, cond, mask=None, generator=None):
    """Ein Flow-Matching-Loss auf einem Batch (Schritte 2 bis 6 oben)."""
    B = x1.shape[0]
    x0 = source_sample(model.cfg, B, x1.device, generator)
    t = torch.rand(B, device=x1.device, generator=generator)
    x_t = (1 - t[:, None]) * x0 + t[:, None] * x1
    err = (model(x_t, t, lidar, cond) - (x1 - x0)) ** 2                    # [B, 40]
    if mask is None:
        return err.mean()
    m = mask.repeat_interleave(2, dim=1).float()                            # [B, 20] -> [B, 40] (x und y)
    return (err * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def sample(model, lidar, cond, n_steps: int, generator=None) -> torch.Tensor:
    """Wege ziehen: Start x0 -> Weg in n_steps Euler-Schritten. Rückgabe [B, 40] (skaliert)."""
    B = cond.shape[0] if cond.numel() else lidar.shape[0]
    x = source_sample(model.cfg, B, lidar.device, generator)
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((B,), i * dt, device=x.device)
        x = x + dt * model(x, t, lidar, cond)
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Bewertung
# ─────────────────────────────────────────────────────────────────────────────
def _collides(pts_vehicle: np.ndarray, pose: np.ndarray, scene: Scene, radius: float) -> bool:
    path = np.vstack([[0.0, 0.0], pts_vehicle])
    fine = resample_polyline(path, spacing=0.05)
    return bool(scene.clearance(vehicle_to_world(fine, pose)).min() < radius)


@torch.no_grad()
def evaluate(model, td: TrainingData, cfg: TrainConfig, device, max_poses: int | None = None, seed: int = 0) -> dict:
    model.eval()
    poses = td.val_poses()
    if max_poses is not None and len(poses) > max_poses:
        poses = poses[np.random.default_rng(seed).choice(len(poses), max_poses, replace=False)]
    if len(poses) == 0:
        return {}
    K = cfg.n_samples
    first = np.array([td.samples_of_pose(ds, p)[0] for ds, p in poses])
    lidar = torch.from_numpy(np.repeat(td.arrays["lidar"][first], K, 0)).to(device)
    cond = torch.from_numpy(np.repeat(td.arrays["cond"][first], K, 0)).to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    xs = sample(model, lidar, cond, cfg.ode_steps, g).cpu().numpy().reshape(len(poses), K, 20, 2) * cfg.traj_scale

    ade_min, covered, collided = [], [], []
    scene_cache: dict = {}
    for (ds, p), x in zip(poses, xs):
        idx = td.samples_of_pose(ds, p)
        d = td.raw[ds]
        local = td.keys[idx, 3]
        experts = d["traj"][local, 1:, :]                                    # [E, 20, 2] Meter
        masks = d["mask"][local, 1:].copy()
        masks[:, 0] = True              # sehr kurze Wege: erster Punkt nach dem Start = ihr Endpunkt
        w = d["weight"][local]
        # mittlerer Abstand gezogener Weg k <-> Expertenweg e (über die gültigen Punkte von e)
        dist = np.linalg.norm(x[:, None] - experts[None], axis=-1)           # [K, E, 20]
        ade = (dist * masks[None]).sum(-1) / masks.sum(-1)[None]              # [K, E]
        ade_min.append(ade.min())
        covered.append(float((w * (ade.min(0) < COVER_TOL)).sum() / w.sum()))
        key = (int(ds), int(d["scene_id"][local[0]]))
        if key not in scene_cache:
            scene_cache[key] = Scene.from_dict(d["scenes"][key[1]])
        pose = d["start"][local[0]].astype(np.float64)
        radius = d["meta"]["car"]["radius"]
        collided += [_collides(xk, pose, scene_cache[key], radius) for xk in x]
    model.train()
    return {"min_ade": float(np.mean(ade_min)), "coverage": float(np.mean(covered)),
            "collision": float(np.mean(collided)), "eval_poses": int(len(poses))}


@torch.no_grad()
def val_loss(model, td: TrainingData, cfg: TrainConfig, device, seed: int = 0) -> float:
    """Loss auf allen Validierungs-Samples, mit festem Rauschen (vergleichbar über Epochen)."""
    if len(td.val_idx) == 0:
        return float("nan")
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    total, n = 0.0, 0
    for i in range(0, len(td.val_idx), 1024):
        b = td.val_idx[i:i + 1024]
        x1, lidar, cond, mask = _batch(td, b, device)
        loss = flow_matching_loss(model, x1, lidar, cond, mask if cfg.use_mask else None, g)
        total, n = total + float(loss) * len(b), n + len(b)
    model.train()
    return total / n


def _batch(td: TrainingData, idx: np.ndarray, device, flip: np.ndarray | None = None):
    """Tensoren für die Samples idx. flip[i] = True: Sample i links/rechts gespiegelt (siehe Data.py)."""
    a = td.arrays
    x1, lidar, cond = a["x1"][idx], a["lidar"][idx], a["cond"][idx]
    if flip is not None and flip.any():
        x1, cond = x1.copy(), cond.copy()
        x1[flip, 1::2] *= -1                                   # y aller Wegpunkte
        cond[flip] *= td.cond_mirror_sign                      # Ziel-y, omega0
        if lidar.shape[1]:
            lidar = np.where(flip[:, None], a["lidar_mirror"][idx], lidar)
    return (torch.from_numpy(x1).to(device), torch.from_numpy(lidar).to(device),
            torch.from_numpy(cond).to(device), torch.from_numpy(a["mask"][idx]).to(device))


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train(cfg: TrainConfig, on_epoch=None, should_stop=None, run_dir: str | None = None) -> str:
    """Trainiert und speichert laufend unter run_dir. on_epoch(epoch, row) nach jeder Epoche,
    should_stop() -> True bricht ab (Zwischenstand bleibt gespeichert). Rückgabe: run_dir."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = pick_device(cfg)
    td = TrainingData(cfg)
    model = build_model(cfg, td.lidar_dim, td.cond_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(td.train_idx) / cfg.batch_size))
    total_steps = cfg.epochs * steps_per_epoch
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, total_steps) if cfg.lr_schedule == "cosine"
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0))

    run_dir = run_dir or os.path.join(RUNS_DIR, time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(run_dir, exist_ok=True)
    info = {**td.describe(), "parameters": count_parameters(model), "device": str(device),
            "steps_per_epoch": steps_per_epoch, "status": "läuft", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2, ensure_ascii=False)
    history: list[dict] = []

    def save(status: str, with_model: bool = True):
        info["status"] = status
        info["epochs_done"] = len(history)
        with open(os.path.join(run_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump({"info": info, "history": history}, f, indent=1, ensure_ascii=False)
        if with_model:
            torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), "epoch": len(history),
                        "lidar_dim": td.lidar_dim, "cond_dim": td.cond_dim}, os.path.join(run_dir, "model.pt"))

    # Samples proportional zu ihrem Gewicht ziehen: jede Pose gleich oft, ihre Wege nach Anteil
    w = td.arrays["weight"][td.train_idx].astype(np.float64)
    p_train = w / w.sum() if cfg.weighted_sampling else np.full(len(w), 1.0 / len(w))
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        losses = []
        for _ in range(steps_per_epoch):
            b = td.train_idx[rng.choice(len(td.train_idx), cfg.batch_size, p=p_train)]
            flip = rng.random(len(b)) < 0.5 if cfg.mirror else None
            x1, lidar, cond, mask = _batch(td, b, device, flip)
            loss = flow_matching_loss(model, x1, lidar, cond, mask if cfg.use_mask else None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss(model, td, cfg, device),
               "lr": float(sched.get_last_lr()[0]), "seconds": round(time.time() - t0, 1)}
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            row.update(evaluate(model, td, cfg, device, cfg.eval_poses))
        history.append(row)
        if on_epoch is not None:
            on_epoch(epoch, row)
        save("läuft", with_model="min_ade" in row)       # Verlauf jede Epoche, Modell bei jeder Auswertung
        if should_stop is not None and should_stop():
            save("abgebrochen")
            return run_dir
    save("fertig")
    return run_dir


# ─────────────────────────────────────────────────────────────────────────────
# Gespeicherte Runs
# ─────────────────────────────────────────────────────────────────────────────
def list_runs() -> list[str]:
    if not os.path.isdir(RUNS_DIR):
        return []
    runs = [os.path.join(RUNS_DIR, d) for d in os.listdir(RUNS_DIR)
            if os.path.isfile(os.path.join(RUNS_DIR, d, "history.json"))]
    return sorted(runs, reverse=True)


def load_run(run_dir: str, device: str = "cpu"):
    """Rückgabe: model (eval), cfg, history-dict."""
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location=device, weights_only=True)
    cfg = TrainConfig.from_dict(ckpt["config"])
    model = build_model(cfg, ckpt["lidar_dim"], ckpt["cond_dim"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with open(os.path.join(run_dir, "history.json"), encoding="utf-8") as f:
        hist = json.load(f)
    return model, cfg, hist


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+")
    parser.add_argument("--config", default=None, help="TrainConfig als JSON (z. B. Flow_Matching/configs/klein.json)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-lidar", action="store_true")
    parser.add_argument("--no-mirror", action="store_true", help="nicht links/rechts spiegeln")
    parser.add_argument("--source", choices=["noise", "line"], default=None, help="Startverteilung x0")
    parser.add_argument("--sigma", type=float, default=None, help="Streuung der Startverteilung")
    args = parser.parse_args()
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = TrainConfig.from_dict({"mirror": True, **json.load(f)})
        cfg.datasets = args.datasets
    else:
        cfg = TrainConfig(datasets=args.datasets)
    if args.epochs:
        cfg.epochs = args.epochs
    if args.no_lidar:
        cfg.use_lidar = False
    if args.no_mirror:
        cfg.mirror = False
    if args.source:
        cfg.source = args.source
    if args.sigma is not None:
        cfg.source_sigma = args.sigma

    def show(epoch, row):
        extra = (f"  minADE {row['min_ade']:.3f} m  Abdeckung {row['coverage']:.0%}  Kollision {row['collision']:.0%}"
                 if "min_ade" in row else "")
        print(f"Epoche {epoch:4d}  Loss {row['train_loss']:.4f}  Val {row['val_loss']:.4f}{extra}", flush=True)

    print("Gespeichert:", train(cfg, on_epoch=show))
