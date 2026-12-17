"""
App_Training.py — Seite "Training" der App: Flow-Matching-Netz konfigurieren, trainieren, ansehen.

    Seitenleiste   alle Einstellungen aus Flow_Matching/Config.py + "Training starten"
    Hauptbereich   Live-Verlauf während des Trainings; danach für jeden gespeicherten Run:
                   Kennzahlen, Verlauf von Loss und Metriken, gezogene Wege auf Validierungs-Posen
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from Car_Model import vehicle_to_world
from Dataset_Format import dataset_files, list_datasets
from Generate_Testset import HERE
from Flow_Matching.Config import TrainConfig
from Flow_Matching.Data import TrainingData
from Flow_Matching.Model import build_model, count_parameters, input_dims
from Flow_Matching.Train import list_runs, load_run, pick_device, sample, train
from Plot_Testset import _lidar_from_meta
from Scenes.Base_Scene import Scene
from Scenes.Plot_Scene import COLOR_GOAL, COLOR_START, label_pose, plot_scene

LR_STEPS = [1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3]
WD_STEPS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]


# ─────────────────────────────────────────────────────────────────────────────
# Seitenleiste
# ─────────────────────────────────────────────────────────────────────────────
def _config_form(base: TrainConfig, datasets: list[str]) -> TrainConfig:
    c = asdict(base)
    default = [d for d in c["datasets"] if d in datasets] or datasets[:1]
    c["datasets"] = st.multiselect(
        "Datensätze", datasets, default=default,
        format_func=lambda p: os.path.basename(p) + (f" ({len(dataset_files(p))} Teile)" if os.path.isdir(p) else ""),
        help="Werden zusammengelegt. Training und Validierung werden nach Szenen getrennt.")

    with st.expander("Eingaben (was das Netz sieht)", expanded=True):
        c1, c2, c3 = st.columns(3)
        c["use_lidar"] = c1.toggle("LiDAR", c["use_lidar"])
        c["use_goal"] = c2.toggle("Ziel", c["use_goal"])
        c["use_speed"] = c3.toggle("v0, ω0", c["use_speed"],
                                   help="Geschwindigkeit und Drehrate an der Pose. Nötig, damit das Netz weiß, "
                                        "ob es umdrehen darf (nur im Stand).")
        if c["use_lidar"]:
            c1, c2 = st.columns(2)
            c["lidar_bins"] = c1.number_input(
                "LiDAR-Sektoren", 36, 1450, int(c["lidar_bins"]), 36,
                help="Die 1450 Strahlen werden zu so vielen Sektoren zusammengefasst (nächstes Hindernis "
                     "je Sektor). Plus pro Sektor der Anteil Strahlen mit Echo. Eingabegröße = 2 × Sektoren.")
            c["lidar_encoding"] = c2.selectbox(
                "Abstand kodieren als", ["inverse", "linear", "cartesian"],
                ["inverse", "linear", "cartesian"].index(c["lidar_encoding"]),
                format_func={"inverse": "1 / Abstand (nah = groß)", "linear": "Abstand / Reichweite",
                             "cartesian": "Punkt (x, y) im Fahrzeugframe"}.get,
                help="1 / Abstand betont nahe Hindernisse, die für die nächsten 2 m zählen.")
        c1, c2 = st.columns(2)
        c["traj_scale"] = c1.number_input("Weg teilen durch (m)", 0.1, 10.0, float(c["traj_scale"]), 0.1,
                                          help="Wegpunkte werden damit auf ca. [-1, 1] gebracht (Horizont 2 m).")
        c["goal_scale"] = c2.number_input("Ziel teilen durch (m)", 0.1, 20.0, float(c["goal_scale"]), 0.5)

    with st.expander("Netz", expanded=True):
        c1, c2 = st.columns(2)
        c["hidden"] = c1.select_slider("Breite Hauptnetz", [64, 128, 256, 384, 512, 768, 1024], int(c["hidden"]))
        c["n_layers"] = c2.number_input("Schichten Hauptnetz", 1, 12, int(c["n_layers"]))
        if c["use_lidar"]:
            c["lidar_hidden"] = c1.select_slider("LiDAR-Encoder Breite", [64, 128, 256, 512, 1024],
                                                 int(c["lidar_hidden"]))
            c["lidar_features"] = c2.select_slider("LiDAR-Merkmale", [16, 32, 64, 128, 256, 512],
                                                   int(c["lidar_features"]),
                                                   help="So viele Zahlen gibt der LiDAR-Encoder ans Hauptnetz.")
        c["time_emb"] = c1.select_slider("Zeit-Einbettung", [16, 32, 64, 128], int(c["time_emb"]))
        c["dropout"] = c2.number_input("Dropout", 0.0, 0.8, float(c["dropout"]), 0.05)
        cfg = TrainConfig(**c)
        n = count_parameters(build_model(cfg, *input_dims(cfg)))
        st.caption(f"Parameter: **{n:,}**".replace(",", "."))

    with st.expander("Training", expanded=True):
        c1, c2 = st.columns(2)
        c["epochs"] = c1.number_input("Epochen", 1, 100000, int(c["epochs"]), 50,
                                      help="Eine Epoche = so viele Schritte, dass jedes Trainings-Sample "
                                           "im Mittel einmal drankommt.")
        c["batch_size"] = c2.select_slider("Batchgröße", [32, 64, 128, 256, 512, 1024, 2048], int(c["batch_size"]))
        c["lr"] = c1.select_slider("Lernrate", LR_STEPS, min(LR_STEPS, key=lambda v: abs(v - c["lr"])),
                                   format_func=lambda v: f"{v:g}")
        c["weight_decay"] = c2.select_slider("Weight Decay", WD_STEPS,
                                             min(WD_STEPS, key=lambda v: abs(v - c["weight_decay"])),
                                             format_func=lambda v: f"{v:g}")
        c["lr_schedule"] = c1.selectbox("Lernraten-Verlauf", ["cosine", "constant"],
                                        ["cosine", "constant"].index(c["lr_schedule"]),
                                        format_func={"cosine": "Cosinus (fällt auf 0)", "constant": "konstant"}.get)
        c["grad_clip"] = c2.number_input("Gradient Clipping", 0.0, 100.0, float(c["grad_clip"]), 0.5,
                                         help="0 = aus")
        c["weighted_sampling"] = st.toggle(
            "Samples nach Gewicht ziehen", c["weighted_sampling"],
            help="An: Jede Pose kommt gleich oft dran, ihre Wege im Verhältnis ihrer Gewichte. So lernt das Netz "
                 "das richtige Verhältnis zwischen z. B. links und rechts.")
        c["use_mask"] = st.toggle(
            "Aufgefüllte Punkte ignorieren (Maske)", c["use_mask"],
            help="Aus: Alle 20 Punkte zählen. Hinter dem Wegende wiederholt sich der letzte Punkt = dort anhalten. "
                 "An: Nur gültige Punkte zählen im Loss.")
        c["mirror"] = st.toggle(
            "Links/rechts spiegeln", c["mirror"],
            help="Jedes Trainings-Sample wird mit Wahrscheinlichkeit 0,5 an der Fahrzeugachse gespiegelt "
                 "(Scan, Ziel, Weg, Drehrate). Verdoppelt die Szenen, ohne neu zu generieren. Die vom Roboter "
                 "verdeckten Strahlen bleiben dabei an ihrer echten Stelle.")
        c1, c2 = st.columns(2)
        c["source"] = c1.selectbox(
            "Start x0", ["noise", "line"], ["noise", "line"].index(c["source"]),
            format_func={"noise": "Rauschen", "line": "Gerade + Rauschen"}.get,
            help="Woraus der Weg entsteht. Gerade: 20 Punkte geradeaus plus Rauschen; das Netz lernt nur noch, "
                 "wie weit jeder Punkt von der Geraden weg muss.")
        c["source_sigma"] = c2.number_input(
            "Streuung σ", 0.01, 2.0, float(c["source_sigma"]), 0.05,
            help="Standardabweichung des Rauschens (in skalierten Einheiten, × 'Weg teilen durch' = Meter).")
        c1, c2, c3 = st.columns(3)
        c["val_fraction"] = c1.number_input("Anteil Val-Szenen", 0.05, 0.9, float(c["val_fraction"]), 0.05)
        c["seed"] = c2.number_input("Seed", 0, 10**9, int(c["seed"]))
        c["device"] = c3.selectbox("Gerät", ["auto", "cuda", "cpu"], ["auto", "cuda", "cpu"].index(c["device"]))

    with st.expander("Auswertung"):
        c1, c2 = st.columns(2)
        c["eval_every"] = c1.number_input("Bewerten alle (Epochen)", 1, 10000, int(c["eval_every"]))
        c["eval_poses"] = c2.number_input("Bewertete Val-Posen", 10, 100000, int(c["eval_poses"]), 10)
        c["n_samples"] = c1.number_input("Gezogene Wege pro Pose (K)", 1, 64, int(c["n_samples"]))
        c["ode_steps"] = c2.number_input("Schritte beim Ziehen", 1, 200, int(c["ode_steps"]),
                                         help="Euler-Schritte von Rauschen (t = 0) zu Weg (t = 1).")
    return TrainConfig(**c)


# ─────────────────────────────────────────────────────────────────────────────
# Hauptbereich
# ─────────────────────────────────────────────────────────────────────────────
def _charts(history: list[dict], slots=None):
    df = pd.DataFrame(history).set_index("epoch")
    slots = slots or st.columns(2)
    with slots[0]:
        st.markdown("**Loss**")
        st.line_chart(df[["train_loss", "val_loss"]].rename(columns={"train_loss": "Training",
                                                                     "val_loss": "Validierung"}),
                      x_label="Epoche", height=260)
    ev = df.dropna(subset=["min_ade"]) if "min_ade" in df else None
    with slots[1]:
        st.markdown("**Bewertung auf Validierungs-Posen**")
        if ev is not None and len(ev):
            st.line_chart(pd.DataFrame({"Abdeckung": ev["coverage"], "Kollision": ev["collision"],
                                        "minADE (m)": ev["min_ade"]}), x_label="Epoche", height=260)
        else:
            st.caption("Noch keine Bewertung.")


@st.cache_resource(show_spinner="Lade Datensätze …")
def _training_data(cfg_json: str) -> TrainingData:
    return TrainingData(TrainConfig.from_dict(json.loads(cfg_json)))


def _explorer(run_dir: str):
    if not os.path.isfile(os.path.join(run_dir, "model.pt")):
        st.info("Für diesen Run gibt es noch kein gespeichertes Modell (wird bei der ersten Bewertung gespeichert).")
        return
    model, cfg, _ = load_run(run_dir)
    if not all(os.path.exists(p) for p in cfg.datasets):
        st.warning("Die Datensätze dieses Runs gibt es nicht mehr.")
        return
    td = _training_data(json.dumps(cfg.to_dict(), sort_keys=True))
    poses = td.val_poses()
    st.markdown("**Gezogene Wege auf Validierungs-Posen** (Szenen, die das Netz nie gesehen hat)")
    c1, c2, c3 = st.columns([3, 1, 1])
    k = c1.slider("Validierungs-Pose", 0, len(poses) - 1, 0, key=f"tr_pose_{run_dir}")
    K = c2.number_input("Wege ziehen", 1, 64, max(cfg.n_samples, 16), key=f"tr_K_{run_dir}")
    seed = c3.number_input("Seed", 0, 10**6, 0, key=f"tr_seed_{run_dir}")

    ds, pair = poses[k]
    idx = td.samples_of_pose(ds, pair)
    d = td.raw[ds]
    local = td.keys[idx, 3]
    i0 = local[0]
    lidar = torch.from_numpy(np.repeat(td.arrays["lidar"][idx[:1]], K, 0))
    cond = torch.from_numpy(np.repeat(td.arrays["cond"][idx[:1]], K, 0))
    xs = sample(model, lidar, cond, cfg.ode_steps, torch.Generator().manual_seed(int(seed)))
    xs = xs.numpy().reshape(K, 20, 2) * cfg.traj_scale

    pose, goal = d["start"][i0].astype(float), d["goal"][i0].astype(float)
    scene = Scene.from_dict(d["scenes"][int(d["scene_id"][i0])])
    scene.start, scene.goal = pose, goal
    radius = d["meta"]["car"]["radius"]
    fig, (ax_w, ax_v) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    plot_scene(ax_w, scene, robot_radius=radius,
               title=f"{os.path.basename(cfg.datasets[ds])} · Szene {d['scene_id'][i0]} · Pose {pair} · "
                     f"v0 = {d['v0'][i0]:.2f} m/s")
    colors = plt.cm.tab10(np.arange(K) % 10)
    for x, col in zip(xs, colors):
        w = vehicle_to_world(np.vstack([[0, 0], x]), pose)
        ax_w.plot(w[:, 0], w[:, 1], "-", color=col, lw=1.2, alpha=0.8, zorder=6)
        ax_v.plot(*np.vstack([[0, 0], x]).T, "-", color=col, lw=1.2, alpha=0.8, zorder=6)
    for j in local:
        e = d["traj"][j][d["mask"][j]]
        w = vehicle_to_world(e, pose)
        ax_w.plot(w[:, 0], w[:, 1], "k--", lw=1.0 + 3 * d["weight"][j], zorder=7)
        ax_v.plot(e[:, 0], e[:, 1], "k--", lw=1.0 + 3 * d["weight"][j], zorder=7)
    lid = _lidar_from_meta(d["meta"])
    if lid is not None:
        r = d["obs/lidar"][i0].astype(float)
        hit = np.isfinite(r) & (r < lid.cfg.max_range)
        a = lid.beam_angles
        r = np.where(hit, r, 0.0)
        ax_v.scatter((lid.cfg.mount_x + r * np.cos(a))[hit], (lid.cfg.mount_y + r * np.sin(a))[hit],
                     s=3, color="#d81b60")
    g = d["goal_rel"][i0]
    ax_v.arrow(0, 0, 0.4, 0, width=0.03, head_width=0.12, color=COLOR_START, length_includes_head=True)
    label_pose(ax_v, g[0], g[1], "Ziel", COLOR_GOAL)
    ax_v.plot(g[0], g[1], "o", color=COLOR_GOAL)
    lim = max(2.5, float(np.abs(xs).max()) + 0.5)
    ax_v.set_xlim(-lim, lim); ax_v.set_ylim(-lim, lim)
    ax_v.set_aspect("equal"); ax_v.grid(alpha=0.3)
    ax_v.set_title("Fahrzeugframe (Netz-Sicht): farbig = gezogen, schwarz gestrichelt = Experte", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def page_training():
    st.title("Training: Flow Matching")
    datasets = list_datasets(os.path.join(HERE, "Test_Sets"))     # .npz-Dateien und Ordner mit Teilen
    if not datasets:
        st.info("Noch kein Datensatz vorhanden.")
        return

    with st.sidebar:
        st.header("Training")
        cfg = _config_form(st.session_state.get("tr_cfg", TrainConfig()), datasets)
        st.session_state["tr_cfg"] = cfg
        dev = pick_device(cfg)
        st.caption(f"Gerät: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""))
        start = st.button("Training starten", type="primary", width="stretch", disabled=not cfg.datasets)

    if start:
        st.subheader("Training läuft")
        st.caption("Während des Trainings nichts anderes anklicken: Jede Bedienung startet die Seite neu und "
                   "bricht das Training ab. Der Verlauf wird jede Epoche gespeichert, das Modell bei jeder Bewertung.")
        bar = st.progress(0.0)
        status = st.empty()
        slots = st.columns(2)
        chart_area = [slots[0].empty(), slots[1].empty()]
        rows = []

        def on_epoch(epoch, row):
            rows.append(row)
            bar.progress(epoch / cfg.epochs, text=f"Epoche {epoch}/{cfg.epochs} · {row['seconds']:.0f} s")
            ev = next((r for r in reversed(rows) if "min_ade" in r), None)
            status.markdown(f"Loss **{row['train_loss']:.4f}** · Val **{row['val_loss']:.4f}**"
                            + (f" · minADE **{ev['min_ade']:.3f} m** · Abdeckung **{ev['coverage']:.0%}** · "
                               f"Kollision **{ev['collision']:.0%}**" if ev else ""))
            if epoch % max(1, cfg.epochs // 60) == 0 or "min_ade" in row:
                _charts(rows, [chart_area[0].container(), chart_area[1].container()])

        run_dir = train(cfg, on_epoch=on_epoch)
        st.session_state["tr_run"] = run_dir
        st.success(f"Fertig: {os.path.basename(run_dir)}")

    runs = list_runs()
    if not runs:
        st.info("Noch kein Training. Links einstellen und **Training starten** klicken.")
        return

    def label(r):
        with open(os.path.join(r, "history.json"), encoding="utf-8") as f:
            h = json.load(f)
        ev = [x for x in h["history"] if "min_ade" in x]
        tail = f" · minADE {ev[-1]['min_ade']:.3f} m · Kollision {ev[-1]['collision']:.0%}" if ev else ""
        return f"{os.path.basename(r)} · {h['info'].get('status', '?')} · {len(h['history'])} Epochen{tail}"

    current = st.session_state.get("tr_run", runs[0])
    run_dir = st.selectbox("Run", runs, runs.index(current) if current in runs else 0, format_func=label)
    st.session_state["tr_run"] = run_dir
    with open(os.path.join(run_dir, "history.json"), encoding="utf-8") as f:
        hist = json.load(f)
    info, history = hist["info"], hist["history"]
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        run_cfg = json.load(f)

    ev = [x for x in history if "min_ade" in x]
    m = st.columns(6)
    m[0].metric("Status", info.get("status", "?"), help="'läuft' bei einem alten Run = unterbrochen")
    m[1].metric("Samples (Train/Val)", f"{info['samples']['train']} / {info['samples']['val']}",
                help=f"Szenen: {info['scenes']['train']} / {info['scenes']['val']}")
    m[2].metric("Parameter", f"{info['parameters']:,}".replace(",", "."))
    if ev:
        m[3].metric("minADE", f"{ev[-1]['min_ade']:.3f} m",
                    help="Mittlerer Punktabstand des besten von K gezogenen Wegen zum nächsten Expertenweg")
        m[4].metric("Abdeckung", f"{ev[-1]['coverage']:.0%}",
                    help="Anteil der Expertenwege (nach Gewicht), die ein gezogener Weg bis auf 0,2 m trifft. "
                         "Niedrig = das Netz kennt manche Varianten (z. B. die andere Seite) nicht.")
        m[5].metric("Kollision", f"{ev[-1]['collision']:.0%}",
                    help="Anteil gezogener Wege, die ein Hindernis berühren (Fahrzeugkreis). Expertenwege: 0 %.")
    if history:
        _charts(history)
    with st.expander("Config dieses Runs"):
        st.json(run_cfg)
    _explorer(run_dir)
