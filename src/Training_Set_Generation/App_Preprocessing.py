"""
App_Preprocessing.py — Seite "Preprocessing" der App: Wege eines Datensatzes glätten und
ein Geschwindigkeitsprofil daraus machen (Trajectory_Profile.py), ansehen, speichern.

Nicht Teil der Trainingsdaten. Gespeichert wird unter Test_Sets/Profile/<Datensatz>_profil_<Zeit>.npz
"""

from __future__ import annotations

import glob
import os
import time
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.collections import LineCollection

from Car_Model import vehicle_to_world
from Dataset_Format import load_dataset
from Generate_Testset import HERE
from Scenes.Base_Scene import Scene
from Scenes.Plot_Scene import PATH_COLORS, plot_scene
from Trajectory_Profile import PHASE_TURN, ProfileConfig, process_dataset, sample_profile, save_profiles

PROFILE_DIR = os.path.join(HERE, "Test_Sets", "Profile")
SMOOTHING_STEPS = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


@st.cache_data
def _load(path: str) -> dict:
    return load_dataset(path)


def _profile_form(base: ProfileConfig) -> ProfileConfig:
    c = asdict(base)
    with st.expander("Glätten", expanded=True):
        c["smoothing"] = st.select_slider(
            "Glättung λ", SMOOTHING_STEPS, value=min(SMOOTHING_STEPS, key=lambda v: abs(v - c["smoothing"])),
            help="0 = Kurve geht genau durch die Punkte (Knicke bleiben scharf). Größer = ruhigere Kurve, "
                 "die aber Ecken abschneidet. Wie weit, steht unten als 'Abweichung'.")
        c1, c2 = st.columns(2)
        c["knot_spacing"] = c1.number_input(
            "Spline-Abschnitt (m)", 0.05, 1.0, float(c["knot_spacing"]), 0.05,
            help="Länge eines Spline-Abschnitts. Kürzer = die Kurve kann engere Bögen fahren.")
        c["ds"] = c2.number_input(
            "Abtastabstand (m)", 0.005, 0.2, float(c["ds"]), 0.005, format="%.3f",
            help="Punktabstand der geglätteten Kurve im Ergebnis.")
    with st.expander("Fahrzeuggrenzen", expanded=True):
        c1, c2 = st.columns(2)
        c["v_max"] = c1.number_input("v_max (m/s)", 0.05, 5.0, float(c["v_max"]), 0.05,
                                     help="Höchstgeschwindigkeit auf gerader Strecke.")
        c["omega_max"] = c2.number_input("ω_max (rad/s)", 0.1, 10.0, float(c["omega_max"]), 0.1,
                                         help="Höchste Drehrate. Begrenzt die Geschwindigkeit in Kurven: "
                                              "v ≤ ω_max / Krümmung.")
        c["a_max"] = c1.number_input("a_max (m/s²)", 0.05, 10.0, float(c["a_max"]), 0.05,
                                     help="Beschleunigen.")
        c["d_max"] = c2.number_input("Bremsen (m/s²)", 0.05, 10.0, float(c["d_max"]), 0.05,
                                     help="Verzögerung beim Bremsen.")
        c["a_lat_max"] = c1.number_input("Querbeschl. (m/s²)", 0.05, 10.0, float(c["a_lat_max"]), 0.05,
                                         help="In Kurven: v ≤ √(Querbeschleunigung / Krümmung).")
        c["alpha_max"] = c2.number_input("Drehbeschl. (rad/s²)", 0.1, 20.0, float(c["alpha_max"]), 0.1,
                                         help="Winkelbeschleunigung beim Drehen auf der Stelle.")
    with st.expander("Randbedingungen"):
        c["use_dataset_v0"] = st.toggle(
            "v am Start aus dem Datensatz (v0)", bool(c["use_dataset_v0"]),
            help="An: Jedes Profil beginnt mit der Geschwindigkeit, die der Roboter an dieser Pose hatte. "
                 "Fährt er, beginnt die Kurve in Fahrtrichtung (kein Drehen auf der Stelle). Ältere "
                 "Datensätze ohne v0: alle stehen. Aus: der Wert darunter für alle.")
        c1, c2 = st.columns(2)
        c["v_start"] = c1.number_input("v am Start (m/s)", 0.0, 5.0, float(c["v_start"]), 0.05,
                                       disabled=c["use_dataset_v0"],
                                       help="Gilt nur, wenn v0 aus dem Datensatz aus ist.")
        c["v_end"] = c2.number_input("v am Ende (m/s)", 0.0, 5.0, float(c["v_end"]), 0.05,
                                     help="0 = am Ende des Wegs anhalten können. Dahinter ist unbekannt.")
        c["turn_in_place_deg"] = st.slider(
            "Erst auf der Stelle drehen ab (°)", 0, 180, int(c["turn_in_place_deg"]),
            help="Zeigt der Weg am Anfang weiter als diesen Winkel von der Fahrzeugrichtung weg, dreht der "
                 "Roboter zuerst auf der Stelle. 180 = nie.")
    return ProfileConfig(**c)


def _speed_line(ax, x, y, v, vmax, lw=3.0):
    pts = np.stack([x, y], -1)
    segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, cmap="viridis", norm=plt.Normalize(0.0, vmax), linewidth=lw, zorder=6)
    lc.set_array(0.5 * (v[:-1] + v[1:]))
    ax.add_collection(lc)
    return lc


def _explorer(data: dict, prof: dict, cfg: ProfileConfig):
    n = len(data["weight"])
    episode_id = data.get("episode_id", data["pair_id"])
    step = data.get("step", np.zeros(n, dtype=int))
    perturbed = data.get("perturbed", np.zeros(n, dtype=bool))

    c1, c2 = st.columns([2, 5])
    scene_id = c1.selectbox("Szene", sorted(np.unique(data["scene_id"]).tolist()), key="pp_scene")
    in_scene = data["scene_id"] == scene_id
    episode = c1.selectbox("Fahrt", sorted(np.unique(episode_id[in_scene]).tolist()), key="pp_episode")
    on_ep = np.flatnonzero(in_scene & (episode_id == episode))
    pairs = sorted(np.unique(data["pair_id"][on_ep]).tolist(),
                   key=lambda p: (int(step[data["pair_id"] == p][0]), bool(perturbed[data["pair_id"] == p][0])))
    labels = {}
    for p in pairs:
        i0 = np.flatnonzero(data["pair_id"] == p)[0]
        labels[p] = (f"Schritt {int(step[i0])}{' (versetzt)' if perturbed[i0] else ''} · "
                     f"{int((data['pair_id'] == p).sum())} Wege")
    pair = pairs[0] if len(pairs) == 1 else c2.select_slider("Pose", pairs, format_func=labels.get, key="pp_pose")
    c2.caption(labels[pair])
    zoom = c2.toggle("Auf die Wege zoomen", value=True, key="pp_zoom")

    idx = np.flatnonzero(data["pair_id"] == pair)
    i0 = idx[0]
    pose, goal = data["start"][i0].astype(float), data["goal"][i0].astype(float)
    scene = Scene.from_dict(data["scenes"][int(data["scene_id"][i0])])
    scene.start, scene.goal = pose, goal
    colors = [PATH_COLORS[k % len(PATH_COLORS)] for k in range(len(idx))]
    profs = [sample_profile(prof, i) for i in idx]

    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.35, wspace=0.18)
    ax_w = fig.add_subplot(gs[:, 0])
    ax_v = fig.add_subplot(gs[0, 1])
    ax_o = fig.add_subplot(gs[1, 1], sharex=ax_v)

    plot_scene(ax_w, scene, robot_radius=data["meta"]["car"]["radius"],
               title=f"Paar {pair} · Szene {scene_id} · Farbe der Kurve = Geschwindigkeit")
    vmax = max(cfg.v_max, 1e-3)
    lc = None
    shown = [pose[None, :2]]
    for color, i, p in zip(colors, idx, profs):
        orig = vehicle_to_world(data["traj"][i][data["mask"][i]], pose)
        shown.append(orig)
        ax_w.plot(orig[:, 0], orig[:, 1], "o", ms=4.5, mfc="none", mec=color, mew=1.2, zorder=7)
        drive = p["phase"] != PHASE_TURN
        xy = vehicle_to_world(np.stack([p["x"][drive], p["y"][drive]], -1), pose)
        lc = _speed_line(ax_w, xy[:, 0], xy[:, 1], p["v"][drive], vmax)
        ax_v.plot(p["t"], p["v"], color=color, lw=1.6)
        ax_o.plot(p["t"], p["omega"], color=color, lw=1.6)
        turn = p["phase"] == PHASE_TURN
        if turn.any():
            ax_v.axvspan(0, p["t"][turn].max(), color=color, alpha=0.08, lw=0)
    if lc is not None:
        fig.colorbar(lc, ax=ax_w, fraction=0.035, pad=0.02, label="v (m/s)")
    on_ep_pose = (episode_id == episode) & ~perturbed
    ax_w.plot(data["start"][on_ep_pose, 0], data["start"][on_ep_pose, 1], "k.", ms=4, zorder=5)
    if zoom:
        pts = np.concatenate(shown)
        lo, hi = pts.min(0) - 0.6, pts.max(0) + 0.6
        half = 0.5 * max(hi - lo)                            # quadratischer Ausschnitt
        mid = 0.5 * (lo + hi)
        ax_w.set_xlim(mid[0] - half, mid[0] + half)
        ax_w.set_ylim(mid[1] - half, mid[1] + half)

    ax_v.axhline(cfg.v_max, color="0.6", ls="--", lw=0.8)
    ax_v.set_ylabel("v (m/s)"); ax_v.grid(alpha=0.3); ax_v.set_title("Geschwindigkeit", fontsize=9)
    for s in (cfg.omega_max, -cfg.omega_max):
        ax_o.axhline(s, color="0.6", ls="--", lw=0.8)
    ax_o.set_ylabel("ω (rad/s)"); ax_o.set_xlabel("t (s)"); ax_o.grid(alpha=0.3)
    ax_o.set_title("Drehrate (schattiert: Drehen auf der Stelle)", fontsize=9)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Kreise = Punkte des ursprünglichen Wegs, Linie = geglättete Kurve, Farbe = Geschwindigkeit. "
               "Schwarze Punkte = Posen dieser Fahrt. Gestrichelt rechts: v_max bzw. ±ω_max.")

    names = data["meta"].get("profiles") or []
    rows = []
    for k, i in enumerate(idx):
        prof_names = ", ".join(nm for b, nm in enumerate(names) if (int(data.get("profiles", np.zeros(n, int))[i]) >> b) & 1)
        rows.append({
            "Farbe": colors[k], "Weg": k + 1, "Fahrerprofile": prof_names or "–",
            "Länge (m)": prof["stat_length"][i], "Dauer (s)": prof["stat_duration"][i],
            "davon Drehen (s)": prof["stat_t_turn"][i], "max. Abweichung (cm)": 100 * prof["stat_max_dev"][i],
            "v_peak (m/s)": prof["stat_v_peak"][i], "max. Krümmung (1/m)": prof["stat_kappa_max"][i],
        })
    st.dataframe(pd.DataFrame(rows).style.map(lambda c: f"background-color: {c}; color: {c}", subset=["Farbe"]),
                 hide_index=True, width="stretch",
                 column_config={k: st.column_config.NumberColumn(format="%.2f")
                                for k in ("Länge (m)", "Dauer (s)", "davon Drehen (s)", "max. Abweichung (cm)",
                                          "v_peak (m/s)", "max. Krümmung (1/m)")})


def _summary(prof: dict):
    m = st.columns(5)
    m[0].metric("Wege", len(prof["offsets"]) - 1)
    m[1].metric("Dauer (Median)", f"{np.median(prof['stat_duration']):.1f} s",
                help=f"90 %: {np.percentile(prof['stat_duration'], 90):.1f} s")
    m[2].metric("Abweichung (90 %)", f"{100 * np.percentile(prof['stat_max_dev'], 90):.1f} cm",
                help=f"Größter Abstand der geglätteten Kurve vom Originalweg. "
                     f"Median {100 * np.median(prof['stat_max_dev']):.1f} cm, max {100 * prof['stat_max_dev'].max():.1f} cm")
    m[3].metric("Drehen auf der Stelle", f"{100 * np.mean(prof['stat_t_turn'] > 0):.0f} %",
                help="Anteil der Wege, die mit einer Drehung auf der Stelle beginnen")
    m[4].metric("Krümmung (Median der Maxima)", f"{np.median(prof['stat_kappa_max']):.2f} 1/m",
                help=f"Engster Bogen pro Weg. 90 %: {np.percentile(prof['stat_kappa_max'], 90):.2f} 1/m "
                     f"(Radius {1 / max(np.percentile(prof['stat_kappa_max'], 90), 1e-9):.2f} m)")


def page_preprocessing():
    datasets = sorted(glob.glob(os.path.join(HERE, "Test_Sets", "*.npz")), reverse=True)
    st.title("Preprocessing: Glätten und Geschwindigkeitsprofil")
    st.caption("Nicht Teil der Trainingsdaten: So würde der Netz-Output im Betrieb aufbereitet, bevor der "
               "Regler ihn bekommt. Hier läuft es auf den Expertenwegen eines Datensatzes.")
    if not datasets:
        st.info("Noch kein Datensatz vorhanden. Zuerst auf der Seite 'Datensatz generieren' einen erzeugen.")
        return

    with st.sidebar:
        st.header("Preprocessing")
        current = st.session_state.get("dataset", datasets[0])
        path = st.selectbox("Datensatz", datasets, datasets.index(current) if current in datasets else 0,
                            format_func=os.path.basename, key="pp_dataset")
        cfg = _profile_form(st.session_state.get("pp_cfg", ProfileConfig()))
        st.session_state["pp_cfg"] = cfg
        run = st.button("Profile berechnen", type="primary", width="stretch")

    data = _load(path)
    if run:
        bar = st.sidebar.progress(0.0, text="Berechne …")
        t0 = time.time()
        prof = process_dataset(data, cfg, on_progress=lambda i, n: bar.progress(i / n, text=f"Weg {i}/{n}"))
        bar.empty()
        st.session_state["pp_result"] = {"path": path, "cfg": cfg, "prof": prof, "seconds": time.time() - t0}

    res = st.session_state.get("pp_result")
    if res is None or res["path"] != path:
        st.info("Links Werte einstellen und auf **Profile berechnen** klicken.")
        return
    if res["cfg"] != cfg:
        st.warning("Die Werte links wurden geändert. Angezeigt wird noch das alte Ergebnis: "
                   "**Profile berechnen** klicken, um es zu aktualisieren.")

    with st.sidebar:
        if st.button("Bearbeitete Trajektorien speichern", width="stretch",
                     help="Speichert das angezeigte Ergebnis (mit seinen Werten) unter Test_Sets/Profile/"):
            os.makedirs(PROFILE_DIR, exist_ok=True)
            name = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(PROFILE_DIR, f"{name}_profil_{time.strftime('%Y-%m-%d_%H-%M-%S')}.npz")
            save_profiles(out, res["prof"], res["cfg"], path)
            st.success(f"Gespeichert: Test_Sets/Profile/{os.path.basename(out)}")

    st.caption(f"{os.path.basename(path)} · berechnet in {res['seconds']:.1f} s")
    _summary(res["prof"])
    _explorer(data, res["prof"], res["cfg"])
