"""
App.py — Oberfläche für die Datensatz-Generierung.

    Seitenleiste   Config einstellen + "Datensatz generieren" -> Test_Sets/<Datum_Uhrzeit>.npz
    Hauptbereich   Dashboard des neuen (oder eines älteren) Datensatzes:
                   Kennzahlen, Übersicht, Trajektorien-Explorer (mit A*-Raster), Config, Rohdaten

Zweite Seite "Preprocessing" (App_Preprocessing.py): Wege eines Datensatzes glätten,
Geschwindigkeitsprofil berechnen, ansehen und speichern.
Dritte Seite "Training" (App_Training.py): Flow-Matching-Netz konfigurieren, trainieren, Ergebnisse ansehen.

Start (aus dem Ordner Training_Set_Generation, mit der venv):
    streamlit run App.py
"""

from __future__ import annotations

import copy
import dataclasses
import glob
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from Dataset_Format import load_dataset, save_dataset
from Generate_Testset import HERE, ROLLOUT_DEFAULTS, TRAJECTORY_DEFAULTS, VEHICLE_DEFAULTS, generate, new_dataset_path
from Plot_Testset import _lidar_from_meta, _solver_from_meta, plot_pair
from Scenes import SCENES
from Scenes.Plot_Scene import PATH_COLORS
from Solvers import SOLVERS
from App_Preprocessing import page_preprocessing
from App_Training import page_training

st.set_page_config(page_title="Datensatz-Generator", layout="wide")  # gilt für beide Seiten


# ─────────────────────────────────────────────────────────────────────────────
# Seitenleiste: Config einstellen
# ─────────────────────────────────────────────────────────────────────────────
def config_form(base: dict) -> dict:
    """Formular mit Startwerten aus base. Gibt die eingestellte Config zurück."""
    cfg = copy.deepcopy(base)
    scene_p = cfg["scene"].setdefault("params", {})
    solver_p = cfg["solver"].setdefault("params", {})
    lidar = next(s for s in cfg["sensors"] if s["type"] == "lidar")
    lidar_p = lidar.setdefault("params", {})

    with st.expander("Allgemein", expanded=True):
        c1, c2 = st.columns(2)
        cfg["n_scenes"] = c1.number_input(
            "Anzahl Szenen", 1, 10000, cfg["n_scenes"],
            help="Wie viele zufällige Räume erzeugt werden. Mehr Szenen = mehr Vielfalt, "
                 "aber längere Laufzeit (ca. 10 s pro Szene mit 5 Fahrten, Rollout und 4 Profilen).")
        cfg["seed"] = c2.number_input(
            "Seed", 0, 10**9, cfg["seed"],
            help="Startwert des Zufallsgenerators. Gleicher Seed + gleiche Config = exakt gleicher Datensatz. "
                 "Anderer Seed = andere Szenen.")
        if cfg["car"].get("rechteck"):
            st.caption("Roboter als Rechteck, Maße und Puffer aus fahrzeug.py (car.rechteck in der Config).")
        else:
            cfg["car"]["radius"] = st.number_input(
                "Roboterradius (m)", 0.05, 2.0, float(cfg["car"]["radius"]), 0.05,
                help="Der Roboter wird als Kreis modelliert. Der Solver hält den Robotermittelpunkt mindestens "
                     "so weit (plus Sicherheitsabstand) von Hindernissen fern.")

    with st.expander("Szene", expanded=True):
        cfg["scene"]["type"] = st.selectbox(
            "Szenengenerator", list(SCENES), list(SCENES).index(cfg["scene"]["type"]),
            help="Wie die Räume aufgebaut werden. Neue Generatoren in Scenes/ anlegen und in Scenes/__init__.py "
                 "eintragen, dann erscheinen sie hier.")
        x0, x1, y0, y1 = scene_p.get("bounds", [0.0, 5.4, -2.75, 2.75])
        c1, c2 = st.columns(2)
        length = c1.number_input("Raumlänge x (m)", 2.0, 50.0, float(x1 - x0), 0.5,
                                 help="Ausdehnung des Raums in x-Richtung. Der Raum ist von Wänden umgeben. Labor: ca. 5,4 m.")
        width = c2.number_input("Raumbreite y (m)", 2.0, 50.0, float(y1 - y0), 0.5,
                                help="Ausdehnung des Raums in y-Richtung. Der Raum ist von Wänden umgeben. Labor: ca. 5,5 m.")
        scene_p["bounds"] = [0.0, length, -width / 2, width / 2]
        # nur Parameter behalten, die der gewählte Generator kennt (beim Wechsel des Generators)
        valid = {f.name for f in dataclasses.fields(SCENES[cfg["scene"]["type"]].Config)}
        for k in [k for k in scene_p if k not in valid]:
            del scene_p[k]
        parcours = cfg["scene"]["type"] == "parcours"
        if parcours:
            scene_p["n_structures"] = list(st.slider(
                "Strukturen pro Szene", 0, 8, tuple(scene_p.get("n_structures", [2, 4])),
                help="Engpass, Schlauch (Gang), U-Form (Sackgasse), L-Form (Ecke), Reihe. Gebaut aus "
                     "aufgereihten Euro-Boxen, manchmal aus einem dünnen Brett. Passt eine Struktur "
                     "nicht mehr in den Raum, entfällt sie."))
            c1, c2 = st.columns(2)
            scene_p["passage_width"] = list(c1.slider(
                "Durchfahrtsbreite (m)", 0.6, 2.0, tuple(map(float, scene_p.get("passage_width", [0.8, 1.3]))), 0.05,
                help="Lücke im Engpass und Breite des Schlauchs. Der Roboter braucht mindestens "
                     "2 × Radius + 2 × Sicherheitsabstand (0,7 m)."))
            scene_p["board_prob"] = c2.slider(
                "Anteil Bretter", 0.0, 1.0, float(scene_p.get("board_prob", 0.15)), 0.05,
                help="Anteil der Wände, die ein dünnes Brett statt einer Kistenreihe sind.")
        scene_p["n_boxes"] = list(st.slider(
            "Einzelne Kisten pro Szene" if parcours else "Boxen pro Szene", 0, 30,
            tuple(scene_p.get("n_boxes", [0, 3] if parcours else [2, 6])),
            help="Pro Szene wird eine Anzahl zwischen Minimum und Maximum gewürfelt. "
                 "Passen nicht alle in den Raum, werden es weniger."))
        scene_p["box_length"] = list(st.slider(
            "Boxlänge (m)", 0.1, 3.0, tuple(map(float, scene_p.get("box_length", [0.55, 0.65]))), 0.05,
            help="Lange Seite jeder Box, gewürfelt in diesem Bereich. Kisten im Labor: ca. 0,60 m "
                 "(Euro-Box 60 × 40 cm, gemessen aus der SLAM-Karte in data/)."))
        scene_p["box_width"] = list(st.slider(
            "Boxbreite (m)", 0.1, 3.0, tuple(map(float, scene_p.get("box_width", [0.35, 0.45]))), 0.05,
            help="Kurze Seite jeder Box, gewürfelt in diesem Bereich. Kisten im Labor: ca. 0,40 m. "
                 "Die Drehung der Box ist zufällig."))

    with st.expander("Fahrten", expanded=True):
        p = cfg["pairs"]
        p["per_scene"] = st.number_input(
            "Fahrten pro Szene", 1, 100, p["per_scene"],
            help="Wie viele Fahraufgaben (Start → Ziel) pro Raum gewürfelt werden. "
                 "Der Start bekommt eine zufällige Ausrichtung.")
        c1, c2 = st.columns(2)
        p["min_dist"] = c1.number_input(
            "Mindestabstand Start–Ziel (m)", 0.0, 50.0, float(p["min_dist"]), 0.5,
            help="Luftlinie, die Start und Ziel mindestens auseinanderliegen. "
                 "Größer = längere, interessantere Wege. Zu groß für den Raum = keine Paare.")
        p["min_clearance"] = c2.number_input(
            "Freiraum um Start/Ziel (m)", 0.0, 5.0, float(p["min_clearance"]), 0.05,
            help="So viel Platz muss um Start und Ziel frei sein. Sollte größer als "
                 "Roboterradius + Sicherheitsabstand sein, sonst findet der Solver oft keinen Weg.")

        rc = {**ROLLOUT_DEFAULTS, **cfg.get("rollout", {})}
        cfg["rollout"] = rc
        rc["enabled"] = st.toggle(
            "Fahrt abfahren (Rollout)", bool(rc["enabled"]),
            help="An: Der Roboter fährt ein Stück auf dem Weg seines Fahrerprofils, richtet sich in "
                 "Fahrtrichtung aus, scannt neu und plant neu, bis er am Ziel ist. Jede Pose wird ein "
                 "Trainingsbeispiel. So lernt das Netz die Lagen, in denen es im Betrieb wirklich steht. "
                 "Aus: nur der Start jeder Fahrt.")
        if rc["enabled"]:
            c1, c2 = st.columns(2)
            rc["step"] = c1.number_input(
                "Schrittweite (m)", 0.05, 3.0, float(rc["step"]), 0.05,
                help="So weit fährt der Roboter zwischen zwei Planungen (höchstens bis zur Sichtgrenze). "
                     "Kleiner = mehr, aber ähnlichere Beispiele.")
            rc["max_steps"] = c2.number_input(
                "Max. Schritte pro Fahrt", 1, 500, int(rc["max_steps"]),
                help="Fahrten, die so lange nicht ankommen, werden abgebrochen.")
            rc["perturb_prob"] = st.slider(
                "Anteil versetzter Posen", 0.0, 1.0, float(rc["perturb_prob"]), 0.05,
                help="An so vielen Posen gibt es zusätzlich ein Beispiel aus einer leicht danebenliegenden "
                     "Pose. Das Netz lernt so, auf den Weg zurückzufinden. Die Fahrt selbst geht normal weiter.")
            c1, c2 = st.columns(2)
            rc["perturb_lateral"] = c1.number_input(
                "Seitlicher Versatz bis (m)", 0.0, 1.0, float(rc["perturb_lateral"]), 0.05)
            rc["perturb_yaw_deg"] = c2.number_input(
                "Verdrehung bis (°)", 0.0, 180.0, float(rc["perturb_yaw_deg"]), 5.0)
            rc["use_speed"] = st.toggle(
                "Mit Geschwindigkeit fahren", bool(rc["use_speed"]),
                help="An: Der Roboter fährt den geglätteten Weg mit Geschwindigkeitsprofil ab und hat an jeder "
                     "Pose eine Geschwindigkeit (v0, ω0 im Datensatz). Steht er, sind alle Wege erlaubt. Fährt "
                     "er, nur Wege, die aus dieser Fahrt heraus fahrbar sind: kein Richtungssprung, kein "
                     "Umdrehen. Geht keiner, bremst er so weit wie nötig, notfalls bis zum Stillstand. "
                     "Aus: Der Roboter steht an jeder Pose (v0 = 0).")
            if rc["use_speed"]:
                c1, c2 = st.columns(2)
                rc["stop_prob"] = c1.slider(
                    "Anteil Halte", 0.0, 1.0, float(rc["stop_prob"]), 0.05,
                    help="An so vielen Posen hält der Roboter an (v0 = 0). Dort sind wieder alle Wege "
                         "erlaubt, auch Umdrehen. So sieht das Netz auch Stillstand mitten in der Fahrt.")
                rc["max_dev"] = c2.number_input(
                    "Max. Abweichung beim Einlenken (m)", 0.01, 0.5, float(rc["max_dev"]), 0.01,
                    help="Ein fahrender Roboter kann die Richtung nicht sprunghaft ändern. Die geglättete "
                         "Kurve beginnt deshalb in Fahrtrichtung und darf höchstens so weit vom Weg "
                         "abweichen, sonst gilt der Weg aus der Fahrt heraus als nicht fahrbar.")

    with st.expander("Fahrzeuggrenzen"):
        vc = {**VEHICLE_DEFAULTS, **cfg.get("vehicle", {})}
        cfg["vehicle"] = vc
        st.caption("Für das Geschwindigkeitsprofil im Rollout und die Fahrbarkeit aus der Fahrt heraus.")
        c1, c2 = st.columns(2)
        vc["v_max"] = c1.number_input("v_max (m/s)", 0.05, 5.0, float(vc["v_max"]), 0.05)
        vc["omega_max"] = c2.number_input("ω_max (rad/s)", 0.1, 10.0, float(vc["omega_max"]), 0.1)
        vc["a_max"] = c1.number_input("Beschleunigen (m/s²)", 0.05, 10.0, float(vc["a_max"]), 0.05)
        vc["d_max"] = c2.number_input("Bremsen (m/s²)", 0.05, 10.0, float(vc["d_max"]), 0.05)
        vc["a_lat_max"] = c1.number_input("Querbeschl. (m/s²)", 0.05, 10.0, float(vc["a_lat_max"]), 0.05)
        vc["alpha_max"] = c2.number_input("Drehbeschl. (rad/s²)", 0.1, 20.0, float(vc["alpha_max"]), 0.1)

    with st.expander("Fahrerprofile", expanded=True):
        use_profiles = st.toggle(
            "Fahrerprofile benutzen", bool(cfg.get("profiles")),
            help="An: Pro Profil plant A* genau einen Weg mit eigenen Parametern. Gleiche Wege werden "
                 "zusammengelegt, Gewicht = Anteil der Profile, die ihn fahren. So entstehen verschiedene "
                 "Arten, denselben Parcours zu fahren. Aus: mehrere Wege per Strafkosten (Solver unten).")
        if use_profiles:
            rows = cfg.get("profiles") or [{"name": "zügig", "safety_margin": 0.05}]
            df = pd.DataFrame([{
                "Name": r.get("name", ""),
                "Sicherheitsabstand (m)": float(r.get("safety_margin", solver_p.get("safety_margin", 0.05))),
                "Abstandskosten": float(r.get("clearance_weight", 0.0)),
                "Abstandsbereich (m)": float(r.get("clearance_range", 0.5)),
                "Häufigkeit": float(r.get("weight", 1.0)),
            } for r in rows])
            df = st.data_editor(
                df, num_rows="dynamic", hide_index=True, width="stretch",
                column_config={
                    "Sicherheitsabstand (m)": st.column_config.NumberColumn(
                        min_value=0.0, max_value=1.0, step=0.01, format="%.2f",
                        help="Wie weit die Boxen aufgeblasen werden (zusätzlich zum Roboterradius)."),
                    "Abstandskosten": st.column_config.NumberColumn(
                        min_value=0.0, max_value=20.0, step=0.5, format="%.1f",
                        help="0 = fährt knapp vorbei. Größer = hält Abstand, wo es wenig Umweg kostet "
                             "(fährt mittig durch Lücken)."),
                    "Abstandsbereich (m)": st.column_config.NumberColumn(
                        min_value=0.05, max_value=3.0, step=0.05, format="%.2f",
                        help="Bis zu diesem Abstand von der Sperrzone kosten Zellen mehr."),
                    "Häufigkeit": st.column_config.NumberColumn(
                        min_value=0.0, max_value=100.0, step=0.5, format="%.1f",
                        help="Relatives Gewicht des Profils (beim Zusammenlegen und bei der Wahl des Fahrers)."),
                })
            profiles = []
            for _, r in df.iterrows():
                if not str(r["Name"]).strip() or not (r["Häufigkeit"] > 0):
                    continue
                prof = {"name": str(r["Name"]).strip(), "safety_margin": float(r["Sicherheitsabstand (m)"])}
                if r["Abstandskosten"] > 0:
                    prof["clearance_weight"] = float(r["Abstandskosten"])
                    prof["clearance_range"] = float(r["Abstandsbereich (m)"])
                if r["Häufigkeit"] != 1.0:
                    prof["weight"] = float(r["Häufigkeit"])
                profiles.append(prof)
            cfg["profiles"] = profiles
        else:
            cfg.pop("profiles", None)

    with st.expander("Solver"):
        cfg["solver"]["type"] = st.selectbox(
            "Solver", list(SOLVERS), list(SOLVERS).index(cfg["solver"]["type"]),
            help="Verfahren, das die Wege sucht. astar = A* auf einem Raster, danach geglättet.")
        c1, c2 = st.columns(2)
        solver_p["resolution"] = c1.number_input(
            "Rasterzelle (m)", 0.02, 1.0, float(solver_p.get("resolution", 0.05)), 0.01,
            help="Kantenlänge einer A*-Rasterzelle. Kleiner = genauer, findet auch enge Lücken, "
                 "aber deutlich langsamer.")
        solver_p["safety_margin"] = c2.number_input(
            "Sicherheitsabstand (m)", 0.0, 1.0, float(solver_p.get("safety_margin", 0.05)), 0.01,
            help="Zusätzlicher Abstand zu Hindernissen über den Roboterradius hinaus. "
                 "Im A*-Raster rot als Sperrzone sichtbar. Mit Fahrerprofilen gilt der Wert des Profils.")
        solver_p["max_paths"] = c1.number_input(
            "Max. Wege pro Paar", 1, 20, solver_p.get("max_paths", 5),
            help="Nur ohne Fahrerprofile: Höchstens so viele verschiedene Wege werden pro Pose gespeichert "
                 "(z. B. links oder rechts um eine Box).")
        solver_p["min_path_distance"] = c2.number_input(
            "Mindestabstand zweier Wege (m)", 0.0, 5.0, float(solver_p.get("min_path_distance", 0.5)), 0.1,
            help="Zwei Wege gelten erst als verschieden, wenn sie an ihrer weitesten Stelle "
                 "so weit auseinanderliegen (Hausdorff-Abstand). Sonst wird der zweite verworfen.")
        solver_p["max_length_ratio"] = c1.number_input(
            "Max. Länge × kürzester Weg", 1.0, 5.0, float(solver_p.get("max_length_ratio", 1.5)), 0.1,
            help="Umwege, die länger als dieses Vielfache des kürzesten Wegs sind, werden verworfen. "
                 "1,5 = höchstens 50 % länger.")
        solver_p["length_tau"] = c2.number_input(
            "Längengewichtung τ (m)", 0.05, 10.0, float(solver_p.get("length_tau", 1.0)), 0.1,
            help="Bestimmt das Gewicht jedes Wegs: w ∝ exp(−Umweg / τ). Kleiner τ = kurze Wege "
                 "stark bevorzugt. Großer τ = alle Wege fast gleich wichtig.")

    with st.expander("LiDAR"):
        c1, c2 = st.columns(2)
        lidar_p["n_beams"] = c1.number_input(
            "Strahlen", 1, 3600, lidar_p.get("n_beams", 1450),
            help="Anzahl Messstrahlen, gleichmäßig über das Sichtfeld verteilt. "
                 "Das ist auch die Länge des LiDAR-Vektors, den das Netz bekommt. "
                 "Echter Roboter: 1450.")
        lidar_p["max_range"] = c2.number_input(
            "Reichweite (m)", 0.5, 100.0, float(lidar_p.get("max_range", 12.0)), 0.5,
            help="Weiter entfernte Hindernisse sieht der LiDAR nicht. Echter Roboter: 12 m.")
        fov_deg = st.slider(
            "Sichtfeld (°)", 10, 360, int(round(np.rad2deg(lidar_p.get("fov", 2 * np.pi)))),
            help="Öffnungswinkel des Scans. 360° = Rundumsicht, kleiner = symmetrisch um die Fahrtrichtung.")
        lidar_p["fov"] = float(np.deg2rad(fov_deg))
        lidar_p["dropouts"] = st.toggle(
            "Messausfälle wie echter Sensor", lidar_p.get("dropouts", True),
            help="Ausfälle an Kanten (~3 cm), auf Flächen (häufiger bei streifendem Einfall und "
                 "großem Abstand) und in den vom Roboter verdeckten Sektoren (152–155°, 165–169°). "
                 "Werte aus den echten Aufnahmen in data/ gemessen, siehe Sensors/Lidar.py.")
        no_echo = st.radio(
            "Kein Echo speichern als", ["inf (wie echter Sensor)", "Reichweite"], horizontal=True,
            index=0 if lidar_p.get("no_return_value") is None else 1,
            help="Was im Datensatz steht, wenn ein Strahl nichts misst (nichts in Reichweite, "
                 "zu nah oder Ausfall). Der echte Sensor liefert inf.")
        lidar_p["no_return_value"] = None if no_echo.startswith("inf") else float(lidar_p["max_range"])

    with st.expander("Trajektorie", expanded=True):
        tc = {**TRAJECTORY_DEFAULTS, **cfg["trajectory"]}
        cfg["trajectory"] = tc
        tc["expert_sees"] = "scan" if st.toggle(
            "Experte kennt nur den Start-Scan", tc["expert_sees"] == "scan",
            help="An: A* plant nur mit den Hindernissen, die der LiDAR am Start sieht. Alles Verdeckte "
                 "gilt als frei. So hängt der Weg nur von dem ab, was auch das Netz sieht. "
                 "Aus: A* kennt die ganze Szene (auch Boxen hinter anderen Boxen).") else "scene"
        local = st.toggle(
            "Wege kürzen (lokaler Horizont)", tc["horizon"] == "local",
            help="An: Wege enden an der Sichtgrenze, am Ziel oder nach (Punkte − 1) × Abstand. "
                 "Fester Punktabstand, dahinter Maske = False. Aus: ganzer Weg bis zum Ziel.")
        tc["horizon"] = "local" if local else "full"
        c1, c2 = st.columns(2)
        tc["n_points"] = c1.number_input(
            "Punkte pro Weg", 2, 512, int(tc["n_points"]),
            help="Ausgabegröße des Netzes. Ganzer Weg: gleichmäßig bis zum Ziel verteilt. "
                 "Gekürzt: Punkte im festen Abstand, Horizont = (Punkte − 1) × Abstand.")
        if local:
            tc["spacing"] = c2.number_input(
                "Punktabstand (m)", 0.01, 1.0, float(tc["spacing"]), 0.01,
                help="Abstand zwischen zwei Wegpunkten.")
            st.caption(f"Horizont = {(tc['n_points'] - 1) * tc['spacing']:.2f} m")
            tc["cut_at_visibility"] = st.toggle(
                "An der Sichtgrenze abschneiden", bool(tc["cut_at_visibility"]),
                help="Der Weg endet, sobald der Roboterkreis den am Start gesehenen Freiraum verlässt.")

    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Hauptbereich: Dashboard
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load(path: str) -> dict:
    return load_dataset(path)


def pair_table(data: dict) -> pd.DataFrame:
    """Eine Zeile pro Pose (Paar aus Pose und Ziel)."""
    pairs, first, n_paths = np.unique(data["pair_id"], return_index=True, return_counts=True)
    shortest = [data["length"][data["pair_id"] == p].min() for p in pairs]
    n = len(data["pair_id"])
    return pd.DataFrame({
        "Paar": pairs,
        "Szene": data["scene_id"][first],
        "Fahrt": data.get("episode_id", data["pair_id"])[first],
        "Schritt": data.get("step", np.zeros(n, dtype=int))[first],
        "versetzt": data.get("perturbed", np.zeros(n, dtype=bool))[first],
        "v0 (m/s)": data.get("v0", np.zeros(n, dtype=np.float32))[first],
        "Wege": n_paths,
        "Luftlinie (m)": np.hypot(*data["goal_rel"][first, :2].T),
        "kürzester Weg (m)": shortest,
    })


def profile_names(data: dict, i: int) -> str:
    """Namen der Fahrerprofile, die Sample i fahren."""
    names = data["meta"].get("profiles") or []
    if not names or "profiles" not in data:
        return "–"
    return ", ".join(n for k, n in enumerate(names) if (int(data["profiles"][i]) >> k) & 1)


def tab_overview(data: dict, pairs: pd.DataFrame):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Verschiedene Wege pro Paar**")
        st.bar_chart(pairs["Wege"].value_counts().sort_index(), x_label="Wege pro Paar", y_label="Anzahl Paare")
    with c2:
        st.markdown("**Länge aller Wege**")
        counts, edges = np.histogram(data["length"], bins=20)
        st.bar_chart(pd.Series(counts, index=np.round((edges[:-1] + edges[1:]) / 2, 1)),
                     x_label="Weglänge (m)", y_label="Anzahl Wege")
    st.markdown("**Alle Paare** (Tabelle sortierbar per Klick auf die Spalte)")
    st.dataframe(pairs, hide_index=True, width="stretch", height=300,
                 column_config={c: st.column_config.NumberColumn(format="%.2f")
                                for c in ("Luftlinie (m)", "kürzester Weg (m)")})


def tab_explorer(data: dict, pairs: pd.DataFrame):
    meta = data["meta"]
    c1, c2, c3 = st.columns([2, 3, 2])
    scene = c1.selectbox("Szene", sorted(pairs["Szene"].unique()))
    in_scene = pairs[pairs["Szene"] == scene]
    episode = c1.selectbox("Fahrt", sorted(in_scene["Fahrt"].unique()),
                           help="Eine Fahrt = ein Start und ein Ziel. Mit Rollout fährt der Roboter "
                                "Schritt für Schritt, jede Pose ist ein eigenes Beispiel.")
    in_ep = in_scene[in_scene["Fahrt"] == episode].sort_values(["Schritt", "versetzt"])
    labels = {int(r["Paar"]): f"Schritt {int(r['Schritt'])}{' (versetzt)' if r['versetzt'] else ''} · "
                              f"v = {r['v0 (m/s)']:.2f} m/s · {int(r['Wege'])} Wege" for _, r in in_ep.iterrows()}
    keys = list(labels)
    pair = keys[0] if len(keys) == 1 else c2.select_slider(
        "Pose", keys, format_func=labels.get,
        help="Pose innerhalb der Fahrt. Versetzte Posen liegen leicht neben dem Weg.")
    show_grid = c3.toggle("A*-Raster", value=True, help="Rot = dort darf der Robotermittelpunkt nicht hin "
                                                         "(Hindernis + Radius + Sicherheitsabstand)")
    show_lidar = c3.toggle("LiDAR (rechts)", value=True)

    idx = np.flatnonzero(data["pair_id"] == pair)
    lengths = data["length"][idx]
    paths = pd.DataFrame({
        "Farbe": [PATH_COLORS[k % len(PATH_COLORS)] for k in range(len(idx))],
        "Weg": np.arange(1, len(idx) + 1),
        "Länge (m)": lengths,
        "× kürzester": lengths / lengths.min(),
        "Gewicht": data["weight"][idx],
        "Fahrerprofile": [profile_names(data, i) for i in idx],
    })
    show = st.multiselect("Wege anzeigen", list(range(len(idx))), default=list(range(len(idx))),
                          format_func=lambda k: f"Weg {k + 1}")
    if not show:
        st.info("Mindestens einen Weg auswählen.")
        return

    fig, (ax_w, ax_v) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    plot_pair(ax_w, ax_v, data, int(pair), _lidar_from_meta(meta) if show_lidar else None,
              _solver_from_meta(meta) if show_grid else None, show=show)
    if "episode_id" in data:
        on_ep = (data["episode_id"] == episode) & ~data["perturbed"]
        ax_w.plot(data["start"][on_ep, 0], data["start"][on_ep, 1], "k.", ms=4, zorder=5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Links: Weltansicht, schwarze Punkte = Posen dieser Fahrt. Rechts: Fahrzeugframe an der Pose "
               "(x nach vorne, y nach links). Linienbreite = Gewicht.")

    st.dataframe(paths.style.map(lambda c: f"background-color: {c}; color: {c}", subset=["Farbe"]),
                 hide_index=True, width="stretch",
                 column_config={"Länge (m)": st.column_config.NumberColumn(format="%.2f"),
                                "× kürzester": st.column_config.NumberColumn(format="%.2f"),
                                "Gewicht": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0,
                                                                           format="%.2f")})


def tab_data(data: dict):
    rows = []
    for key, v in data.items():
        if isinstance(v, np.ndarray):
            first = np.round(v[0].reshape(-1)[:5].astype(float), 3).tolist()
            rows.append({"Array": key, "Form": str(v.shape), "Typ": str(v.dtype),
                         "erstes Sample": str(first) + (" …" if v[0].size > 5 else "")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("1 Sample = 1 Weg. Alle Wege eines Paars teilen sich dieselben Sensordaten. "
               "Format: siehe Dataset_Format.py")


def page_generate():
    """Seite 1: Config einstellen, Datensatz generieren, Dashboard."""
    with st.sidebar:
        st.header("Config")
        config_files = sorted(glob.glob(os.path.join(HERE, "configs", "*.json")))
        config_file = st.selectbox(
            "Startwerte aus", config_files, format_func=os.path.basename,
            help="Config-Datei aus configs/, deren Werte unten vorausgefüllt werden. Änderungen hier verändern "
                 "die Datei nicht, sie werden nur im neuen Datensatz gespeichert.")
        with open(config_file, encoding="utf-8") as f:
            config = config_form(json.load(f))

        if st.button("Datensatz generieren", type="primary", width="stretch"):
            bar = st.progress(0.0, text="Generiere …")
            t0 = time.time()
            arrays, scenes, meta = generate(
                config, verbose=False,
                on_scene=lambda i, n: bar.progress(i / n, text=f"Szene {i}/{n}  ({time.time() - t0:.0f} s)"))
            meta["config_file"] = os.path.basename(config_file) + " (App)"
            meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
            out = new_dataset_path()
            os.makedirs(os.path.dirname(out), exist_ok=True)
            save_dataset(out, arrays, scenes, meta)
            bar.empty()
            st.success(f"Gespeichert: {os.path.basename(out)}  ({time.time() - t0:.0f} s)")
            st.session_state["dataset"] = out

    st.title("Datensatz-Dashboard")
    datasets = sorted(glob.glob(os.path.join(HERE, "Test_Sets", "*.npz")), reverse=True)  # neuester zuerst
    if not datasets:
        st.info("Noch kein Datensatz vorhanden. Links einstellen und auf **Datensatz generieren** klicken.")
        return

    current = st.session_state.get("dataset", datasets[0])
    path = st.selectbox("Datensatz", datasets, datasets.index(current) if current in datasets else 0,
                        format_func=os.path.basename)
    st.session_state["dataset"] = path
    data = load(path)
    meta = data["meta"]
    pairs = pair_table(data)
    st.caption(f"erzeugt {meta.get('created', '?')} · Startwerte aus {meta.get('config_file', '?')}")

    m = st.columns(6)
    m[0].metric("Szenen", len(data["scenes"]))
    m[1].metric("Fahrten", meta.get("n_episodes", len(pairs)),
                help=f"Start + Ziel. Abgebrochen (kein Fortschritt): {meta.get('n_episodes_stuck', 0)}")
    m[2].metric("Posen", len(pairs), help="Pose + Ziel = ein Beispiel für das Netz (mit einem oder mehreren Wegen)")
    m[3].metric("ohne Lösung", meta["n_pairs_failed"], help="Posen, für die der Experte keinen Weg fand (verworfen)")
    m[4].metric("Samples", len(data["weight"]), help="1 Sample = 1 Weg")
    m[5].metric("Ø Wege pro Pose", f"{pairs['Wege'].mean():.1f}")

    t1, t2, t3, t4 = st.tabs(["Trajektorien", "Übersicht", "Config", "Daten"])
    with t1:
        tab_explorer(data, pairs)
    with t2:
        tab_overview(data, pairs)
    with t3:
        st.json(meta["config"])
    with t4:
        tab_data(data)


pages = st.navigation([
    st.Page(page_generate, title="Datensatz generieren", icon=":material/database:", default=True),
    st.Page(page_preprocessing, title="Preprocessing", icon=":material/timeline:", url_path="preprocessing"),
    st.Page(page_training, title="Training", icon=":material/model_training:", url_path="training"),
], position="top")
pages.run()
