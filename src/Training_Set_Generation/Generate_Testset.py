"""
Generate_Testset.py — Trainingsdatensatz erzeugen.

Ablauf pro Szene:
    1. Szene würfeln (Szenengenerator aus der Config)
    2. pairs.per_scene Fahrten: zufälliger Start (zufällige Ausrichtung) und Ziel
    3. Pro Pose der Fahrt ein "Paar" (Pose + Ziel):
       a) Experte plant von der Pose zum Ziel
            trajectory.expert_sees = "scene": kennt die ganze Szene
                                     "scan":  kennt nur, was der Scan an der Pose zeigt
                                              (Scenes/Observed_Scene.py)
            profiles (optional): ein Weg pro Fahrerprofil (z. B. knapp an Boxen vorbei,
                                 vorsichtig, mittig). Gleiche Wege werden zusammengelegt,
                                 Gewicht = Anteil der Profile, die ihn fahren.
            ohne profiles:       mehrere Wege per Strafkosten, gewichtet nach Länge
       b) trajectory.horizon = "full":  ganzer Weg, n_points Punkte gleichmäßig verteilt
                               "local": Weg an Sichtgrenze / Ziel / (n_points-1)*spacing
                                        gekürzt, fester Punktabstand, Maske für den Rest
                                        (Trajectory_Horizon.py)
       c) Sensoren messen an der Pose (Fahrzeug steht)
       d) Pro Weg ein Sample: (Sensordaten, Ziel relativ, Weg relativ, Maske, Gewicht)
    4. rollout.enabled: Das Fahrzeug fährt rollout.step Meter auf dem Weg des
       Fahrerprofils dieser Fahrt (höchstens bis zur Sichtgrenze), richtet sich in
       Fahrtrichtung aus und plant neu, bis das Ziel erreicht ist. So entstehen
       Samples aus Lagen, in denen der Roboter im Betrieb wirklich steht: unterwegs,
       mitten im Ausweichen, kurz vor dem Ziel.
       Mit Wahrscheinlichkeit rollout.perturb_prob gibt es zusätzlich ein Sample
       von einer seitlich versetzten und verdrehten Pose (lernt zurückzufinden).
       Die Fahrt selbst geht von der unversetzten Pose weiter.

Rechteckprüfung (config["car"]["rechteck"], Maße und Puffer in fahrzeug.py): A* plant
mit dem Innenkreis, danach muss der gespeicherte Teil des Wegs mit dem Rechteck frei
sein (gegen die Hindernisse, die auch der Experte kennt). Sonst plant A* mit mehr
Abstand neu, bis zum Außenkreis. Klappt auch das nicht, reicht ein kleinerer Puffer
(TIGHT_BUFFERS), berühren darf der Roboter nie. Sonst wird der Weg verworfen.
Steht das Fahrzeug, muss auch die Drehung auf der Stelle in die erste Fahrtrichtung
ohne Berührung gehen. Gedrehte Extra-Posen (rollout.turn_prob) bekommen deshalb nur
Richtungen, aus denen das möglich ist: viel Platz = jede, wenig Platz = nur manche.

Keine Fahrbarkeitsprüfung. Das Format steht in Dataset_Format.py.

Aufruf (aus dem Ordner Training_Set_Generation):
    python Generate_Testset.py                                   # configs/default.json
    python Generate_Testset.py --config configs/mein_test.json
    python Generate_Testset.py --n-scenes 5                      # schneller Test

Gespeichert wird unter Test_Sets/<Datum_Uhrzeit>.npz. Die benutzte Config
steht im Datensatz unter meta["config"].
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

from Car_Model import CarConfig, VehicleState, vehicle_to_world, world_to_vehicle, wrap_angle
from Dataset_Format import save_dataset
from fahrzeug import Fahrzeug, drehung_frei, freiraum, pfad_frei, rand_punkte
from Scenes import SCENES
from Scenes.Observed_Scene import ObservedScene
from Sensors import SENSORS
from Solvers import SOLVERS
from Solvers.Base_Solver import resample_polyline
from Trajectory_Horizon import END_GOAL, END_STOP, cut_and_sample, merge_similar, points_at, visibility_cut
from Trajectory_Profile import ProfileConfig, drive_along, start_feasible, state_at

HERE = os.path.dirname(os.path.abspath(__file__))

# Defaults für config["trajectory"]; ältere Configs ohne diese Felder erzeugen ganze Wege wie bisher
TRAJECTORY_DEFAULTS = {
    "n_points": 32,
    "horizon": "full",            # "full" | "local"
    "spacing": 0.1,               # m, Punktabstand bei "local"
    "expert_sees": "scene",       # "scene" | "scan"
    "cut_at_visibility": True,    # bei "local": an der Sichtgrenze abschneiden
    "merge_distance": 0.2,        # m, gekürzte Wege, die so nah beieinander liegen, werden eins
    "min_length": 0.3,            # m, kürzere gültige Stücke werden verworfen
}

# Defaults für config["rollout"]; ohne diesen Eintrag nur ein Paar pro Fahrt (der Start)
ROLLOUT_DEFAULTS = {
    "enabled": False,
    "step": 0.4,                  # m, so weit fährt das Fahrzeug bis zur nächsten Planung
    "max_steps": 30,              # höchstens so viele Posen pro Fahrt
    "perturb_prob": 0.0,          # Anteil der Posen mit zusätzlichem versetztem Sample
    "perturb_lateral": 0.15,      # m, seitlicher Versatz gleichverteilt in [-x, x]
    "perturb_yaw_deg": 30.0,      # Grad, Verdrehung gleichverteilt in [-x, x]
    "stop_prob": 0.0,             # Anteil der Posen, an denen das Fahrzeug steht (v = 0, alle Wege erlaubt)
    "use_speed": False,           # True: Fahrzeug hat an jeder Pose eine Geschwindigkeit (v0, omega0).
                                  #       Fährt es, gelten nur Wege, die aus v0 heraus fahrbar sind
                                  #       (Trajectory_Profile.start_feasible). Umdrehen = erst anhalten.
    "max_dev": 0.1,               # m, so weit darf die in Fahrtrichtung beginnende Kurve vom Weg abweichen
    "start_v": [0.0, 0.0],        # m/s, Geschwindigkeit am Start jeder Fahrt, gleichverteilt (nur mit use_speed)
    # Experte mit Gedächtnis (alle aus = Verhalten wie bisher):
    "memory": False,              # True: Trefferpunkte aller Scans der Fahrt bleiben Hindernisse (nur expert_sees=scan)
    "commit_ratio": 0.0,          # > 0: an der bisherigen Route festhalten, solange sie frei ist und keine neue
                                  #      Route kürzer als commit_ratio * Restlänge ist (z. B. 0.8). 0 = aus
    "commit_update": False,       # True: nur die Seite der alten Route behalten (links/rechts am Hindernis vorbei).
                                  #       Führt ein neuer Weg auf derselben Seite vorbei, gilt der neue
    "stop_label": False,          # True: findet der Experte keinen Weg, wird "stehen bleiben" gespeichert
                                  #       (alle Punkte (0, 0), end_reason = Stopp) und die Fahrt endet
    "stall_window": 0,            # > 0: Pendelfilter. Wird in den letzten stall_window Schritten mindestens
    "stall_max": 3,               #      stall_max-mal der Restweg nicht kürzer, endet die Fahrt und die Posen
                                  #      dieser Schritte werden verworfen
    "turn_prob": 0.0,             # > 0: an so einem Anteil der Posen zusätzlich ein Sample "steht, beliebig gedreht":
                                  #      gleiche Stelle, Richtung gleichverteilt über 360°, v0 = 0, mit turn_omega_prob
                                  #      ein omega0 != 0 (dreht gerade auf der Stelle). Lehrt Wenden und Ziele hinten
    "turn_omega_prob": 0.5,       # Anteil dieser Samples mit omega0 gleichverteilt in [-omega_max, omega_max]
    "label_blocked": False,       # True: ist beim Fahren kein Weg aus v0 heraus fahrbar, trotzdem an dieser Pose die
                                  #       Wege speichern, die nur zu schnell sind (Richtung passt, mit Abbremsen
                                  #       fahrbar). Lehrt "schnell, Hindernis direkt voraus". Danach wird wie bisher
                                  #       gebremst
}

# Defaults für config["vehicle"]: Grenzen des Fahrzeugs für Geschwindigkeitsprofil und Fahrbarkeit
# (Felder von Trajectory_Profile.ProfileConfig)
VEHICLE_DEFAULTS = {
    "v_max": 0.8, "a_max": 0.5, "d_max": 0.8, "omega_max": 1.5, "a_lat_max": 0.6, "alpha_max": 2.0,
    "smoothing": 1.0, "knot_spacing": 0.2,
}
V_MOVING = 0.05                   # m/s, darüber gilt das Fahrzeug als fahrend

# config["profiles"]: Fahrerprofile. Jeder Eintrag überschreibt Solver-Parameter, z. B.
#   {"name": "vorsichtig", "safety_margin": 0.2}
#   {"name": "mittig", "clearance_weight": 2.0, "clearance_range": 0.6}
# "weight" (optional, Default 1) = wie häufig dieses Profil vorkommt.
PROFILE_KEYS_IGNORED = ("name", "weight")

TURN_TRIES = 50                   # gedrehte Extra-Pose: so oft eine Richtung würfeln, aus der die Drehung frei ist
TIGHT_BUFFERS = (0.5, 0.2)        # geht es mit vollem Puffer nirgends weiter: Anteile des Puffers, die dann reichen
REPLAN_STEPS = 3                  # Rechteckprüfung nicht bestanden: so oft mit mehr Abstand neu planen


def trajectory_config(config: dict) -> dict:
    tc = {**TRAJECTORY_DEFAULTS, **config.get("trajectory", {})}
    if tc["horizon"] not in ("full", "local") or tc["expert_sees"] not in ("scene", "scan"):
        raise ValueError(f"Ungültige trajectory-Config: {tc}")
    return tc


def rollout_config(config: dict) -> dict:
    return {**ROLLOUT_DEFAULTS, **config.get("rollout", {})}


def vehicle_config(config: dict) -> ProfileConfig:
    return ProfileConfig(**{**VEHICLE_DEFAULTS, **config.get("vehicle", {})})


# ─────────────────────────────────────────────────────────────────────────────
# Bausteine aus der Config
# ─────────────────────────────────────────────────────────────────────────────
def fahrzeug_config(config: dict) -> Fahrzeug | None:
    """Rechteck des Fahrzeugs, None = nur Kreis (ältere Configs).
    config["car"]["rechteck"]: true = Maße aus fahrzeug.py, oder {"puffer": 0.08, ...} zum Überschreiben."""
    r = config.get("car", {}).get("rechteck")
    if not r:
        return None
    return Fahrzeug(**(r if isinstance(r, dict) else {}))


def car_config(config: dict) -> CarConfig:
    """Fahrzeugkreis. Mit Rechteck = Innenkreis ohne Puffer; den Puffer bringt safety_margin."""
    fz = fahrzeug_config(config)
    if fz is not None:
        return CarConfig(radius=fz.innenradius - fz.puffer)
    return CarConfig(**{k: v for k, v in config.get("car", {}).items() if k != "rechteck"})


def solver_params(config: dict) -> dict:
    """Solver-Parameter; mit Rechteck ist der Sicherheitsabstand mindestens der Puffer."""
    params = dict(config["solver"].get("params", {}))
    fz = fahrzeug_config(config)
    if fz is not None:
        params["safety_margin"] = max(float(params.get("safety_margin", 0.0)), fz.puffer)
    return params


def build(config: dict):
    """Szenengenerator, Solver und Sensoren aus der Config erzeugen."""
    car = car_config(config)
    scene_gen = SCENES[config["scene"]["type"]](**config["scene"].get("params", {}))
    solver = SOLVERS[config["solver"]["type"]](car, **solver_params(config))
    sensors = [SENSORS[s["type"]](**s.get("params", {})) for s in config["sensors"]]
    names = [s.name for s in sensors]
    if len(set(names)) != len(names):
        raise ValueError(f"Sensornamen müssen eindeutig sein: {names}")
    return car, scene_gen, solver, sensors


@dataclass
class Plan:
    """Ein Weg des Experten von einer Pose zum Ziel."""

    waypoints: np.ndarray     # [K, 2] Weltframe, erster Punkt = Pose, letzter = Ziel
    length: float             # m
    weight: float             # Anteil an allen Wegen dieser Pose, Summe = 1
    profile: int              # Index in config["profiles"], -1 ohne Profile


def same_side(a: np.ndarray, b: np.ndarray, points: np.ndarray) -> bool:
    """Führen zwei Wege mit gleichem Start und Ziel auf derselben Seite an allen Hindernissen vorbei?
    Ja, wenn zwischen ihnen (im Polygon aus beiden Wegen) kein Hindernispunkt liegt."""
    p = np.vstack([a, b[::-1]])
    q = np.roll(p, -1, axis=0)
    inside = np.zeros(len(points), dtype=bool)
    for (x0, y0), (x1, y1) in zip(p, q):
        if y0 == y1:
            continue
        cross = (y0 > points[:, 1]) != (y1 > points[:, 1])
        inside ^= cross & (points[:, 0] < x0 + (points[:, 1] - y0) * (x1 - x0) / (y1 - y0))
    return not inside.any()


class Expert:
    """Plant von einer Pose zum Ziel.

    Ohne Profile: der Solver aus der Config, Alternativen per Strafkosten.
    Mit Profilen: pro Profil ein Solver mit eigenen Parametern, je ein Weg
    (oder profile["max_paths"]). Kommt ein Profil mit seinem Sicherheitsabstand
    nicht aus der Startlage heraus, plant es mit dem Abstand, der dort noch geht.
    Mit Rechteck: siehe _solve.
    """

    def __init__(self, config: dict, car: CarConfig):
        self.car = car
        self.solver_cls = SOLVERS[config["solver"]["type"]]
        self.base = solver_params(config)
        self.fahrzeug = fahrzeug_config(config)
        self.rejected = False       # hat die Rechteckprüfung beim letzten Aufruf Wege verworfen?
        self.n_replanned = 0        # Wege erst mit mehr Abstand gefunden
        self.n_tight = 0            # Wege nur mit verkleinertem Puffer frei
        self.default_solver = self.solver_cls(car, **self.base)
        self.profiles = list(config.get("profiles") or [])
        w = np.array([float(p.get("weight", 1.0)) for p in self.profiles])
        self.profile_weights = w / w.sum() if len(w) else w
        self.names = [p.get("name", f"Profil {k}") for k, p in enumerate(self.profiles)]

    def _solve(self, params: dict, world, start, goal, path_ok) -> list:
        """Ein Solver-Lauf. Mit path_ok (Rechteckprüfung) bleiben nur Wege, die sie bestehen. Besteht
        keiner, plant A* mit mehr Abstand neu, höchstens bis zum Außenkreis. Hilft auch das nicht, gilt
        für die gefundenen Wege ein kleinerer Puffer (TIGHT_BUFFERS)."""
        sols = self.solver_cls(self.car, **params).solve(world, start, goal)
        if path_ok is None or not sols:
            return sols
        fz = self.fahrzeug
        extra = np.linspace(0.0, fz.aussenradius - fz.innenradius, REPLAN_STEPS + 1)[1:]

        def passing(sols, share=1.0):
            ok = [s for s in sols if path_ok(s.waypoints, share)]
            total = sum(s.weight for s in ok)
            for s in ok:
                s.weight /= total
            return ok

        tried = []
        for k in range(REPLAN_STEPS + 1):
            ok = passing(sols)
            if ok:
                self.n_replanned += k > 0
                return ok
            tried.append(sols)
            if k < REPLAN_STEPS:
                margin = params["safety_margin"] + float(extra[k])
                sols = self.solver_cls(self.car, **{**params, "safety_margin": margin}).solve(world, start, goal)
        for share in TIGHT_BUFFERS:
            for sols in reversed(tried):                     # zuerst die Wege mit dem größten Abstand
                ok = passing(sols, share)
                if ok:
                    self.n_tight += 1
                    return ok
        self.rejected = True
        return []

    def alternatives(self, world, start, goal, path_ok=None) -> list[Plan]:
        """Mehrere verschiedene Wege per Strafkosten, ohne Fahrerprofil."""
        self.rejected = False
        return [Plan(s.waypoints, s.length, s.weight, -1) for s in self._solve(self.base, world, start, goal, path_ok)]

    def solve(self, world, start: np.ndarray, goal: np.ndarray, path_ok=None) -> list[Plan]:
        """path_ok(waypoints, share) -> bool (share = Anteil des Puffers): Prüfung mit dem Rechteck, None = nur Kreis."""
        if not self.profiles:
            return self.alternatives(world, start, goal, path_ok)

        self.rejected = False
        tight = float(min(world.clearance(start[:2]), world.clearance(goal[:2]))) - self.car.radius - 0.01
        plans: list[Plan] = []
        for k, prof in enumerate(self.profiles):
            params = {**self.base, "max_paths": 1,
                      **{a: b for a, b in prof.items() if a not in PROFILE_KEYS_IGNORED}}
            margin = float(params.get("safety_margin", 0.05))
            if self.fahrzeug is not None:
                margin = max(margin, self.fahrzeug.puffer)
            for m in dict.fromkeys([margin, min(margin, max(tight, 0.0))]):   # erst normal, dann enger
                sols = self._solve({**params, "safety_margin": m}, world, start, goal, path_ok)
                if sols:
                    plans += [Plan(s.waypoints, s.length, self.profile_weights[k] * s.weight, k) for s in sols]
                    break
        if not plans:
            return []
        ratio = float(self.base.get("max_length_ratio", 1.5))
        shortest = min(p.length for p in plans)
        plans = [p for p in plans if p.length <= ratio * shortest + 1e-9]
        total = sum(p.weight for p in plans)
        for p in plans:
            p.weight /= total
        return plans


def sample_pair(scene, rng, min_dist: float, min_clearance: float, max_tries: int = 200):
    """Zufällige Start- und Zielpose mit Freiraum und Mindestabstand. None, wenn nichts gefunden."""
    xmin, xmax, ymin, ymax = scene.bounds
    m = min_clearance

    def free_point():
        for _ in range(max_tries):
            p = rng.uniform([xmin + m, ymin + m], [xmax - m, ymax - m])
            if scene.clearance(p) >= m:
                return p
        return None

    start_xy = free_point()
    if start_xy is None:
        return None
    for _ in range(max_tries):
        goal_xy = free_point()
        if goal_xy is not None and np.hypot(*(goal_xy - start_xy)) >= min_dist:
            heading = float(np.arctan2(*(goal_xy - start_xy)[::-1]))
            start = np.array([*start_xy, rng.uniform(-np.pi, np.pi)])
            goal = np.array([*goal_xy, heading])
            return start, goal
    return None


def perturb_pose(pose: np.ndarray, scene, car: CarConfig, rc: dict, rng, tries: int = 20, pose_ok=None):
    """Pose seitlich versetzen und verdrehen. None, wenn keine freie Lage gefunden.
    pose_ok(pose) -> bool: zusätzliche Prüfung mit dem Rechteck."""
    normal = np.array([-np.sin(pose[2]), np.cos(pose[2])])
    for _ in range(tries):
        p = pose[:2] + rng.uniform(-rc["perturb_lateral"], rc["perturb_lateral"]) * normal
        if scene.clearance(p) >= car.radius + 0.05 and scene.in_bounds(p, margin=car.radius):
            yaw = wrap_angle(pose[2] + np.deg2rad(rng.uniform(-rc["perturb_yaw_deg"], rc["perturb_yaw_deg"])))
            if pose_ok is None or pose_ok([*p, yaw]):
                return np.array([*p, yaw])
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Generierung
# ─────────────────────────────────────────────────────────────────────────────
def new_dataset_path() -> str:
    """Neuer Dateiname aus dem Erzeugungszeitpunkt, z. B. Test_Sets/2026-11-17_14-32-05.npz"""
    return os.path.join(HERE, "Test_Sets", time.strftime("%Y-%m-%d_%H-%M-%S") + ".npz")


def generate(config: dict, verbose: bool = True, on_scene=None):
    """on_scene(i, n): optional, wird nach jeder Szene aufgerufen (Fortschrittsanzeige der App)."""
    car, scene_gen, _, sensors = build(config)
    expert = Expert(config, car)
    fahrzeug = expert.fahrzeug                               # None = nur Kreis
    rng = np.random.default_rng(config["seed"])
    pairs_cfg = config["pairs"]
    tc = trajectory_config(config)
    rc = rollout_config(config)
    vcfg = vehicle_config(config)
    n_points = tc["n_points"]
    lidar = next((s for s in sensors if s.name == "lidar"), None)
    needs_scan = tc["expert_sees"] == "scan" or (tc["horizon"] == "local" and tc["cut_at_visibility"])
    if needs_scan and lidar is None:
        raise ValueError("expert_sees='scan' bzw. cut_at_visibility braucht einen LiDAR in config['sensors']")

    keys = ("goal_rel", "traj", "mask", "traj_length", "end_reason", "weight", "length", "start", "goal",
            "scene_id", "pair_id", "episode_id", "step", "perturbed", "profile", "profiles", "v0", "omega0")
    samples = {k: [] for k in keys}
    obs = {s.name: [] for s in sensors}
    stats = {"merged": 0, "too_short": 0, "failed": 0, "pairs": 0, "infeasible_paths": 0, "forced_stops": 0,
             "continued_on_alternative": 0, "slowed_down": 0, "labeled_blocked": 0,
             "committed": 0, "commit_updated": 0, "stops": 0, "stalled": 0, "stalled_dropped": 0,
             "rect_rejected": 0, "rect_contact": 0}
    scenes = []
    episode_id = 0
    n_stuck = 0
    t0 = time.time()

    @dataclass
    class Candidate:
        """Ein Weg, der als Sample gespeichert wurde (zum Weiterfahren im Rollout)."""
        points: np.ndarray      # gültige Punkte im Fahrzeugframe der Pose
        length: float           # Länge des ganzen Wegs bis zum Ziel
        profile: int
        weight: float
        route: np.ndarray       # ganzer geplanter Weg im Weltframe (für commit_ratio)

    def route_remainder(route: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """Rest der bisherigen Route ab dem Punkt, der der Pose am nächsten liegt (Pose vorangestellt)."""
        fine = resample_polyline(route, spacing=0.05)
        k = int(np.argmin(np.linalg.norm(fine - pose[:2], axis=1)))
        return np.vstack([pose[:2], fine[k + 1:]]) if k + 1 < len(fine) else np.vstack([pose[:2], fine[-1:]])

    def cut_path(waypoints, observed):
        """Gespeicherter Teil des Wegs: Punkte [n_points, 2], Maske, Länge, Endgrund."""
        if tc["horizon"] == "full":
            return (resample_polyline(waypoints, n=n_points), np.ones(n_points, dtype=bool),
                    float(np.linalg.norm(np.diff(waypoints, axis=0), axis=1).sum()), END_GOAL)
        s_vis = visibility_cut(waypoints, observed, car.radius) if tc["cut_at_visibility"] else None
        return cut_and_sample(waypoints, n_points, tc["spacing"], s_vis)

    def can_continue(waypoints, pose, observed, v0):
        """Ist der gespeicherte Teil des Wegs aus der Fahrt mit v0 heraus fahrbar?"""
        pts, mask, _, _ = cut_path(waypoints, observed)
        return start_feasible(world_to_vehicle(pts[mask], pose), vcfg, v0, rc["max_dev"])[0]

    def rect_check(world, pose, observed, obstacles, standing):
        """Prüfung path_ok(waypoints, Anteil des Puffers) für den gespeicherten Teil des Wegs. Steht das Fahrzeug schon
        näher als der Puffer an einem Hindernis, gilt der Puffer, der dort noch da ist: die Lage am Start
        kann der Weg nicht ändern. Berühren darf es nie.
        standing: Das Fahrzeug steht und dreht sich erst in die Fahrtrichtung, auch das muss frei sein."""
        pts = world.points if world is observed else obstacles
        here = freiraum(fahrzeug, pose, pts)

        def path_ok(waypoints, share=1.0):
            cut, mask, _, _ = cut_path(waypoints, observed)
            path = cut[mask]
            ahead = np.flatnonzero(np.linalg.norm(path - path[0], axis=1) >= 0.04)
            if len(ahead) == 0:
                return True                                  # kein Weg, der gespeichert wird (zu kurz)
            d = path[ahead[0]] - path[0]
            heading = float(np.arctan2(d[1], d[0]))
            if standing and not drehung_frei(fahrzeug, pose, heading, obstacles):
                return False
            start = min(here, freiraum(fahrzeug, [*path[0], heading], pts))
            if start < 0:
                return False
            return pfad_frei(replace(fahrzeug, puffer=min(share * fahrzeug.puffer, max(start - 1e-6, 0.0))), path, pts)
        return path_ok

    def free_turn_yaw(pose, cands, obstacles):
        """Zufällige Richtung (360°), aus der sich das Fahrzeug an der Pose in die Richtung des Wegs drehen
        kann, ohne anzustoßen. None, wenn keine gefunden."""
        points = max(cands, key=lambda c: c.weight).points
        ahead = np.flatnonzero(np.linalg.norm(points, axis=1) >= 0.04)
        for _ in range(TURN_TRIES):
            yaw = rng.uniform(-np.pi, np.pi)
            if fahrzeug is None or len(ahead) == 0:
                return yaw
            x, y = points[ahead[0]]
            if drehung_frei(fahrzeug, [*pose[:2], yaw], pose[2] + np.arctan2(y, x), obstacles):
                return yaw
        return None

    def store_stop(scene, scene_id, pose, goal, step, perturbed):
        """Kein Weg: "stehen bleiben" speichern (alle Punkte auf (0, 0), nur der erste gilt)."""
        state = VehicleState.standing(pose)
        for s in sensors:
            s.reset(rng)
            obs[s.name].append(s.observe(scene, state, rng))
        mask = np.zeros(n_points, dtype=bool); mask[0] = True
        for key, val in (("traj", np.zeros((n_points, 2))), ("mask", mask), ("traj_length", 0.0),
                         ("end_reason", END_STOP), ("goal_rel", np.array([*world_to_vehicle(goal[:2], pose),
                                                                           wrap_angle(goal[2] - pose[2])])),
                         ("weight", 1.0), ("length", 0.0), ("start", pose), ("goal", goal), ("scene_id", scene_id),
                         ("pair_id", stats["pairs"]), ("episode_id", episode_id), ("step", step),
                         ("perturbed", perturbed), ("profile", -1), ("profiles", 0), ("v0", 0.0), ("omega0", 0.0)):
            samples[key].append(val)
        stats["pairs"] += 1
        stats["stops"] += 1

    def add_pair(scene, scene_id, pose, goal, step, perturbed, v0=0.0, w0=0.0, mem=None, prev=None):
        """Experte plant von pose zum Ziel, Samples anhängen.
        mem:  Gedächtnis der Fahrt {"points": ...} (rollout.memory) oder None
        prev: (Route im Weltframe, Profil) der bisherigen Fahrt (rollout.commit_ratio) oder None
        Rückgabe: Liste der gespeicherten Wege (Candidate); ("blocked", v_ok) wenn das Fahrzeug fährt und
        kein Weg aus v0 heraus fahrbar ist (v_ok = Geschwindigkeit, bei der einer ginge, 0 = erst anhalten);
        "stop" wenn es keinen Weg gibt und rollout.stop_label "stehen bleiben" gespeichert hat;
        None wenn es keinen Weg gibt."""
        if fahrzeug is not None and freiraum(fahrzeug, pose, obstacles) < 0:
            stats["rect_contact"] += 1                       # so kann der Roboter nicht stehen
            stats["failed"] += 1
            return None
        observed = ObservedScene.from_lidar(scene, lidar, pose) if needs_scan else None
        if mem is not None and observed is not None:
            seen = observed.remember(mem["points"])
            if not perturbed:                       # nur tatsächlich angefahrene Posen erweitern das Gedächtnis
                mem["points"] = seen
        world = observed if tc["expert_sees"] == "scan" else scene
        path_ok = rect_check(world, pose, observed, obstacles, v0 <= V_MOVING) if fahrzeug is not None else None
        plans = expert.solve(world, pose, goal, path_ok)
        rejected = expert.rejected and not plans
        if prev is not None and rc["commit_ratio"] > 0:
            rest = route_remainder(prev[0], pose)
            rest_len = float(np.linalg.norm(np.diff(rest, axis=0), axis=1).sum())
            fine = resample_polyline(rest, spacing=0.05) if len(rest) > 1 else rest
            free = (np.min(world.clearance(fine)) >= car.radius + 0.03) and bool(np.all(world.in_bounds(fine, car.radius)))
            free = free and (path_ok is None or path_ok(rest))
            if free and rest_len > 0.1 and (not plans or min(p.length for p in plans) >= rc["commit_ratio"] * rest_len):
                new = None
                if rc["commit_update"]:                      # alte Seite, aber neu geplant (hält besser Abstand)
                    known = observed.points if observed is not None else rand_punkte(scene.box_corners())
                    new = next((p for p in plans if same_side(rest, p.waypoints, known)
                                and (v0 <= V_MOVING or can_continue(p.waypoints, pose, observed, v0))), None)
                plans = [replace(new, weight=1.0) if new is not None else Plan(rest, rest_len, 1.0, prev[1])]
                stats["committed"] += new is None
                stats["commit_updated"] += new is not None
        moving = v0 > V_MOVING
        if not plans:
            if moving and rc["stop_label"]:
                return ("blocked", 0.0)                  # erst anhalten, dann "stehen bleiben"
            if rejected:                                 # Weg vorhanden, aber zu eng fürs Rechteck: kein Label
                stats["rect_rejected"] += 1
                stats["failed"] += 1
                return None
            if rc["stop_label"]:
                store_stop(scene, scene_id, pose, goal, step, perturbed)
                return "stop"
            stats["failed"] += 1
            return None

        def prepare(plans):
            """Wege kürzen/abtasten; zu kurze und (beim Fahren) nicht fahrbare verwerfen."""
            trajs, masks, cut_lengths, reasons = [], [], [], []
            for pl in plans:
                pts, mask, s_cut, reason = cut_path(pl.waypoints, observed)
                trajs.append(pts); masks.append(mask); cut_lengths.append(s_cut); reasons.append(reason)
            keep = [k for k in range(len(plans)) if cut_lengths[k] >= min(tc["min_length"], plans[k].length)]
            n_short = len(plans) - len(keep)
            n_bad, v_ok, slow = 0, 0.0, []
            if moving:          # nur Wege, die aus v0 heraus fahrbar sind (kein Richtungssprung, kein Umdrehen)
                checks = {k: start_feasible(world_to_vehicle(trajs[k][masks[k]], pose), vcfg, v0, rc["max_dev"])
                          for k in keep}
                ok = [k for k in keep if checks[k][0]]
                slow = [k for k in keep if checks[k][1] == "zu schnell für diesen Weg"]
                v_ok = max((c[2] for c in checks.values()), default=0.0)
                n_bad, keep = len(keep) - len(ok), ok
            return trajs, masks, cut_lengths, reasons, keep, n_short, n_bad, v_ok, slow

        trajs, masks, cut_lengths, reasons, keep, n_short, n_bad, v_ok, slow = prepare(plans)
        stats["too_short"] += n_short
        stats["infeasible_paths"] += n_bad
        blocked = None                                      # gesetzt: Wege gespeichert, danach trotzdem bremsen
        if moving and not keep:
            # Kein Profilweg setzt die Fahrt fort (die kürzesten Wege liegen jetzt z. B. auf der anderen
            # Seite einer Kiste). Dann Alternativen suchen: weiterfahren, wenn es einen fahrbaren Weg
            # gibt, der höchstens max_length_ratio länger ist. Sonst anhalten.
            alt = expert.alternatives(world, pose, goal, path_ok)
            res = prepare(alt)
            if not res[4]:
                blocked = ("blocked", max(v_ok, res[7]))   # höchste Geschwindigkeit, bei der ein Weg ginge
                if not rc["label_blocked"]:
                    return blocked
                # Wege speichern, die nur mit Abbremsen fahrbar sind (Profilwege zuerst, sonst Alternativen)
                if not slow and res[8]:
                    plans, (trajs, masks, cut_lengths, reasons, _, _, _, _, slow) = alt, res
                if not slow:
                    return blocked
                keep = slow
                stats["labeled_blocked"] += 1
            else:
                plans, (trajs, masks, cut_lengths, reasons, keep, _, _, _, _) = alt, res
                stats["continued_on_alternative"] += 1
        if not keep:
            stats["failed"] += 1
            return None

        # gleiche (gekürzte) Wege zusammenlegen, Gewichte addieren
        kept, weights, groups = merge_similar([trajs[k] for k in keep], [masks[k] for k in keep],
                                              [plans[k].weight for k in keep], tc["merge_distance"])
        stats["merged"] += len(keep) - len(kept)

        # Sensoren an der Pose
        state = VehicleState.standing(pose)
        measurements = {}
        for s in sensors:
            s.reset(rng)
            measurements[s.name] = s.observe(scene, state, rng)

        goal_rel = np.array([*world_to_vehicle(goal[:2], pose), wrap_angle(goal[2] - pose[2])])
        out = []
        for i, w, members in zip(kept, weights, groups):
            k = keep[i]
            pl = plans[k]
            rel = world_to_vehicle(trajs[k], pose)
            samples["traj"].append(rel)
            samples["mask"].append(masks[k])
            samples["traj_length"].append(cut_lengths[k])
            samples["end_reason"].append(reasons[k])
            samples["goal_rel"].append(goal_rel)
            samples["weight"].append(w)
            samples["length"].append(pl.length)
            samples["start"].append(pose)
            samples["goal"].append(goal)
            samples["scene_id"].append(scene_id)
            samples["pair_id"].append(stats["pairs"])
            samples["episode_id"].append(episode_id)
            samples["step"].append(step)
            samples["perturbed"].append(perturbed)
            samples["profile"].append(pl.profile)
            samples["profiles"].append(sum(1 << plans[keep[j]].profile for j in members
                                           if plans[keep[j]].profile >= 0))
            samples["v0"].append(v0)
            samples["omega0"].append(w0)
            for name, z in measurements.items():
                obs[name].append(z)
            out.append(Candidate(rel[masks[k]], pl.length, pl.profile, w, pl.waypoints))
        stats["pairs"] += 1
        return blocked if blocked is not None else out

    for i in range(config["n_scenes"]):
        scene = scene_gen.sample(rng)
        if scene is None:
            print(f"  Szene {i}: kein gültiger Aufbau gefunden, übersprungen")
            continue
        scene_id = len(scenes)
        scenes.append(scene.to_dict())
        obstacles = rand_punkte(scene.box_corners()) if fahrzeug is not None else None
        n_before = len(samples["weight"])

        from_scene = bool(pairs_cfg.get("from_scene", False))   # Start und Ziel gibt die Szene vor
        for _ in range(1 if from_scene else pairs_cfg["per_scene"]):
            if from_scene:
                pair = (np.asarray(scene.start, float), np.asarray(scene.goal, float))
            else:
                pair = sample_pair(scene, rng, pairs_cfg["min_dist"], pairs_cfg["min_clearance"])
            if pair is None:
                stats["failed"] += 1
                continue
            pose, goal = pair
            driver = int(rng.choice(len(expert.profiles), p=expert.profile_weights)) if expert.profiles else -1
            # Start: Fahrzeug steht, oder fährt mit zufälliger Geschwindigkeit geradeaus (rollout.start_v)
            v0 = w0 = 0.0
            if rc["use_speed"] and rc["start_v"][1] > 0:     # (sonst kein Zufallswert: alte Configs bleiben gleich)
                v0 = float(rng.uniform(*rc["start_v"]))
            last = None                                      # (Pose, Fahrkurve, s) der letzten Fahrt
            mem = {"points": None} if rc["memory"] and needs_scan else None
            prev = None                                      # (Route, Profil) für commit_ratio
            hist = []                                        # pro Schritt: (Samples davor, Restweg, kein Fortschritt)

            for step in range(rc["max_steps"] if rc["enabled"] else 1):
                n_step0 = len(samples["weight"])
                res = add_pair(scene, scene_id, pose, goal, step, False, v0, w0, mem, prev)
                if isinstance(res, tuple):
                    # Kein Weg aus v0 heraus: auf dem bisherigen Weg bremsen. Geht ein Weg bei kleinerer
                    # Geschwindigkeit, nur so weit; sonst bis zum Stillstand (dann ist alles erlaubt)
                    v_ok = res[1] - 0.05
                    targets = ([v_ok] if v_ok > V_MOVING else []) + [0.0]
                    if last is None:                         # gleich die erste Pose: geradeaus bremsen
                        prev_pose = pose
                    else:
                        prev_pose, curve, s_now = last
                    for v_t in targets:
                        ds = (v0 ** 2 - v_t ** 2) / (2 * vcfg.d_max)
                        if last is None:
                            x, y, th, v_c, w_c = ds, 0.0, 0.0, 1.0, 0.0
                        else:
                            x, y, th, v_c, w_c = state_at(curve, s_now + ds)
                        xy = vehicle_to_world(np.array([[x, y]]), prev_pose)[0]
                        if scene.clearance(xy) < car.radius or not scene.in_bounds(xy, margin=car.radius):
                            res = None
                            break
                        pose = np.array([*xy, wrap_angle(prev_pose[2] + th)])
                        w_t = w_c / v_c * v_t if v_c > 1e-6 else 0.0     # omega = kappa * v
                        stats["slowed_down" if v_t > 0 else "forced_stops"] += 1
                        res = add_pair(scene, scene_id, pose, goal, step, False, v_t, w_t if v_t > 0 else 0.0,
                                       mem, prev)
                        if not isinstance(res, tuple):
                            v0, w0 = v_t, (w_t if v_t > 0 else 0.0)
                            break
                if res is None or isinstance(res, (tuple, str)):
                    break                                    # kein Weg ("stop": stehen bleiben gespeichert)
                cands = res

                if rc["enabled"] and rc["perturb_prob"] > 0 and rng.random() < rc["perturb_prob"]:
                    p2 = perturb_pose(pose, scene, car, rc, rng, pose_ok=None if fahrzeug is None else
                                      lambda p: freiraum(fahrzeug, p, obstacles) >= 0)
                    if p2 is not None:
                        add_pair(scene, scene_id, p2, goal, step, True, v0, w0, mem, prev)
                if rc["enabled"] and rc["turn_prob"] > 0 and rng.random() < rc["turn_prob"]:
                    yaw3 = free_turn_yaw(pose, cands, obstacles)
                    if yaw3 is not None:
                        w3 = (float(rng.uniform(-vcfg.omega_max, vcfg.omega_max))
                              if rng.random() < rc["turn_omega_prob"] else 0.0)
                        add_pair(scene, scene_id, np.array([*pose[:2], yaw3]), goal, step, True, 0.0, w3, mem, prev)
                if not rc["enabled"]:
                    break

                # Ein Stück auf dem Weg des Fahrers weiterfahren (geglättet, mit Geschwindigkeitsprofil)
                drive = next((c for c in cands if c.profile == driver), max(cands, key=lambda c: c.weight))
                if drive.length <= rc["step"] + 1e-9:
                    break                                    # Ziel erreicht
                prev = (drive.route, drive.profile)
                if rc["stall_window"] > 0:
                    # Pendelfilter: wird der Restweg in den letzten Schritten mehrfach nicht kürzer, endet die
                    # Fahrt, und die Samples dieser Schritte (ab dem ersten Schritt ohne Fortschritt) fliegen raus
                    no_prog = bool(hist) and drive.length > hist[-1][1] - 0.1
                    hist.append((n_step0, drive.length, no_prog))
                    win = hist[-rc["stall_window"]:]
                    if sum(h[2] for h in win) >= rc["stall_max"]:
                        cut = next(h[0] for h in win if h[2])
                        stats["stalled"] += 1
                        stats["stalled_dropped"] += len(samples["weight"]) - cut
                        for key in samples:
                            del samples[key][cut:]
                        for name in obs:
                            del obs[name][cut:]
                        break
                valid_len = float(np.linalg.norm(np.diff(drive.points, axis=0), axis=1).sum())
                advance = min(rc["step"], valid_len)
                if advance < 0.1:
                    n_stuck += 1                             # Sichtgrenze direkt vor dem Fahrzeug
                    break
                if rc["use_speed"]:
                    (x, y, th, v, w), curve = drive_along(drive.points, vcfg, v0, advance, v0 > V_MOVING)
                else:
                    here, ahead = points_at(drive.points, np.array([advance, advance + 0.1]))
                    (x, y), th, v, w, curve = here, float(np.arctan2(*(ahead - here)[::-1])), 0.0, 0.0, None
                new_xy = vehicle_to_world(np.array([[x, y]]), pose)[0]
                if scene.clearance(new_xy) < car.radius:     # geglättete Kurve streift ein Hindernis
                    n_stuck += 1
                    break
                last = (pose, curve, advance)
                pose = np.array([*new_xy, wrap_angle(pose[2] + th)])
                v0, w0 = (v, w) if rc["use_speed"] else (0.0, 0.0)
                if rc["stop_prob"] > 0 and rng.random() < rc["stop_prob"]:
                    v0 = w0 = 0.0                            # Fahrzeug hält hier an
            else:
                if rc["enabled"]:
                    n_stuck += 1                             # max_steps erreicht
            episode_id += 1

        if verbose:
            print(f"  Szene {i + 1}/{config['n_scenes']}: {len(scene.boxes)} Boxen, "
                  f"{len(samples['weight']) - n_before} Samples  ({time.time() - t0:.0f} s)")
        if on_scene is not None:
            on_scene(i + 1, config["n_scenes"])

    arrays = {
        "goal_rel": np.array(samples["goal_rel"], dtype=np.float32).reshape(-1, 3),
        "traj": np.array(samples["traj"], dtype=np.float32).reshape(-1, n_points, 2),
        "mask": np.array(samples["mask"], dtype=bool).reshape(-1, n_points),
        "traj_length": np.array(samples["traj_length"], dtype=np.float32),
        "end_reason": np.array(samples["end_reason"], dtype=np.int8),
        "weight": np.array(samples["weight"], dtype=np.float32),
        "length": np.array(samples["length"], dtype=np.float32),
        "start": np.array(samples["start"], dtype=np.float32).reshape(-1, 3),
        "goal": np.array(samples["goal"], dtype=np.float32).reshape(-1, 3),
        "scene_id": np.array(samples["scene_id"], dtype=np.int32),
        "pair_id": np.array(samples["pair_id"], dtype=np.int32),
        "episode_id": np.array(samples["episode_id"], dtype=np.int32),
        "step": np.array(samples["step"], dtype=np.int16),
        "perturbed": np.array(samples["perturbed"], dtype=bool),
        "profile": np.array(samples["profile"], dtype=np.int8),
        "profiles": np.array(samples["profiles"], dtype=np.int32),
        "v0": np.array(samples["v0"], dtype=np.float32),
        "omega0": np.array(samples["omega0"], dtype=np.float32),
    }
    for s in sensors:
        arrays[f"obs/{s.name}"] = np.array(obs[s.name], dtype=s.spec().dtype).reshape(-1, *s.spec().shape)

    meta = {
        "config": config,
        "car": car.__dict__,
        "fahrzeug": asdict(fahrzeug) if fahrzeug is not None else None,   # Rechteck und Puffer, None = nur Kreis
        "scene_generator": scene_gen.describe(),
        "solver": expert.default_solver.describe(),
        "profiles": expert.names,
        "sensors": [s.describe() for s in sensors],
        "trajectory": tc,
        "rollout": rc,
        "vehicle": asdict(vcfg),
        "n_episodes": episode_id,
        "n_episodes_stuck": n_stuck,
        "n_pairs": stats["pairs"],
        "n_pairs_failed": stats["failed"],
        "n_paths_merged": stats["merged"],
        "n_paths_too_short": stats["too_short"],
        "n_paths_infeasible": stats["infeasible_paths"],
        "n_forced_stops": stats["forced_stops"],
        "n_continued_on_alternative": stats["continued_on_alternative"],
        "n_slowed_down": stats["slowed_down"],
        "n_labeled_blocked": stats["labeled_blocked"],
        "n_committed": stats["committed"],
        "n_commit_updated": stats["commit_updated"],         # alte Seite behalten, Weg neu geplant
        "n_stop_labels": stats["stops"],
        "n_episodes_stalled": stats["stalled"],
        "n_samples_stalled_dropped": stats["stalled_dropped"],
        "n_rect_replanned": expert.n_replanned,              # Weg erst mit mehr Abstand frei
        "n_rect_tight": expert.n_tight,                      # Weg nur mit verkleinertem Puffer frei
        "n_rect_rejected": stats["rect_rejected"],           # Posen ohne Weg, der die Rechteckprüfung besteht
        "n_rect_contact": stats["rect_contact"],             # Posen verworfen: Roboter berührt ein Hindernis
    }
    return arrays, scenes, meta


# ─────────────────────────────────────────────────────────────────────────────
# Große Datensätze: in Teilen, parallel
# ─────────────────────────────────────────────────────────────────────────────
def _generate_shard(job: tuple) -> dict:
    """Ein Teil in einem eigenen Prozess erzeugen und sofort speichern (nichts Großes zurückgeben)."""
    config, path, config_file = job
    arrays, scenes, meta = generate(config, verbose=False)
    meta["config_file"] = config_file
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_dataset(path, arrays, scenes, meta)
    keys = ("n_episodes", "n_episodes_stuck", "n_pairs", "n_pairs_failed")
    return {"path": path, "samples": int(len(arrays["weight"])), "scenes": len(scenes),
            **{k: int(meta[k]) for k in keys}}


def generate_sharded(config: dict, out_dir: str, scenes_per_shard: int = 25, workers: int = 4,
                     config_file: str = "", on_shard=None) -> dict:
    """config["n_scenes"] Szenen in Teilen zu scenes_per_shard, verteilt auf workers Prozesse.
    Jeder Teil ist ein normaler Datensatz out_dir/shard_XXX.npz mit eigenem Seed (aus config["seed"]
    abgeleitet, also reproduzierbar). on_shard(fertig, gesamt, info) nach jedem Teil."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # numpy/BLAS in den Arbeitsprozessen nur einen Thread: sonst bremsen sich die Prozesse gegenseitig
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.makedirs(out_dir, exist_ok=True)
    n_total = int(config["n_scenes"])
    n_shards = -(-n_total // scenes_per_shard)
    seeds = np.random.SeedSequence(int(config["seed"])).generate_state(n_shards)
    jobs = []
    for k in range(n_shards):
        c = copy.deepcopy(config)
        c["n_scenes"] = min(scenes_per_shard, n_total - k * scenes_per_shard)
        c["seed"] = int(seeds[k])
        jobs.append((c, os.path.join(out_dir, f"shard_{k:03d}.npz"), config_file))
    info = {"config": config, "config_file": config_file, "n_shards": n_shards,
            "scenes_per_shard": scenes_per_shard, "workers": workers, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_generate_shard, j) for j in jobs]
        for fut in as_completed(futures):
            results.append(fut.result())
            if on_shard is not None:
                on_shard(len(results), n_shards, results[-1])

    totals = {k: sum(r[k] for r in results) for k in ("samples", "scenes", "n_episodes", "n_episodes_stuck",
                                                     "n_pairs", "n_pairs_failed")}
    info.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "totals": totals,
                 "shards": sorted(results, key=lambda r: r["path"])})
    with open(os.path.join(out_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trainingsdatensatz erzeugen.")
    parser.add_argument("--config", default=os.path.join(HERE, "configs", "default.json"))
    parser.add_argument("--out", default=None, help="Ausgabedatei (.npz). Default: Test_Sets/<Datum_Uhrzeit>.npz")
    parser.add_argument("--n-scenes", type=int, default=None, help="Anzahl Szenen überschreiben")
    parser.add_argument("--seed", type=int, default=None, help="Seed überschreiben")
    parser.add_argument("--overwrite", action="store_true", help="Vorhandene Ausgabedatei ersetzen")
    parser.add_argument("--workers", type=int, default=0,
                        help="> 0: in Teilen parallel erzeugen; Ergebnis ist ein Ordner Test_Sets/<Zeit>/ mit "
                             "shard_XXX.npz (fürs Training wie ein Datensatz)")
    parser.add_argument("--scenes-per-shard", type=int, default=25)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    config = copy.deepcopy(config)
    if args.n_scenes is not None:
        config["n_scenes"] = args.n_scenes
    if args.seed is not None:
        config["seed"] = args.seed
    if args.workers > 0:
        out_dir = args.out or os.path.splitext(new_dataset_path())[0]
        if os.path.exists(out_dir) and os.listdir(out_dir) and not args.overwrite:
            raise SystemExit(f"{out_dir} existiert schon und ist nicht leer.")
        t0 = time.time()
        print(f"Config: {args.config}\n{config['n_scenes']} Szenen in Teilen zu {args.scenes_per_shard}, "
              f"{args.workers} Prozesse -> {out_dir}", flush=True)

        def show(done, total, r):
            el = time.time() - t0
            print(f"  Teil {done}/{total} fertig ({r['samples']} Samples)  {el / 60:.1f} min, "
                  f"noch ca. {el / done * (total - done) / 60:.1f} min", flush=True)

        tot = generate_sharded(config, out_dir, args.scenes_per_shard, args.workers,
                               os.path.basename(args.config), show)
        print(f"\nGespeichert: {out_dir}\n  {tot['scenes']} Szenen, {tot['n_episodes']} Fahrten "
              f"({tot['n_episodes_stuck']} abgebrochen), {tot['n_pairs']} Posen, {tot['samples']} Samples, "
              f"{(time.time() - t0) / 60:.1f} min")
        raise SystemExit(0)

    out = args.out or new_dataset_path()
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"{out} existiert schon. --overwrite anhängen, um die Datei zu ersetzen.")

    print(f"Config: {args.config}")
    arrays, scenes, meta = generate(config)
    meta["config_file"] = os.path.basename(args.config)
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    save_dataset(out, arrays, scenes, meta)

    n = len(arrays["weight"])
    print(f"\nGespeichert: {out}")
    print(f"  {len(scenes)} Szenen, {meta['n_episodes']} Fahrten ({meta['n_episodes_stuck']} abgebrochen), "
          f"{meta['n_pairs']} Posen ({meta['n_pairs_failed']} ohne Lösung), {n} Samples")
    if meta["fahrzeug"]:
        print(f"  Rechteckprüfung: {meta['n_rect_replanned']} Wege mit mehr Abstand neu geplant, "
              f"{meta['n_rect_rejected']} Posen ohne freien Weg verworfen, "
              f"{meta['n_rect_contact']} Posen mit Berührung verworfen")
    for k, v in arrays.items():
        print(f"  {k:12s} {str(v.shape):16s} {v.dtype}")
