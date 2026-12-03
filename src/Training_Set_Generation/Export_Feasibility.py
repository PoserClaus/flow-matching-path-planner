"""
Export_Feasibility.py — Trajektorien + Szenen für eine Fahrbarkeitsprüfung exportieren.

Schreibt JSON, das ohne diesen Code lesbar ist (Python json, MATLAB jsondecode, …):

    info        Konventionen (Einheiten, Frames, Box-Format)
    car         Fahrzeugmodell der Generierung (Kreis) + Sicherheitsabstand pro Fahrerprofil
    vehicle     Grenzen und Glättung, mit denen die Profile berechnet wurden (nur mit --profile)
    scenes      pro Szene: befahrbarer Bereich, Boxen, Wände (alles Quader)
    samples     pro Sample: Pose, Ziel, Geschwindigkeit an der Pose, Expertenweg (nur gültige
                Punkte) im Welt- und Fahrzeugframe, Gewicht, Fahrerprofile, Herkunft und
                    check        Vorprüfung des Expertenwegs (Polylinie)
                    profile      (mit --profile) geglättete Trajektorie mit Geschwindigkeitsprofil im
                                 Weltframe: t, s, x, y, theta, kappa, v, omega, a, phase
                    profile_check  Vorprüfung der geglätteten Trajektorie

Mit --profile entsteht ein Ordner Test_Sets/Fahrbarkeit/<Name>/ mit fahrbarkeit.json und
LIESMICH.md, dazu <Name>.zip zum Weitergeben.

    cd src/Training_Set_Generation
    python Export_Feasibility.py                                   # neuester Datensatz, nur Expertenwege
    python Export_Feasibility.py --profile Test_Sets/Profile/<name>.npz   # mit geglätteten Profilen
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile

import numpy as np

from Car_Model import vehicle_to_world
from Dataset_Format import load_dataset, newest_dataset
from Generate_Testset import HERE
from Scenes.Base_Scene import Scene
from Solvers.Base_Solver import resample_polyline
from Trajectory_Horizon import END_NAMES
from Trajectory_Profile import PHASE_DRIVE, load_profiles, sample_profile

BOX_KEYS = ("x", "y", "yaw", "length", "width", "height")
OUT_DIR = os.path.join(HERE, "Test_Sets", "Fahrbarkeit")


def check(traj_world: np.ndarray, pose: np.ndarray, scene: Scene) -> dict:
    """Einfache Vorprüfung eines Expertenwegs (gültige Punkte, Weltframe)."""
    fine = resample_polyline(traj_world, spacing=0.02) if len(traj_world) > 1 else traj_world
    out = {"min_clearance": round(float(np.min(scene.clearance(fine))), 4)}
    seg = np.diff(traj_world, axis=0)
    seg = seg[np.linalg.norm(seg, axis=1) > 1e-6]
    if len(seg):
        heading = np.arctan2(seg[:, 1], seg[:, 0])
        first = (heading[0] - pose[2] + np.pi) % (2 * np.pi) - np.pi
        turns = np.abs((np.diff(heading) + np.pi) % (2 * np.pi) - np.pi)
        out["initial_turn_deg"] = round(float(np.degrees(abs(first))), 2)
        out["max_turn_deg"] = round(float(np.degrees(turns.max())) if len(turns) else 0.0, 2)
    else:
        out["initial_turn_deg"] = out["max_turn_deg"] = 0.0
    return out


def profile_check(p: dict, scene: Scene, v0: float, max_dev: float, radius: float) -> dict:
    """Vorprüfung der geglätteten Trajektorie (Weltframe). Ersetzt keine echte Prüfung."""
    drive = p["phase"] == PHASE_DRIVE
    xy = np.stack([p["x"][drive], p["y"][drive]], -1)
    clr = float(np.min(scene.clearance(xy))) if len(xy) else float("inf")
    v, k = p["v"].astype(float), p["kappa"].astype(float)
    return {
        "min_clearance": round(clr, 4),
        "collision_circle": bool(clr < radius),
        "max_dev_from_expert": round(float(max_dev), 4),
        "duration": round(float(p["t"][-1]), 3),
        "turn_in_place_s": round(float(p["t"][~drive].max()) if (~drive).any() else 0.0, 3),
        "v_peak": round(float(v.max()), 4),
        "max_abs_omega": round(float(np.abs(p["omega"]).max()), 4),
        "max_accel": round(float(p["a"].max()), 4),
        "max_decel": round(float(-p["a"].min()), 4),
        "max_lat_accel": round(float((v ** 2 * np.abs(k))[drive].max()) if drive.any() else 0.0, 4),
        # Startgeschwindigkeit, die das Profil nicht halten konnte (Kurve am Anfang zu eng für v0)
        "v_start_jump": round(max(0.0, float(v0) - float(v[drive][0] if drive.any() else 0.0)), 4),
    }


def export(data: dict, prof: dict | None = None) -> dict:
    meta = data["meta"]
    names = meta.get("profiles") or []
    cfg = meta["config"]
    radius = meta["car"]["radius"]
    base_margin = cfg["solver"].get("params", {}).get("safety_margin", 0.05)
    margins = {p.get("name", f"Profil {k}"): p.get("safety_margin", base_margin)
               for k, p in enumerate(cfg.get("profiles") or [])}
    if prof is not None and len(prof["offsets"]) - 1 != len(data["weight"]):
        raise ValueError("Profildatei passt nicht zum Datensatz (andere Anzahl Samples)")

    scenes, scene_objs = [], []
    for sid, sd in enumerate(data["scenes"]):
        sc = Scene.from_dict(sd)
        scene_objs.append(sc)
        scenes.append({
            "scene_id": sid,
            "bounds": {"xmin": sc.bounds[0], "xmax": sc.bounds[1], "ymin": sc.bounds[2], "ymax": sc.bounds[3]},
            "boxes": [dict(zip(BOX_KEYS, map(float, b))) for b in sc.boxes],
            "walls": [dict(zip(BOX_KEYS, map(float, b))) for b in sc.wall_boxes],
        })

    samples = []
    for i in range(len(data["weight"])):
        m = data["mask"][i]
        pose = data["start"][i].astype(np.float64)
        tv = data["traj"][i][m].astype(np.float64)
        tw = vehicle_to_world(tv, pose)
        sc = scene_objs[int(data["scene_id"][i])]
        prof_names = [n for k, n in enumerate(names) if (int(data["profiles"][i]) >> k) & 1]
        s = {
            "sample": i,
            "scene_id": int(data["scene_id"][i]),
            "pair_id": int(data["pair_id"][i]),
            "episode_id": int(data["episode_id"][i]),
            "step": int(data["step"][i]),
            "perturbed": bool(data["perturbed"][i]),
            "pose": [round(float(v), 4) for v in pose],
            "goal": [round(float(v), 4) for v in data["goal"][i][:2]],
            "v0": round(float(data["v0"][i]), 4),
            "omega0": round(float(data["omega0"][i]), 4),
            "weight": round(float(data["weight"][i]), 4),
            "profiles": prof_names,
            "safety_margin": min((margins[p] for p in prof_names), default=base_margin),
            "end_reason": END_NAMES.get(int(data["end_reason"][i]), "?"),
            "traj_length": round(float(data["traj_length"][i]), 4),
            "traj_world": np.round(tw, 4).tolist(),
            "traj_vehicle": np.round(tv, 4).tolist(),
            "check": check(tw, pose, sc),
        }
        if prof is not None:
            p = sample_profile(prof, i)
            xy = vehicle_to_world(np.stack([p["x"], p["y"]], -1).astype(np.float64), pose)
            pw = {
                "t": p["t"], "s": p["s"], "x": xy[:, 0], "y": xy[:, 1],
                "theta": (p["theta"].astype(np.float64) + pose[2] + np.pi) % (2 * np.pi) - np.pi,
                "kappa": p["kappa"], "v": p["v"], "omega": p["omega"], "a": p["a"],
            }
            s["profile"] = {k: np.round(np.asarray(v, dtype=np.float64), 4).tolist() for k, v in pw.items()}
            s["profile"]["phase"] = p["phase"].astype(int).tolist()
            pc = {**p, "x": xy[:, 0], "y": xy[:, 1]}
            s["profile_check"] = profile_check(pc, sc, data["v0"][i], float(prof["stat_max_dev"][i]), radius)
        samples.append(s)

    tc = meta.get("trajectory", {})
    out = {
        "info": {
            "dataset": meta.get("created"),
            "units": "m, s, rad (Winkel in *_deg in Grad)",
            "world_frame": "x, y wie in scenes; Winkel gegen den Uhrzeigersinn ab der x-Achse",
            "vehicle_frame": "Ursprung = Fahrzeugmitte an der Pose, x nach vorne, y nach links",
            "traj": f"Expertenweg (Polylinie der Fahrzeugmitte), Punktabstand {tc.get('spacing')} m, "
                    f"erster Punkt = Pose, nur gültige Punkte, höchstens "
                    f"{(tc.get('n_points', 1) - 1) * tc.get('spacing', 0):.1f} m",
            "box": "Quader: x, y = Mittelpunkt, yaw, length entlang der lokalen x-Achse, width, height",
            "walls": "dünne Quader direkt außerhalb von bounds",
            "v0": "Geschwindigkeit an der Pose (m/s); 0 = steht",
            "end_reason": "Horizont = maximale Länge erreicht, Ziel = Ziel erreicht, "
                          "Sichtgrenze = dahinter hat der LiDAR an der Pose nichts gesehen",
        },
        "car": {
            "model": "Kreis (nur so wurde geplant und vorgeprüft)",
            "radius": radius,
            "safety_margin_per_profile": margins or {"(ohne Profile)": base_margin},
        },
        "scenes": scenes,
        "samples": samples,
    }
    if prof is not None:
        out["vehicle"] = prof["meta"]["config"]
        out["info"]["profile"] = ("geglättete Trajektorie, alle ds Meter: t (s), s (m), x, y, theta (Weltframe), "
                                  "kappa (1/m), v (m/s), omega (rad/s), a (m/s²), phase (0 = Drehen auf der "
                                  "Stelle, 1 = Fahren). Beginnt bei t = 0 an der Pose, endet mit v = 0.")
        out["info"]["profile_source"] = prof["meta"]["source_dataset"]
    return out


def readme(result: dict, name: str) -> str:
    s = result["samples"]
    n = len(s)
    pc = [x["profile_check"] for x in s]
    coll = sum(c["collision_circle"] for c in pc)
    jump = sum(c["v_start_jump"] > 0.02 for c in pc)
    clr = np.array([c["min_clearance"] for c in pc])
    dev = np.array([c["max_dev_from_expert"] for c in pc])
    dur = np.array([c["duration"] for c in pc])
    v = result["vehicle"]
    r = result["car"]["radius"]
    return f"""# Trajektorien für die Fahrbarkeitsprüfung

Datensatz `{result['info']['profile_source']}`, Profile `{name}`.
{len(result['scenes'])} Szenen, {n} Trajektorien. Alles steht in `fahrbarkeit.json`.

## Was drin ist

Pro Sample gibt es zwei Fassungen desselben Wegs:

- `traj_world`: der Expertenweg, wie er im Trainingsdatensatz steht. Polylinie der
  Fahrzeugmitte, Punkte alle 0,1 m, höchstens 2 m.
- `profile`: dieser Weg geglättet (B-Spline) und mit Geschwindigkeitsprofil. Das ist die
  Trajektorie, die ein Regler bekommen würde, mit t, s, x, y, theta, kappa, v, omega, a und
  phase (0 = Drehen auf der Stelle, 1 = Fahren). Punkte alle {v['ds']} m, Start an der Pose mit
  der Geschwindigkeit `v0`, Ende mit v = 0.

Die Szenen (`scenes`) enthalten alle Hindernisse als Quader: Boxen und die Wände des Raums.
Die Pose (`pose` = x, y, yaw) verbindet Weg und Szene. Konventionen stehen in `info`.

## Mit diesen Grenzen wurde das Profil berechnet

| Größe | Wert |
|---|---|
| v_max | {v['v_max']} m/s |
| Beschleunigen | {v['a_max']} m/s² |
| Bremsen | {v['d_max']} m/s² |
| Drehrate ω_max | {v['omega_max']} rad/s |
| Querbeschleunigung | {v['a_lat_max']} m/s² |
| Drehbeschleunigung (nur auf der Stelle) | {v['alpha_max']} rad/s² |
| Erst auf der Stelle drehen ab | {v['turn_in_place_deg']}° (nur wenn das Fahrzeug steht) |
| Glättung λ / Spline-Abschnitt | {v['smoothing']} / {v['knot_spacing']} m |

Das sind Platzhalter, keine gemessenen Werte des Scout Mini.

## Was schon vorgeprüft ist (`profile_check`)

Nur mit dem Kreismodell (r = {r} m) und nur gegen die Szene:

- Kollision der geglätteten Kurve: {coll} von {n}. Kleinster Abstand Fahrzeugmitte–Hindernis
  {clr.min():.3f} m (Median {np.median(clr):.3f} m).
- Abweichung der geglätteten Kurve vom Expertenweg: Median {100 * np.median(dev):.1f} cm,
  max {100 * dev.max():.1f} cm.
- Dauer: Median {np.median(dur):.1f} s.
- `v_start_jump` > 0: Die Kurve am Anfang ist für die Startgeschwindigkeit v0 zu eng, das Profil
  beginnt langsamer als v0 (Geschwindigkeitssprung). Betrifft {jump} von {n}.

## Was nicht modelliert ist

- Echter Grundriss des Roboters (geplant und vorgeprüft wurde mit einem Kreis).
- Drehbeschleunigung während der Fahrt (ω = κ·v kann sich schnell ändern), Ruck.
- Längs- und Querbeschleunigung gemeinsam, Raddrehzahlen (Spurbreite).
- Unter {v['turn_in_place_deg']}° Anfangswinkel beginnt die Kurve eines stehenden Fahrzeugs
  schräg zur Fahrzeugrichtung, ohne Drehung vorweg.

## Lesen

```python
import json
d = json.load(open("fahrbarkeit.json", encoding="utf-8"))
s = d["samples"][0]
scene = d["scenes"][s["scene_id"]]
s["profile"]["t"], s["profile"]["x"], s["profile"]["v"]
```

MATLAB: `d = jsondecode(fileread('fahrbarkeit.json'));`
"""


def export_simple(data: dict, prof: dict, folder: str, name: str) -> str:
    """Einfachstes Paket: szenen.csv (Boxen und Wände), trajektorien.csv (geglättete Wege, x/y im
    Weltframe), geschwindigkeitsprofil.csv (dieselben Wege mit t, v, omega, a, ...), LIESMICH.txt.
    Rückgabe: Pfad der zip-Datei."""
    os.makedirs(folder, exist_ok=True)
    rows = ["szene,art,x,y,yaw,laenge,breite"]
    for sid, sd in enumerate(data["scenes"]):
        sc = Scene.from_dict(sd)
        for art, boxes in (("kiste", sc.boxes), ("wand", sc.wall_boxes)):
            for b in boxes:
                rows.append(f"{sid},{art},{b[0]:.4f},{b[1]:.4f},{b[2]:.4f},{b[3]:.4f},{b[4]:.4f}")
    with open(os.path.join(folder, "szenen.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")

    rows = ["trajektorie,szene,x,y"]
    rows_v = ["trajektorie,szene,t,s,x,y,theta,kappa,v,omega,a,phase"]
    for i in range(len(data["weight"])):
        p = sample_profile(prof, i)
        pose = data["start"][i].astype(np.float64)
        sid = int(data["scene_id"][i])
        xy_all = vehicle_to_world(np.stack([p["x"], p["y"]], -1).astype(np.float64), pose)
        theta = (p["theta"].astype(np.float64) + pose[2] + np.pi) % (2 * np.pi) - np.pi
        drive = p["phase"] == PHASE_DRIVE                    # Drehen auf der Stelle: gleicher Punkt, weglassen
        rows += [f"{i},{sid},{x:.4f},{y:.4f}" for x, y in xy_all[drive]]
        rows_v += [f"{i},{sid},{p['t'][k]:.3f},{p['s'][k]:.4f},{xy_all[k, 0]:.4f},{xy_all[k, 1]:.4f},"
                   f"{theta[k]:.4f},{p['kappa'][k]:.4f},{p['v'][k]:.4f},{p['omega'][k]:.4f},{p['a'][k]:.4f},"
                   f"{int(p['phase'][k])}" for k in range(len(p["t"]))]
    with open(os.path.join(folder, "trajektorien.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    with open(os.path.join(folder, "geschwindigkeitsprofil.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows_v) + "\n")
    vc = prof["meta"]["config"]

    ds = prof["meta"]["config"]["ds"]
    radius = data["meta"]["car"]["radius"]
    with open(os.path.join(folder, "LIESMICH.txt"), "w", encoding="utf-8") as f:
        f.write(f"""Geglättete Trajektorien und Szenen

szenen.csv
  Alle Hindernisse als Rechtecke, eine Zeile pro Rechteck.
  szene    Nummer der Szene
  art      kiste oder wand (die vier Wände um den Raum)
  x, y     Mittelpunkt in m
  yaw      Drehung in rad (gegen den Uhrzeigersinn)
  laenge   Seite entlang der gedrehten x-Achse in m
  breite   Seite quer dazu in m

trajektorien.csv
  Die geglätteten Wege, eine Zeile pro Punkt, Punkte der Reihe nach.
  trajektorie  Nummer der Trajektorie
  szene        in welcher Szene sie liegt (passt zu szenen.csv)
  x, y         Punkt in m, gleiches Koordinatensystem wie die Szene

geschwindigkeitsprofil.csv
  Dieselben Wege mit Geschwindigkeitsprofil, eine Zeile pro Punkt, der Reihe nach.
  trajektorie, szene  wie in trajektorien.csv
  t        Zeit in s ab der Startpose
  s        gefahrene Strecke in m
  x, y     Punkt in m
  theta    Fahrtrichtung in rad (gegen den Uhrzeigersinn)
  kappa    Krümmung in 1/m
  v        Geschwindigkeit in m/s
  omega    Drehrate in rad/s
  a        Beschleunigung in m/s² (negativ = bremsen)
  phase    0 = Drehen auf der Stelle (v = 0, x/y bleiben gleich), 1 = Fahren
  Jedes Profil endet mit v = 0. Berechnet mit diesen Grenzen (Platzhalter, keine Messwerte):
  v_max {vc['v_max']} m/s, Beschleunigen {vc['a_max']} m/s², Bremsen {vc['d_max']} m/s²,
  Drehrate {vc['omega_max']} rad/s, Querbeschleunigung {vc['a_lat_max']} m/s²,
  Drehbeschleunigung auf der Stelle {vc['alpha_max']} rad/s².

Die Punkte beschreiben die Fahrzeugmitte, Abstand {ds} m, Länge höchstens 2 m.
Geplant wurde mit einem kreisförmigen Fahrzeug, Radius {radius} m.
{len(data['scenes'])} Szenen, {len(data['weight'])} Trajektorien.
""")
    zpath = folder + ".zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in ("szenen.csv", "trajektorien.csv", "geschwindigkeitsprofil.csv", "LIESMICH.txt"):
            z.write(os.path.join(folder, fn), f"{name}/{fn}")
    return zpath


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?", default=None, help="Datensatz (.npz), Default: neuester "
                                                                 "bzw. der, aus dem --profile entstanden ist")
    parser.add_argument("--profile", default=None, help="Profildatei aus dem Preprocessing (Test_Sets/Profile/)")
    parser.add_argument("--out", default=None, help="Ausgabe (.json) ohne --profile")
    parser.add_argument("--simple", action="store_true",
                        help="mit --profile: nur szenen.csv + trajektorien.csv (geglättete x/y) + LIESMICH.txt")
    args = parser.parse_args()

    prof = load_profiles(args.profile) if args.profile else None
    if args.dataset:
        path = args.dataset
    elif prof is not None:
        path = os.path.join(HERE, "Test_Sets", prof["meta"]["source_dataset"])
    else:
        path = newest_dataset(os.path.join(HERE, "Test_Sets"))
    if args.simple:
        if prof is None:
            raise SystemExit("--simple braucht --profile")
        name = os.path.splitext(os.path.basename(args.profile))[0] + "_einfach"
        zpath = export_simple(load_dataset(path), prof, os.path.join(OUT_DIR, name), name)
        print(f"Zum Weitergeben: {zpath}  ({os.path.getsize(zpath) / 1e6:.1f} MB)")
        raise SystemExit(0)
    result = export(load_dataset(path), prof)

    if prof is None:
        out = args.out or os.path.splitext(path)[0] + "_fahrbarkeit.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        print(f"Gespeichert: {out}  ({os.path.getsize(out) / 1e6:.1f} MB)")
    else:
        name = os.path.splitext(os.path.basename(args.profile))[0]
        folder = os.path.join(OUT_DIR, name)
        os.makedirs(folder, exist_ok=True)
        jpath, rpath = os.path.join(folder, "fahrbarkeit.json"), os.path.join(folder, "LIESMICH.md")
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        with open(rpath, "w", encoding="utf-8") as f:
            f.write(readme(result, name))
        zpath = folder + ".zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(jpath, f"{name}/fahrbarkeit.json")
            z.write(rpath, f"{name}/LIESMICH.md")
        print(f"Gespeichert: {folder}/ (fahrbarkeit.json {os.path.getsize(jpath) / 1e6:.1f} MB, LIESMICH.md)")
        print(f"Zum Weitergeben: {zpath}  ({os.path.getsize(zpath) / 1e6:.1f} MB)")

    s = result["samples"]
    clr = np.array([x["check"]["min_clearance"] for x in s])
    r = result["car"]["radius"]
    print(f"  {len(result['scenes'])} Szenen, {len(s)} Samples")
    print(f"  Expertenwege (Kreis r = {r} m): Kollision bei {np.sum(clr < r)}, kleinster Abstand {clr.min():.3f} m")
    if prof is not None:
        pc = [x["profile_check"] for x in s]
        c2 = np.array([c["min_clearance"] for c in pc])
        print(f"  Geglättete Profile: Kollision bei {sum(c['collision_circle'] for c in pc)}, "
              f"kleinster Abstand {c2.min():.3f} m, Geschwindigkeitssprung am Start bei "
              f"{sum(c['v_start_jump'] > 0.02 for c in pc)}")
