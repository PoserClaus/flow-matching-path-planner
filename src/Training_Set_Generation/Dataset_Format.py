"""
Dataset_Format.py — Speicherformat des Trainingsdatensatzes (.npz, nur numpy).

Ein Sample = ein Weg des Experten von einer Pose zum Ziel in einer Szene.
Hat eine Pose mehrere Wege (z. B. verschiedene Fahrerprofile), entstehen mehrere
Samples mit gleicher Beobachtung (multimodal), ihre Gewichte summieren sich pro
Pose (pair_id) zu 1.

Arrays (M = Anzahl Samples, N = Punkte pro Trajektorie):
    obs/<sensor>   [M, ...]   Sensormessung an der Pose, z. B. obs/lidar [M, 360]
    goal_rel       [M, 3]     Ziel im Fahrzeugframe der Pose (x, y, yaw)
    v0             [M]        Geschwindigkeit an der Pose in m/s (Eingabe fürs Netz). 0 = steht: alle Wege
                              erlaubt. > 0: nur Wege, die aus dieser Fahrt heraus fahrbar sind (kein Umdrehen)
    omega0         [M]        Drehrate an der Pose in rad/s (Eingabe fürs Netz)
    traj           [M, N, 2]  Weg im Fahrzeugframe der Pose, traj[:, 0] = (0, 0).
                              horizon "full":  N Punkte gleichmäßig bis zum Ziel
                              horizon "local": fester Punktabstand (meta["trajectory"]["spacing"]),
                                               gekürzt an Sichtgrenze / Ziel / Horizont,
                                               dahinter mit dem letzten gültigen Punkt aufgefüllt
    mask           [M, N]     True = Punkt gehört zum Weg. Im Loss nur diese Punkte werten.
                              Bei "full" immer True.
    traj_length    [M]        Länge des gültigen (gekürzten) Teils in m
    end_reason     [M]        Warum der Weg endet: 0 = Horizont, 1 = Ziel, 2 = Sichtgrenze, 3 = Stopp (kein Weg)
    weight         [M]        Gewicht des Wegs innerhalb seines Paars (Summe pro Paar = 1)
    length         [M]        Länge des ganzen Expertenwegs bis zum Ziel in m
    goal           [M, 3]     Zielpose im Weltframe
    start          [M, 3]     (Name historisch) Pose, an der gemessen und geplant wurde
    scene_id       [M]        Index in scenes
    pair_id        [M]        Laufende Nummer der Pose (Pose + Ziel, global). Gewichte summieren pro pair_id zu 1
    episode_id     [M]        Laufende Nummer der Fahrt (ein Start, ein Ziel, mehrere Posen beim Rollout)
    step           [M]        Schritt innerhalb der Fahrt (0 = Start)
    perturbed      [M]        True = seitlich versetzte / verdrehte Pose (nicht Teil der Fahrt)
    profile        [M]        Fahrerprofil des Wegs (Index in meta["profiles"]), -1 ohne Profile
    profiles       [M]        Bitmaske aller Profile, die diesen Weg fahren (Bit k = meta["profiles"][k])

Zusätzlich (als JSON-Text):
    scenes         Liste von Scene.to_dict()  -> Scene.from_dict()
    meta           benutzte Config (meta["config"]), Config-Datei, Erzeugungszeit,
                   Beschreibung von Szenengenerator, Solver, Sensoren, Version

Wichtig fürs Training: Train/Val nach scene_id trennen, nicht nach Sample.
Ältere Datensätze haben manche Felder nicht (Version 1: mask/traj_length/end_reason,
Version 2: episode_id/step/perturbed/profile/profiles, Version 3: v0/omega0); load_dataset ergänzt sie.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

FORMAT_VERSION = 4   # 2: mask, traj_length, end_reason; 3: episode_id, step, perturbed, profile(s); 4: v0, omega0


def save_dataset(path: str, arrays: dict[str, np.ndarray], scenes: list[dict], meta: dict) -> None:
    meta = {**meta, "format_version": FORMAT_VERSION}
    np.savez_compressed(
        path,
        **arrays,
        scenes=np.array(json.dumps(scenes)),
        meta=np.array(json.dumps(meta, default=_to_json)),
    )


def load_dataset(path: str) -> dict:
    """Lädt den Datensatz. Rückgabe: Arrays wie oben, plus 'scenes' (Liste) und 'meta' (dict).
    Ein Ordner mit Teilen (Generate_Testset --workers) wird zu einem Datensatz zusammengesetzt."""
    if os.path.isdir(path):
        return _join_shards(path)
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    data["scenes"] = json.loads(str(data["scenes"]))
    data["meta"] = json.loads(str(data["meta"]))
    if "mask" not in data:                                   # Version 1: ganze Wege
        data["mask"] = np.ones(data["traj"].shape[:2], dtype=bool)
        data["traj_length"] = data["length"].copy()
        data["end_reason"] = np.ones(len(data["length"]), dtype=np.int8)
    if "episode_id" not in data:                             # Version 2: ein Paar pro Fahrt, ohne Profile
        m = len(data["length"])
        data["episode_id"] = data["pair_id"].copy()
        data["step"] = np.zeros(m, dtype=np.int16)
        data["perturbed"] = np.zeros(m, dtype=bool)
        data["profile"] = np.full(m, -1, dtype=np.int8)
        data["profiles"] = np.zeros(m, dtype=np.int32)
    if "v0" not in data:                                     # Version 3: Fahrzeug steht an jeder Pose
        data["v0"] = np.zeros(len(data["length"]), dtype=np.float32)
        data["omega0"] = np.zeros(len(data["length"]), dtype=np.float32)
    return data


def _join_shards(folder: str) -> dict:
    """Alle Teile eines Ordners hintereinander. Die laufenden Nummern werden durchgezählt."""
    parts = [load_dataset(f) for f in dataset_files(folder)]
    offset = {"scene_id": 0, "pair_id": 0, "episode_id": 0}
    for d in parts:
        n = {"scene_id": len(d["scenes"]), "pair_id": d["meta"]["n_pairs"], "episode_id": d["meta"]["n_episodes"]}
        for k in offset:
            d[k] = d[k] + offset[k]
            offset[k] += n[k]
    data = {k: np.concatenate([d[k] for d in parts]) for k in parts[0] if k not in ("scenes", "meta")}
    data["scenes"] = [s for d in parts for s in d["scenes"]]
    meta = dict(parts[0]["meta"])
    for k, v in meta.items():
        if k.startswith("n_") and isinstance(v, int):        # Zähler aller Teile addieren
            meta[k] = sum(d["meta"].get(k, 0) for d in parts)
    info = os.path.join(folder, "info.json")
    if os.path.exists(info):                                 # Config des ganzen Datensatzes statt der des ersten Teils
        with open(info, encoding="utf-8") as f:
            meta["config"] = json.load(f)["config"]
    data["meta"] = meta
    return data


def dataset_files(path: str) -> list[str]:
    """Ein Datensatz ist eine .npz-Datei oder ein Ordner mit Teilen shard_XXX.npz (Generate_Testset --workers).
    Rückgabe: die zugehörigen .npz-Dateien."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "shard_*.npz")))
        if not files:
            raise FileNotFoundError(f"Keine shard_*.npz in {path}")
        return files
    return [path]


def list_datasets(folder: str) -> list[str]:
    """Alle Datensätze in folder: .npz-Dateien und Ordner mit Teilen, neueste zuerst."""
    items = glob.glob(os.path.join(folder, "*.npz"))
    items += [d for d in glob.glob(os.path.join(folder, "*"))
              if os.path.isdir(d) and glob.glob(os.path.join(d, "shard_*.npz"))]
    return sorted(items, key=os.path.basename, reverse=True)


def newest_dataset(folder: str = "Test_Sets") -> str:
    """Pfad des zuletzt erzeugten Datensatzes in folder (Datei oder Ordner mit Teilen)."""
    files = list_datasets(folder)
    if not files:
        raise SystemExit(f"Kein Datensatz in {folder}/ gefunden. Zuerst Generate_Testset.py ausführen.")
    return max(files, key=os.path.getmtime)


def _to_json(obj):
    """numpy-Typen in JSON-Typen umwandeln (z. B. np.float64 in Configs)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Nicht JSON-serialisierbar: {type(obj)}")
