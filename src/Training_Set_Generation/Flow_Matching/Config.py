"""
Config.py — alle Einstellungen für ein Training an einer Stelle.

Wird mit dem Run gespeichert (Runs/<Zeit>/config.json), damit jedes Ergebnis
nachvollziehbar ist. Die App-Seite "Training" zeigt jedes Feld als Eingabe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields


@dataclass
class TrainConfig:
    # ── Daten ────────────────────────────────────────────────────────────────
    datasets: list = field(default_factory=list)   # Pfade zu .npz-Datensätzen (werden zusammengelegt)
    val_fraction: float = 0.2      # Anteil der SZENEN für die Validierung (nie nach Samples trennen)

    # ── Eingaben (Bedingung c) ───────────────────────────────────────────────
    use_lidar: bool = True         # LiDAR-Scan als Eingabe
    use_goal: bool = True          # Ziel (x, y) im Fahrzeugframe
    use_speed: bool = True         # v0, omega0
    lidar_bins: int = 360          # Strahlen werden auf so viele Sektoren zusammengefasst (Minimum je Sektor)
    lidar_encoding: str = "inverse"  # "inverse": min_range / r (nah = 1, fern -> 0); "linear": r / max_range;
                                     # "cartesian": nächster Treffer je Sektor als (x, y) im Fahrzeugframe
    cartesian_range: float = 4.0   # m, "cartesian": Punkte werden durch diesen Wert geteilt, weiter weg = auf dem Kreis
    goal_scale: float = 4.0        # m, Ziel wird durch diesen Wert geteilt
    traj_scale: float = 2.0        # m, Wegpunkte werden durch diesen Wert geteilt (Horizont 2 m -> ca. [-1, 1])
    v_norm: float | None = None    # m/s, v0 wird durch diesen Wert geteilt. None: v_max aus dem Datensatz (alte Runs, 0,8)
    omega_norm: float | None = None  # rad/s, omega0 wird durch diesen Wert geteilt. None: omega_max aus dem Datensatz (1,5)
                                     # Fest setzen, wenn Datensätze mit verschiedenen Fahrzeuggrenzen gemischt werden

    # ── Netz ─────────────────────────────────────────────────────────────────
    lidar_hidden: int = 256        # versteckte Breite des LiDAR-Encoders
    lidar_features: int = 128      # Merkmale, die der LiDAR-Encoder ans Hauptnetz gibt
    time_emb: int = 64             # Größe der Zeit-Einbettung (Sinus/Cosinus)
    hidden: int = 512              # Breite des Hauptnetzes
    n_layers: int = 4              # Schichten des Hauptnetzes
    dropout: float = 0.0

    # ── Training ─────────────────────────────────────────────────────────────
    epochs: int = 300
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_schedule: str = "cosine"    # "cosine" (fällt auf 0) oder "constant"
    grad_clip: float = 1.0
    weighted_sampling: bool = True  # Samples proportional zu weight ziehen (jede Pose gleich oft, Wege nach Anteil)
    use_mask: bool = False         # True: aufgefüllte Punkte (Maske False) zählen nicht im Loss
    mirror: bool = True            # jedes Trainings-Sample mit Wahrscheinlichkeit 0.5 links/rechts spiegeln

    # ── Startverteilung x0 (woraus der Weg entsteht) ─────────────────────────
    source: str = "noise"          # "noise": x0 ~ N(0, sigma^2); "line": Gerade nach vorne + N(0, sigma^2)
    source_sigma: float = 1.0      # Streuung des Rauschens (skaliert, also * traj_scale in m)
    line_spacing: float = 0.1      # m, Punktabstand der Geraden ("line"); wie im Datensatz
    seed: int = 0
    device: str = "auto"           # "auto", "cuda" oder "cpu"

    # ── Auswertung ───────────────────────────────────────────────────────────
    eval_every: int = 25           # alle so viele Epochen: Wege ziehen und bewerten
    eval_poses: int = 150          # so viele Validierungs-Posen werden bewertet
    n_samples: int = 8             # K: gezogene Wege pro Pose
    ode_steps: int = 20            # Euler-Schritte beim Ziehen (t von 0 bis 1)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        d = {"mirror": False, **d}      # Runs von vor dem Spiegeln wurden ohne trainiert
        return cls(**{k: v for k, v in d.items() if k in names})
