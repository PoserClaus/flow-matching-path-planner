# 03_engstelle300_256x3

Größenreihe.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-06_14-21-09` (Original), trainiert am 2026-12-06 14:21:09
- Netz: Hauptnetz 256 × 3, LiDAR-Encoder 360 → 256 → 64, Zeit-Einbettung 64; **299.176 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 1 min auf cuda; Loss am Ende: Train 0.0065, Val 0.0079

## Daten

- `engstelle_300`: 300 Szenen T-Engstelle (configs/engstelle.json, Seed 0)
- Zusammen: 240 Trainings- und 60 Validierungsszenen, 2318 / 602 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse

- Kollision 13,8 % (Validierungsszenen des 300er-Datensatzes, K = 8)

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
