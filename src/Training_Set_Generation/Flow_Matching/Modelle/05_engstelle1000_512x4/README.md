# 05_engstelle1000_512x4

Datenreihe.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-06_14-49-50` (Original), trainiert am 2026-12-06 14:49:50
- Netz: Hauptnetz 512 × 4, LiDAR-Encoder 720 → 256 → 128, Zeit-Einbettung 64; **1.151.464 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 3 min auf cuda; Loss am Ende: Train 0.0025, Val 0.0340

## Daten

- `engstelle_1000`: 1000 Szenen T-Engstelle (configs/engstelle.json, Seed 0; enthält die 300er)
- Zusammen: 800 Trainings- und 200 Validierungsszenen, 7713 / 1995 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse

- Kollision 3,2 % auf engstelle_test_seed12345 (K = 8)

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
