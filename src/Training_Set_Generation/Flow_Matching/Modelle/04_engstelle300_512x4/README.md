# 04_engstelle300_512x4

Größenreihe, größtes Netz; zugleich Startpunkt der Datenreihe.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-06_14-21-57` (Original), trainiert am 2026-12-06 14:21:57
- Netz: Hauptnetz 512 × 4, LiDAR-Encoder 720 → 256 → 128, Zeit-Einbettung 64; **1.151.464 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 1 min auf cuda; Loss am Ende: Train 0.0037, Val 0.0128

## Daten

- `engstelle_300`: 300 Szenen T-Engstelle (configs/engstelle.json, Seed 0)
- Zusammen: 240 Trainings- und 60 Validierungsszenen, 2318 / 602 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse

- Kollision 9,6 % (Validierungsszenen des 300er-Datensatzes, K = 8)
- Kollision 6,2 % auf engstelle_test_seed12345 (K = 8)

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
