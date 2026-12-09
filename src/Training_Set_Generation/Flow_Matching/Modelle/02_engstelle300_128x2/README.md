# 02_engstelle300_128x2

Größenreihe.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-06_14-20-13` (Original), trainiert am 2026-12-06 14:20:13
- Netz: Hauptnetz 128 × 2, LiDAR-Encoder 360 → 128 → 32, Zeit-Einbettung 32; **87.016 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 1 min auf cuda; Loss am Ende: Train 0.0110, Val 0.0134

## Daten

- `engstelle_300`: 300 Szenen T-Engstelle (configs/engstelle.json, Seed 0)
- Zusammen: 240 Trainings- und 60 Validierungsszenen, 2318 / 602 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse

- Kollision 27,1 % (Validierungsszenen des 300er-Datensatzes, K = 8)

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
