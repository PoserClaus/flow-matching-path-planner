# 06_engstelle3000_512x4

Datenreihe, nur T. Referenz für die Übertragbarkeitstests.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-06_15-15-33` (Original), trainiert am 2026-12-06 15:15:33
- Netz: Hauptnetz 512 × 4, LiDAR-Encoder 720 → 256 → 128, Zeit-Einbettung 64; **1.151.464 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 8 min auf cuda; Loss am Ende: Train 0.0020, Val 0.0026

## Daten

- `engstelle_3000`: 3000 Szenen T-Engstelle (configs/engstelle.json, Seed 0; enthält die 1000er)
- Zusammen: 2399 Trainings- und 600 Validierungsszenen, 23240 / 5816 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse


Kollision pro Sample (K = 16), Testsets mit Seed 12345 (fremde Szenen):

| Testset / Klasse | Kollision | alle 8 von 8 kollidieren | minADE | Stopp erkannt |
|---|---|---|---|---|
| T-Engstelle | 2,7 % | 0,4 % | 1,6 cm | – |
| Kiste im Weg (Experte v1) | 20,3 % | 10,7 % | 7,0 cm | – |
| v2: Kiste im Weg | 11,9 % | 6,5 % | 5,3 cm | – |
| v2: Tasche einseitig | 31,7 % | 16,6 % | 19,7 cm | – |
| v2: Tasche zu | 5,3 % | 0,7 % | 3,8 cm | 0 % |

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
