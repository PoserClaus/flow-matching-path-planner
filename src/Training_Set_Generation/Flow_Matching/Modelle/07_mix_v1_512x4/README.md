# 07_mix_v1_512x4

T + zufällige Kisten + Kisten im Weg (Experte v1).

## Training

- Lauf: `Flow_Matching/Runs/2026-12-08_23-11-22` (Original), trainiert am 2026-12-08 23:11:22
- Netz: Hauptnetz 512 × 4, LiDAR-Encoder 720 → 256 → 128, Zeit-Einbettung 64; **1.151.464 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 15 min auf cuda; Loss am Ende: Train 0.0023, Val 0.0036

## Daten

- `engstelle_3000`: 3000 Szenen T-Engstelle (configs/engstelle.json, Seed 0; enthält die 1000er)
- `engstelle_wegkisten_1000`: 1000 Szenen T-Engstelle mit tieferem Vorraum und 1-2 Kisten im Weg, Experte v1 ohne Gedächtnis (configs/engstelle_wegkisten.json, Seed 0)
- `engstelle_kisten_500`: 500 Szenen T-Engstelle mit 1-3 zufällig verteilten Zusatzkisten (configs/engstelle_kisten.json, Seed 0)
- Zusammen: 3560 Trainings- und 890 Validierungsszenen, 36928 / 9214 Samples (ein Sample = Pose + Scan + ein Expertenweg)

## Ergebnisse


Kollision pro Sample (K = 16), Testsets mit Seed 12345 (fremde Szenen):

| Testset / Klasse | Kollision | alle 8 von 8 kollidieren | minADE | Stopp erkannt |
|---|---|---|---|---|
| T-Engstelle | 2,4 % | 0,3 % | 1,4 cm | – |
| Kiste im Weg (Experte v1) | 10,1 % | 0,9 % | 3,5 cm | – |
| v2: Kiste im Weg | 5,7 % | 0,5 % | 3,0 cm | – |
| v2: Tasche einseitig | 23,0 % | 7,7 % | 15,1 cm | – |
| v2: Tasche zu | 4,6 % | 0,7 % | 4,4 cm | 0 % |

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
