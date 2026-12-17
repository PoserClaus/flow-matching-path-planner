# 09_kartesisch_512x4

Gleiche Daten und gleiches Netz wie 08, aber der LiDAR wird **kartesisch** eingegeben: je Sektor der nächste Treffer als
Punkt (x, y) im Fahrzeugframe statt als inverser Abstand. Versuch aus [../../EXPERIMENTE.md](../../EXPERIMENTE.md), Abschnitt 13.
In allen Testklassen 0,5–1,7 Prozentpunkte schlechter als 08.

## Training

- Lauf: `Flow_Matching/Runs/2026-12-14_19-20-58` (Original), trainiert am 2026-12-14 19:20:58
- Config: `configs/gross_512x4_kartesisch.json` (`lidar_encoding = "cartesian"`, `cartesian_range = 4.0`)
- Netz: Hauptnetz 512 × 4, LiDAR-Encoder 1080 → 256 → 128, Zeit-Einbettung 64; **1.243.624 Parameter**
- Epochen 1000, Batch 256, Lernrate 0.001 (cosine), Weight Decay 0.0001, Gradient Clip 1.0
- Startverteilung x0: noise, σ = 0.25 (skaliert); Links/rechts-Spiegeln: ja; Maske im Loss: nein
- Gewichtetes Ziehen der Samples: ja; Validierung: 20 % der Szenen (Seed 0)
- Dauer 17 min auf cuda; Loss am Ende: Train 0.0022, Val 0.0035 (08: 0.0033)

## LiDAR-Eingang

360 Sektoren à 1°. Pro Sektor 3 Werte, als Blöcke hintereinander (erst alle x, dann alle y, dann alle Echo-Anteile):

- x = (0,074 m + r · cos φ) / 4 m und y = (r · sin φ) / 4 m. Dabei ist r der kürzeste Abstand im Sektor, gemessen ab dem Sensor, und φ der Winkel dieses Strahls.
- r ist auf 4 m begrenzt. Strahlen ohne Echo und Treffer weiter als 4 m liegen auf dem 4-m-Kreis.
- Anteil der Strahlen mit Echo.

Das ergibt 1080 Zahlen. `lidar_features` in `Flow_Matching/Data.py` rechnet das aus der Config aus; beim Ziehen ist
nichts anders als bei 08.

## Daten

Wie 08: `engstelle_3000`, `engstelle_kisten_500`, `engstelle_wegkisten_v2_1000`
(3598 Trainings- und 899 Validierungsszenen, 36750 / 9275 Samples).

## Ergebnisse

Kollision pro Sample (K = 16), Testsets mit Seed 12345, in Klammern Modell 08:

| Testset / Klasse | Kollision | alle 8 von 8 kollidieren | minADE | Stopp erkannt |
|---|---|---|---|---|
| T-Engstelle | 2,6 % (2,1) | 0,1 % (0,1) | 1,5 cm (1,4) | – |
| Kiste im Weg (Experte v1) | 12,9 % (11,2) | 2,7 % (1,8) | 5,1 cm (4,7) | – |
| v2: Kiste im Weg | 7,2 % (6,1) | 1,1 % (0,9) | 2,8 cm (2,6) | – |
| v2: Tasche einseitig | 4,9 % (4,1) | 0,5 % (0,0) | 3,5 cm (3,6) | – |
| v2: Tasche zu | 3,0 % (2,4) | 0,0 % (0,0) | 2,7 cm (2,4) | 85 % (89) |

Ein- und Ausgänge, Laden und Ziehen: siehe [../README.md](../README.md).
