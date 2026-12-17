# Versuchsprotokoll Flow-Matching-Pfadplaner

Dieses Protokoll beschreibt die Kette der Änderungen in zeitlicher Reihenfolge.
Zu jedem Schritt steht, warum wir ihn gemacht haben, was sich geändert hat
(Code, Configs, Commits, Runs) und was dabei herauskam.

Einheiten und Messgrößen, wenn nicht anders angegeben:

| Messgröße | Bedeutung |
|---|---|
| **Kollision** | Anteil gezogener Samples, deren Pfad (Roboterradius 0,3 m) ein Hindernis der echten Szene trifft |
| **alle K** | Anteil Posen, bei denen *alle* K gezogenen Samples kollidieren, also kein brauchbarer Pfad dabei ist |
| **minADE** | mittlerer Punktabstand des besten von K Samples zum Expertenpfad |
| **Stopp erkannt** | alle Punkte eines Samples liegen innerhalb 0,15 m vom Start |

Datensätze liegen in `Test_Sets/`, Trainingsläufe in `Flow_Matching/Runs/`. Beide
sind nicht im Git. Die veröffentlichten Modelle liegen in [Modelle/](Modelle/).

---

## Überblick

| # | Schritt | Commit | Wichtigstes Ergebnis |
|---|---|---|---|
| 1 | Grundpipeline (Zufallsboxen, A*, Lidar) | 5d67616, ae07225 | Datensatz-App, noch kein Training |
| 2 | Realistisches Lidar, scan-konsistenter Experte, Parcours | dfd22be | Labels nur bis zur Sichtgrenze, Format v4 |
| 3 | Flow-Matching-Training auf Parcours | 9465696 | ca. 40 % → 19–22 % Kollision; Spiegelung und σ = 0,25 helfen |
| 4 | Szenen Wand und Engstelle | 9465696 | Wand zu leicht (2,7 %), Engstelle als Hauptszene |
| 5 | Netzgröße und Datenmenge (Skalierung) | 9465696 | 512×4 + 3000 Szenen: 2,6 % |
| 6 | Transfer in neue Umgebungen | 4cb1855 (Configs) | L und Zufallskisten unkritisch, Kisten im Weg 20,2 % |
| 7 | Mix v1 (Training mit Wegkisten) | – | Wegkisten 20,2 → 10,4 % |
| 8 | Analyse: Experte plant rückwärts | – | Experte plante durch Unbekanntes, Pendelepisoden |
| 9 | Experte v2 und Taschen-Szenen | 4cb1855 | Gedächtnis, Routentreue, Stopp-Label, Pendelfilter |
| 10 | Mix v2 | bcf2bf9 (Modell 08) | Tasche einseitig 31,7 → 4,1 %, Stopp erkannt 88,6 % |
| 11 | Modelle veröffentlicht | bcf2bf9 | Ordner `Modelle/` mit README je Modell |
| 12 | Netzpfade wie Expertenlabels kürzen | – (nur Auswertung) | 53–71 % der Kollisionen fallen weg |
| 13 | Kartesische Lidar-Kodierung | noch nicht committet | 0,5–1,7 Prozentpunkte schlechter als polar; polar bleibt |

---

## 1. Grundpipeline

**Commits:** 5d67616 (12.11.2026), ae07225 (17.11.2026)

- Szenen mit Zufallsboxen; der A*-Löser liefert mehrere verschiedene Pfade, gewichtet nach Länge.
- Lidar- und IMU-Modell; Beobachtungen im Roboterframe.
- Generator, der aus einer Config einen Datensatz (`.npz`) erzeugt; Viewer und Streamlit-App (`App.py`).
- In ae07225 wurde das erste Trainingsmodul wieder entfernt. Erst sollte der Datensatz stimmen.
- Die IMU fiel aus der Standard-Config, denn der Roboter steht und die IMU liefert dann keine Information.

---

## 2. Realistisches Lidar, scan-konsistenter Experte, Parcours

**Commit:** dfd22be (03.12.2026)

**Warum:** Das Netz soll später auf dem echten Roboter laufen. Simulierte Scans
und Labels müssen deshalb zu dem passen, was der Roboter wirklich sieht.

**Änderungen**

| Bereich | Änderung |
|---|---|
| Lidar | Nachbau des RPLIDAR A2M12: 1450 Strahlen, 12 m Reichweite, `inf` ohne Echo, entfernungsabhängiges Rauschen, Ausfälle an Kanten und Flächen, vom Roboter verdeckte Sektoren. Kalibriert auf echten Aufnahmen (`Compare_Lidar_Real.py`). |
| Raum | Raum- und Kistengrößen aus der SLAM-Karte des Labors: 5,4 × 5,5 m, Eurokisten 60 × 40 cm |
| Experte | Plant nur auf dem Startscan (`Scenes/Observed_Scene.py`). Pfade werden an der Sichtgrenze, am Ziel oder nach 2 m Horizont abgeschnitten (`Trajectory_Horizon.py`; Horizont mit `Analyze_Horizon.py` gewählt). Fester Punktabstand 0,1 m mit Maske. |
| Fahrerprofile | eng, vorsichtig, sehr vorsichtig, mittig. Sie ersetzen die Strafvarianten; A* bekommt optional Abstandskosten. |
| Rollouts | Der Roboter fährt seinen Pfad ab und plant neu, dazu verschobene Posen. Jede Pose hat v0/ω0. Während der Fahrt gelten nur Pfade als Label, die aus der aktuellen Bewegung fahrbar sind; sonst wird gebremst. |
| Szenen | Parcours-Generator mit Engstellen, Gängen, U- und L-Formen und Reihen aus Kisten oder Brettern |
| Format | Version 4 (Maske, Episode/Schritt, Profile, v0/ω0); alte Datensätze bleiben ladbar |

**Folge für alles Weitere:** Labels sind unterschiedlich lang. An der
Sichtgrenze, am Ziel oder bei Stopp endet ein Label früher. Im Training werden
die restlichen Punkte mit dem letzten Punkt aufgefüllt (`use_mask = False`).
Darum lernt das Netz, dass ein Pfad auch früh enden kann (siehe Schritt 12).

---

## 3. Flow-Matching-Training auf Parcours

**Commit:** 9465696 (08.12.2026), Paket `Flow_Matching/`

**Aufbau**
- x_t = (1−t)·x0 + t·x1; das Netz sagt die Geschwindigkeit v voraus; 20 Euler-Schritte.
- Ausgabe: 20 Punkte (x, y) im Fahrzeugframe, skaliert mit 2 m.
- Lidar: 1450 Strahlen → 360 Sektoren. Je Sektor der kürzeste Abstand, „invers“ kodiert als min(0,15/r, 1), dazu der Echoanteil. Das ergibt 720 Werte.
- Weitere Eingänge: Ziel (x, y)/4, v0/0,8, ω0/1,5.
- Lidar-Encoder (MLP) 720 → 256 → 128, danach das Hauptnetz.

**Versuche und Ergebnisse (Parcours-Testset)**

| Variante | Kollision | Bemerkung |
|---|---|---|
| Erster kleiner Datensatz | ca. 40 % | Ausgangspunkt |
| Großer Datensatz | ca. 22 % | Datenmenge war der größte Hebel |
| CNN-Lidar-Encoder | 20,9 % | kaum besser als das MLP, wieder entfernt |
| Links/rechts-Spiegelung | 22,1 %, minADE 6,2 cm | bleibt drin: verdoppelt die Daten ohne Nachteil |
| Hindernisstrafe im Loss, w = 50 / 1000 | 18,9 % / 17,7 % | kleiner Gewinn, wieder entfernt: verzerrt das Flow-Matching-Ziel |
| Quellverteilung Rauschen σ = 0,25 statt 1 | ca. 19 %, minADE 5,1–5,4 cm | σ = 0,25 ist seitdem Standard |
| Quellverteilung „Linie“ | ca. 19 % | kein Vorteil gegenüber Rauschen |

**Erkenntnis:** Der Parcours war zu vielfältig, um einzelne Effekte sauber zu
messen. Deshalb sind wir auf kontrollierte Szenen umgestiegen.

---

## 4. Szenen Wand und Engstelle

**Commit:** 9465696

| Szene | Aufbau | Ergebnis |
|---|---|---|
| `wand` | Fahrt auf eine Wand zu | 2,7 % Kollision, zu leicht als Prüfstein |
| `engstelle` | Gang mit Durchlass, dahinter eine Querwand, die eine T-Kreuzung bildet; das Ziel liegt in der Szene; zufällige Startgeschwindigkeit | Hauptszene für alle weiteren Versuche |

---

## 5. Netzgröße und Datenmenge

**Commit:** 9465696 (Größen-Presets und Skalierungsplots)
**Modelle:** 01–06 in [Modelle/](Modelle/)

**Netzgröße** (Datensatz `engstelle_300`)

| Modell | Netz | Kollision |
|---|---|---|
| 01 | 64×2 | 44,6 % |
| 02 | 128×2 | 27,1 % |
| 03 | 256×3 | 13,8 % |
| 04 | 512×4 | 9,6 % |

Ein höheres Abstandsgewicht (Clearance 4) brachte bei 512×4 mit ca. 9 % kaum etwas.

**Datenmenge** (Netz 512×4)

| Modell | Szenen | Kollision |
|---|---|---|
| 04 | 300 | 6,2 % |
| 05 | 1000 | 3,2 % |
| 06 | 3000 | 2,6 % |

*Hinweis: In der Größenreihe steht 512×4 bei 9,6 %, in der Datenreihe bei 6,2 %.
Den Grund für den Unterschied muss man noch in den Runs nachprüfen (Testset und Auswertung).*

**Skalierungsfit** Kollision = c + a·x^(−b)

| Reihe | c (Untergrenze) | a | b |
|---|---|---|---|
| Netzparameter | 6,0 % | 7,17e4 | 0,72 |
| Datenmenge | 2,4 % | 6,44e3 | 1,30 |

**Erkenntnis:** Mehr Daten senken die Kollisionen stärker als ein größeres Netz.
Ab ca. 3000 Szenen sind wir nahe an der Untergrenze von 2,4 %. Ab hier wird die
Datenqualität, also Szenenvielfalt und Expertenverhalten, wichtiger als die Menge.

---

## 6. Transfer in neue Umgebungen

**Modell:** 06 (nur auf T-Engstelle trainiert)
**Configs:** `engstelle_L.json`, `engstelle_kisten.json`, `engstelle_weit.json`, `engstelle_wegkisten.json` (in 4cb1855 committet)

Neue Optionen in `Scenes/Passage.py`, standardmäßig alle aus (alte Datensätze bleiben reproduzierbar, das ist geprüft):

| Option | Was sie macht |
|---|---|
| `l_prob` | L-Abschnitt statt T |
| `extra_boxes` | Kisten zufällig im Raum, mit Freiraum um den Pfad („Kisten zufällig“) |
| `path_boxes` | Kisten gezielt im Vorraum zwischen Gangausgang und Querwand, also auf dem Weg („Kiste im Weg“) |
| `gap_to_wall` | weiterer Abstand zur Querwand („weit“) |

| Testset | Kollision (Modell 06) |
|---|---|
| T (Training) | 2,6 % |
| L | 2,5–2,7 % |
| Kisten zufällig | 3,9–4,0 % (keine Treffer an den Zusatzkisten) |
| **Kiste im Weg** | **20,2 %** (77 % der Treffer an der Kiste) |

Weitere Messungen bei „Kiste im Weg“:
- Bei K = 8 Samples kollidieren auf 10,9 % der Posen alle 8.
- Die ersten Kollisionen liegen meist 0,8–2 m vom Start entfernt.

**Erkenntnis:** Die Geometrie (L, Abstand) überträgt sich gut. Ein Hindernis,
das das Netz nie auf dem Weg gesehen hat, ignoriert es dagegen weitgehend.

---

## 7. Mix v1: Training mit Kisten im Weg

**Daten:** engstelle_3000 + engstelle_kisten_500 + engstelle_wegkisten_1000
**Modell:** 07 (Run 2026-12-08_23-11-22)

| Testset | Modell 06 | Mix v1 (07) |
|---|---|---|
| T | 2,6 % | unverändert |
| Kiste im Weg | 20,2 % | 10,4 % |
| alle 8 kollidieren (K = 8) | 10,9 % | 0,8 % |

**Lossverlauf:** Auf Wegkisten lag der Val-Loss bei 0,0057, der Train-Loss bei
0,0033. Das Netz überfittet dort, auf T liegt der Val-Loss bei 0,0027.
Einige Posen zeigten einen Fächer von Samples in alle Richtungen, obwohl die
Szene einem T stark ähnelte.

---

## 8. Analyse: Warum plant der Experte rückwärts?

Die Fächer aus Schritt 7 gingen auf widersprüchliche Expertenlabels zurück. Zwei Ursachen:

1. **Planen durch Unbekanntes:** 8 % der Wegkisten-Szenen sind mit der vollen
   Szene gar nicht lösbar. Der Scan-Experte hielt die unsichtbare Rückseite einer
   Kistenreihe für frei und plante hindurch. Nach dem Einfahren sah er die Wand
   und wollte zurück, teilweise durch die zuvor gesehene Wand.
2. **Pendeln:** Eine einzelne Episode wechselte von Schritt 6 bis 28 zwischen zwei
   Routen hin und her. Sie lieferte 23 der 28 Rückwärtslabels.

Kein Label führte durch ein echtes Hindernis. Das Problem war die
Widersprüchlichkeit der Labels, nicht ihre Gültigkeit.

**Vorgaben des Nutzers daraus:**
- kein Planen durch Unbekanntes;
- ein Gedächtnis für gesehene Hindernisse;
- Sackgassen und zu enge Stellen ins Training aufnehmen;
- anhalten, wenn es wirklich keinen Weg gibt;
- Pendelposen herausfiltern.

---

## 9. Experte v2 und Taschen-Szenen

**Commit:** 4cb1855 (09.12.2026)
**Config:** `engstelle_wegkisten_v2.json`

**Experte v2** (Schalter im Rollout, standardmäßig aus):

| Schalter | Wert | Wirkung |
|---|---|---|
| `memory` | true | Alle Scantreffer einer Episode bleiben Hindernis (`ObservedScene.remember`) |
| `commit_ratio` | 0,8 | Die alte Route bleibt, außer sie ist blockiert oder eine neue ist kürzer als 0,8 × Restlänge |
| `stop_label` | true | Kein Weg: Label aus lauter Nullen, `end_reason` 3 = „Stopp“. In Fahrt wird erst gebremst. |
| `stall_window` / `stall_max` | 6 / 3 | Wenn die Planlänge über mehrere Schritte nicht um mehr als 0,1 m sinkt, endet die Episode. Samples ab dem ersten Stillstand werden verworfen (Pendelfilter). |

**Neue Szenen** (`pocket` in `Passage.py`): Taschen hinter der Querwand, vom Start aus nicht sichtbar.

| Tasche | Aufbau | Erwartetes Verhalten |
|---|---|---|
| „zu“ | ringsum geschlossen | einfahren, erkennen, anhalten |
| „einseitig“ | eine Seite offen, mindestens 0,8 m hinter der Wand | Ausweg finden |

- Das Ziel liegt außerhalb der Tasche.
- Die Querwand wurde verlängert, damit es keinen Schlupf zwischen Wandende und Seitenwand gibt.
- Anteil im Datensatz: je 15 % „zu“ und „einseitig“.

Datensätze: `engstelle_wegkisten_v2_1000` (998 Szenen, 12194 Samples),
Testset `engstelle_wegkisten_v2_test_seed12345` (99 Szenen, 1221 Samples).

---

## 10. Mix v2

**Daten:** engstelle_3000 + engstelle_kisten_500 + engstelle_wegkisten_v2_1000
**Modell:** 08 (Run 2026-12-09_00-42-42)

Auswertung je Szenenklasse mit K = 16:

| Klasse | Kollision | alle K | Weiteres |
|---|---|---|---|
| T | 2,1 % | 0,1 % | |
| Kiste im Weg (v2) | 6,1 % | 0,9 % | |
| Tasche einseitig | **4,1 %** | 0 % | minADE 3,6 cm; vorher 23,0 % (Mix v1) und 31,7 % (Modell 06) |
| Tasche zu | 2,4 % | | **Stopp erkannt 88,6 %** |

„Falsche Stopps“ von ca. 4–5 % in anderen Klassen sind fast nur Posen kurz vor
dem Ziel. Bei 6,2 % der T-Posen ist schon der Expertenpfad kürzer als 0,15 m.

**Erkenntnis:** Saubere Expertenlabels (v2) brachten bei Sackgassen mehr als die
größere Datenmenge davor.

---

## 11. Modelle veröffentlicht

**Commit:** bcf2bf9

[Modelle/](Modelle/) enthält die Modelle 01–08. Jedes hat `model.pt`,
`config.json`, `history.json` und eine README zu Training, Daten und Ergebnissen.
Die Übersichts-README beschreibt Netzein- und -ausgänge.
[beispiel_ziehen.py](Modelle/beispiel_ziehen.py) zeigt, wie man aus einem rohen Scan Pfade zieht.

---

## 12. Netzpfade wie die Expertenlabels kürzen

**Warum:** Die Labels enden an Sichtgrenze, Ziel oder Horizont. Das Netz gibt
aber immer 20 Punkte aus, und auch der Teil hinter der Sichtgrenze wurde bisher
als Kollision gezählt.

**Vorgehen** (nur Auswertung, kein neues Training): Jeden gezogenen Pfad genauso
kürzen wie die Expertenlabels. Gekürzt wird am Ziel (< 0,1 m), an der Sichtgrenze
des aktuellen Scans oder nach 2 m. Die Sichtgrenze wird zweimal bestimmt: mit
idealem Scan und mit verrauschtem Scan. Der verrauschte Scan ist das, was der
Roboter wirklich hätte.

Kollision mit Modell 08:

| Testset | ungekürzt | gekürzt, ideal | gekürzt, verrauscht |
|---|---|---|---|
| T | 1,9 % | 0,5 % | 0,8 % |
| Wegkisten v1 | 10,8 % | 3,5 % | 4,7 % |
| v2 Kiste im Weg | 5,9 % | 1,9 % | 2,4 % |
| v2 Tasche einseitig | 3,6 % | 0,5 % | 1,0 % |
| v2 Tasche zu | 2,2 % | 0,2 % | 1,0 % |

- Mit verrauschtem Scan fallen **53–71 % der Kollisionen weg**.
- Modell 06 auf „einseitig“: 30,8 → 6,1 %.
- Übrig bleiben vor allem abgeschnittene Ecken im sichtbaren Bereich und gelegentlich Samples in die falsche Richtung.

**Offen:** Schritt 2 des Vorschlags, also ein Training mit `use_mask` und voller Maske für Stopp-Labels.

---

## 13. Kartesische Lidar-Kodierung

**Status:** Ausgewertet. Der Code ist noch nicht committet.

**Idee (Nutzer):** Das Netz bekommt bisher je Sektor einen Abstand an fester
Winkelposition (polar). Die Ausgabe liegt aber kartesisch im Fahrzeugframe.
Gibt man die Hindernisse gleich als Punkte im Fahrzeugframe ein, muss das Netz
die Umrechnung nicht selbst lernen.

**Änderungen**

| Datei | Änderung |
|---|---|
| `Data.py` | Je Sektor der nächste Treffer als (x + 0,074 m Lidar-Versatz, y) / 4 m, dazu der Echoanteil. Das ergibt 1080 statt 720 Eingänge. Punkte über 4 m und Strahlen ohne Echo liegen auf dem 4-m-Kreis. |
| `Config.py` | `lidar_encoding = "cartesian"`, `cartesian_range = 4.0` |
| `Model.py` | 3 Werte je Sektor bei kartesischer Kodierung |
| `App_Training.py` | Auswahl „Punkt (x, y) im Fahrzeugframe“ |
| `configs/gross_512x4_kartesisch.json` | wie 512×4, nur mit kartesischer Kodierung |

**Prüfungen:**
- Die Kodierung stimmt mit einer direkten Berechnung überein (max. Fehler 4e-8).
- Gespiegelte Scans ergeben zu 96,9 % die gespiegelten Punkte. Der Rest kommt von den verdeckten Sektoren.

**Versuch:** gleiche Daten wie Mix v2, Vergleich mit Modell 08 je Klasse, ungekürzt und gekürzt.

**Run:** `Runs/2026-12-14_19-20-58` (1.243.624 Parameter, Modell 08 hat 1.151.464; 1000 Epochen)

**Training:** Der Train-Loss ist gleich (0,0022). Der Val-Loss ist höher: 0,0035
gegenüber 0,0033 bei Modell 08. Die kartesische Variante generalisiert also etwas schlechter.

**Klassenauswertung** (K = 16, ungekürzt)

| Klasse | Kollision Mix v2 (polar) | Kollision kartesisch | alle K (polar / kartesisch) | minADE (polar / kartesisch) |
|---|---|---|---|---|
| T | 2,1 % | 2,6 % | 0,1 / 0,1 % | 1,4 / 1,5 cm |
| Wegkisten v1 | 11,2 % | 12,9 % | 1,8 / 2,7 % | 4,7 / 5,1 cm |
| v2 Kiste im Weg | 6,1 % | 7,2 % | 0,9 / 1,1 % | 2,6 / 2,8 cm |
| v2 Tasche einseitig | 4,1 % | 4,9 % | 0,0 / 0,5 % | 3,6 / 3,5 cm |
| v2 Tasche zu | 2,4 % | 3,0 % | 0,0 / 0,0 % | 2,4 / 2,7 cm |

Stopp erkannt in „Tasche zu“: 88,6 % (polar) gegenüber 85,2 % (kartesisch).

**Gekürzt wie die Expertenlabels** (Kollision mit verrauschtem Scan)

| Testset | polar | kartesisch |
|---|---|---|
| T | 0,8 % | 1,1 % |
| Wegkisten v1 | 4,7 % | 5,5 % |
| v2 Kiste im Weg | 2,4 % | 3,1 % |
| v2 Tasche einseitig | 1,0 % | 2,1 % |
| v2 Tasche zu | 1,0 % | 1,7 % |

**Erkenntnis:** Die kartesische Kodierung ist in allen Klassen um 0,5–1,7
Prozentpunkte schlechter und in keiner besser. Es ist ein einzelner Lauf mit
einem Seed, ein Teil des Abstands kann also Zufall sein. Einen Vorteil zeigt
der Versuch aber nicht.

Mögliche Gründe:
- Bei der polaren Kodierung ist die Position im Vektor schon der Winkel. Das MLP muss nur den Abstand lesen.
- Kartesisch muss es x und y je Sektor gemeinsam auswerten.
- Die inverse Abstandskodierung betont nahe Hindernisse stark. Kartesisch ist der Maßstab linear bis 4 m, nahe Hindernisse fallen also weniger auf.

Polar bleibt Standard. Die kartesische Option bleibt im Code und ist für weitere Versuche wählbar.

---

## 14. Erster Test auf dem Roboter, Simulation und Mix v3

**Beobachtungen mit Modell 08 auf dem Roboter** (offener Raum, eine Kiste, Pure Pursuit):
- Liegt das Ziel mehr als etwa ±45° neben dem Roboter, werden die Wege deutlich schlechter.
- Steht eine Kiste genau zwischen Roboter und Ziel, fährt er hinein oder ist unentschlossen.
- Der Roboter wendet nie auf der Stelle; die Wege haben immer einen kleinen Radius.

**Gemessene Fahrzeugdaten:** v_max 1,43 m/s, ω_max etwa 1,0 rad/s, Beschleunigung 2,6 m/s²,
Bremsen 3,4 m/s². Bisher waren im Datensatz 0,8 m/s, 0,5 m/s² und 0,8 m/s² angenommen.

**Simulation** (`sim_tests.py`, Scratchpad): Drehtest auf der Stelle, Kiste seitlich verschoben
zwischen Start und Ziel, v0-Sweep mit Kiste mittig. Modell 08 zeigt alle drei Probleme.

**Ursache:** Lücken in den Trainingsdaten.
- Ziel hinter dem Roboter: nur 0,4 % der Samples in Engstelle und Kisten.
- Wendung aus dem Stand: nur 3–4 % der Labels beginnen mit einem Knick über 90°.
- Dazu das zu träge Fahrzeugmodell.

**Änderungen v3:**
- Neue Szene `offener_raum`: 1–2 Kisten auf der Linie Start–Ziel, 0–2 freie Kisten.
- Rollout-Option `turn_prob`: Zusätzliche Posen im Stand mit zufälliger Richtung, bei der Hälfte mit ω0 ≠ 0.
- Fahrzeugdaten wie gemessen, start_v bis 1,43 m/s.
- `TrainConfig.v_norm` / `omega_norm`: Die Normierung bleibt bei 0,8 / 1,5 und damit kompatibel zum Code auf dem Roboter.
- Daten: offener_raum_v3_2000, engstelle_v3_3000, engstelle_kisten_v3_500, engstelle_wegkisten_v3_1000,
  insgesamt 68.783 Trainings-Samples. Netz 512×4, 1000 Epochen, Val-Loss 0,0034.

**Ergebnis Simulation, Drehtest** (Fortschritt zum Ziel je Wegmeter / Kollision):

| Zielwinkel | 08 frei | v3 frei | 08 Kiste seitlich | v3 Kiste seitlich |
|---|---|---|---|---|
| 0–45° | 0,97 / 0 % | 1,00 / 0 % | 0,84 / 17 % | 0,78 / 0 % |
| 46–90° | 0,73 / 0 % | 1,00 / 0 % | 0,54 / 26 % | 0,79 / 0 % |
| 91–135° | 0,41 / 0 % | 1,00 / 0 % | 0,17 / 12 % | 0,80 / 0 % |
| 136–180° | 0,16 / 1 % | 1,00 / 0 % | 0,21 / 28 % | 0,79 / 0 % |

Die Startrichtung weicht bei v3 im Median 2° vom Experten ab (bei 08 waren es bis zu 67°).
v3 wendet auf der Stelle.

**Kiste mittig, Anteil der Wege in die Kiste:**

| v0 (m/s) | 0 | 0,3 | 0,6 | 0,8 | 1,0–1,43 |
|---|---|---|---|---|---|
| 08 | 45 % | 53 % | 62 % | 69 % | 61–66 % |
| v3 | 17 % | 48 % | 91 % | 100 % | 100 % |

Aus dem Stand ist v3 deutlich besser. Bei Fahrt ist es schlechter als 08. Bei Versatz ±0,1 m
zur Mitte und v0 = 0 wählt v3 jetzt beide Seiten (bei 08 gab es immer nur eine).

**Ursache für die Fahrt-Schwäche:** Kann der Experte beim Fahren keinen Weg aus v0 heraus fahren
(Kiste direkt voraus), speichert er an dieser Pose **kein Sample**, sondern bremst und labelt erst
die langsamere Pose. Deshalb kommt „schnell, Kiste direkt voraus“ in den Daten nicht vor. Das Netz
extrapoliert „schnell“ als „geradeaus“. Mit start_v bis 1,43 m/s ist die Lücke größer geworden.

**Alte Testsets** (Kollision pro Sample, ungekürzt / gekürzt mit verrauschtem Scan):

| Testset | 08 | v3 |
|---|---|---|
| T | 2,1 / 0,8 % | 3,6 / 1,4 % |
| L | 2,5 / 1,1 % | 4,1 / 1,9 % |
| Kisten | 2,8 / 1,0 % | 5,1 / 2,2 % |
| Wegkisten v1 | 11,2 / 4,7 % | 15,0 / 6,5 % |
| v2 Kiste im Weg | 6,1 / 2,4 % | 9,1 / 3,4 % |
| v2 Tasche einseitig | 4,1 / 1,0 % | 6,1 / 2,4 % |
| v2 Tasche zu | 2,4 / 1,0 % | 5,1 / 2,2 % |
| Offener Raum v3 (neu) | 6,6 / 1,9 % | 3,1 / 1,1 % |

Stopp erkannt (Tasche zu): 88,6 % → 80,9 %. Auf den alten Testsets ist v3 etwa 1–2 Prozentpunkte
schlechter. Ein Teil davon kommt daher, dass die alten Labels mit dem alten, trägen Fahrzeugmodell
erzeugt wurden.

---

## 15. Mix v3b: blockierte Fahrt-Posen labeln

**Änderung:** neue Rollout-Option `label_blocked` (Default aus).
- Bisher: Ist beim Fahren kein Weg aus v0 heraus fahrbar, speichert der Experte an dieser Pose kein Sample.
- Neu: Er speichert dort die Wege, die nur „zu schnell“ sind, also in Fahrtrichtung beginnen und mit Abbremsen fahrbar sind. Danach bremst er wie bisher.
- Configs `configs/*_v3b.json` = v3 + `label_blocked`. Daten: 99.323 Samples (v3: 85.723, etwa +15 %).
- Training wie Mix v3. Lauf `Runs/2026-12-17_21-52-47`, Val-Loss 0,0037.

**Kiste mittig, Anteil der Wege in die Kiste:**

| v0 (m/s) | 0 | 0,3 | 0,6 | 0,8 | 1,0 | 1,2 | 1,43 |
|---|---|---|---|---|---|---|---|
| 08 | 45 % | 53 % | 62 % | 69 % | 66 % | 61 % | 66 % |
| v3 | 17 % | 48 % | 91 % | 100 % | 100 % | 100 % | 100 % |
| v3b | 5 % | 5 % | 3 % | 3 % | 5 % | 2 % | 6 % |

Die restlichen Wege weichen aus (links 8–14 %, rechts 38–64 %) oder enden vor der Kiste
(19–47 %, bei höherer Geschwindigkeit mehr). Der Drehtest bleibt so gut wie bei v3
(Fortschritt 1,00 frei, 0,79–0,81 mit Kiste, keine Kollision).

**Testsets** (Kollision gekürzt, verrauschter Scan; v3 → v3b):
T 1,4 → 1,1 %, L 1,9 → 1,5 %, Kisten 2,2 → 1,9 %, Wegkisten v1 6,5 → 6,3 %,
v2 Kiste 3,4 → 3,8 %, v2 einseitig 2,4 → 1,8 %, v2 zu 2,2 → 1,2 %, offener Raum 1,1 → 1,1 %.
Modell 08 bleibt auf den alten Engstellen-Testsets leicht vorn (0,8–1,0 %).
Stopp erkannt (Tasche zu): 74,6 % (v3 80,9 %, 08 88,6 %).

**Erkenntnis:** Die Datenlücke „schnell, Hindernis direkt voraus“ war die Ursache. Mix v3b
ist der Kandidat für den nächsten Test auf dem Roboter.

---

## Offene Punkte

- Training mit `use_mask` und voller Maske für Stopp-Labels (Schritt 12, Teil 2).
- Scan-Ausfälle beim Kürzen vorsichtiger behandeln: Ein Strahl ohne Echo zählt derzeit als frei bis 12 m.
- Optional: kartesische Kodierung mit einem zweiten Seed oder mit inverser Abstandsskalierung wiederholen, um den Abstand abzusichern.
- Stopp-Erkennung in Sackgassen ist mit v3/v3b gesunken (88,6 → 74,6 %), prüfen.
