"""Normierte Skalierungsplots im Stil der Excel-Diagramme: Netzgröße und Datenmenge."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = sys.argv[1]
BLUE, ORANGE, GREY, TITLE = "#1F5AA6", "#ED7D31", "#D9D9D9", "#44546A"
if any("Segoe UI" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams.update({"font.size": 12})


def fit_floor(x, y):
    """y = c + a * x^-b; b per Gittersuche, a und c linear (c >= 0)."""
    best = None
    for b in np.linspace(0.1, 3.0, 2901):
        X = np.stack([np.ones_like(x), x ** -b], 1)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        if coef[0] < 0 or coef[1] <= 0:
            continue
        err = ((X @ coef - y) ** 2).sum()
        if best is None or err < best[0]:
            best = (err, b, *coef)
    _, b, c, a = best
    return c, a, b


def chart(ax, title, labels, x_meas, y_meas, x_extra, extra_labels, res_label, unit_fmt):
    c, a, b = fit_floor(x_meas, y_meas)
    x_all = np.concatenate([x_meas, x_extra])
    lab_all = labels + extra_labels
    n_m = len(x_meas)
    idx = np.arange(len(x_all))
    y0 = y_meas[0]
    coll = y_meas / y0 * 100                                      # Kollision normiert: erster Punkt = 100 %
    coll_fit = (c + a * x_all ** -b) / y0 * 100
    res = x_all / x_all.max() * 100                               # Aufwand normiert: größter Punkt = 100 %
    plateau = c / y0 * 100

    ax.axvspan(n_m - 0.5, len(x_all) - 0.5, color="#F2F2F2", zorder=0)
    ax.text(len(x_all) - 0.6, 108, "erwartet (hochgerechnet)", color="#7F7F7F", fontsize=11, ha="right", va="top")
    ax.plot(idx[:n_m], coll, "-", color=BLUE, lw=3, label="Kollision (gemessen)", zorder=3)
    ax.plot(idx[n_m - 1:], coll_fit[n_m - 1:], "--", color=BLUE, lw=2.5, label="Kollision (erwartet)", zorder=3)
    ax.plot(idx[:n_m], res[:n_m], "-", color=ORANGE, lw=3, label=res_label, zorder=3)
    ax.plot(idx[n_m - 1:], res[n_m - 1:], "--", color=ORANGE, lw=2.5, zorder=3)
    ax.axhline(plateau, color=BLUE, ls=":", lw=1.8, zorder=2)
    ax.text(-0.3, plateau - 3, f"erwartetes Plateau ≈ {plateau:.0f} % des Startwerts  (≈ {c:.1f} % Kollisionen)".replace(".", ","),
            color=BLUE, ha="left", va="top", fontsize=11)
    for i in range(n_m):
        ax.annotate(f"{y_meas[i]:.1f} %".replace(".", ","), (idx[i], coll[i]), xytext=(8, 4),
                    textcoords="offset points", ha="left", color=BLUE, fontsize=11, fontweight="bold")
    for i in range(n_m, len(x_all)):
        ax.annotate(f"≈ {c + a * x_all[i] ** -b:.1f} %".replace(".", ","), (idx[i], coll_fit[i]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=BLUE, fontsize=10.5)
    ax.set_xticks(idx, [f"{l}\n{unit_fmt(x)}" for l, x in zip(lab_all, x_all)], fontsize=10)
    ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20), [f"{v} %" for v in range(0, 101, 20)])
    ax.set_xlim(-0.4, len(x_all) - 0.6)
    ax.grid(axis="y", color=GREY); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(length=0)
    ax.set_title(title, color=TITLE, fontsize=15, pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=10)
    return c, a, b


fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
# Netz: Kollisionen auf den Validierungsszenen des 300er-Datensatzes
c1 = chart(axes[0], "Netz-Skalierungseffekt (300 Trainingsszenen)", ["64×2", "128×2", "256×3", "512×4"],
           np.array([36_104, 87_016, 299_176, 1_151_464], float), np.array([44.6, 27.1, 13.8, 9.6]),
           np.array([4.6e6, 18.4e6]), ["1024×4", "2048×4"], "Parameter (normiert, größter = 100 %)",
           lambda x: (f"{x / 1e6:.2f} Mio.".replace(".", ",", 1) if x >= 1e6 else f"{x / 1e3:.0f} Tsd."))
# Daten: Kollisionen auf dem frischen Testset
c2 = chart(axes[1], "Daten-Skalierungseffekt (Netz 512×4)", ["300", "1.000", "3.000"],
           np.array([300, 1000, 3000], float), np.array([6.2, 3.2, 2.6]),
           np.array([10_000, 30_000]), ["10.000", "30.000"], "Samples (normiert, größter = 100 %)",
           lambda x: "≈ " + f"{round(x * 9.7, -2):,.0f}".replace(",", ".") + " Samples")
fig.text(0.5, 0.005, "Kollision: erster Messpunkt = 100 %.  Aufwand: größter gezeigter Wert = 100 %.  "
         "Erwartete Werte: Anpassung Kollision = Sockel + a · Aufwand^(−b) an die Messpunkte.",
         ha="center", color="#7F7F7F", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT, dpi=110)
print("Netz:  Kollision = %.2f %% + %.3g * Parameter^-%.2f" % c1)
print("Daten: Kollision = %.2f %% + %.3g * Szenen^-%.2f" % c2)
