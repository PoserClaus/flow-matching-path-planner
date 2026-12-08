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

# Variante mit zwei Achsen: links echte Kollisionsrate (%), rechts der Aufwand in echten Einheiten.


def chart(ax, title, labels, x_meas, y_meas, x_extra, extra_labels, res_label, res_scale, res_unit, y_max):
    c, a, b = fit_floor(x_meas, y_meas)
    x_all = np.concatenate([x_meas, x_extra])
    n_m = len(x_meas)
    idx = np.arange(len(x_all))
    fit = c + a * x_all ** -b

    ax.axvspan(n_m - 0.5, len(x_all) - 0.5, color="#F2F2F2", zorder=0)
    ax.text(len(x_all) - 0.6, y_max * 0.98, "erwartet", color="#7F7F7F", fontsize=11,
            ha="right", va="top")
    ax.plot(idx[:n_m], y_meas, "-o", color=BLUE, lw=3, ms=7, label="Kollision gemessen (linke Achse)", zorder=4)
    ax.plot(idx[n_m - 1:], fit[n_m - 1:], "--", color=BLUE, lw=2.5, label="Kollision erwartet", zorder=4)
    ax.axhline(c, color=BLUE, ls=":", lw=1.8, zorder=2)
    ax.text(-0.3, c - y_max * 0.015, f"erwartetes Plateau ≈ {c:.1f} %".replace(".", ","), color=BLUE,
            ha="left", va="top", fontsize=11)
    for i in range(n_m):
        ax.annotate(f"{y_meas[i]:.1f} %".replace(".", ","), (idx[i], y_meas[i]), xytext=(8, 5),
                    textcoords="offset points", ha="left", color=BLUE, fontsize=11, fontweight="bold")
    for i in range(n_m, len(x_all)):
        ax.annotate(f"≈ {fit[i]:.1f} %".replace(".", ","), (idx[i], fit[i]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=BLUE, fontsize=10.5)
    ax.set_ylim(0, y_max)
    ax.set_ylabel("Kollisionsrate (%)", color=BLUE)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g} %"))
    ax.tick_params(axis="y", colors=BLUE, length=0)

    ax2 = ax.twinx()
    res = x_all / res_scale
    ax2.plot(idx[:n_m], res[:n_m], "-o", color=ORANGE, lw=3, ms=7, label=res_label + " (rechte Achse)", zorder=3)
    ax2.plot(idx[n_m - 1:], res[n_m - 1:], "--", color=ORANGE, lw=2.5, zorder=3)
    ax2.set_ylim(0, res.max() * 1.12)
    ax2.set_ylabel(f"{res_label} ({res_unit})", color=ORANGE)
    ax2.tick_params(axis="y", colors=ORANGE, length=0)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

    ax.set_xticks(idx, labels + extra_labels, fontsize=11)
    ax.set_xlim(-0.4, len(x_all) - 0.6)
    ax.grid(axis="y", color=GREY); ax.set_axisbelow(True)
    for a_ in (ax, ax2):
        for s in ("top", "right", "left"):
            a_.spines[s].set_visible(False)
        a_.spines["bottom"].set_color(GREY)
    ax.tick_params(axis="x", length=0)
    ax.set_title(title, color=TITLE, fontsize=15, pad=14)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10)
    return c, a, b


fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
c1 = chart(axes[0], "Netz-Skalierungseffekt (300 Trainingsszenen)",
           ["64×2\n36 Tsd.", "128×2\n87 Tsd.", "256×3\n299 Tsd.", "512×4\n1,15 Mio."],
           np.array([36_104, 87_016, 299_176, 1_151_464], float), np.array([44.6, 27.1, 13.8, 9.6]),
           np.array([4.6e6]), ["1024×4\n≈ 4,6 Mio."],
           "Parameter", 1e6, "Mio.", 50)
c2 = chart(axes[1], "Daten-Skalierungseffekt (Netz 512×4)",
           ["300", "1.000", "3.000"], np.array([300, 1000, 3000], float), np.array([6.2, 3.2, 2.6]),
           np.array([6_000]), ["6.000"], "Trainingsszenen", 1e3, "Tsd.", 7)
fig.text(0.5, 0.005, ("Modell: Kollision = c + a · x^(−b),  x = Parameter bzw. Trainingsszenen.   "
                      f"Netz: c = {c1[0]:.1f} %, a = {c1[1]:.3g}, b = {c1[2]:.2f}.   "
                      f"Daten: c = {c2[0]:.1f} %, a = {c2[1]:.3g}, b = {c2[2]:.2f}.").replace(".", ",") +
         "   Netz gemessen auf Val-Szenen des 300er-Datensatzes, Daten auf eigenem Testset.",
         ha="center", color="#7F7F7F", fontsize=10)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT, dpi=110)
