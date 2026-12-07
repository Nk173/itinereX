"""Total road length l_T vs N for the city-centred windows, in the style of
Barthelemy (2011) Fig 20b (figure from Barthelemy & Flammini 2008, data from
Cardillo et al. 2006).

Linear axes; dashed curve = fit l_T = mu N^beta (log-log least squares).
Roman (black circles) and modern (red squares) in separate panels, using the
same cities as fig_edges_vs_nodes.py (windows with >= 3 nodes in both networks).
Length is measured along the road line, in 2D (no terrain); for roads crossing
the window edge only the part inside counts.

Run from this folder:  python fig_length_vs_nodes.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from city_windows import L_KM
from common import OUT

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})

PANELS = [
    ("(a) Roman", f"data/city_windows_L{L_KM}km.csv",
     dict(marker="o", color="black", s=22), "red"),
    ("(b) Modern", f"data/city_windows_modern_L{L_KM}km.csv",
     dict(marker="s", color="red", s=16), "black"),
]

tables = [pd.read_csv(OUT / path) for _, path, _, _ in PANELS]
both = np.logical_and.reduce([t.N.values >= 3 for t in tables])  # same cities in both panels
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (title, _, style, fit_col), w in zip(axes, PANELS, tables):
    w = w[both]
    beta, log_mu = np.polyfit(np.log(w.N), np.log(w.lT_km), 1)
    mu = np.exp(log_mu)
    xmax = w.N.max() * 1.05
    xs = np.linspace(1, xmax, 200)
    ax.plot(xs, mu * xs ** beta, "--", color=fit_col, lw=1.2,
            label=fr"Fit $l_T = {mu:.0f}\,N^{{{beta:.2f}}}$")
    ax.scatter(w.N, w.lT_km, zorder=3, **style)
    ax.set(xlim=(0, xmax), ylim=(0, None))
    ax.set_xlabel("N"); ax.set_ylabel(r"$l_T$ (km)")
    ax.set_title(f"{title} ({len(w)} cities)", loc="left", fontsize=10)
    ax.legend(loc="lower right", fontsize=8, edgecolor="black", fancybox=False)
    print(f"{title}: l_T = {mu:.1f} N^{beta:.3f}")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"maps/fig_length_vs_nodes_L{L_KM}km.{ext}", dpi=200)
