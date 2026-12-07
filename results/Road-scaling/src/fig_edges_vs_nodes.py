"""E vs N for the city-centred windows, in the style of Barthelemy (2011) Fig 20a.

Linear axes; dotted line = linear fit E = sN, dashed = tree limit E = N - 1,
solid = random planar graph E = (13/7)N. Roman (black circles) and modern
(red squares) in separate panels; inset zooms on small N for the modern panel.

Reads the window tables written by city_windows.py.
Run from this folder:  python fig_edges_vs_nodes.py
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
     dict(marker="o", color="black", s=22), None),
    ("(b) Modern", f"data/city_windows_modern_L{L_KM}km.csv",
     dict(marker="s", color="red", s=16), 60),
]


def draw(ax, w, style, xmax, slope, legend=True):
    xs = np.linspace(0, xmax, 100)
    ax.plot(xs, slope * xs, ":", color="black", lw=1, label=f"Linear fit (E = {slope:.2f} N)")
    ax.plot(xs, np.maximum(xs - 1, 0), "--", color="black", lw=1, label="Tree limit")
    ax.plot(xs, 13 / 7 * xs, "-", color="black", lw=1, label="Random planar graph")
    ax.scatter(w.N, w.E, zorder=3, **style)
    ax.set(xlim=(0, xmax), ylim=(0, 13 / 7 * xmax))
    if legend:
        ax.legend(loc="lower right", fontsize=8, edgecolor="black", fancybox=False)


tables = [pd.read_csv(OUT / path) for _, path, _, _ in PANELS]
# same cities in both panels: keep windows with >= 3 nodes in BOTH networks
both = np.logical_and.reduce([t.N.values >= 3 for t in tables])
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (title, path, style, inset_max), w in zip(axes, PANELS, tables):
    w = w[both]
    slope = np.sum(w.N * w.E) / np.sum(w.N ** 2)
    xmax = w.N.max() * 1.05
    draw(ax, w, style, xmax, slope)
    ax.set_xlabel("N"); ax.set_ylabel("E", rotation=0, labelpad=10)
    ax.set_title(f"{title} ({len(w)} cities)", loc="left", fontsize=10)
    if inset_max:
        ins = ax.inset_axes([0.1, 0.55, 0.38, 0.4])
        draw(ins, w[w.N <= inset_max], style, inset_max, slope, legend=False)
        ins.tick_params(labelsize=7)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"maps/fig_edges_vs_nodes_L{L_KM}km.{ext}", dpi=200)
