"""Cell form factor phi = 4A / (pi D^2), after Laemmer, Gehlsen & Helbing (2006)
(discussed in Barthelemy 2011, Sec. III.B.1): the cell's area over the area of the
circle whose diameter D is the cell's largest extent (greatest distance between two
points of its boundary). phi = 1 for a disc, 0.83 for a regular hexagon, 0.64 for a
square, 0.55 for an equilateral triangle, -> 0 for a long thin strip. Laemmer et al.
find most cells of German cities between 0.3 and 0.6.

Same cells as fig22_cell_degree_area.py (faces enclosed by the real road lines,
A >= (240 m)^2), for the Roman network and the modern
GRIP network.

Writes maps/fig22_form_factor.{png,pdf} and data/fig22_form_factor_summary.csv.
Run from this folder:  python fig22_form_factor.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUT
from fig22_cell_degree_area import usable_cells

BIN = 0.05
REFERENCE = {"square": 2 / np.pi, "triangle": np.sqrt(3) / np.pi}

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})


def main():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    rows = []
    for ax, (label, network, col) in zip(axes, [("(a) Roman", "roman", "black"),
                                                ("(b) Modern", "grip_empire", "red")]):
        faces, A, D, _ = usable_cells(network)
        phi = 4 * A / (np.pi * D ** 2)
        bins = np.arange(0, 1 + BIN, BIN)
        h, _ = np.histogram(phi, bins)
        ax.axvspan(0.3, 0.6, color="0.9", zorder=0, label="Laemmer et al.: most cells")
        ax.bar(bins[:-1] + BIN / 2, h / h.sum(), width=BIN * 0.6, color=col, zorder=2)
        for name, v in REFERENCE.items():
            ax.axvline(v, ls=":", color="grey", lw=1, zorder=1)
            right = name == "square"
            ax.text(v + (0.01 if right else -0.01), 0.97, name, transform=ax.get_xaxis_transform(),
                    fontsize=7, color="grey", va="top", ha="left" if right else "right")
        ax.set(xlim=(0, 1), xlabel=r"Form factor $\phi = 4A/(\pi D^2)$")
        ax.set_title(f"{label} ({len(phi):,} cells)", loc="left", fontsize=10)
        rows.append(dict(network=label[4:], n_cells=len(phi), median_phi=np.median(phi),
                         mean_phi=phi.mean(), share_0_3_to_0_6=np.mean((phi >= 0.3) & (phi <= 0.6)),
                         share_below_0_3=np.mean(phi < 0.3), share_above_0_6=np.mean(phi > 0.6)))
    axes[0].set_ylabel(r"$P(\phi)$")
    axes[1].legend(loc="upper right", bbox_to_anchor=(1, 0.9), fontsize=7, edgecolor="black",
                   fancybox=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/fig22_form_factor.{ext}", dpi=200)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "data/fig22_form_factor_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
