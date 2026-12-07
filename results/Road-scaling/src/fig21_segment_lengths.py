"""Segment-length distribution P(l1), in the style of Barthelemy (2011) Fig 21
(London in the paper, from Masucci et al.).

Pooled over every junction-to-junction segment of (a) the whole Roman network and
(b) the modern GRIP highways + primary network over the same footprint
(build_modern_network.py empire). As in the paper, the density is computed in
fixed-width bins (BIN_KM) and drawn on log axes, so bins crowd towards long
lengths and bins holding a single segment form the floor at the bottom right.
The dashed line is a maximum-likelihood power law with exponential cut-off,
P(l1) ~ l1^-alpha exp(-l1/lambda), fitted to all segments >= L_MIN_KM (powerlaw
package). A pure power law is rejected for both networks (fig21_powerlaw_tests.py,
after Clauset, Shalizi & Newman 2009). Fit values in data/fig21_summary.csv.

Both networks are cut at l1 >= 240 m: modern junctions within 240 m are merged,
and Roman segments below the 240 m cleaning tolerance are mostly snapping
artefacts, so this keeps the comparison like for like.

Run from this folder:  python fig21_segment_lengths.py
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import powerlaw

from common import OUT, load_roman

L_MIN_KM = 0.24
BIN_KM = 5.0  # fixed bin width, as in the paper's linear bins
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})


def truncated_powerlaw(x: np.ndarray):
    """MLE fit of P(l) ~ l^-alpha exp(-l/lambda) for l >= L_MIN_KM; returns fit and pdf."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = powerlaw.Fit(x, xmin=L_MIN_KM, verbose=False).truncated_power_law
    return dict(alpha=t.alpha, cutoff_km=1 / t.Lambda), t.pdf


def main():
    _, roman = load_roman()
    modern = pd.read_csv(OUT / "data/grip_empire_edges.csv")
    panels = [("(a) Roman", roman.len_km.values, dict(marker="o", facecolors="none", edgecolors="black", linewidths=0.5, s=22), "red"),
              ("(b) Modern", modern.len_km.values, dict(marker="s", facecolors="none", edgecolors="red", linewidths=0.5, s=18), "black")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    rows, floor = [], []
    for ax, (title, l, style, fit_col) in zip(axes, panels):
        l = l[l >= L_MIN_KM]
        fit, pdf = truncated_powerlaw(l)
        bins = np.arange(L_MIN_KM, l.max() + BIN_KM, BIN_KM)
        h, e = np.histogram(l, bins=bins, density=True)
        mid, m = (e[1:] + e[:-1]) / 2, h > 0
        ax.scatter(mid[m], h[m], zorder=3, **style)
        floor.append(h[m].min())
        xs = np.logspace(np.log10(L_MIN_KM), np.log10(l.max()), 200)
        ax.plot(xs, pdf(xs), "--", color=fit_col, lw=1.2,
                label=r"$l_1^{-%.2f}\,e^{-l_1/%.0f\,\mathrm{km}}$" % (fit["alpha"], fit["cutoff_km"]))
        ax.legend(loc="lower left", fontsize=8, edgecolor="black", fancybox=False)
        ax.set(xscale="log", yscale="log", xlabel=r"$l_1$ (km)")
        ax.set_title(f"{title} ({len(l):,} segments)", loc="left", fontsize=10)
        rows.append(dict(network=title[4:], n_segments=len(l), median_km=np.median(l), **fit))
    axes[0].set_ylabel(r"$P(l_1)$")
    axes[0].set_ylim(bottom=min(floor) / 5)  # fit curve is cut just below the one-segment floor
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/fig21_segment_length_distribution.{ext}", dpi=200)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "data/fig21_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
