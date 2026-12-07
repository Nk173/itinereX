"""Cell-degree distribution P(k_c) and cell-area distribution P(A), in the style of
Barthelemy (2011) Fig 22 (Dresden, from Laemmer et al. 2006), for the whole Roman
network and the modern GRIP highways + primary network over the same footprint
(build_modern_network.py empire).

Cells are the faces enclosed by roads. Edges are drawn as straight lines between
their end nodes (the graph used for N, E and l1) in the equal-area projection,
merged and noded with shapely, then polygonised; only bounded faces count, and
dead-end roads do not split cells. Cells smaller than A_MIN = (240 m)^2, the
cleaning tolerance, are dropped: they are slivers left where straight edges cross
or overlap (few in the Roman drawing, a few thousand in the modern one, mostly
flyovers, kept as dividing the land).

Cell degree k_c (Laemmer, Gehlsen & Helbing 2006): the number of neighbouring
cells, i.e. cells sharing a stretch of road border (touching at a point only does
not count). The dashed line is a Clauset-Shalizi-Newman
power-law fit to the tail of P(A) (x_min by minimum KS distance).

Writes maps/fig22_cell_degree_area.{png,pdf} and data/fig22_summary.csv.
Run from this folder:  python fig22_cell_degree_area.py
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import powerlaw
import shapely

from common import OUT, laea, load_roman
from fig21_segment_lengths import L_MIN_KM

A_MIN_KM2 = L_MIN_KM ** 2

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})


def cells(nodes, edges) -> np.ndarray:
    """Bounded faces (km coordinates) of the straight-line drawing of the graph."""
    x, y = laea(nodes.lon.values, nodes.lat.values)
    pos = pd.DataFrame({"x": x, "y": y}, index=nodes.node_id.values)
    e = edges[edges.u != edges.v]
    p0, p1 = pos.loc[e.u].values, pos.loc[e.v].values
    lines = shapely.linestrings(np.stack([p0, p1], axis=1))
    noded = shapely.union_all(lines)  # nodes any crossing chords
    return shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))


def cell_degrees(faces) -> np.ndarray:
    """Number of neighbouring cells: faces sharing a border of positive length."""
    i, j = shapely.STRtree(faces).query(faces, predicate="touches")
    keep = i < j
    i, j = i[keep], j[keep]
    shared = shapely.length(shapely.intersection(faces[i], faces[j])) > 1e-9
    i, j = i[shared], j[shared]
    return np.bincount(np.concatenate([i, j]), minlength=len(faces))


def main():
    rn, re_ = load_roman()
    mn = pd.read_csv(OUT / "data/grip_empire_nodes.csv")
    me = pd.read_csv(OUT / "data/grip_empire_edges.csv")
    panels = [("Roman", rn, re_, dict(marker="o", edgecolor="black"), "black", "red"),
              ("Modern", mn, me, dict(marker="s", edgecolor="red"), "red", "black")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    rows = []
    for j, (name, nodes, edges, mstyle, col, fit_col) in enumerate(panels):
        faces = cells(nodes, edges)
        A = shapely.area(faces)
        n_sliver = int(np.sum(A < A_MIN_KM2))
        faces, A = faces[A >= A_MIN_KM2], A[A >= A_MIN_KM2]

        # (a) cell degree (number of neighbouring cells), as bars
        k = cell_degrees(faces)
        ks, counts = np.unique(k, return_counts=True)
        ax = axes[0, j]
        ax.bar(ks, counts / counts.sum(), width=0.5, color=col)
        ax.set(xlim=(-0.5, 20.5), xlabel=r"Cell degree $k_c$", ylabel=r"$P(k_c)$")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_title(f"({'ab'[j]}) {name} ({len(k):,} cells)", loc="left", fontsize=10)

        # (b) cell areas: log-binned density on log axes, with CSN tail fit
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = powerlaw.Fit(A, verbose=False)
            R_ln, p_ln = f.distribution_compare("power_law", "lognormal", normalized_ratio=True)
            R_tpl, p_tpl = f.distribution_compare("power_law", "truncated_power_law",
                                                  normalized_ratio=True, nested=True)
        a, xmin = f.power_law.alpha, f.power_law.xmin
        bins = np.logspace(np.log10(A.min()), np.log10(A.max()), 40)
        h, e = np.histogram(A, bins=bins, density=True)
        mid, m = np.sqrt(e[1:] * e[:-1]), h > 0
        ax = axes[1, j]
        ax.scatter(mid[m], h[m], facecolors="none", linewidths=0.5, s=22, zorder=3, **mstyle)
        frac = np.mean(A >= xmin)
        xs = np.logspace(np.log10(xmin), np.log10(A.max()), 50)
        ax.plot(xs, frac * (a - 1) / xmin * (xs / xmin) ** -a, "--", color=fit_col, lw=1.2,
                label=r"$A^{-%.2f}$ for $A \geq %.0f$ km$^2$" % (a, xmin))
        ax.set(xscale="log", yscale="log", xlabel=r"Cell area $A$ (km$^2$)", ylabel=r"$P(A)$")
        ax.legend(loc="lower left", fontsize=8, edgecolor="black", fancybox=False)
        ax.set_title(f"({'cd'[j]}) {name} ({len(A):,} cells)", loc="left", fontsize=10)
        rows.append(dict(network=name, mean_kc=k.mean(), mode_kc=int(ks[counts.argmax()]),
                         **{f"P(kc={i})": np.mean(k == i) for i in range(0, 9)},
                         share_kc_3to6=np.mean((k >= 3) & (k <= 6)),
                         n_cells=len(A), n_slivers_dropped=n_sliver, median_area_km2=np.median(A), alpha_A=a,
                         xmin_A_km2=xmin, n_tail_A=int(np.sum(A >= xmin)),
                         R_PL_vs_LN=R_ln, p_PL_vs_LN=p_ln, R_PL_vs_TPL=R_tpl, p_PL_vs_TPL=p_tpl))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/fig22_cell_degree_area.{ext}", dpi=200)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "data/fig22_summary.csv", index=False)
    print(s.T.to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
