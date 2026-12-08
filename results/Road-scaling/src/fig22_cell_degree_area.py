"""Cell-degree distribution P(k_c) and cell-area distribution P(A), in the style of
Barthelemy (2011) Fig 22 (Dresden, from Laemmer et al. 2006), for the whole Roman
network and the modern GRIP highways + primary network over the same footprint
(build_modern_network.py empire).

Cells are the faces enclosed by roads: the road line of every edge (its real
shape, common.load_lines) in the equal-area projection, merged and noded with
shapely, then polygonised; only bounded faces count, and
dead-end roads do not split cells. Cells smaller than A_MIN = (240 m)^2, the
cleaning tolerance, are dropped (slivers where road lines cross or overlap), in both
networks. Roads that cross without a junction (mostly modern flyovers) are
noded, so they divide the land, as in Laemmer et al., who add virtual nodes at
crossings.

Cell degree k_c (Laemmer, Gehlsen & Helbing 2006): the number of neighbouring
cells, i.e. cells sharing a stretch of road border (touching at a point only does
not count).

P(A) is fitted over all kept cells (A >= A_MIN) by maximum likelihood with three models
(powerlaw package): power law, lognormal, and power law with exponential cut-off.
They are compared pairwise by normalised log-likelihood ratio tests (Clauset,
Shalizi & Newman 2009; Vuong). The model with the highest likelihood is drawn
(dashed); if the runner-up cannot be rejected (p >= P_SIG) it is drawn too (dotted).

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

from common import OUT, load_lines
from fig21_segment_lengths import L_MIN_KM

A_MIN_KM2 = L_MIN_KM ** 2
P_SIG = 0.1
MODELS = ("power_law", "lognormal", "truncated_power_law")


def fit_models(A):
    """MLE fits over A >= A_MIN; pairwise LR tests; label and pdf of each model."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = powerlaw.Fit(A, xmin=A_MIN_KM2, verbose=False)
        ll = {m: float(np.sum(getattr(f, m).loglikelihoods(A))) for m in MODELS}
        tests = {}
        for a, b in (("power_law", "lognormal"), ("power_law", "truncated_power_law"),
                     ("lognormal", "truncated_power_law")):
            tests[(a, b)] = f.distribution_compare(a, b, normalized_ratio=True,
                                                   nested=(a, b) == ("power_law", "truncated_power_law"))
    pl, ln, tpl = f.power_law, f.lognormal, f.truncated_power_law
    labels = {"power_law": r"$A^{-%.2f}$" % pl.alpha,
              "lognormal": r"lognormal ($\mu=%.2f$, $\sigma=%.2f$)" % (ln.mu, ln.sigma),
              "truncated_power_law": r"$A^{-%.2f}\,e^{-A/%.0f\,\mathrm{km}^2}$" % (tpl.alpha, 1 / tpl.Lambda)}
    params = dict(PL_alpha=pl.alpha, LN_mu=ln.mu, LN_sigma=ln.sigma,
                  TPL_alpha=tpl.alpha, TPL_cutoff_km2=1 / tpl.Lambda,
                  **{f"loglik_{m}": ll[m] for m in MODELS},
                  **{f"R_{a}_vs_{b}": r for (a, b), (r, _) in tests.items()},
                  **{f"p_{a}_vs_{b}": q for (a, b), (_, q) in tests.items()})
    order = sorted(MODELS, key=ll.get, reverse=True)
    best, second = order[0], order[1]
    key = (best, second) if (best, second) in tests else (second, best)
    p_best = tests[key][1]
    shown = [best] if p_best < P_SIG else [best, second]
    params.update(best_model=best, runner_up=second, p_best_vs_runner_up=p_best)
    return shown, {m: getattr(f, m).pdf for m in MODELS}, labels, params

plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})


def cells(lines) -> np.ndarray:
    """Bounded faces (km coordinates) enclosed by the road lines."""
    noded = shapely.union_all(lines)  # nodes any crossing roads
    return shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))


def road_cells(network: str) -> np.ndarray:
    """All faces of a network ("roman" or "grip_empire"), cached in data/{network}_cells.gpkg
    (equal-area km; gitignored). Delete the cache after rebuilding a network."""
    import geopandas as gpd
    path = OUT / f"data/{network}_cells.gpkg"
    if path.exists():
        return gpd.read_file(path).geometry.values
    faces = cells(load_lines(network))
    gpd.GeoDataFrame(geometry=faces).to_file(path, driver="GPKG")
    return faces


def max_diameter(faces) -> np.ndarray:
    """Largest extent D: greatest distance between two boundary points (convex-hull vertices)."""
    out = np.empty(len(faces))
    for i, hull in enumerate(shapely.convex_hull(faces)):
        xy = shapely.get_coordinates(hull)
        d = xy[:, None, :] - xy[None, :, :]
        out[i] = np.sqrt((d ** 2).sum(-1).max())
    return out


def usable_cells(network: str):
    """Cells kept for analysis: A >= A_MIN. Returns faces, areas, largest extents D,
    and the number of dropped cells."""
    faces = road_cells(network)
    A = shapely.area(faces)
    small = A < A_MIN_KM2
    faces, A = faces[~small], A[~small]
    return faces, A, max_diameter(faces), dict(n_slivers_dropped=int(small.sum()))


def cell_degrees(faces) -> np.ndarray:
    """Number of neighbouring cells: faces sharing a border of positive length."""
    i, j = shapely.STRtree(faces).query(faces, predicate="touches")
    keep = i < j
    i, j = i[keep], j[keep]
    shared = shapely.length(shapely.intersection(faces[i], faces[j])) > 1e-9
    i, j = i[shared], j[shared]
    return np.bincount(np.concatenate([i, j]), minlength=len(faces))


def main():
    panels = [("Roman", "roman", dict(marker="o", edgecolor="black"), "black", "red"),
              ("Modern", "grip_empire", dict(marker="s", edgecolor="red"), "red", "black")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    rows = []
    for j, (name, network, mstyle, col, fit_col) in enumerate(panels):
        faces, A, _, dropped = usable_cells(network)

        # (a) cell degree (number of neighbouring cells), as bars
        k = cell_degrees(faces)
        ks, counts = np.unique(k, return_counts=True)
        ax = axes[0, j]
        ax.bar(ks, counts / counts.sum(), width=0.5, color=col)
        ax.set(xlim=(-0.5, 20.5), xlabel=r"Cell degree $k_c$", ylabel=r"$P(k_c)$")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_title(f"({'ab'[j]}) {name} ({len(k):,} cells)", loc="left", fontsize=10)

        # (b) cell areas: log-binned density on log axes, with the best-fitting model
        shown, pdfs, labels, fit = fit_models(A)
        bins = np.logspace(np.log10(A.min()), np.log10(A.max()), 40)
        h, e = np.histogram(A, bins=bins, density=True)
        mid, m = np.sqrt(e[1:] * e[:-1]), h > 0
        ax = axes[1, j]
        ax.scatter(mid[m], h[m], facecolors="none", linewidths=0.5, s=22, zorder=3, **mstyle)
        xs = np.logspace(np.log10(A_MIN_KM2), np.log10(A.max()), 200)
        for model, (ls, c) in zip(shown, (("--", fit_col), (":", "grey"))):
            ax.plot(xs, pdfs[model](xs), ls, color=c, lw=1.2, label=labels[model])
        ax.set_ylim(h[m].min() / 5, h[m].max() * 5)
        ax.set(xscale="log", yscale="log", xlabel=r"Cell area $A$ (km$^2$)", ylabel=r"$P(A)$")
        ax.legend(loc="lower left", fontsize=8, edgecolor="black", fancybox=False)
        ax.set_title(f"({'cd'[j]}) {name} ({len(A):,} cells)", loc="left", fontsize=10)
        rows.append(dict(network=name, mean_kc=k.mean(), mode_kc=int(ks[counts.argmax()]),
                         **{f"P(kc={i})": np.mean(k == i) for i in range(0, 9)},
                         share_kc_3to6=np.mean((k >= 3) & (k <= 6)),
                         n_cells=len(A), **dropped, median_area_km2=np.median(A),
                         **fit))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/fig22_cell_degree_area.{ext}", dpi=200)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "data/fig22_summary.csv", index=False)
    print(s.T.to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
