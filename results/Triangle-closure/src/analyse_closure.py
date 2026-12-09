"""P(edge AC | theta) for the Roman road network, with terrain. Reads data/wedges.csv
(build_wedges.py).

Sample: wedges whose two roads B-A and B-C are each >= 1 km (the chord angle of shorter
edges is set by junction-snapping noise; 4,359 wedges) and whose straight A-C line is on
land (<= 5 % of samples below sea level; a direct road there would have to cross water).
Sea wedges are summarised separately.

Terrain of the straight A-C line:
  terrain_penalty  Tobler time on the straight line / Tobler time of the same distance on
                   flat ground (1 = flat; how much harder the direct line is than its length)
  barrier_m        highest point on the line above the higher of A and C
Terrain classes: terciles of terrain_penalty (flat / moderate / rugged).

Closure levels T1-T3 are shape-verified triangles (build_wedges.py): the road loop lies within
0.05 x perimeter of the triangle B-A'-C'. The summary also reports how many closures under
the earlier, shape-blind definitions (T*_topo) fail the shape test, and what shape they are.

Confidence intervals of P(closure | theta bin): 95 % cluster bootstrap over junctions B
(N_BOOT resamples of the junctions with replacement, all wedges of a drawn junction kept;
percentile interval), because wedges at the same junction share roads and are not
independent. Columns P_*_lo / P_*_hi; the Wilson interval, which assumes independent wedges,
is kept as P_*_wilson_lo / _hi.

Outputs
  data/closure_by_theta.csv          P(T1), P(T2), P(T3) per 15 deg bin with 95 % CIs (chord
                                     and tangent angle; also P(T*_topo))
  data/closure_by_theta_terrain.csv  same per terrain tercile
  data/closure_models.csv            logistic models: geometry only vs geometry + terrain
  data/closure_summary.txt
  maps/closure_vs_theta.png, maps/closure_vs_theta_by_terrain.png
Run from this folder:  python analyse_closure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, StandardScaler

OUT = Path(__file__).resolve().parents[1]
TIERS = {"T1": "Three-edge triangle (direct A–C road)",
         "T2": "+ junctions on the A–C side",
         "T3": "+ junctions on all three sides"}
SHORT = {"T1": "T1 three-edge triangle", "T2": "T2 junctions on A–C side", "T3": "T3 junctions on all sides"}
# house style of the Road-scaling figures: serif, boxed axes, inward ticks on all sides,
# black / red open markers, black-framed legend, "(a) ..." panel titles
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": True,
                     "axes.spines.right": True, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black",
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "legend.frameon": True})
MARKERS = {"T1": ("black", "o"), "T2": ("red", "s"), "T3": ("grey", "^")}
TERRAIN_MARKERS = {"flat": ("black", "o"), "moderate": ("red", "s"), "rugged": ("grey", "^")}
YLABEL = r"$P(\mathrm{closure}\mid\theta)$"
BINS = np.arange(0, 181, 15)
N_BOOT = 1000
FLAT_PACE = 0.6 * np.exp(3.5 * 0.05)  # Tobler s/m at slope 0 (both directions equal)


def wilson(k, n, z=1.96):
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, c - h, c + h


def by_theta(df, col="theta", tiers=TIERS, n_boot=None, seed=1):
    """P(closure) per theta bin, with 95 % cluster-bootstrap CIs (junctions B resampled) and
    Wilson CIs (wedges treated as independent)."""
    n_boot = N_BOOT if n_boot is None else n_boot
    b = pd.cut(df[col], BINS, include_lowest=True)
    g = df.groupby(b, observed=False)
    out = pd.DataFrame({"theta_lo": BINS[:-1], "theta_hi": BINS[1:], "n": g.size().values})
    nb = len(BINS) - 1
    ok = b.cat.codes.to_numpy() >= 0
    bin_ = b.cat.codes.to_numpy()[ok]
    junc, uj = pd.factorize(df.B_node_id.to_numpy()[ok])
    # per (junction, bin) totals and closures, so each replicate is a weighted bincount
    pair = junc * nb + bin_
    up, inv = np.unique(pair, return_inverse=True)
    pj, pb = up // nb, up % nb
    tot = np.bincount(inv, minlength=len(up)).astype(float)
    hits = {t: np.bincount(inv, weights=df[t].to_numpy()[ok].astype(float), minlength=len(up)) for t in tiers}
    rng = np.random.default_rng(seed)
    boot = {t: np.empty((n_boot, nb)) for t in tiers}
    for r in range(n_boot):
        wj = np.bincount(rng.integers(0, len(uj), len(uj)), minlength=len(uj))[pj].astype(float)
        den = np.bincount(pb, weights=wj * tot, minlength=nb)
        for t in tiers:
            with np.errstate(invalid="ignore", divide="ignore"):
                boot[t][r] = np.bincount(pb, weights=wj * hits[t], minlength=nb) / den
    for t in tiers:
        p, wlo, whi = wilson(g[t].sum().values, out.n.values)
        out[f"P_{t}"] = p
        out[f"P_{t}_lo"], out[f"P_{t}_hi"] = np.nanpercentile(boot[t], [2.5, 97.5], axis=0)
        out[f"P_{t}_wilson_lo"], out[f"P_{t}_wilson_hi"] = wlo, whi
    return out


def style(ax):
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 30))
    ax.set_ylim(0, 0.7)


def series(ax, tab, key, color, marker, label):
    """Open markers joined by a thin line; 95 % cluster-bootstrap CI as error bars."""
    x = (tab.theta_lo + tab.theta_hi) / 2
    p = tab[f"P_{key}"]
    ax.errorbar(x, p, yerr=[p - tab[f"P_{key}_lo"], tab[f"P_{key}_hi"] - p], fmt="none",
                ecolor=color, elinewidth=0.6, capsize=2, capthick=0.6)
    ax.plot(x, p, "-", color=color, lw=0.8)
    ax.scatter(x, p, marker=marker, facecolors="none", edgecolors=color, linewidths=0.6, s=24,
               zorder=3, label=label)


def fit_auc(df, cols, y, groups, spline_col="theta"):
    """Grouped (by junction B) 5-fold CV AUC, and full-data fit."""
    num = [c for c in cols if c != spline_col]
    pre = ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3), [spline_col])]
                            + ([("n", StandardScaler(), num)] if num else []))
    model = make_pipeline(pre, LogisticRegression(C=1e6, max_iter=5000))
    X, Y = df[cols], df[y].astype(int).values
    pred = np.zeros(len(df))
    for tr, te in GroupKFold(5).split(X, Y, groups):
        pred[te] = model.fit(X.iloc[tr], Y[tr]).predict_proba(X.iloc[te])[:, 1]
    model.fit(X, Y)
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    ll = float((Y * np.log(p) + (1 - Y) * np.log(1 - p)).sum())
    return roc_auc_score(Y, pred), ll, model


def odds_ratios(df, cols, y, groups, terrain, n_boot=200, seed=1):
    """OR per inter-quartile step of each terrain variable, cluster bootstrap over B."""
    rng = np.random.default_rng(seed)
    iqr = {t: df[t].quantile(0.75) - df[t].quantile(0.25) for t in terrain}

    def coefs(d):
        num = [c for c in cols if c != "theta"]
        pre = ColumnTransformer([("s", SplineTransformer(n_knots=6, degree=3), ["theta"]),
                                 ("n", "passthrough", num)])
        m = make_pipeline(pre, LogisticRegression(C=1e6, max_iter=5000)).fit(d[cols], d[y].astype(int))
        beta = m[-1].coef_[0][-len(num):]
        return {t: float(np.exp(beta[num.index(t)] * iqr[t])) for t in terrain}

    point = coefs(df)
    ub = groups.unique()
    idx = {b: np.flatnonzero(groups.values == b) for b in ub}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        boots.append(coefs(df.iloc[take]))
    bt = pd.DataFrame(boots)
    return {t: (point[t], bt[t].quantile(0.025), bt[t].quantile(0.975), iqr[t]) for t in terrain}


def main():
    w = pd.read_csv(OUT / "data/wedges.csv")
    w["terrain_penalty"] = w.t_direct_h / (w.d_AC * 1000 * FLAT_PACE / 3600)
    w["log_terrain_penalty"] = np.log(w.terrain_penalty)
    w["barrier_100m"] = w.barrier_m / 100
    w["log_len_BA"], w["log_len_BC"] = np.log(w.len_BA), np.log(w.len_BC)
    w["side_ratio"] = np.log(np.maximum(w.len_BA, w.len_BC) / np.minimum(w.len_BA, w.len_BC))
    w["log_sum_len"] = np.log(w.len_BA + w.len_BC)
    short = (w.len_BA < 1) | (w.len_BC < 1)
    sea = w.sea_frac > 0.05
    land = w[~short & ~sea].copy()
    seaw = w[~short & sea].copy()
    land["terrain"] = pd.qcut(land.terrain_penalty, 3, labels=["flat", "moderate", "rugged"])
    lines = [f"wedges (pairs of roads at a junction): {len(w):,}",
             f"  excluded, a side < 1 km: {short.sum():,}",
             f"  straight A-C crosses water (>5 % below sea level): {(~short & sea).sum():,}",
             f"  analysed (land): {len(land):,} at {land.B_node_id.nunique():,} junctions"]
    for t in TIERS:
        lines.append(f"  P({t}) land {land[t].mean():.3f}; sea {seaw[t].mean():.3f}")
    c2 = land.T2 & ~land.T1
    lines.append(f"  T2 closures that are not T1: {c2.sum():,}; intermediate junctions on A-C side "
                 f"median {land.route_AC_hops[c2].median():.0f}, "
                 f"distribution {land.route_AC_hops[c2].value_counts().sort_index().head(6).to_dict()}")
    lines.append(f"  T3 closures that are not T2: {(land.T3 & ~land.T2).sum():,}")
    lines.append("  shape test (loop within 0.05 x perimeter of triangle B-A'-C'):")
    for t in TIERS:
        topo = land[f"{t}_topo"]
        lines.append(f"    {t}: shape-blind closures {topo.sum():,}, of which triangular {(topo & land[t]).sum():,} "
                     f"({(topo & land[t]).sum() / max(topo.sum(), 1):.0%}); triangular but not shape-blind "
                     f"{(land[t] & ~topo).sum():,}")
    fail = land.T3_topo & ~land.T3
    cls = pd.cut(land.best_loop_corners[fail], [-10, 2, 3, 4, 1e9],
                 labels=["flat (<=2 corners)", "3 corners, other places", "quadrilateral", ">=5 corners / curved"])
    lines.append(f"    shape-blind T3 closures rejected: {fail.sum():,}; best-fitting loop: "
                 f"{cls.value_counts().to_dict()}")
    dth = (land.theta_triangle - land.theta)[land.T3].abs()
    lines.append(f"    |angle at B of the closing triangle - wedge angle| (T3): median {dth.median():.1f} deg, "
                 f"90th pct {dth.quantile(0.9):.1f} deg")
    lines.append(f"    wedges whose T3 corner search was capped at 60 pairs: {land.T3_candidates_capped.sum():,}")
    for tol in (0.025, 0.1):
        lines.append(f"    tolerance {tol}: P(T1) {land[f'T1_tol{tol}'].mean():.3f}, P(T2) {land[f'T2_tol{tol}'].mean():.3f}, "
                     f"P(T3) {land[f'T3_tol{tol}_L50'].mean():.3f}")
    q = land.groupby("terrain", observed=True).terrain_penalty.agg(["min", "max"]).round(3)
    lines.append(f"  terrain terciles (Tobler penalty of straight A-C): {q.to_dict('index')}")

    # --- closure by angle
    tab = by_theta(land, tiers=list(TIERS) + [f"{t}_topo" for t in TIERS])
    tab_tan = by_theta(land, "theta_tan").add_prefix("tan_")
    pd.concat([tab, tab_tan], axis=1).to_csv(OUT / "data/closure_by_theta.csv", index=False)
    sens = by_theta(land, tiers=[f"T{k}_tol{tol}" for tol in (0.025, 0.05, 0.1) for k in (1, 2)]
                    + [f"T3_tol{tol}_L{L}" for tol in (0.025, 0.05, 0.1) for L in (25, 50)])
    sens.to_csv(OUT / "data/closure_by_theta_sensitivity.csv", index=False)
    terr = pd.concat([by_theta(g).assign(terrain=k) for k, g in land.groupby("terrain", observed=True)])
    terr.to_csv(OUT / "data/closure_by_theta_terrain.csv", index=False)

    # --- models: does terrain predict closure beyond geometry?
    geo = ["theta", "log_len_BA", "log_len_BC"]
    ter = ["log_terrain_penalty", "barrier_100m"]
    rows = []
    for t in TIERS:
        a0, l0, _ = fit_auc(land, geo, t, land.B_node_id)
        a1, l1, _ = fit_auc(land, geo + ter, t, land.B_node_id)
        orr = odds_ratios(land, geo + ter, t, land.B_node_id, ter)
        r = dict(tier=t, n=len(land), closure_rate=land[t].mean(), auc_geometry=a0,
                 auc_geometry_terrain=a1, lr_stat=2 * (l1 - l0))
        for v, (p, lo, hi, iqr) in orr.items():
            r.update({f"OR_iqr_{v}": p, f"OR_iqr_{v}_lo": lo, f"OR_iqr_{v}_hi": hi, f"iqr_{v}": iqr})
        rows.append(r)
        lines.append(f"  {t}: CV AUC geometry {a0:.3f} -> +terrain {a1:.3f}; LR {2 * (l1 - l0):.1f} (2 df); "
                     + "; ".join(f"OR per IQR {v} {p:.2f} [{lo:.2f}, {hi:.2f}]" for v, (p, lo, hi, _) in orr.items()))
    pd.DataFrame(rows).to_csv(OUT / "data/closure_models.csv", index=False)
    # angle alone vs flat gain vs terrain gain as single predictors
    for t in TIERS:
        lines.append(f"  {t}: AUC of single predictors (in-sample): -theta {roc_auc_score(land[t], -land.theta):.3f}, "
                     f"flat saving {roc_auc_score(land[t], land.gain_flat):.3f}, "
                     f"terrain (Tobler) saving {roc_auc_score(land[t], land.gain_terrain):.3f}")
    (OUT / "data/closure_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    plot_figures()


def plot_figures():
    """closure_vs_theta and closure_vs_theta_by_terrain, from the CSVs written by main()."""
    tab = pd.read_csv(OUT / "data/closure_by_theta.csv")
    terr = pd.read_csv(OUT / "data/closure_by_theta_terrain.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for t, (col, mk) in MARKERS.items():
        series(ax, tab, t, col, mk, TIERS[t])
    style(ax)
    ax.set(xlabel=r"Angle $\theta = \angle ABC$ (degrees)", ylabel=YLABEL)
    ax.set_title(f"Roman ({int(tab.n.sum()):,} wedges)", loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, edgecolor="black", fancybox=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/closure_vs_theta.{ext}", dpi=200)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for j, (ax, t) in enumerate(zip(axes, TIERS)):
        for k, (col, mk) in TERRAIN_MARKERS.items():
            series(ax, terr[terr.terrain == k], t, col, mk, f"{k} A–C line")
        style(ax)
        ax.set(xlabel=r"Angle $\theta$ (degrees)", ylabel=YLABEL)
        ax.set_title(f"({'abc'[j]}) {SHORT[t]}", loc="left", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8, edgecolor="black", fancybox=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/closure_vs_theta_by_terrain.{ext}", dpi=200)

if __name__ == "__main__":
    main()
