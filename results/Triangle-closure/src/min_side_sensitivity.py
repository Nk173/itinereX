"""Sensitivity of the triangle-closure results to the minimum road length of the two sides
B-A and B-C (analyse_closure.py uses 1 km, a methodological choice: below it the chord angle
is increasingly set by junction-snapping noise, but nothing fixes the value).

Thresholds MIN_SIDES (km); 0 = every wedge whose angle is defined (both sides have non-zero
straight length). Everything else as in analyse_closure.py: land wedges (straight A-C <= 5 %
below sea level), terrain terciles recomputed within each sample, same logistic model and
cluster bootstrap over junctions B.

Outputs
  data/closure_min_side_summary.csv   per threshold: n, closure rates, CV AUC, terrain ORs (95 % CI)
  data/closure_min_side_by_theta.csv  per threshold and 15 deg bin: P(T1), P(T2), P(T3), Wilson CI
  maps/closure_min_side.png           P(closure | theta) per threshold, one panel per tier
Run from this folder:  python min_side_sensitivity.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyse_closure import (FLAT_PACE, INK, INK2, OUT, TIERS, SHORT, by_theta, fit_auc,
                             odds_ratios, style)

MIN_SIDES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
RAMP = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"]  # one hue, light -> dark


def main():
    w = pd.read_csv(OUT / "data/wedges.csv")
    w["terrain_penalty"] = w.t_direct_h / (w.d_AC * 1000 * FLAT_PACE / 3600)
    w["log_terrain_penalty"] = np.log(w.terrain_penalty)
    w["barrier_100m"] = w.barrier_m / 100
    w["log_len_BA"], w["log_len_BC"] = np.log(w.len_BA), np.log(w.len_BC)
    defined = w.theta.notna() & np.isfinite(w.log_terrain_penalty) & (w.d_AC > 0)
    land_all = w[defined & (w.sea_frac <= 0.05)]
    print(f"wedges {len(w):,}; angle or A-C terrain undefined (coincident nodes) {(~defined).sum():,}; "
          f"land with defined angle {len(land_all):,}")

    geo = ["theta", "log_len_BA", "log_len_BC"]
    ter = ["log_terrain_penalty", "barrier_100m"]
    rows, curves = [], []
    for m in MIN_SIDES:
        land = land_all[(land_all.len_BA >= m) & (land_all.len_BC >= m)]
        curves.append(by_theta(land).assign(min_side_km=m))
        r = dict(min_side_km=m, n_wedges=len(land), n_junctions=land.B_node_id.nunique())
        for t in TIERS:
            auc, _, _ = fit_auc(land, geo + ter, t, land.B_node_id)
            orr = odds_ratios(land, geo + ter, t, land.B_node_id, ter)
            r[f"P_{t}"] = land[t].mean()
            r[f"auc_{t}"] = auc
            for v, (p, lo, hi, _) in orr.items():
                r.update({f"OR_{v}_{t}": p, f"OR_{v}_{t}_lo": lo, f"OR_{v}_{t}_hi": hi})
        rows.append(r)
        print(f"min side {m} km: {len(land):,} wedges; "
              + "; ".join(f"P({t}) {r[f'P_{t}']:.3f}, OR penalty {r[f'OR_log_terrain_penalty_{t}']:.2f} "
                          f"[{r[f'OR_log_terrain_penalty_{t}_lo']:.2f}, {r[f'OR_log_terrain_penalty_{t}_hi']:.2f}], "
                          f"OR barrier {r[f'OR_barrier_100m_{t}']:.2f} "
                          f"[{r[f'OR_barrier_100m_{t}_lo']:.2f}, {r[f'OR_barrier_100m_{t}_hi']:.2f}]"
                          for t in TIERS), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "data/closure_min_side_summary.csv", index=False)
    C = pd.concat(curves, ignore_index=True)
    C.to_csv(OUT / "data/closure_min_side_by_theta.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4), dpi=200, sharey=True)
    for ax, t in zip(axes, TIERS):
        for m, col in zip(MIN_SIDES, RAMP):
            g = C[C.min_side_km == m]
            x = (g.theta_lo + g.theta_hi) / 2
            lab = "all (> 0 km)" if m == 0 else f"≥ {m:g} km" + (" (main)" if m == 1 else "")
            ax.plot(x, g[f"P_{t}"], color=col, lw=2.6 if m == 1 else 1.6, marker="o", ms=3,
                    markeredgecolor="white", markeredgewidth=0.6, label=lab)
        style(ax)
        ax.set_title(SHORT[t], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("θ = ∠ABC (degrees)", color=INK, fontsize=9)
    axes[0].set_ylabel(r"$P(\mathrm{closure}\mid\theta)$", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK, title="Both roads B–A, B–C",
                   title_fontsize=7.5, loc="upper right")
    fig.text(0.01, 0.01, "Land wedges; minimum road length of the two sides varied. "
             "Wilson CIs in data/closure_min_side_by_theta.csv.", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "maps/closure_min_side.png")
    fig.savefig(OUT / "maps/closure_min_side.pdf")


if __name__ == "__main__":
    main()
