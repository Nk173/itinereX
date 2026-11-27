"""
province_scenario_classification.py
Classify each province into one of three scenarios, from its dominant-cluster
recall/precision at a single travel-time threshold (province_match_breakdown.py):

  A. Strong correspondence      recall >= 0.7 and precision >= 0.7
     The province IS (approximately) one internally connected HAC region --
     consistent with administrative divisions tracking transport geography.
  B. Cross-provincial integration   recall >= 0.7 and precision <  0.7
     The province stays in one piece, but the HAC region it belongs to also
     swallows its neighbours -- travel-time connectivity crossed the
     administrative boundary (the Alps + Narbonensis case, Belgica/Germania
     Superior/Lugdunensis, etc.)
  C. Internal fragmentation      recall <  0.7  (precision not informative
     here: a province that doesn't hold together has no single "home"
     cluster to be precise about)
     The province itself splits across several distinct HAC regions --
     administrative unity did not imply strong internal terrestrial
     integration.

Thresholds are round numbers close to the sample median (recall median 0.75,
precision median 0.72 across 47 provinces) -- not fitted to produce a
particular split.

Outputs:
  data/province_scenario_<t>h.csv
  maps/province_scenario_scatter_<t>h.png

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/province_scenario_classification.py [threshold_hours]
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
T_H = float(sys.argv[1]) if len(sys.argv) > 1 else 74.11
IN_CSV = ROOT / f"data/province_match_{T_H:g}h.csv"
OUT_CSV = ROOT / f"data/province_scenario_{T_H:g}h.csv"
OUT_PNG = ROOT / f"maps/province_scenario_scatter_{T_H:g}h.png"

R_THR, P_THR = 0.7, 0.7
COLORS = {"A": "#1a9850", "B": "#4575b4", "C": "#d73027"}
LABELS = {
    "A": "A  strong correspondence  (recall & precision high)",
    "B": "B  cross-provincial integration  (recall high, precision low)",
    "C": "C  internal fragmentation  (recall low)",
}

df = pd.read_csv(IN_CSV)


def classify(row):
    if row.recall < R_THR:
        return "C"
    return "A" if row.precision >= P_THR else "B"


df["scenario"] = df.apply(classify, axis=1)
df = df.sort_values(["scenario", "f1"], ascending=[True, False])
df.to_csv(OUT_CSV, index=False)

for s in "ABC":
    sub = df[df.scenario == s]
    print(f"{LABELS[s]}: {len(sub)} provinces")
    print("   " + ", ".join(sub.province.tolist()))
print(f"\nCSV -> {OUT_CSV}")

# ── scatter plot ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 8))
for s in "ABC":
    sub = df[df.scenario == s]
    ax.scatter(sub.precision, sub.recall, s=sub.n_nodes.clip(upper=400) / 4 + 15,
               color=COLORS[s], alpha=0.75, edgecolors="white", linewidths=.5, label=LABELS[s], zorder=3)

ax.axvline(P_THR, color="#999", lw=.8, ls="--", zorder=1)
ax.axhline(R_THR, color="#999", lw=.8, ls="--", zorder=1)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Precision  (is the province's dominant cluster exclusive to it?)")
ax.set_ylabel("Recall  (does the province stay in one piece?)")
ax.set_title(f"Province ↔ HAC-cluster correspondence at t = {T_H:g} h\n"
             f"marker size ∝ number of nodes", loc="left", fontsize=12.5)

# label a few representative points per scenario (largest provinces by node count)
for s in "ABC":
    sub = df[df.scenario == s].sort_values("n_nodes", ascending=False).head(4)
    for _, row in sub.iterrows():
        ax.annotate(row.province, (row.precision, row.recall), fontsize=8,
                    xytext=(4, 4), textcoords="offset points", color=COLORS[s])

ax.text(0.73, 0.03, "A", fontsize=28, color=COLORS["A"], alpha=.25, ha="center", va="bottom")
ax.text(0.03, 0.85, "B", fontsize=28, color=COLORS["B"], alpha=.25, ha="left", va="center")
ax.text(0.5, 0.35, "C\n(recall < 0.7)", fontsize=20, color=COLORS["C"], alpha=.25, ha="center", va="center")
ax.legend(loc="lower left", fontsize=9.5, framealpha=.9)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=160)
plt.close()
print(f"Plot -> {OUT_PNG}")
