"""
scenario_node_weighted_sweep.py
Is 74.11h (the macro-F1 peak) actually the best threshold for the
NODE-weighted A/B/C split, or just the threshold the paper already reports?

For a log-spaced sweep of thresholds, compute each province's dominant-
cluster recall/precision (same definition as province_match_breakdown.py /
province_scenario_classification.py), classify into:
  A strong correspondence      recall >= 0.7 and precision >= 0.7
  B cross-provincial merge     recall >= 0.7 and precision <  0.7
  C internal fragmentation     recall <  0.7
then report the NODE-weighted share of each (every node gets one vote,
not every province) -- the node-weighted figures already in the README
(41% A / 12% B / 47% C at 74.11h) came from exactly one threshold; this
checks whether any other threshold in a comparison range does better.

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/scenario_node_weighted_sweep.py [lo_h] [hi_h]
"""
from __future__ import annotations
import sys, pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"
OUT_CSV = ROOT / "data/scenario_node_weighted_sweep.csv"

LO_H = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
HI_H = float(sys.argv[2]) if len(sys.argv) > 2 else 1323.0
N_THRESH = 300
R_THR, P_THR = 0.7, 0.7

D = pickle.load(open(PKL, "rb"))
nt = D["node_table"]
prov = dict(zip(nt.node_id, nt.province_coarse))
comp_results = pickle.load(open(CACHE, "rb"))


def classify_at(t_h):
    t = t_h * 3600
    lab, off = {}, 0
    for ids, Z in comp_results:
        fl = fcluster(Z, t=t, criterion="distance")
        for nid, l in zip(ids, fl):
            lab[nid] = l + off
        off += int(fl.max())

    rows = [(prov.get(nid, "Unknown"), l) for nid, l in lab.items() if prov.get(nid, "Unknown") != "Unknown"]
    d = pd.DataFrame(rows, columns=["province", "cluster"])
    clus_size = d.cluster.value_counts().to_dict()

    n_A = n_B = n_C = 0
    n_prov_A = n_prov_B = n_prov_C = 0
    for p, g in d.groupby("province"):
        n = len(g)
        vc = g.cluster.value_counts()
        k = vc.index[0]
        overlap = vc.iloc[0]
        recall = overlap / n
        precision = overlap / clus_size[k]
        if recall < R_THR:
            scenario = "C"
        elif precision >= P_THR:
            scenario = "A"
        else:
            scenario = "B"
        if scenario == "A":
            n_A += n; n_prov_A += 1
        elif scenario == "B":
            n_B += n; n_prov_B += 1
        else:
            n_C += n; n_prov_C += 1
    total = n_A + n_B + n_C
    return dict(threshold_h=t_h, n_clusters=d.cluster.nunique(),
                pct_A=n_A / total, pct_B=n_B / total, pct_C=n_C / total,
                n_provA=n_prov_A, n_provB=n_prov_B, n_provC=n_prov_C)


thr = np.geomspace(LO_H, HI_H, N_THRESH)
rows = [classify_at(t) for t in thr]
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

best_A = df.loc[df.pct_A.idxmax()]
worst_C = df.loc[df.pct_C.idxmin()]
ref = df.iloc[(df.threshold_h - 74.11).abs().idxmin()]

print(f"\nReference (74.11h, macro-F1 peak): A={ref.pct_A:.1%}  B={ref.pct_B:.1%}  C={ref.pct_C:.1%}")
print(f"Best  %A anywhere in [{LO_H:g},{HI_H:g}]h: {best_A.pct_A:.1%} at {best_A.threshold_h:.1f}h "
      f"(B={best_A.pct_B:.1%}, C={best_A.pct_C:.1%})")
print(f"Lowest %C anywhere in [{LO_H:g},{HI_H:g}]h: {worst_C.pct_C:.1%} at {worst_C.threshold_h:.1f}h "
      f"(A={worst_C.pct_A:.1%}, B={worst_C.pct_B:.1%})")

print("\nTop 10 thresholds by %A:")
print(df.sort_values("pct_A", ascending=False).head(10)[["threshold_h", "pct_A", "pct_B", "pct_C"]]
      .to_string(index=False))
