"""
macro_f1_threshold_search.py
Province-weighted (not node-weighted) alignment score vs. threshold.

ARI and NMI are both node-weighted: every node casts one implicit vote, so a
1,000-node province dominates a 10-node province 100x over. That hides cases
like the four Alpine provinces, which all share one dominant cluster that is
mostly Narbonensis/Lugdunensis (precision ~0.03-0.07) -- 25 bad nodes out of
10,430 barely moves ARI or NMI.

This script gives every province one vote instead of every node one vote:
  for province p, dominant cluster k* = the cluster holding most of p's nodes
    recall(p)    = |p in k*| / |p|          (does p stay in one piece?)
    precision(p) = |p in k*| / |k*|         (is k* actually about p?)
    f1(p)        = harmonic mean
  macro_f1(t) = mean(f1(p) over all provinces)   -- unweighted by province size

Same dominant-cluster logic as province_match_breakdown.py, just swept across
every threshold (like province_alignment_curve.py) instead of evaluated once.

Caveat this script checks for: a 1-4 node province can only take a handful of
discrete recall/precision values, so its F1 is coarse and noisy. We report
macro-F1 both over all provinces and restricted to provinces with >= MIN_NODES
nodes, so the effect of tiny provinces on the peak is visible rather than
silently baked in.

Outputs (network0-average/):
  data/macro_f1_sweep.csv          threshold_h, n_clusters, macro_f1_all, macro_f1_min5
  maps/province_alignment_curve_macrof1.png
  stdout: macro-F1-selected peak (all provinces, and >=5-node provinces),
          compared against the ARI (77.14h) / NMI (77.14h) peaks, bootstrap CI

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/macro_f1_threshold_search.py
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster

matplotlib.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})

ROOT  = Path(__file__).resolve().parents[1]
PKL   = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"
OUT_CSV = ROOT / "data/macro_f1_sweep.csv"
OUT_PNG = ROOT / "maps/province_alignment_curve_macrof1.png"

N_THRESH = 400
MIN_NODES = 5
SNAPSHOT_HOURS = [6, 12, 24, 48, 168, 288]
ARI_NMI_PEAK_H = 77.14
TOPK = 100
NBOOT = 500
SEED = 42


def macro_f1(clusters: np.ndarray, truth: np.ndarray, min_nodes: int = 1):
    """Per-province dominant-cluster F1, averaged unweighted over provinces
    with >= min_nodes known nodes. Returns (macro_f1, n_provinces_used)."""
    df = pd.DataFrame({"province": truth, "cluster": clusters})
    clus_size = df.cluster.value_counts()
    f1s = []
    for p, g in df.groupby("province"):
        n = len(g)
        if n < min_nodes:
            continue
        vc = g.cluster.value_counts()
        overlap = vc.iloc[0]
        recall = overlap / n
        precision = overlap / clus_size[vc.index[0]]
        f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
        f1s.append(f1)
    return (float(np.mean(f1s)) if f1s else 0.0), len(f1s)


# ── load (same cache/pkl as province_alignment_curve.py) ───────────────────
D = pickle.load(open(PKL, "rb"))
nt = D["node_table"]
prov_coarse = dict(zip(nt.node_id, nt.province_coarse))
comp_results = pickle.load(open(CACHE, "rb"))

all_ids = [nid for ids, _ in comp_results for nid in ids]
mask = np.array([prov_coarse.get(i, "Unknown") != "Unknown" for i in all_ids])
kept = np.array(all_ids)[mask]
tc = np.array([prov_coarse[i] for i in kept])
pos = {nid: k for k, nid in enumerate(kept)}
n_provinces_total = len(set(tc))
print(f"{len(kept)} / {len(all_ids)} nodes with a known province, "
      f"{n_provinces_total} coarse provinces")

sizes = pd.Series(tc).value_counts()
n_small = int((sizes < MIN_NODES).sum())
print(f"  {n_small} / {n_provinces_total} provinces have < {MIN_NODES} nodes: "
      f"{sorted(sizes[sizes < MIN_NODES].index.tolist())}")

all_h = np.unique(np.concatenate([Z[:, 2] for _, Z in comp_results]))
thr = np.unique(np.geomspace(3600, all_h.max(), N_THRESH))


def assign(t):
    out = np.full(len(kept), -1, dtype=np.int64)
    off = 0
    for ids, Z in comp_results:
        lbl = fcluster(Z, t=t, criterion="distance")
        for nid, l in zip(ids, lbl):
            p = pos.get(nid)
            if p is not None:
                out[p] = l + off
        off += int(lbl.max())
    return out


print(f"Sweeping {len(thr)} thresholds...")
label_mat = np.empty((len(thr), len(kept)), dtype=np.int64)
rows = []
for i, t in enumerate(thr):
    cl = assign(t)
    label_mat[i] = cl
    f1_all, n_all = macro_f1(cl, tc, min_nodes=1)
    f1_min5, n_min5 = macro_f1(cl, tc, min_nodes=MIN_NODES)
    rows.append(dict(threshold_h=t / 3600, n_clusters=len(np.unique(cl)),
                      macro_f1_all=f1_all, n_provinces_all=n_all,
                      macro_f1_min5=f1_min5, n_provinces_min5=n_min5))
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

pk_all = df.loc[df.macro_f1_all.idxmax()]
pk_min5 = df.loc[df.macro_f1_min5.idxmax()]
print(f"\nmacro-F1 peak (all {n_provinces_total} provinces): "
      f"{pk_all.macro_f1_all:.3f} at {pk_all.threshold_h:.1f} h "
      f"({pk_all.threshold_h/24:.2f} d), {int(pk_all.n_clusters)} clusters")
print(f"macro-F1 peak (>= {MIN_NODES}-node provinces only, "
      f"n={int(pk_min5.n_provinces_min5)}): {pk_min5.macro_f1_min5:.3f} at "
      f"{pk_min5.threshold_h:.1f} h ({pk_min5.threshold_h/24:.2f} d), "
      f"{int(pk_min5.n_clusters)} clusters")
print(f"For comparison, the ARI/NMI peak is at {ARI_NMI_PEAK_H:g} h.")

# ── bootstrap CI (resample nodes, same method as nmi_threshold_search.py) ──
rng = np.random.default_rng(SEED)
N = len(kept)


def bootstrap_ci(score_col: str, min_nodes: int):
    top = np.argsort(df[score_col].values)[-TOPK:]
    bt, bs = np.empty(NBOOT), np.empty(NBOOT)
    for b in range(NBOOT):
        s = rng.integers(0, N, N)
        tb = tc[s]
        sb = np.array([macro_f1(label_mat[k][s], tb, min_nodes=min_nodes)[0] for k in top])
        j = int(np.argmax(sb))
        bt[b] = thr[top[j]] / 3600
        bs[b] = sb[j]
    tlo, thi = np.percentile(bt, [2.5, 97.5])
    slo, shi = np.percentile(bs, [2.5, 97.5])
    return (tlo, thi), (slo, shi), bt


print(f"\nBootstrapping the all-province macro-F1 peak ({NBOOT} resamples)...")
(tlo, thi), (slo, shi), bt = bootstrap_ci("macro_f1_all", min_nodes=1)
print(f"  95% CI threshold [{tlo:.1f}h, {thi:.1f}h]   95% CI macro-F1 [{slo:.3f}, {shi:.3f}]")
uniq_t = sorted(set(np.round(bt, 1)))
print(f"  bootstrap thresholds selected: {uniq_t[:10]}{' ...' if len(uniq_t) > 10 else ''}")
if len(uniq_t) > 5:
    print("  -> noisy: the resample-to-resample dominant-cluster assignment for small "
          "provinces moves the selected peak around more than the ARI/NMI bootstrap did. "
          "Treat this CI as indicative, not as tight as the ARI/NMI ones.")
else:
    print("  -> stable: comparable sharpness to the ARI/NMI bootstrap.")

# ── plot ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 5.5))
x = df.threshold_h
ax.plot(x, df.macro_f1_all, color="#27ae60", lw=2.0, label=f"all {n_provinces_total} provinces")
ax.plot(x, df.macro_f1_min5, color="#8e44ad", lw=1.6, ls="--",
        label=f">= {MIN_NODES}-node provinces (n={int(pk_min5.n_provinces_min5)})")
ax.set_xscale("log")
ax.set_xlabel("Travel-time threshold (hours)")
ax.set_ylabel("Mean per-province F1 (macro-averaged)")
ax.set_ylim(0, 1)
for h in SNAPSHOT_HOURS:
    ax.axvline(h, color="#ccc", lw=.8, ls="--", alpha=.7)
    ax.text(h * 1.03, .98, f"{h}h" if h < 48 else f"{h//24}d", color="#999",
            fontsize=13, va="top", transform=ax.get_xaxis_transform())
ax.axvline(pk_all.threshold_h, color="#27ae60", lw=1.0, alpha=.4)
ax.axvline(ARI_NMI_PEAK_H, color="#999", lw=1.2, ls=":")
ax.annotate(f"macro-F1 peak {pk_all.macro_f1_all:.2f} @ {pk_all.threshold_h:.0f} h",
            xy=(pk_all.threshold_h, pk_all.macro_f1_all),
            xytext=(pk_all.threshold_h * 1.6, pk_all.macro_f1_all - .12),
            fontsize=14, color="#27ae60",
            arrowprops=dict(arrowstyle="->", color="#27ae60", lw=.8))
ax.text(ARI_NMI_PEAK_H * 1.05, .78, f"ARI/NMI peak\n({ARI_NMI_PEAK_H:g}h)",
        color="#999", fontsize=12, va="top")
ax.legend(loc="upper left")
ax.set_title("HAC travel-time clusters vs. Roman provinces — macro-averaged F1")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close()
print(f"\nPlot -> {OUT_PNG}")
print("\nDone.")
