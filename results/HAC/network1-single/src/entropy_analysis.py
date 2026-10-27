"""
entropy_analysis.py
Shannon entropy of the cluster-size distribution across travel-time
thresholds, following Molinero, Murcio & Arcaute (2017), "The angular
nature of road networks" (Sci. Rep. 7:4312).

  H_j = - sum_i p_{i,j} log(p_{i,j}),     p_{i,j} = M_{i,j} / M

M_{i,j} is the number of nodes in cluster i at threshold j; M is the total
number of nodes. Nodes not yet part of any multi-node cluster are pooled
into a single state (their total count as one mass term), not counted
individually. That pooling is not a simplification -- it's required: if
every still-isolated node were counted as its own singleton state, the
sweep would start at its maximum possible entropy (all N nodes as N equal
singletons) and merging could then only ever decrease it (merging/grouping
cannot increase Shannon entropy), making a peak mathematically impossible.
Pooling isolated nodes into one state is what lets H rise before it falls.

Outputs (results/HAC/network1-single/):
  data/entropy_curve.csv     threshold_h, entropy, n_real_clusters, largest_cluster, unclustered_frac
  maps/entropy_combined.pdf  entropy-vs-threshold curve (top) + 3 snapshot
                              maps (bottom): before, at, and after the peak

Usage (from repo root):
  python results/HAC/network1-single/src/entropy_analysis.py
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
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
})

ROOT        = Path(__file__).resolve().parents[1]   # results/HAC/network1-single/
CACHE_PATH  = ROOT / "data" / "hac_linkage_single_cache.pkl"
GRAPH_PKL   = Path("data_cleaning/cleaned_data/G_clean_weighted_with_ids.pkl")
OUT_CSV     = ROOT / "data" / "entropy_curve.csv"
OUT_PDF     = ROOT / "maps" / "entropy_combined.pdf"

# Snapshot thresholds either side of the peak (wherever it turns out to be)
LEFT_H, RIGHT_H = 5.0, 24.0

_PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
    "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#c0c0c0", "#000000",
]
def col(c): return _PALETTE[int(c) % len(_PALETTE)]


print(f"Loading linkage cache from {CACHE_PATH}...")
with open(CACHE_PATH, "rb") as f:
    components = pickle.load(f)
node_order = [nodes for nodes, Z in components]
comp_Z     = [Z for nodes, Z in components]
N = sum(len(n) for n in node_order)
print(f"  {N} nodes across {len(components)} components")

print(f"Loading node/edge geometry from {GRAPH_PKL}...")
with open(GRAPH_PKL, "rb") as f:
    graph_data = pickle.load(f)
nodes_4326 = graph_data["nodes_4326"]
edges_4326 = graph_data["edges_4326"]


def cluster_sizes_at(t: float) -> np.ndarray:
    sizes = []
    for nodes, Z in zip(node_order, comp_Z):
        if len(nodes) == 1:
            sizes.append(1)
            continue
        labels = fcluster(Z, t=t, criterion="distance")
        _, counts = np.unique(labels, return_counts=True)
        sizes.extend(counts.tolist())
    return np.array(sizes)


def entropy_at(sizes: np.ndarray) -> float:
    singles = sizes[sizes == 1]
    multi = sizes[sizes >= 2]
    masses = list(multi)
    if singles.sum() > 0:
        masses.append(int(singles.sum()))
    p = np.asarray(masses, dtype=float) / sizes.sum()
    return float(-(p * np.log(p)).sum())


def assign_clusters(t: float) -> dict:
    assignment, offset = {}, 0
    for nodes, Z in zip(node_order, comp_Z):
        labels = [1] if len(nodes) == 1 else fcluster(Z, t=t, criterion="distance").tolist()
        for nid, lbl in zip(nodes, labels):
            assignment[nid] = lbl + offset
        offset += max(labels)
    return assignment


# ── Sweep every distinct merge height ──────────────────────────────────────
print("Sweeping thresholds...")
all_heights = np.array(sorted(set(float(h) for Z in comp_Z for h in Z[:, 2])))
H       = np.empty(len(all_heights))
n_real  = np.empty(len(all_heights), dtype=int)
largest = np.empty(len(all_heights), dtype=int)
unclust = np.empty(len(all_heights))

for i, t in enumerate(all_heights):
    sizes = cluster_sizes_at(t)
    H[i] = entropy_at(sizes)
    n_real[i]  = int((sizes >= 2).sum())
    largest[i] = int(sizes.max())
    unclust[i] = float(sizes[sizes == 1].sum()) / N

hours = all_heights / 3600.0

pd.DataFrame({
    "threshold_h": hours, "entropy": H, "n_real_clusters": n_real,
    "largest_cluster": largest, "unclustered_frac": unclust,
}).to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

peak_idx = int(np.argmax(H))
peak_h = hours[peak_idx]
print(f"Peak entropy H = {H[peak_idx]:.3f} nats at t = {peak_h:.2f} h")

snap_targets = [LEFT_H, peak_h, RIGHT_H]
snap = [(hours[i := int(np.argmin(np.abs(hours - target)))], i) for target in snap_targets]
snap_desc = ["before the peak", "at the peak", "after the peak"]
print("Snapshots:", [(round(h, 1), d) for (h, _), d in zip(snap, snap_desc)])

# ── Combined figure: entropy curve (row 1) + 3 snapshot maps (row 2) ──────
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=.45, wspace=.08)

axe = fig.add_subplot(gs[0, :])
axe.plot(hours, H, color="#8e44ad", lw=1.8)
axe.set_xscale("log")
# A handful of near-zero merge heights (coincident points, floating-point
# artefacts) otherwise stretch the axis out to 1e-7h with nothing to show.
axe.set_xlim(1e-2, hours.max() * 1.05)
axe.set_xlabel("Travel-time threshold (hours)")
axe.set_ylabel("Shannon entropy H (nats)")
axe.set_title("(a)  Entropy of the cluster-size distribution — itinereX network", loc="left")

for i, ((h, _), sub) in enumerate(zip(snap, "bcd")):
    axe.axvline(h, color="#c0392b", lw=1.2, alpha=.6)
    y = .97 if i % 2 == 0 else .88
    axe.text(h * 1.03, y, f"({sub}) {h:.1f}h", color="#c0392b", fontsize=13,
              va="top", transform=axe.get_xaxis_transform())

for col_i, ((h, idx), desc, sub) in enumerate(zip(snap, snap_desc, "bcd")):
    ax = fig.add_subplot(gs[1, col_i])
    edges_4326.plot(ax=ax, color="#cccccc", linewidth=0.25, alpha=0.6)

    cl = assign_clusters(h * 3600)
    nn = nodes_4326.copy()
    nn["c"] = nn["node_id"].map(cl).fillna(-1).astype(int).map(col)
    nn.plot(ax=ax, color=nn["c"].tolist(), markersize=0.8, alpha=0.85)

    ax.set_title(
        f"({sub})  t = {h:.1f}h, {desc}\n"
        f"H={H[idx]:.2f}, {n_real[idx]} clusters, largest {largest[idx] / N * 100:.1f}%",
        fontsize=12, loc="left",
    )
    ax.set_axis_off()

plt.savefig(OUT_PDF, dpi=150, bbox_inches="tight")
plt.savefig(OUT_PDF.with_suffix(".png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Combined figure -> {OUT_PDF}")
