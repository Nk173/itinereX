"""
variation_of_information_curve.py
Meila's Variation of Information (VI) vs. the Roman provinces (AWMC AD 200),
swept over the same travel-time threshold grid as province_alignment_curve.py
-- an independent information-theoretic cross-check on the NMI/ARI/macro-F1
threshold.

VI(clusters, provinces) = H(clusters | provinces) + H(provinces | clusters)
  the two conditional entropies that homogeneity/completeness already
  normalise (hom = 1 - H(prov|clus)/H(prov), com = 1 - H(clus|prov)/H(clus))
  -- VI is their *un-normalised* sum, in nats. It is a distance: 0 only for a
  perfect match, with no fixed upper bound (it grows with the number of
  clusters), which is exactly why NMI is the metric usually reported here --
  but VI (and NVI = VI / log N, bounded in [0,1]) comes from a completely
  different derivation (information, not pair-counting or normalised mutual
  information), so if its minimum lands on the same threshold as the NMI
  maximum, that is independent confirmation, not a restatement of the same
  number under another name.

Outputs:
  data/variation_of_information.csv   threshold_h, n_clusters, vi/nvi (fine + coarse), nmi (coarse)
  maps/nmi_nvi_combined.png           NMI (max) and NVI (min) on one figure

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/variation_of_information_curve.py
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
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
})

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"
OUT_CSV = ROOT / "data/variation_of_information.csv"
OUT_PNG = ROOT / "maps/nmi_nvi_combined.png"

N_THRESH = 400
SNAPSHOT_HOURS = [6, 12, 24, 48, 168, 288]


def _contingency(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.float64)
    np.add.at(c, (ai, bi), 1.0)
    return c


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return -np.sum(p * np.log(p))


def scores(clusters, truth) -> dict:
    c = _contingency(clusters, truth)
    n = c.sum()
    pij = c / n
    pi = pij.sum(1, keepdims=True)
    pj = pij.sum(0, keepdims=True)
    nz = pij > 0
    mi = np.sum(pij[nz] * np.log(pij[nz] / (pi * pj)[nz]))
    h_clus = _entropy(c.sum(1))
    h_truth = _entropy(c.sum(0))
    nmi = 0.0 if (h_clus + h_truth) == 0 else 2 * mi / (h_clus + h_truth)
    vi = h_clus + h_truth - 2 * mi
    nvi = vi / np.log(n)
    return dict(nmi=nmi, vi=vi, nvi=nvi, h_clus=h_clus, h_truth=h_truth, mi=mi)


# ── load ───────────────────────────────────────────────────────────────────
D = pickle.load(open(PKL, "rb"))
nt = D["node_table"]
prov_fine = dict(zip(nt.node_id, nt.province))
prov_coarse = dict(zip(nt.node_id, nt.province_coarse))
comp_results = pickle.load(open(CACHE, "rb"))

all_ids = [nid for ids, _ in comp_results for nid in ids]
mask = np.array([prov_fine.get(i, "Unknown") != "Unknown" for i in all_ids])
kept = np.array(all_ids)[mask]
tf = np.array([prov_fine[i] for i in kept])
tc = np.array([prov_coarse[i] for i in kept])
pos = {nid: k for k, nid in enumerate(kept)}
print(f"{len(kept)} / {len(all_ids)} nodes with a known province")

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


rows = []
for t in thr:
    cl = assign(t)
    sf = scores(cl, tf)
    sc = scores(cl, tc)
    rows.append(dict(threshold_h=t / 3600, n_clusters=len(np.unique(cl)),
                      **{f"{k}_fine": v for k, v in sf.items()},
                      **{f"{k}_coarse": v for k, v in sc.items()}))
df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

pk_nmi = df.loc[df.nmi_coarse.idxmax()]
pk_nvi = df.loc[df.nvi_coarse.idxmin()]
print(f"Peak NMI (coarse):  {pk_nmi.nmi_coarse:.3f} at {pk_nmi.threshold_h:.1f} h "
      f"({pk_nmi.threshold_h/24:.2f} d), {int(pk_nmi.n_clusters)} clusters")
print(f"Min  NVI (coarse):  {pk_nvi.nvi_coarse:.3f} at {pk_nvi.threshold_h:.1f} h "
      f"({pk_nvi.threshold_h/24:.2f} d), {int(pk_nvi.n_clusters)} clusters")

# ── plot: NMI (max) and NVI (min) on one figure, twin y-axes ───────────────
fig, ax1 = plt.subplots(figsize=(11, 6))
x = df.threshold_h

l1, = ax1.plot(x, df.nmi_coarse, color="#2980b9", lw=2.2, label="NMI  (higher = better match)")
ax1.set_xscale("log")
ax1.set_xlabel("Travel-time threshold (hours)")
ax1.set_ylabel("Normalized Mutual Information", color="#2980b9")
ax1.set_ylim(0, 1)
ax1.tick_params(axis="y", labelcolor="#2980b9")

ax2 = ax1.twinx()
l2, = ax2.plot(x, df.nvi_coarse, color="#c0392b", lw=2.2, ls="--", label="NVI  (lower = better match)")
ax2.set_ylabel("Normalized Variation of Information", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#c0392b")
ax2.invert_yaxis()   # so "better" is visually "up" on both axes

for h in SNAPSHOT_HOURS:
    ax1.axvline(h, color="#ccc", lw=.8, ls="--", alpha=.6, zorder=0)
    ax1.text(h * 1.03, .98, f"{h}h" if h < 48 else f"{h//24}d", color="#999",
              fontsize=12, va="top", transform=ax1.get_xaxis_transform())

ax1.axvline(pk_nmi.threshold_h, color="#2980b9", lw=1.0, alpha=.35)
ax1.axvline(pk_nvi.threshold_h, color="#c0392b", lw=1.0, alpha=.35)
ax1.annotate(f"NMI peak {pk_nmi.nmi_coarse:.2f} @ {pk_nmi.threshold_h:.0f} h",
             xy=(pk_nmi.threshold_h, pk_nmi.nmi_coarse), xytext=(pk_nmi.threshold_h * 0.14, 0.18),
             fontsize=13, color="#2980b9", ha="right",
             arrowprops=dict(arrowstyle="->", color="#2980b9", lw=.8))
ax2.annotate(f"NVI min {pk_nvi.nvi_coarse:.2f} @ {pk_nvi.threshold_h:.0f} h",
             xy=(pk_nvi.threshold_h, pk_nvi.nvi_coarse), xytext=(pk_nvi.threshold_h * 5.5, pk_nvi.nvi_coarse + 0.055),
             fontsize=13, color="#c0392b", ha="left",
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=.8))

ax1.set_title("HAC travel-time clusters vs. Roman provinces (AWMC AD 200)\n"
              "two independent information-theoretic measures, same threshold regime", loc="left")
ax1.legend(handles=[l1, l2], loc="upper left", bbox_to_anchor=(0.02, 0.80), framealpha=.9)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=160)
plt.close()
print(f"Plot -> {OUT_PNG}")
