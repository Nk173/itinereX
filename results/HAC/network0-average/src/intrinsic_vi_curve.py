"""
intrinsic_vi_curve.py
A province-FREE companion to variation_of_information_curve.py.

variation_of_information_curve.py compares the HAC partition at threshold t
to the AWMC provinces -- both terms of that VI reference provinces. This
script instead compares the HAC partition at t to the partition at the next
threshold t' in the sweep (adjacent step, every node, no province labels
anywhere), to see whether the network's own internal merge structure has a
transition near the ~74-90h regime where province alignment peaks, or near
the ~14h percolation-slope critical point, or neither.

Why raw adjacent-step VI doesn't work (and the fix)
----------------------------------------------------
HAC with an increasing threshold only ever merges clusters, never splits
them, so partition_t is always a *refinement* of partition_t' for t < t':
every fine cluster sits inside exactly one coarse cluster. That nesting
collapses one half of VI exactly: H(coarse | fine) = 0 (the coarse label is
a deterministic function of the fine one), so

    VI(t, t') = H(fine | coarse) = H(partition_t) - H(partition_t')
              = the raw drop in Shannon entropy of the cluster-size
                distribution between the two thresholds.

That raw drop is NOT comparable across the sweep: once only ~10 clusters
remain, a single merge swaps a large share of total entropy mechanically,
regardless of whether anything structurally interesting is happening --
which is exactly the artifact in the first version of this script (the
biggest "transitions" were all at 700-1300h, where almost nothing is left
to merge). Two normalizations fix this:

  relH(t)  = DeltaH / H(t)     fraction of the *current* partition's
             information lost in this one step -- bounded in [0, 1],
             comparable at any cluster count.
  dH/dlnt  = DeltaH / Delta(ln t)   entropy lost per log-unit of threshold
             -- the direct information-theoretic analogue of the
             percolation critical-point definition (d ln n / d ln t,
             hac_percolation.py), just tracking entropy instead of raw
             cluster count.

Outputs:
  data/intrinsic_vi.csv          threshold_h, n_clusters, H, delta_H, relH, dH_dlnt
  maps/intrinsic_vi_curve.png    both normalized curves vs. province NMI/NVI

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/intrinsic_vi_curve.py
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
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 12,
})

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"
VI_PROV_CSV = ROOT / "data/variation_of_information.csv"
OUT_CSV = ROOT / "data/intrinsic_vi.csv"
OUT_PNG = ROOT / "maps/intrinsic_vi_curve.png"

N_THRESH = 400
SNAPSHOT_HOURS = [6, 12, 24, 48, 168, 288]


def entropy(labels) -> float:
    counts = np.bincount(labels)
    p = counts[counts > 0] / counts.sum()
    return -np.sum(p * np.log(p))


def vi_full(a, b) -> float:
    """Exact pairwise VI, used only as a sanity check on the nesting identity."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.float64)
    np.add.at(c, (ai, bi), 1.0)
    n = c.sum()
    pij = c / n
    pi, pj = pij.sum(1, keepdims=True), pij.sum(0, keepdims=True)
    nz = pij > 0
    mi = np.sum(pij[nz] * np.log(pij[nz] / (pi * pj)[nz]))
    return entropy(a) + entropy(b) - 2 * mi


# ── load (ALL nodes, not just known-province ones) ──────────────────────────
D = pickle.load(open(PKL, "rb"))
comp_results = pickle.load(open(CACHE, "rb"))
all_ids = [nid for ids, _ in comp_results for nid in ids]
pos = {nid: k for k, nid in enumerate(all_ids)}
n_all = len(all_ids)
print(f"{n_all} nodes total (no province filter)")

all_h = np.unique(np.concatenate([Z[:, 2] for _, Z in comp_results]))
thr = np.unique(np.geomspace(3600, all_h.max(), N_THRESH))


def assign_all(t):
    out = np.empty(n_all, dtype=np.int64)
    off = 0
    for ids, Z in comp_results:
        lbl = fcluster(Z, t=t, criterion="distance")
        for nid, l in zip(ids, lbl):
            out[pos[nid]] = l + off
        off += int(lbl.max())
    return out


labels = [assign_all(t) for t in thr]
H = np.array([entropy(l) for l in labels])
n_clusters = np.array([len(np.unique(l)) for l in labels])

# sanity check: VI(t, t') should equal H(t) - H(t') exactly, since partition_t
# refines partition_t' (HAC only merges as threshold grows)
for i in (0, len(thr) // 2, len(thr) - 2):
    exact = vi_full(labels[i], labels[i + 1])
    nested = H[i] - H[i + 1]
    print(f"  sanity check i={i}: VI_full={exact:.6f}  H(t)-H(t')={nested:.6f}  "
          f"(match: {np.isclose(exact, nested)})")

delta_H = H[:-1] - H[1:]
dlnt = np.diff(np.log(thr))
rows = pd.DataFrame(dict(
    threshold_h=thr[:-1] / 3600, threshold_h_next=thr[1:] / 3600,
    n_clusters=n_clusters[:-1], n_clusters_next=n_clusters[1:],
    H=H[:-1], H_next=H[1:], delta_H=delta_H,
    relH=delta_H / H[:-1], dH_dlnt=delta_H / dlnt,
))
rows.to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

pk_rel = rows.loc[rows.relH.idxmax()]
pk_slope = rows.loc[rows.dH_dlnt.idxmax()]
print(f"Largest relative entropy loss (relH): {pk_rel.relH:.3f} at "
      f"{pk_rel.threshold_h:.1f}h ({int(pk_rel.n_clusters)} clusters)")
print(f"Steepest entropy slope (dH/dlnt):     {pk_slope.dH_dlnt:.3f} at "
      f"{pk_slope.threshold_h:.1f}h ({int(pk_slope.n_clusters)} clusters)")

# ── plot: normalized intrinsic curves vs. province NMI/NVI ─────────────────
prov = pd.read_csv(VI_PROV_CSV)

fig, (ax1, ax1b, ax2) = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

ax1.plot(rows.threshold_h, rows.relH, color="#6a3d9a", lw=1.6)
ax1.set_ylabel("relH = $\\Delta H / H(t)$\n[fraction of info lost, this step]")
ax1.set_xscale("log")
ax1.set_title("Intrinsic partition-change rate (province-free), two normalizations, vs. province alignment", loc="left")

ax1b.plot(rows.threshold_h, rows.dH_dlnt, color="#e67e22", lw=1.6)
ax1b.set_ylabel("$dH/d\\ln t$\n[entropy slope, nats per log-hour]")

l1, = ax2.plot(prov.threshold_h, prov.nmi_coarse, color="#2980b9", lw=2.0, label="NMI vs. provinces")
ax2b = ax2.twinx()
l2, = ax2b.plot(prov.threshold_h, prov.nvi_coarse, color="#c0392b", lw=2.0, ls="--", label="NVI vs. provinces")
ax2b.invert_yaxis()
ax2.set_ylabel("NMI", color="#2980b9")
ax2b.set_ylabel("NVI", color="#c0392b")
ax2.tick_params(axis="y", labelcolor="#2980b9")
ax2b.tick_params(axis="y", labelcolor="#c0392b")
ax2.set_xlabel("Travel-time threshold (hours)")
ax2.legend(handles=[l1, l2], loc="lower right", framealpha=.9)

for ax in (ax1, ax1b, ax2):
    for h in SNAPSHOT_HOURS:
        ax.axvline(h, color="#ccc", lw=.7, ls="--", alpha=.6, zorder=0)
    ax.axvline(14, color="#27ae60", lw=1.1, alpha=.5)   # percolation critical threshold
    ax.axvline(78, color="#555", lw=1.0, alpha=.4)      # province-alignment peak

ax1.text(0.012, 0.92, "14h percolation critical pt.", color="#27ae60", fontsize=10,
          transform=ax1.transAxes)
ax1.text(0.012, 0.80, "78h province alignment peak", color="#555", fontsize=10,
          transform=ax1.transAxes)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=160)
plt.close()
print(f"Plot -> {OUT_PNG}")
