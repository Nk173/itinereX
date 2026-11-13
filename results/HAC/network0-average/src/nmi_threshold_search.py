"""
nmi_threshold_search.py
Exhaustive best-threshold search against the AWMC provinces, using NMI
instead of ARI to pick the peak.

Why: ARI is a pair-counting measure, so it penalises a province being split
into several clean, pure HAC sub-clusters almost as heavily as it penalises
genuine disagreement -- every cross-cluster pair within the same true
province counts against it. NMI, via the mutual-information decomposition
I(U;V) = H(U) - H(U|V), does not: if every HAC cluster lies entirely inside
one province (homogeneous, even if a province is split into many clusters),
H(U|V) = 0 and I(U;V) is already maximal, regardless of how finely V
subdivides U. So NMI is the more appropriate criterion if HAC clusters are
expected to be legitimate sub-regions of a province rather than a mismatch
with it. (NMI isn't free to fragment arbitrarily either -- the normalising
H(U)+H(V) term grows with cluster count too, so over-fragmentation is still
penalised, just less harshly than under ARI.)

Caveat this script checks for: unadjusted NMI has a known small upward bias
towards partitions with more clusters, purely by chance (ARI is exactly 0
in expectation for a random partition regardless of cluster count; NMI is
not). We cross-check the NMI-selected peak against Adjusted Mutual
Information (AMI, which does correct for this) on the top NMI candidates,
to confirm the peak isn't just chance-level drift towards finer thresholds.

Reuses the existing linkage cache and province labels -- does not rebuild
the network or recompute the Dijkstra distance matrices.

Outputs (results/HAC/network0-average/):
  data/threshold_sweep_ari_nmi.csv   threshold_h, n_clusters, ari, nmi (every merge height)
  stdout: ARI-best vs NMI-best threshold, bootstrap CIs for both, AMI cross-check

Usage (from repo root, with numpy/scipy/pandas/scikit-learn available):
  python results/HAC/network0-average/src/nmi_threshold_search.py
"""
from __future__ import annotations
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import adjusted_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]   # results/HAC/network0-average/
CACHE = ROOT / "data" / "hac_linkage_average_cache.pkl"
CLUSTERS_CSV = ROOT / "data" / "hac_clusters.csv"
OUT_CSV = ROOT / "data" / "threshold_sweep_ari_nmi.csv"

TOPK = 100
NBOOT = 500
SEED = 42


def adjusted_rand_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Fast ARI via a dense contingency table (sklearn's is dominated by
    type_of_target introspection at this many calls)."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(c, (ai, bi), 1)
    n = c.sum()
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_c = comb2(c).sum()
    sa = comb2(c.sum(1)).sum(); sb = comb2(c.sum(0)).sum()
    exp = sa * sb / comb2(n)
    mx = 0.5 * (sa + sb)
    return 0.0 if mx == exp else (sum_c - exp) / (mx - exp)


def normalized_mutual_info_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Fast NMI, arithmetic-mean normalization (matches sklearn's
    average_method='arithmetic', used elsewhere in this repo)."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    c = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.float64)
    np.add.at(c, (ai, bi), 1.0)
    n = c.sum()
    pij = c / n
    pi = pij.sum(1, keepdims=True)
    pj = pij.sum(0, keepdims=True)
    nz = pij > 0
    mi = np.sum(pij[nz] * np.log(pij[nz] / (pi * pj)[nz]))
    h_a = -(pi[pi > 0] * np.log(pi[pi > 0])).sum()
    h_b = -(pj[pj > 0] * np.log(pj[pj > 0])).sum()
    if h_a + h_b == 0:
        return 1.0 if mi == 0 else 0.0
    return float(2.0 * mi / (h_a + h_b))


print(f"Loading linkage cache from {CACHE}...")
with open(CACHE, "rb") as f:
    components = pickle.load(f)
node_order = [nodes for nodes, Z in components]
comp_Z = [Z for nodes, Z in components]

print(f"Loading province labels from {CLUSTERS_CSV}...")
df = pd.read_csv(CLUSTERS_CSV)
known = df[df.province != "Unknown"].copy()
print(f"  {len(known)} / {len(df)} nodes with known province")

# sanity check against already-published snapshot NMI values before trusting
# anything new: cluster_2d should reproduce NMI ~= 0.803 (Table 1)
check_nmi = normalized_mutual_info_fast(known.province.values, known.cluster_2d.values)
print(f"  sanity check: NMI at the 2d snapshot = {check_nmi:.4f} (published: 0.8029)")
assert abs(check_nmi - 0.8029) < 0.001, "NMI implementation doesn't match the published snapshot value"

kn_ids = known.node_id.tolist()
idx_of = {nid: i for i, nid in enumerate(kn_ids)}
prov_arr = known.set_index("node_id").loc[kn_ids, "province"].values

cand = np.unique(np.concatenate([Z[:, 2] for Z in comp_Z]))
print(f"Sweeping {len(cand)} thresholds...")

label_mat = np.full((len(cand), len(kn_ids)), -1, dtype=np.int32)
for nodes, Z in zip(node_order, comp_Z):
    cols = [(idx_of[n], k) for k, n in enumerate(nodes) if n in idx_of]
    if not cols:
        continue
    loc = np.array([c[1] for c in cols]); gl = np.array([c[0] for c in cols])
    off = int(label_mat.max() + 1)
    for ti, t in enumerate(cand):
        lab = fcluster(Z, t=t, criterion="distance").astype(np.int32)
        label_mat[ti, gl] = lab[loc] + off

ari_full = np.array([adjusted_rand_fast(prov_arr, label_mat[ti]) for ti in range(len(cand))])
nmi_full = np.array([normalized_mutual_info_fast(prov_arr, label_mat[ti]) for ti in range(len(cand))])
n_clusters_full = np.array([len(np.unique(label_mat[ti])) for ti in range(len(cand))])

pd.DataFrame({
    "threshold_h": cand / 3600, "n_clusters": n_clusters_full,
    "ari": ari_full, "nmi": nmi_full,
}).to_csv(OUT_CSV, index=False)
print(f"CSV -> {OUT_CSV}")

ari_bti = int(np.argmax(ari_full))
nmi_bti = int(np.argmax(nmi_full))
print(f"\nARI-best: t={cand[ari_bti]/3600:.2f}h  ARI={ari_full[ari_bti]:.4f}  "
      f"(NMI at that t: {nmi_full[ari_bti]:.4f}, {n_clusters_full[ari_bti]} clusters)")
print(f"NMI-best: t={cand[nmi_bti]/3600:.2f}h  NMI={nmi_full[nmi_bti]:.4f}  "
      f"(ARI at that t: {ari_full[nmi_bti]:.4f}, {n_clusters_full[nmi_bti]} clusters)")

# ── bootstrap CI, same method as the ARI search already in hac_percolation.py ──
rng = np.random.default_rng(SEED)
N = len(kn_ids)


def bootstrap_ci(score_full: np.ndarray, score_fn):
    top = np.argsort(score_full)[-TOPK:]
    bt, bs = np.empty(NBOOT), np.empty(NBOOT)
    for b in range(NBOOT):
        s = rng.integers(0, N, N)
        pb = prov_arr[s]
        sb = np.array([score_fn(pb, label_mat[k][s]) for k in top])
        j = int(np.argmax(sb))
        bt[b] = cand[top[j]] / 3600
        bs[b] = sb[j]
    tlo, thi = np.percentile(bt, [2.5, 97.5])
    slo, shi = np.percentile(bs, [2.5, 97.5])
    return (tlo, thi), (slo, shi), bt


print("\nBootstrapping ARI-selected peak (500 resamples)...")
(ari_tlo, ari_thi), (ari_slo, ari_shi), _ = bootstrap_ci(ari_full, adjusted_rand_fast)
print(f"  95% CI threshold [{ari_tlo:.1f}h, {ari_thi:.1f}h]   95% CI ARI [{ari_slo:.4f}, {ari_shi:.4f}]")

print("Bootstrapping NMI-selected peak (500 resamples)...")
(nmi_tlo, nmi_thi), (nmi_slo, nmi_shi), nmi_bt = bootstrap_ci(nmi_full, normalized_mutual_info_fast)
print(f"  95% CI threshold [{nmi_tlo:.1f}h, {nmi_thi:.1f}h]   95% CI NMI [{nmi_slo:.4f}, {nmi_shi:.4f}]")
print(f"  bootstrap thresholds selected: {sorted(set(np.round(nmi_bt, 1)))[:10]}"
      f"{' ...' if len(set(np.round(nmi_bt,1))) > 10 else ''}")

# ── chance-level cross-check: does AMI agree with NMI on the same peak? ──────
print("\nCross-checking against Adjusted Mutual Information (chance-corrected)...")
top15 = np.argsort(nmi_full)[-15:]
ami15 = np.array([adjusted_mutual_info_score(prov_arr, label_mat[k], average_method="arithmetic") for k in top15])
ami_best_local = int(np.argmax(ami15))
ami_bti = top15[ami_best_local]
print(f"  Among NMI's top 15 candidate thresholds, AMI's own best is "
      f"t={cand[ami_bti]/3600:.2f}h (AMI={ami15[ami_best_local]:.4f})")
if ami_bti == nmi_bti:
    print("  -> agrees exactly with the unadjusted NMI peak: not chance-level drift.")
else:
    print(f"  -> differs from the unadjusted NMI peak (t={cand[nmi_bti]/3600:.2f}h) by "
          f"{(cand[ami_bti]-cand[nmi_bti])/3600:+.2f}h -- check before reporting the NMI peak as-is.")

print("\nDone.")
