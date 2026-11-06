"""
cluster_province_map.py
Map the HAC travel-time clusters at the ARI-peak threshold (default 78.2 h)
against the Roman province boundaries they are being compared with.

  * roads (straight node-to-node segments) and nodes are coloured by HAC cluster;
    neighbouring clusters get different colours (greedy colouring on the
    cluster-adjacency graph); clusters with < MIN_SIZE nodes are grey
  * province boundaries are the AWMC "AD 200" polygons used in the analysis,
    with the Italian regiones + Roma dissolved into "Italia" (= province_coarse,
    the labelling the ARI is computed against)

Cluster labels are produced exactly as in province_match_breakdown.py
(fcluster on the cached per-component average-linkage trees).

Inputs : data/network_paper.pkl              (build_network.py)
         data/hac_linkage_average_cache.pkl  (hac_percolation.py; built here if missing)
Outputs: data/hac_clusters_<t>h.csv
         maps/hac_clusters_vs_provinces_<t>h.png / .pdf

Usage:  python network0-average/src/cluster_province_map.py [threshold_hours]
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"
PROV_SHP = ROOT / "roman-road-networks/data/roman_provinces_simple/roman_provinces.shp"

T_H = float(sys.argv[1]) if len(sys.argv) > 1 else 78.2
TAG = f"{T_H:g}h"
CRS = "EPSG:3035"
MIN_SIZE = 10  # clusters smaller than this are drawn grey

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
           "#e377c2", "#17becf", "#bcbd22", "#3b4cc0", "#f4a300", "#006d5b"]
GREY = "#b5b5b5"


# ── clusters ────────────────────────────────────────────────────────────────
D = pickle.load(open(PKL, "rb"))
G: nx.Graph = D["graph"]
nt = D["node_table"].set_index("node_id")

if CACHE.exists():
    comp_results = pickle.load(open(CACHE, "rb"))
else:  # identical to hac_percolation.py
    print("No linkage cache - computing all-pairs travel times + average linkage (slow)...", flush=True)
    comps = [c for c in sorted(nx.connected_components(G), key=len, reverse=True) if len(c) >= 3]
    comp_results = []
    for c in comps:
        sub = G.subgraph(c)
        keys = list(sub.nodes())
        kidx = {k: i for i, k in enumerate(keys)}
        r, cc, v = zip(*((kidx[a], kidx[b], d["time_s"]) for a, b, d in sub.edges(data=True)))
        A = csr_matrix((v, (r, cc)), shape=(len(keys), len(keys)))
        Dm = dijkstra(A, directed=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Z = linkage(squareform(Dm, checks=False), method="average")
        comp_results.append(([G.nodes[k]["node_id"] for k in keys], Z))
        print(f"  component of {len(keys)} nodes done", flush=True)
    pickle.dump(comp_results, open(CACHE, "wb"))

lab, off = {}, 0
for ids, Z in comp_results:
    fl = fcluster(Z, t=T_H * 3600, criterion="distance")
    for nid, l in zip(ids, fl):
        lab[nid] = int(l) + off
    off += int(fl.max())

df = nt.loc[list(lab)].reset_index()[["node_id", "lon", "lat", "x", "y", "province_coarse"]]
df["cluster"] = df.node_id.map(lab)
known = df[df.province_coarse != "Unknown"]
ari = adjusted_rand_score(known.province_coarse, known.cluster)
nmi = normalized_mutual_info_score(known.province_coarse, known.cluster)
n_clusters = df.cluster.nunique()
print(f"t = {T_H} h: {n_clusters} clusters, ARI = {ari:.3f}, NMI = {nmi:.3f}")
df.drop(columns=["x", "y"]).to_csv(ROOT / f"data/hac_clusters_{TAG}.csv", index=False)

# ── colours: neighbouring clusters differ ───────────────────────────────────
size = df.cluster.value_counts()
big = set(size[size >= MIN_SIZE].index)
edges = D["edge_table"][["u_id", "v_id"]]
eu, ev = edges.u_id.map(lab), edges.v_id.map(lab)
CG = nx.Graph()
CG.add_nodes_from(big)
CG.add_edges_from((a, b) for a, b in zip(eu, ev)
                  if a != b and a in big and b in big)
col_idx, used = {}, [0] * len(PALETTE)
for c in sorted(CG.nodes, key=lambda c: (-CG.degree(c), -size[c])):
    taken = {col_idx[m] for m in CG[c] if m in col_idx}
    k = min((k for k in range(len(PALETTE)) if k not in taken), key=lambda k: used[k])
    col_idx[c] = k
    used[k] += 1
ccol = {c: PALETTE[k] for c, k in col_idx.items()}

# ── geometry (EPSG:3035) ────────────────────────────────────────────────────
pts = gpd.GeoSeries(gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326").to_crs(CRS)
df["px"], df["py"] = pts.x.values, pts.y.values
xy = df.set_index("node_id")[["px", "py"]]

prov = gpd.read_file(PROV_SHP)
prov["coarse"] = prov.province.where(
    ~(prov.province.str.contains("Regio") | (prov.province == "Roma")), "Italia")
prov = prov.dissolve("coarse").reset_index().to_crs(CRS)
prov["geometry"] = prov.geometry.simplify(1_000)

e = edges[edges.u_id.isin(xy.index) & edges.v_id.isin(xy.index)]
cu, cv = e.u_id.map(lab), e.v_id.map(lab)
same = (cu == cv).values
segs = np.stack([xy.loc[e.u_id].values, xy.loc[e.v_id].values], axis=1)
seg_col = [ccol.get(c, GREY) for c in cu]

# ── plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 10.5))
prov.plot(ax=ax, color="#f3f1ec", edgecolor="none", zorder=0)

ax.add_collection(LineCollection(segs[~same], colors="#d0d0d0", linewidths=0.4, zorder=1))
ax.add_collection(LineCollection(segs[same], colors=np.array(seg_col, dtype=object)[same],
                                 linewidths=0.8, zorder=2))
ax.scatter(df.px, df.py, s=1.6, c=[ccol.get(c, GREY) for c in df.cluster],
           linewidths=0, zorder=3)

prov.boundary.plot(ax=ax, color="#222222", linewidth=1.1, zorder=4)
halo = [pe.withStroke(linewidth=2.4, foreground="white")]
for _, r in prov.iterrows():
    p = r.geometry.representative_point()
    ax.text(p.x, p.y, r["coarse"], ha="center", va="center", fontsize=7,
            fontstyle="italic", color="#222222", path_effects=halo, zorder=5)

xmin, ymin, xmax, ymax = prov.total_bounds
ax.set_xlim(xmin - 80_000, xmax + 80_000)
ax.set_ylim(ymin - 80_000, ymax + 80_000)
ax.set_aspect("equal")
ax.set_axis_off()
ax.set_title(f"HAC travel-time clusters at t = {T_H:g} h ({T_H/24:.1f} days) vs Roman provinces",
             fontsize=14, pad=10)
ax.text(0.01, 0.01,
        f"{n_clusters} clusters; ARI = {ari:.2f}, NMI = {nmi:.2f} against province labels (Italy merged).\n"
        "Roads/nodes coloured by cluster (neighbouring clusters differ); grey roads link two different clusters;\n"
        f"grey nodes are clusters with < {MIN_SIZE} nodes. Black lines: province boundaries (AWMC, AD 200).",
        transform=ax.transAxes, fontsize=8.5, color="#444444", va="bottom")

fig.tight_layout()
for ext in ("png", "pdf"):
    out = ROOT / f"maps/hac_clusters_vs_provinces_{TAG}.{ext}"
    fig.savefig(out, dpi=300, bbox_inches="tight")
print("Saved", ROOT / f"maps/hac_clusters_vs_provinces_{TAG}.png", "and .pdf")
