"""
province_cluster_sankey.py
Bipartite / alluvial view of HAC clusters vs. Roman provinces at a single
travel-time threshold -- an alternative to the per-province F1 bar chart
(province_match_breakdown.py) that shows *where* provinces end up, not just
how well, and makes nested/merged structure visible directly instead of
collapsing it into one number.

For threshold t (default: the macro-F1 peak, 74.11h):
  - every province's nodes have a single "dominant" cluster (the one holding
    the most of them -- same definition as province_match_breakdown.py).
  - LEFT column: one bar per province, height = n_nodes. Coloured segment =
    nodes in its dominant cluster (-> recall); grey segment = nodes elsewhere
    (fragmented, not drawn further -- see province_match_*.csv for that).
  - RIGHT column: one bar per *cluster that is some province's dominant
    cluster*, height = that cluster's full node count. Coloured segments =
    the provinces for which this is their dominant cluster, stacked by size
    (-> precision per segment); grey segment = contributions from provinces
    whose dominant cluster is elsewhere (contamination). A single grey bar at
    the bottom, "other clusters", accounts for the rest of the network
    (clusters that are nobody's dominant).
  - A right-hand bar fed by >=2 coloured ribbons *is* the nesting structure:
    e.g. the four Alpine provinces and Narbonensis all share one dominant
    cluster.

Province order on the left is derived from the cluster order on the right
(grouped by dominant cluster, largest contribution first), so the coloured
ribbons cross as little as possible by construction.

Outputs:
  maps/province_cluster_sankey.png

Usage (from repo root):
  /Users/nk821/opt/anaconda3/envs/MIR/bin/python results/HAC/network0-average/src/province_cluster_sankey.py [threshold_hours]
"""
from __future__ import annotations
import sys, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
from scipy.cluster.hierarchy import fcluster

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data/network_paper.pkl"
CACHE = ROOT / "data/hac_linkage_average_cache.pkl"

args = sys.argv[1:]
FOCUS = "--full" not in args
args = [a for a in args if a != "--full"]
T_H = float(args[0]) if args else 74.11
t = T_H * 3600
suffix = "nested" if FOCUS else "full"
OUT_PNG = ROOT / f"maps/province_cluster_sankey_{T_H:g}h_{suffix}.png"

GAP_FRAC = 0.0015   # gap between boxes, as a fraction of the total node count

# ── assign clusters, build contingency table (all known-province nodes) ────
D = pickle.load(open(PKL, "rb"))
nt = D["node_table"]
prov = dict(zip(nt.node_id, nt.province_coarse))
comp_results = pickle.load(open(CACHE, "rb"))

lab, off = {}, 0
for ids, Z in comp_results:
    fl = fcluster(Z, t=t, criterion="distance")
    for nid, l in zip(ids, fl):
        lab[nid] = l + off
    off += int(fl.max())

rows = [(prov.get(nid, "Unknown"), l) for nid, l in lab.items() if prov.get(nid, "Unknown") != "Unknown"]
d = pd.DataFrame(rows, columns=["province", "cluster"])
cont = d.groupby(["province", "cluster"]).size().reset_index(name="count")
total_known = len(d)
n_clusters = d.cluster.nunique()

n_p = cont.groupby("province")["count"].sum()
cluster_total = cont.groupby("cluster")["count"].sum()
dominant = cont.loc[cont.groupby("province")["count"].idxmax()].set_index("province")

print(f"t = {T_H:g} h, {n_clusters} clusters, {total_known} known-province nodes, "
      f"{len(n_p)} provinces, {dominant.cluster.nunique()} distinct dominant clusters")

# ── right column: one entry per displayed cluster + "other clusters" ───────
disp_clusters = sorted(dominant.cluster.unique(),
                        key=lambda c: -cont[cont.cluster == c]["count"].sum())
cluster_members = {c: dominant[dominant.cluster == c].sort_values("count", ascending=False)
                    for c in disp_clusters}
n_nested = sum(1 for c in disp_clusters if len(cluster_members[c]) >= 2)
print(f"nesting: {n_nested} clusters are the dominant cluster for >=2 provinces")

if FOCUS:
    clean_clusters = [c for c in disp_clusters if len(cluster_members[c]) < 2]
    disp_clusters = [c for c in disp_clusters if len(cluster_members[c]) >= 2]
    n_clean_provinces = sum(len(cluster_members[c]) for c in clean_clusters)
    print(f"focus mode: showing only the {len(disp_clusters)} nested clusters / "
          f"{sum(len(cluster_members[c]) for c in disp_clusters)} provinces; "
          f"omitting {len(clean_clusters)} clusters / {n_clean_provinces} provinces "
          f"that map cleanly 1:1")
other_total = total_known - sum(cluster_total[c] for c in disp_clusters)

# ── province order on the left, grouped by dominant cluster ────────────────
province_order = []
for c in disp_clusters:
    province_order.extend(cluster_members[c].index.tolist())

# ── big qualitative palette, one colour per province ────────────────────────
base = (plt.get_cmap("tab20").colors + plt.get_cmap("tab20b").colors + plt.get_cmap("tab20c").colors)
prov_color = {p: base[i % len(base)] for i, p in enumerate(province_order)}
GREY = "#cfcfcf"

gap = GAP_FRAC * total_known * (1.0 if not FOCUS else 1.6)

# left box height: in focus mode, only the part that actually flows to the
# shown cluster (so ribbons line up with the right-hand stacking and don't
# zig-zag on the grey padding of the province above); in the full view, the
# true province size (so the grey remainder still reads as "recall lost").
LEFT_H = (lambda p: dominant.loc[p, "count"]) if FOCUS else (lambda p: n_p[p])

# ── stack left boxes (provinces) ────────────────────────────────────────────
left_box, y = {}, 0.0
for p in province_order:
    h = LEFT_H(p)
    left_box[p] = (y, y + h)
    y += h + gap
left_total = y - gap

# ── stack right boxes (clusters, then "other clusters") ────────────────────
right_box, right_segments, y = {}, {}, 0.0
for c in disp_clusters:
    members = cluster_members[c]
    h = cluster_total[c]
    right_box[c] = (y, y + h)
    segs, yy = [], y
    for p, row in members.iterrows():
        segs.append((p, yy, yy + row["count"]))
        yy += row["count"]
    segs.append((None, yy, y + h))   # contamination / grey remainder
    right_segments[c] = segs
    y += h + gap
other_box = (y, y + other_total) if not FOCUS else None
right_total = ((y + other_total) - gap) if not FOCUS else (y - gap)

# ── draw ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 20) if not FOCUS else (10, 8))
X0, X1 = 0.0, 1.0
BOXW = 0.045 if not FOCUS else 0.07

def declutter(centers: list[tuple[str, float]], min_gap: float) -> dict[str, float]:
    """Greedy two-pass label stacking so labels keep a minimum vertical gap."""
    keys = [k for k, _ in centers]
    ys = [c for _, c in centers]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - min_gap)
    return dict(zip(keys, ys))


min_gap_label = 0.016 * max(left_total, right_total)
left_label_y = declutter([(p, (left_box[p][0] + left_box[p][1]) / 2) for p in province_order], min_gap_label)

for p in province_order:
    y0, y1 = left_box[p]
    if FOCUS:
        ax.add_patch(plt.Rectangle((X0, y0), BOXW, y1 - y0, color=prov_color[p], lw=0))
    else:
        overlap = dominant.loc[p, "count"]
        ysplit = y0 + overlap
        ax.add_patch(plt.Rectangle((X0, y0), BOXW, overlap, color=prov_color[p], lw=0))
        ax.add_patch(plt.Rectangle((X0, ysplit), BOXW, (y1 - ysplit), color=GREY, lw=0))
    cy = (y0 + y1) / 2
    ly = left_label_y[p]
    if abs(ly - cy) > min_gap_label * 0.2:
        ax.plot([X0 - 0.003, X0 - 0.009], [cy, ly], color="#999", lw=.5)
    ax.text(X0 - 0.011, ly, p, ha="right", va="center", fontsize=7.6)

right_label_y = declutter([(c, (right_box[c][0] + right_box[c][1]) / 2) for c in disp_clusters], min_gap_label)

for c in disp_clusters:
    y0, y1 = right_box[c]
    n_mem = len(cluster_members[c])
    label = f"cluster {c}  ({cluster_total[c]} nodes" + (f", {n_mem} provinces)" if n_mem >= 2 else ")")
    weight = "bold" if n_mem >= 2 else "normal"
    col = "#b30000" if n_mem >= 2 else "black"
    cy = (y0 + y1) / 2
    ly = right_label_y[c]
    if abs(ly - cy) > min_gap_label * 0.2:
        ax.plot([X1 + BOXW + 0.003, X1 + BOXW + 0.009], [cy, ly], color="#999", lw=.5)
    ax.text(X1 + BOXW + 0.011, ly, label, ha="left", va="center",
            fontsize=7.6, fontweight=weight, color=col)
    for p, s0, s1 in right_segments[c]:
        color = GREY if p is None else prov_color[p]
        ax.add_patch(plt.Rectangle((X1, s0), BOXW, s1 - s0, color=color, lw=0))

if other_box is not None:
    oy0, oy1 = other_box
    ax.add_patch(plt.Rectangle((X1, oy0), BOXW, oy1 - oy0, color="#999", lw=0))
    ax.text(X1 + BOXW + 0.004, (oy0 + oy1) / 2,
            f"other clusters ({int(other_total)} nodes in clusters\nthat are no province's dominant)",
            ha="left", va="center", fontsize=7.3, style="italic", color="#666")


def ribbon(x0, y0a, y1a, x1, y0b, y1b, color):
    xm = (x0 + x1) / 2
    verts = [(x0, y1a), (xm, y1a), (xm, y1b), (x1, y1b),
             (x1, y0b), (xm, y0b), (xm, y0a), (x0, y0a), (x0, y1a)]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.55))


right_cursor = {c: right_box[c][0] for c in disp_clusters}
for p in province_order:
    y0, y1 = left_box[p]
    overlap = dominant.loc[p, "count"]
    c = dominant.loc[p, "cluster"]
    y0r = right_cursor[c]
    y1r = y0r + overlap
    right_cursor[c] = y1r
    ribbon(X0 + BOXW, y0, y0 + overlap, X1, y0r, y1r, prov_color[p])

ax.set_xlim(-0.30, 1.42)
ax.set_ylim(-gap * 2, max(left_total, right_total) + gap * 2)
ax.invert_yaxis()
ax.set_axis_off()
title = f"HAC clusters ↔ Roman provinces (AWMC AD 200), t = {T_H:g} h"
if FOCUS:
    title += (f"\nonly the {len(disp_clusters)} clusters shared by >=2 provinces (nesting); "
              f"the other {n_clean_provinces} provinces each map\n1:1 to their own cluster "
              f"and are omitted")
else:
    title += ("\ncoloured = province's dominant cluster (recall on the left, precision on the "
              "right); grey = fragmented / contaminating")
ax.set_title(title, fontsize=12.5 if FOCUS else 13, loc="left")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=160)
plt.close()
print(f"Plot -> {OUT_PNG}")
