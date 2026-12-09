"""Triangle closure in seven null models on the same nodes as the Roman network.

Null models 1-4 are the repo's spatial nulls (results/Null-models), regenerated with their own
generator and documented settings by existing_nulls.py:
  1. global_knn_mst                 KNN (k = 4) + Euclidean MST backbone, whole network
  2. global_delaunay_mst            Delaunay + MST backbone, long edges trimmed (0.90 quantile)
  3. province_knn_mst_bridged       KNN + MST per province, joined by MST bridges
  4. province_delaunay_mst_bridged  Delaunay + MST per province, joined by MST bridges
  (all with the empirical province-adjacency mask against sea shortcuts)
Null models 5-7 are geometric proximity graphs (lune-based beta-skeletons; for beta >= 1 each is a subgraph of the Delaunay
triangulation, so candidates are the Delaunay edges):
  5. gabriel   beta = 1    p-q kept if no other node lies strictly inside the circle with
                           diameter p-q
  6. beta_1.2  beta = 1.2  no node strictly inside the lune = intersection of the two circles
                           of radius beta |pq| / 2 centred at (1 - beta/2) p + (beta/2) q and
                           (beta/2) p + (1 - beta/2) q
  7. rng       beta = 2    no node strictly inside the lune of the circles of radius |pq|
                           centred at p and at q
Gabriel contains beta 1.2 contains RNG. All seven are deterministic (one graph each; 1-4 with
the generator's seed 42).

Made comparable with the Roman network as analysed in build_wedges.py:
  - sea: in every null, edges whose straight line runs > 5 % below sea level are removed
    (models 1-4 already mask sea shortcuts between provinces; this also removes water
    crossings inside a province pair; 5 % is the land threshold used for wedges).
  - degree-2 nodes: the cleaned Roman network has none (every node is a junction or a dead
    end, roads between junctions are single edges). In each null, chains through degree-2
    nodes are merged into one edge whose line runs through those nodes, so wedges are formed
    only at junctions. Where two chains join the same pair of junctions, the shorter is kept
    (the Roman network has no parallel edges); chains that close on themselves are dropped.
  - edge lines are straight between nodes (polylines after merging); lengths are line lengths
    in the equal-area plane; Tobler times along the lines.
Wedges, closure levels (shape-verified triangles), terrain and sample filters are exactly as
for the Roman network (build_wedges.compute_wedges, analyse_closure.py).

Outputs
  data/null_models_networks.csv      edges, junctions, degrees, length per network
  data/null_models_by_theta.csv      P(T1), P(T2), P(T3) per 15 deg bin, 95 % cluster-bootstrap CI
  data/null_models_summary.csv       overall closure rates per network
  data/null_models_summary.txt
  data/null_models_wedges_{model}.parquet
  maps/null_models_closure.png
Run from this folder:  python null_models.py
"""
from __future__ import annotations

from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import Delaunay, cKDTree

import dem
from analyse_closure import FLAT_PACE, OUT, SHORT, TIERS, YLABEL, by_theta, series, style
from build_wedges import STEP_KM, common, compute_wedges, line_profiles, tobler_time_h
from existing_nulls import MODELS as EXISTING, load_null

MODELS = {"gabriel": 1.0, "beta_1.2": 1.2, "rng": 2.0}
LABELS = {"roman": "Roman roads",
          "global_knn_mst": "1 Global KNN+MST", "global_delaunay_mst": "2 Global Delaunay+MST",
          "province_knn_mst_bridged": "3 Province KNN+MST", "province_delaunay_mst_bridged": "4 Province Delaunay+MST",
          "gabriel": r"5 Gabriel ($\beta$ = 1)", "beta_1.2": r"6 $\beta$-skeleton ($\beta$ = 1.2)",
          "rng": r"7 RNG ($\beta$ = 2)"}
MARKERS = {"roman": ("black", "o"),
           "global_knn_mst": ("red", "s"), "province_knn_mst_bridged": ("red", "D"),
           "global_delaunay_mst": ("grey", "^"), "province_delaunay_mst_bridged": ("grey", "v"),
           "gabriel": ("red", "s"), "beta_1.2": ("grey", "^"), "rng": ("grey", "v")}
GROUPS = {"Repo spatial nulls (1–4)": ["global_knn_mst", "global_delaunay_mst",
                                       "province_knn_mst_bridged", "province_delaunay_mst_bridged"],
          "Geometric proximity graphs (5–7)": ["gabriel", "beta_1.2", "rng"]}
SEA_MAX = 0.05


def load():
    nodes, edges = common.load_roman()
    nid = {n: i for i, n in enumerate(nodes.node_id)}
    xy = np.c_[common.laea(nodes.lon.values, nodes.lat.values)]
    eu, ev = edges.u.map(nid).to_numpy(), edges.v.map(nid).to_numpy()
    return nodes, xy, eu, ev


def delaunay_edges(xy):
    tri = Delaunay(xy).simplices
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def beta_skeleton(xy, cand, beta):
    """Lune-based beta-skeleton (1 <= beta <= 2) from candidate edges."""
    tree = cKDTree(xy)
    keep = np.ones(len(cand), bool)
    for k, (i, j) in enumerate(cand):
        p, q = xy[i], xy[j]
        d = np.hypot(*(q - p))
        if d == 0:
            keep[k] = False
            continue
        r = beta * d / 2
        c1, c2 = (1 - beta / 2) * p + beta / 2 * q, beta / 2 * p + (1 - beta / 2) * q
        reach = np.sqrt(r ** 2 - (np.hypot(*(c1 - c2)) / 2) ** 2) if beta > 1 else d / 2
        near = tree.query_ball_point((p + q) / 2, max(reach, d / 2) * (1 + 1e-9))
        for m in near:
            if m in (i, j):
                continue
            x = xy[m]
            if np.hypot(*(x - c1)) < r * (1 - 1e-12) and np.hypot(*(x - c2)) < r * (1 - 1e-12):
                keep[k] = False
                break
    return cand[keep]


def sea_mask(xy, e):
    lines = shapely.linestrings(np.stack([xy[e[:, 0]], xy[e[:, 1]]], axis=1))
    prof = line_profiles(lines, STEP_KM)
    sea = np.array([(z[1:-1] < 0).mean() if len(z) > 2 else 0.0 for z, _ in prof])
    return e[sea <= SEA_MAX], int((sea > SEA_MAX).sum())


def contract(xy, e):
    """Merge chains through degree-2 nodes into single polyline edges."""
    adj = defaultdict(list)
    for i, j in e:
        adj[i].append(j)
        adj[j].append(i)
    deg = {n: len(v) for n, v in adj.items()}
    junction = {n for n, d in deg.items() if d != 2}
    seen, out = set(), {}
    dropped_parallel = dropped_loops = 0
    for s in junction:
        for nxt in adj[s]:
            if (s, nxt) in seen:
                continue
            path = [s, nxt]
            seen.add((s, nxt))
            seen.add((nxt, s))
            while path[-1] not in junction:
                a, b = path[-2], path[-1]
                c = adj[b][0] if adj[b][0] != a else adj[b][1]
                seen.add((b, c))
                seen.add((c, b))
                path.append(c)
            u, v = path[0], path[-1]
            if u == v:
                dropped_loops += 1
                continue
            line = xy[path]
            L = float(np.hypot(*np.diff(line, axis=0).T).sum())
            key = (min(u, v), max(u, v))
            if key in out:
                dropped_parallel += 1
                if L >= out[key][1]:
                    continue
            out[key] = (line if u < v else line[::-1], L)
    keys = list(out)
    eu = np.array([k[0] for k in keys])
    ev = np.array([k[1] for k in keys])
    lines = np.array([shapely.LineString(out[k][0]) for k in keys], dtype=object)
    elen = np.array([out[k][1] for k in keys])
    return eu, ev, elen, lines, dict(merged_parallel_dropped=dropped_parallel,
                                     merged_loops_dropped=dropped_loops)


def prepare(w):
    w = w.copy()
    w["terrain_penalty"] = w.t_direct_h / (w.d_AC * 1000 * FLAT_PACE / 3600)
    w["log_terrain_penalty"] = np.log(w.terrain_penalty)
    w["barrier_100m"] = w.barrier_m / 100
    w["log_len_BA"], w["log_len_BC"] = np.log(w.len_BA), np.log(w.len_BC)
    return w[(w.len_BA >= 1) & (w.len_BC >= 1) & (w.sea_frac <= SEA_MAX)
             & np.isfinite(w.log_terrain_penalty)]


def network_stats(name, eu, ev, elen, n_nodes, extra=None):
    deg = np.bincount(np.r_[eu, ev], minlength=n_nodes)
    d = deg[deg > 0]
    return dict(network=name, edges=len(eu), nodes_with_edges=int((deg > 0).sum()),
                mean_degree=float(d.mean()), share_deg1=float((d == 1).mean()),
                share_deg3=float((d == 3).mean()), share_deg4plus=float((d >= 4).mean()),
                total_length_km=float(elen.sum()), median_edge_km=float(np.median(elen)),
                **(extra or {}))


def main():
    nodes, xy, eu0, ev0 = load()
    node_z = dem.elevation(nodes.lon.values, nodes.lat.values)
    w_roman = pd.read_csv(OUT / "data/wedges.csv")
    w_roman["B"] = w_roman.B_node_id
    nets = {"roman": prepare(w_roman)}
    stats = [network_stats("roman", eu0, ev0, common.load_roman()[1].len_km.to_numpy(), len(xy))]

    cand = delaunay_edges(xy)
    print(f"Delaunay edges: {len(cand):,}", flush=True)
    graphs = {}
    for name in EXISTING:
        u, v, info = load_null(name, nodes.node_id.to_numpy())
        graphs[name] = (np.c_[u, v], info)
    for name, beta in MODELS.items():
        graphs[name] = (beta_skeleton(xy, cand, beta), {})
    for name, (e, info0) in graphs.items():
        n_raw = len(e)
        e, n_sea = sea_mask(xy, e)
        eu, ev, elen, lines, info = contract(xy, e)
        info.update(info0)
        prof = line_profiles(lines, 0.2)
        t_edge = np.array([tobler_time_h(z, s) for z, s in prof])
        f = OUT / f"data/null_models_wedges_{name}.parquet"
        if f.exists():  # wedges are deterministic given the graph: reuse
            w = pd.read_parquet(f)
        else:
            w = compute_wedges(xy, eu, ev, elen, lines, t_edge, node_z, verbose=False)
            w["B_node_id"] = nodes.node_id.values[w.B]
            w.to_parquet(f)
        nets[name] = prepare(w)
        stats.append(network_stats(name, eu, ev, elen, len(xy),
                                   dict(edges_before_sea_mask=n_raw, sea_edges_removed=n_sea,
                                        edges_after_sea_mask=len(e), **info)))
        print(f"{name}: {n_raw:,} edges, {n_sea} over sea removed, {len(eu):,} after merging "
              f"degree-2 chains; wedges {len(w):,}, analysed {len(nets[name]):,}", flush=True)
    S = pd.DataFrame(stats)
    S.to_csv(OUT / "data/null_models_networks.csv", index=False)

    # closure by theta, overall rates
    curves, summ, lines_out = [], [], []
    for name, w in nets.items():
        curves.append(by_theta(w).assign(network=name))
        r = dict(network=name, n_wedges=len(w), n_junctions=w.B_node_id.nunique())
        for t in TIERS:
            r[f"P_{t}"] = w[t].mean()
            r[f"n_{t}"] = int(w[t].sum())
        summ.append(r)
        lines_out.append(f"{name}: {len(w):,} wedges at {r['n_junctions']:,} junctions; "
                         + "; ".join(f"P({t}) {r[f'P_{t}']:.3f}" for t in TIERS))
    C = pd.concat(curves, ignore_index=True)
    C.to_csv(OUT / "data/null_models_by_theta.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "data/null_models_summary.csv", index=False)
    txt = [S.round(3).to_string(index=False), ""] + lines_out
    (OUT / "data/null_models_summary.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))
    plot()


def plot():
    C = pd.read_csv(OUT / "data/null_models_by_theta.csv")
    fig, axes = plt.subplots(3, 2, figsize=(10, 11.5))
    for j, (group, names) in enumerate(GROUPS.items()):
        for i, t in enumerate(TIERS):
            ax = axes[i, j]
            for name in ["roman"] + names:
                col, mk = MARKERS[name]
                series(ax, C[C.network == name], t, col, mk, LABELS[name])
            style(ax)
            ax.set_ylim(0, 1)
            ax.set(xlabel=r"Angle $\theta$ (degrees)", ylabel=YLABEL)
            ax.set_title(f"({'abcdef'[i * 2 + j]}) {SHORT[t]}", loc="left", fontsize=10)
        axes[0, j].legend(loc="upper right", fontsize=7.5, edgecolor="black", fancybox=False,
                          title=group, title_fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"maps/null_models_closure.{ext}", dpi=200)


if __name__ == "__main__":
    main()
