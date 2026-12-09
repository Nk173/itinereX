"""Regenerate the repo's four spatial null models (results/Null-models) for the triangle-closure
comparison, with their own generator and documented settings.

The generator (results/Null-models/src/spatial_null_model_rewire.py) reads two pickles that
the cleaning notebook writes but the repo does not hold:
  G_clean_weighted_with_ids.pkl   node_table (node_id, x, y in EPSG:3395), edge_table
  province_subnetworks.pkl        province_subgraphs: one NetworkX graph per province, nodes
                                  keyed by (x, y), edges assigned to that province (crossing
                                  and outside-province edges excluded, as in the notebook)
They are rebuilt here from the cleaned data already in the repo (rrn_nodes.geojson,
G_clean_weighted_edges_with_province.csv), into results/Triangle-closure/cache/ (git-ignored).
Nothing in data_cleaning/ or results/Null-models/ is written.

Models, as in results/Null-models/docs/NULL_MODEL_GENERATION_METHODOLOGY.md (k = 4, seed 42,
uniform_range_times weights, empirical province-adjacency mask on; Delaunay long-edge trim at
the 0.90 quantile, as in the methodology doc, whereas the script default is 0.95):
  1 global_knn_mst              --scope global   --model knn_mst
  2 global_delaunay_mst         --scope global   --model delaunay_mst
  3 province_knn_mst_bridged    --scope province --model knn_mst      --connect-provinces mst_minpair
  4 province_delaunay_mst_bridged --scope province --model delaunay_mst --connect-provinces mst_minpair
Documented edge counts (to check the rebuild): 21,808 / 22,540 / 21,790 / 24,580.

load_null(name) -> (eu, ev) as indices into the node order of common.load_roman().
Run from this folder:  python existing_nulls.py
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE.parent / "cache" / "existing_nulls"
GEN = ROOT / "results/Null-models/src/spatial_null_model_rewire.py"
MODELS = {
    "global_knn_mst": ["--scope", "global", "--model", "knn_mst"],
    "global_delaunay_mst": ["--scope", "global", "--model", "delaunay_mst",
                            "--delaunay-max-dist-quantile", "0.90"],
    "province_knn_mst_bridged": ["--scope", "province", "--model", "knn_mst",
                                 "--connect-provinces", "mst_minpair"],
    "province_delaunay_mst_bridged": ["--scope", "province", "--model", "delaunay_mst",
                                      "--connect-provinces", "mst_minpair",
                                      "--delaunay-max-dist-quantile", "0.90"],
}
DOCUMENTED_EDGES = {"global_knn_mst": 21808, "global_delaunay_mst": 22540,
                    "province_knn_mst_bridged": 21790, "province_delaunay_mst_bridged": 24580}


def node_xy_3395():
    feats = json.loads((ROOT / "data_cleaning/cleaned_data/rrn_nodes.geojson").read_text(encoding="utf-8"))["features"]
    ids = np.array([f["properties"]["node_id"] for f in feats])
    lon = np.array([f["geometry"]["coordinates"][0] for f in feats])
    lat = np.array([f["geometry"]["coordinates"][1] for f in feats])
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3395", always_xy=True).transform(lon, lat)
    return pd.DataFrame({"node_id": ids, "x": x, "y": y})


def build_inputs():
    CACHE.mkdir(parents=True, exist_ok=True)
    nodes = node_xy_3395()
    e = pd.read_csv(ROOT / "data_cleaning/cleaned_data/G_clean_weighted_edges_with_province.csv")
    with open(CACHE / "G_clean_weighted_with_ids.pkl", "wb") as f:
        pickle.dump({"node_table": nodes, "edge_table": e}, f)
    key = {r.node_id: (float(r.x), float(r.y)) for r in nodes.itertuples()}
    subs = {}
    inside = e[~e.is_crossing & ~e.is_outside & e.province.notna()]
    for prov, g in inside.groupby("province"):
        G = nx.Graph()
        for r in g.itertuples():
            u, v = key[r.u_id], key[r.v_id]
            for n, nid in ((u, r.u_id), (v, r.v_id)):
                G.add_node(n, node_id=int(nid), x=n[0], y=n[1])
            G.add_edge(u, v, edge_id=int(r.edge_id), weight=float(r.weight), time_s=float(r.time_s),
                       dist_m=float(r.dist_m))  # as the notebook: no length_m
        subs[prov] = G
    with open(CACHE / "province_subnetworks.pkl", "wb") as f:
        pickle.dump({"province_subgraphs": subs}, f)
    return len(nodes), len(e), len(subs)


def generate():
    for name, args in MODELS.items():
        out = CACHE / f"{name}.pkl"
        if out.exists():
            continue
        cmd = [sys.executable, str(GEN), *args, "--itinereX-dir", str(CACHE),
               "--output-pkl", str(out), "--output-summary-csv", str(CACHE / f"{name}_summary.csv")]
        print(" ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT))


def _graph(name):
    raw = pickle.load(open(CACHE / f"{name}.pkl", "rb"))
    g = raw.get("graph")
    if g is None:
        g = nx.compose_all(list(raw["province_subgraphs"].values()))
    return g


def load_null(name, roman_node_ids):
    """Edges of a null as indices into roman_node_ids (load_roman order); edges touching
    nodes outside that list (2 isolated nodes of the cleaned network) are dropped."""
    nodes = node_xy_3395()
    by_xy = {(float(r.x), float(r.y)): r.node_id for r in nodes.itertuples()}
    idx = {n: i for i, n in enumerate(roman_node_ids)}
    g = _graph(name)

    def nid(n):
        if isinstance(n, tuple):
            return by_xy[(float(n[0]), float(n[1]))]
        return int(n)

    eu, ev, dropped = [], [], 0
    for u, v in g.edges():
        a, b = idx.get(nid(u)), idx.get(nid(v))
        if a is None or b is None or a == b:
            dropped += 1
            continue
        eu.append(a)
        ev.append(b)
    e = np.unique(np.sort(np.c_[eu, ev], axis=1), axis=0)
    return e[:, 0], e[:, 1], dict(edges_in_null_graph=g.number_of_edges(), edges_dropped=dropped,
                                  documented_edges=DOCUMENTED_EDGES[name])


if __name__ == "__main__":
    print("inputs: nodes %d, edges %d, provinces %d" % build_inputs())
    generate()
    for name in MODELS:
        print(name, _graph(name).number_of_edges(), "edges; documented", DOCUMENTED_EDGES[name])
