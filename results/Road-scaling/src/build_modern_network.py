"""Modern road network (GRIP4 highways + primary), cleaned to one node per junction.

The Roman cleaning (240 m snapping, noding at every crossing) suits sparse Roman
linework but not modern roads: dual carriageways and slip roads lie within 240 m
of each other, and flyovers become junctions. Here the aim is the same (one node
per real junction) using steps that suit modern data:

1. Split lines only at T-junctions (a line end lying on another line's interior),
   never where two lines merely cross, so flyovers stay flyovers.
2. Merge junction clusters: segment end points within MERGE_M of each other
   collapse to one node (interchanges, dual-carriageway junctions).
3. Collapse parallel edges to the shortest and remove degree-2 nodes.

Input: data/grip_hw_primary_roman_cells.gpkg from build_modern_grip.py. Two extents:
  windows  lines within 10 km of the city windows (city_windows.L_KM)
           -> grip_nodes.csv / grip_edges.csv  (Figs 20a/b)
  empire   lines in the 200 km cells that hold Roman roads (the Roman footprint)
           -> grip_empire_nodes.csv / grip_empire_edges.csv  (Fig 21)
Each also writes {prefix}_edge_geoms.gpkg: the road line of every edge (lon/lat),
from u to v, end points moved onto the junction node; same edges as the CSV.

Run from this folder:  python build_modern_network.py [windows|empire] [MERGE_M]
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pyproj import Geod
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.ops import substring

DATA = Path(__file__).resolve().parents[1] / "data"
LAEA = "+proj=laea +lat_0=40 +lon_0=15 +R=6371008.8 +units=m"
TOUCH_M = 1.0
EXTENT = sys.argv[1] if len(sys.argv) > 1 else "windows"
MERGE_M = float(sys.argv[2]) if len(sys.argv) > 2 else 240.0  # = Roman snap tolerance
CELL_KM = 200
GEOD = Geod(ellps="WGS84")


def split_at_t_junctions(lines: np.ndarray) -> list:
    ends = np.vstack([[l.coords[0][:2], l.coords[-1][:2]] for l in lines])
    owner = np.repeat(np.arange(len(lines)), 2)
    tree = shapely.STRtree(lines)
    pi, li = tree.query(shapely.points(ends), predicate="dwithin", distance=TOUCH_M)
    cuts = defaultdict(list)
    for p, l in zip(pi, li):
        if owner[p] == l:
            continue
        line = lines[l]
        d = line.project(shapely.Point(ends[p]))
        if TOUCH_M < d < line.length - TOUCH_M:
            cuts[l].append(d)
    out = []
    for i, line in enumerate(lines):
        if i not in cuts:
            out.append(line); continue
        ds = [0.0] + sorted(set(round(d, 2) for d in cuts[i])) + [line.length]
        out += [substring(line, a, b) for a, b in zip(ds[:-1], ds[1:]) if b - a > 0]
    print(f"split {len(cuts):,} lines at T-junctions: {len(lines):,} -> {len(out):,} pieces")
    return out


def subset_to_city_windows(pad_km: float = 10) -> Path:
    from city_windows import L_KM
    out = DATA / f"grip_city_windows_L{L_KM:.0f}km.gpkg"
    if out.exists():
        return out
    from city_windows import L_KM as L_km, select_cities
    g = gpd.read_file(DATA / "grip_hw_primary_roman_cells.gpkg").to_crs(LAEA)
    g = g.explode(index_parts=False)
    c = select_cities(L_km)
    h = (L_km / 2 + pad_km) * 1000
    boxes = [shapely.box(x * 1000 - h, y * 1000 - h, x * 1000 + h, y * 1000 + h)
             for x, y in zip(c.x, c.y)]
    idx = np.unique(g.sindex.query(np.array(boxes), predicate="intersects")[1])
    g.iloc[idx].reset_index(drop=True).to_file(out, driver="GPKG")
    return out


def subset_to_roman_footprint() -> Path:
    """GRIP lines with an end point in a 200 km cell that holds Roman roads (no ring)."""
    out = DATA / "grip_roman_footprint.gpkg"
    if out.exists():
        return out
    from common import laea, load_roman
    nodes, _ = load_roman()
    x, y = laea(nodes.lon.values, nodes.lat.values)
    cells = set(zip(np.floor(x / CELL_KM).astype(int), np.floor(y / CELL_KM).astype(int)))
    g = gpd.read_file(DATA / "grip_hw_primary_roman_cells.gpkg").explode(index_parts=False)
    g = g[g.geometry.geom_type == "LineString"].reset_index(drop=True)
    keep = np.zeros(len(g), bool)
    for which in (0, -1):
        lon = np.array([ls.coords[which][0] for ls in g.geometry])
        lat = np.array([ls.coords[which][1] for ls in g.geometry])
        gx, gy = laea(lon, lat)
        ci, cj = np.floor(gx / CELL_KM).astype(int), np.floor(gy / CELL_KM).astype(int)
        keep |= np.array([(a, b) in cells for a, b in zip(ci, cj)])
    g[keep].reset_index(drop=True).to_file(out, driver="GPKG")
    return out


def main():
    src = subset_to_roman_footprint() if EXTENT == "empire" else subset_to_city_windows()
    prefix = "grip_empire" if EXTENT == "empire" else "grip"
    g = gpd.read_file(src).to_crs(LAEA)
    g = g[g.geometry.geom_type == "LineString"]
    pieces = split_at_t_junctions(g.geometry.values)
    pieces = [p for p in pieces if p.geom_type == "LineString" and p.length > 0]

    # geodesic length of each piece
    ll = gpd.GeoSeries(pieces, crs=LAEA).to_crs(4326)
    length_km = np.array([GEOD.geometry_length(p) for p in ll]) / 1000

    # merge end points within MERGE_M into one junction node
    ends = np.vstack([[p.coords[0][:2], p.coords[-1][:2]] for p in pieces])
    pairs = cKDTree(ends).query_pairs(MERGE_M, output_type="ndarray")
    n = len(ends)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(adj, directed=False)
    cx = np.bincount(lab, ends[:, 0]) / np.bincount(lab)
    cy = np.bincount(lab, ends[:, 1]) / np.bincount(lab)

    # each edge also carries its line, as coordinates running from node "start"
    G = nx.Graph()
    for k, L in enumerate(length_km):
        u, v = lab[2 * k], lab[2 * k + 1]
        if u == v:
            continue  # loop inside one junction cluster
        if not G.has_edge(u, v) or G[u][v]["len_km"] > L:
            G.add_edge(u, v, len_km=L, start=u, xy=np.asarray(pieces[k].coords)[:, :2])

    def oriented(a, b):
        """Coordinates of edge a-b running from a to b."""
        d = G[a][b]
        return d["xy"] if d["start"] == a else d["xy"][::-1]

    # remove degree-2 nodes (summing lengths), repeat until stable
    while True:
        deg2 = [x for x, d in G.degree() if d == 2]
        changed = False
        for x in deg2:
            if x not in G or G.degree(x) != 2:
                continue
            a, b = list(G.neighbors(x))
            if a == b or G.has_edge(a, b):
                continue  # would create a parallel edge / loop; keep the node
            L = G[x][a]["len_km"] + G[x][b]["len_km"]
            xy = np.vstack([oriented(a, x), oriented(x, b)[1:]])
            G.remove_node(x); G.add_edge(a, b, len_km=L, start=a, xy=xy); changed = True
        if not changed:
            break

    ids = {v: i for i, v in enumerate(G.nodes())}
    pts = gpd.GeoSeries(gpd.points_from_xy([cx[v] for v in ids], [cy[v] for v in ids]),
                        crs=LAEA).to_crs(4326)
    nodes = pd.DataFrame({"node_id": list(ids.values()), "lon": pts.x.values, "lat": pts.y.values})
    edges = pd.DataFrame([(ids[u], ids[v], d["len_km"]) for u, v, d in G.edges(data=True)],
                         columns=["u", "v", "len_km"])
    nodes.to_csv(DATA / f"{prefix}_nodes.csv", index=False)
    edges.to_csv(DATA / f"{prefix}_edges.csv", index=False)
    lines = []
    for u, v in G.edges():
        xy = oriented(u, v).copy()
        xy[0], xy[-1] = (cx[u], cy[u]), (cx[v], cy[v])  # end points onto the junction nodes
        lines.append(shapely.LineString(xy))
    gpd.GeoDataFrame(edges[["u", "v"]], geometry=lines, crs=LAEA).to_crs(4326).to_file(
        DATA / f"{prefix}_edge_geoms.gpkg", driver="GPKG")
    deg = pd.Series(dict(G.degree())).value_counts().sort_index()
    print(f"{EXTENT}, merge radius {MERGE_M:.0f} m: {len(nodes):,} nodes, {len(edges):,} edges, "
          f"{edges.len_km.sum():,.0f} km, median edge {edges.len_km.median():.2f} km, "
          f"E/N {len(edges) / len(nodes):.2f}")
    print("degree counts:", deg.head(8).to_dict())


if __name__ == "__main__":
    main()
