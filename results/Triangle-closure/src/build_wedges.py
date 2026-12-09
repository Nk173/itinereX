"""Triangle closure in the Roman road network: one row per wedge A-B-C.

Network: the cleaned Roman network exactly as used elsewhere (Road-scaling/common.py:
load_roman, load_lines; 8,458 nodes, 12,849 edges). Nothing in it is changed. It has no
degree-2 nodes, so every node is a junction or a dead end and every edge runs junction to
junction along its own road line.

Wedge: an unordered pair of edges (B-A, B-C) at a node B. All pairs at every node of degree
>= 2.
  theta        chord angle at B between the straight lines B->A and B->C (equal-area plane)
  theta_tan    angle between the two road lines as they leave B (bearing to the point 1 km
               along each line, or half-way on shorter edges)

Closure, three nested levels (each includes the ones before). Every level requires the closed
road loop to be, in shape, a triangle:
  T1  three-edge triangle: an edge A-C exists, and the loop B-A-C-B is triangular.
  T2  the A-C side may pass through junctions: the shortest road route A -> C avoiding B
      (shorter than going through B), and the loop B -> A -> ... -> C -> B is triangular.
  T3  junctions on all three sides: the corners A', C' may lie further along the two sides.
      A side is followed from B along its straight continuation (at each junction the edge
      pair deflecting least, <= 30 deg, greedily paired = the "stroke") up to LMAX road-km
      from B (LMAX = 25, 50 main); A'-C' is the shortest route avoiding B, shorter than
      A' -> B -> C' along the sides, and the loop B -> ... -> A' -> ... -> C' -> ... -> B is
      triangular. Corner pairs are tried smallest triangle first (at most MAX_CANDIDATES).
Triangular: the loop is drawn with the actual road lines, and its two-sided maximum
distance (Hausdorff) to the triangle B-A'-C' is <= TOL x the triangle's perimeter
(TOL = 0.025, 0.05 main, 0.1). This rejects quadrilaterals whose fourth corner is not
nearly straight, curved loops (circles, arcs), and loops whose corners are elsewhere.
  dev_T1, dev_T2, dev_T3_L*   the smallest deviation found at that level (inf = no loop)
  best_loop_corners           corners of the best-fitting loop (Douglas-Peucker at 0.05 x
                              perimeter): 3 triangle, 4 quadrilateral, >= 5 polygon / curve
  theta_triangle              angle at B of the closing triangle (smallest passing, main)
  T1_topo, T2_topo, T3_topo   the earlier definitions without a shape test (T2/T3: route
                              <= 1.3 x straight A-C distance, shorter than via B; L = 50 km)
  T1, T2, T3                  main: TOL 0.05, LMAX 50 km

Terrain (DEM: dem.py, AWS Terrarium z8, ~470 m), along the straight A-C line sampled
every 250 m:
  sea_frac         share of samples below 0 m (a straight A-C road would cross water)
  barrier_m        highest point on the line minus the higher of A and C
  mean_abs_slope   mean |dz/dx| between samples (dx floored at 250 m, half a DEM pixel)
  t_direct_h       Tobler walking time on the straight line (mean of both directions)
  t_via_b_h        Tobler time of the two actual road lines A-B and B-C (sampled every
                   200 m along the line geometry)
  gain_flat        1 - |AC| / (len BA + len BC)       saving a straight A-C would give on flat ground
  gain_terrain     1 - t_direct_h / t_via_b_h         the same saving in Tobler time
Tobler profiles: elevation clamped at 0 m (coastal samples falling on seabed), slope taken
over >= 250 m and capped at |1|. Edge Tobler times are computed here for this analysis only; the network's own weights are
not modified.

Writes data/wedges.csv, data/edge_terrain.csv.  Run from this folder:  python build_wedges.py
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import dem

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Road-scaling/src"))
import common  # noqa: E402

OUT = HERE.parent
TOLS = (0.025, 0.05, 0.1)  # max loop-to-triangle deviation / triangle perimeter
TOL_MAIN = 0.05
PREFILTER_SLACK = 0.3  # candidate routes: length <= |A'C'| + 0.3 * perimeter (3x the bump a 0.1 loop allows)
MAX_CANDIDATES = 60   # corner pairs tested per wedge, smallest triangles first
LMAXS = (25.0, 50.0)
MAX_DEFLECT = 30.0
TAN_KM = 1.0
STEP_KM = 0.25
MIN_SLOPE_RUN_M = 250.0  # DEM pixel ~470 m; shorter runs give spurious slopes
# common.laea is the spherical LAEA centred on (15 E, 40 N); this is the same projection
INV = Transformer.from_crs(f"+proj=laea +lat_0={common.LAT0} +lon_0={common.LON0} "
                           f"+R={common.R_EARTH_KM * 1000} +units=m +no_defs", "EPSG:4326",
                           always_xy=True)


def to_lonlat(xy_km: np.ndarray):
    return INV.transform(xy_km[:, 0] * 1000, xy_km[:, 1] * 1000)


def tobler_time_h(z: np.ndarray, step_km: np.ndarray) -> float:
    """Mean of both directions, hours, for a profile z (m) with segment lengths step_km."""
    if len(z) < 2:
        return 0.0
    dx = step_km * 1000
    z = np.maximum(z, 0.0)  # sea pixels next to coastal roads -> sea level, not seabed
    s = np.clip(np.diff(z) / np.maximum(dx, MIN_SLOPE_RUN_M), -1, 1)  # >= half a DEM pixel; <= 45 deg
    return float(((dem.tobler_s_per_m(s) + dem.tobler_s_per_m(-s)) / 2 * dx).sum() / 3600)


def line_profiles(lines, step_km):
    """Sample each line every step_km; return per-line (z, step) via one DEM call."""
    pts, owner, steps = [], [], []
    for i, ln in enumerate(lines):
        L = shapely.length(ln)
        n = max(2, int(np.ceil(L / step_km)) + 1)
        d = np.linspace(0, L, n)
        p = shapely.get_coordinates(shapely.line_interpolate_point(ln, d))
        pts.append(p)
        owner.append(np.full(n, i))
        steps.append(np.r_[0, np.diff(d)])
    pts, owner, steps = np.vstack(pts), np.concatenate(owner), np.concatenate(steps)
    lon, lat = to_lonlat(pts)
    z = dem.elevation(lon, lat)
    bounds = np.r_[0, np.cumsum(np.bincount(owner))]
    return [(z[a:b], steps[a + 1:b]) for a, b in zip(bounds[:-1], bounds[1:])]


def triangle_deviation(loop_xy, B, A, C) -> float:
    """Two-sided maximum distance between a closed road loop and the triangle B-A-C, divided by
    the triangle's perimeter (a Hausdorff distance; the triangle side is sampled at 240 points)."""
    tri = np.array([B, A, C, B])
    per = np.hypot(*np.diff(tri, axis=0).T).sum()
    if per <= 0 or len(loop_xy) < 2:
        return np.inf
    ring = shapely.linestrings(tri)
    d1 = shapely.distance(shapely.points(loop_xy), ring).max()
    d2 = shapely.distance(shapely.line_interpolate_point(ring, np.linspace(0, per, 240)),
                          shapely.linestrings(loop_xy)).max()
    return float(max(d1, d2) / per)


def count_corners(loop_xy, tol) -> int:
    """Corners of a closed loop starting and ending at B: Douglas-Peucker with tolerance tol
    (km); 3 = triangle, 4 = quadrilateral, >= 5 = polygon or curve."""
    p = loop_xy
    keep = np.zeros(len(p), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg, q = p[j] - p[i], p[i + 1:j] - p[i]
        L = np.hypot(*seg)
        d = np.abs(seg[0] * q[:, 1] - seg[1] * q[:, 0]) / L if L > 0 else np.hypot(*q.T)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return int(keep.sum() - 1)


def compute_wedges(xy, eu, ev, elen, lines, t_edge, node_z, verbose=True) -> pd.DataFrame:
    """All wedges of a graph (node indices A, B, C) with closure flags, loop shapes and A-C
    terrain. xy: node coordinates (equal-area km); eu, ev, elen: edges (node indices, km);
    lines: edge geometries (km), used for tangents, strokes and loop shapes; t_edge: Tobler
    hours per edge; node_z: node elevations (m). Used for the Roman network (main) and the
    geometric null models (null_geometric.py)."""
    N = len(xy)
    # --- incidence, tangents
    inc = defaultdict(list)  # node -> [(edge, other end)]
    for k, (a, b) in enumerate(zip(eu, ev)):
        inc[a].append((k, b))
        inc[b].append((k, a))
    adj = set(zip(eu, ev)) | set(zip(ev, eu))
    eidx = {(a, b): k for k, (a, b) in enumerate(zip(eu, ev))}
    eidx.update({(b, a): k for (a, b), k in list(eidx.items())})

    def tangent(k, node):
        ln = lines[k]
        c = shapely.get_coordinates(ln)
        L = shapely.length(ln)
        start = np.hypot(*(c[0] - xy[node])) <= np.hypot(*(c[-1] - xy[node]))
        d = min(TAN_KM, L / 2)
        p = shapely.get_coordinates(shapely.line_interpolate_point(ln, d if start else L - d))[0]
        v = p - xy[node]
        return v / (np.hypot(*v) or 1)

    tan = {(k, n): tangent(k, n) for n in inc for k, _ in inc[n]}

    def ang(u, v):
        return np.degrees(np.arccos(np.clip(u @ v, -1, 1)))

    # --- strokes: at each node pair the edges that continue most straight (deflection <= 30)
    cont = {}  # (node, edge) -> continuing edge
    for n, lst in inc.items():
        cand = sorted((180 - ang(tan[(k1, n)], tan[(k2, n)]), k1, k2)
                      for i, (k1, _) in enumerate(lst) for k2, _ in lst[i + 1:])
        for dfl, k1, k2 in cand:
            if dfl > MAX_DEFLECT:
                break
            if (n, k1) not in cont and (n, k2) not in cont:
                cont[(n, k1)], cont[(n, k2)] = k2, k1

    def side(b, k, first):
        """Junctions along the straight continuation from B via edge k:
        [(node, road km from B, edges from B to node)]."""
        out, s, cur, seen, path = [(first, elen[k], [k])], elen[k], first, {b, first}, [k]
        while (cur, k) in cont and s < max(LMAXS):
            k = cont[(cur, k)]
            nxt = eu[k] if ev[k] == cur else ev[k]
            if nxt in seen:
                break
            s += elen[k]
            seen.add(nxt)
            if s > max(LMAXS):
                break
            path = path + [k]
            out.append((nxt, s, path))
            cur = nxt
        return out

    coords = [shapely.get_coordinates(ln) for ln in lines]

    def walk(edge_ids, start):
        """Road-line coordinates along consecutive edges starting at node `start`."""
        parts, cur = [], start
        for k in edge_ids:
            c = coords[k]
            if np.hypot(*(c[0] - xy[cur])) > np.hypot(*(c[-1] - xy[cur])):
                c = c[::-1]
            parts.append(c)
            cur = eu[k] if ev[k] == cur else ev[k]
        return np.vstack(parts) if parts else np.empty((0, 2))

    # --- graph for routes avoiding B
    W = csr_matrix((np.r_[elen, elen] + 1e-9, (np.r_[eu, ev], np.r_[ev, eu])), shape=(N, N))
    W.sum_duplicates()
    BIG = 1e9

    rows = []
    for b in range(N):
        lst = inc.get(b, [])
        if len(lst) < 2:
            continue
        sides = {k: side(b, k, a) for k, a in lst}
        srcs = sorted({n for s in sides.values() for n, _, _ in s})
        # block B
        lo, hi = W.indptr[b], W.indptr[b + 1]
        saved = W.data[lo:hi].copy()
        W.data[lo:hi] = BIG
        col = W.indices[lo:hi]
        rev = [W.indptr[c] + np.flatnonzero(W.indices[W.indptr[c]:W.indptr[c + 1]] == b)[0] for c in col]
        saved_rev = W.data[rev].copy()
        W.data[rev] = BIG
        smax = sorted(s[-1][1] for s in sides.values())
        limit = smax[-1] + smax[-2]  # no useful route is longer than the longest A'-B-C'
        D, P = dijkstra(W, indices=srcs, limit=limit, return_predecessors=True)
        W.data[lo:hi], W.data[rev] = saved, saved_rev
        row_of = {n: i for i, n in enumerate(srcs)}

        def route_edges(i, j):
            p, nodes_ = P[row_of[i]], [j]
            while nodes_[-1] != i:
                nodes_.append(p[nodes_[-1]])
            nodes_ = nodes_[::-1]
            return [eidx[(x, y)] for x, y in zip(nodes_[:-1], nodes_[1:])]

        def loop(e1, ac_edges, e2, a_, c_):
            """B -> A' along side 1, A' -> C' along the route, C' -> B along side 2."""
            return np.vstack([walk(e1, b), walk(ac_edges, a_), walk(e2, b)[::-1]])

        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                (k1, a), (k2, c) = lst[x], lst[y]
                ua, uc = xy[a] - xy[b], xy[c] - xy[b]
                dab, dcb = np.hypot(*ua), np.hypot(*uc)
                th = ang(ua / (dab or 1), uc / (dcb or 1)) if dab > 0 and dcb > 0 else np.nan
                dac = np.hypot(*(xy[a] - xy[c]))
                via = elen[k1] + elen[k2]
                route = D[row_of[a], c]
                r = dict(B=b, A=a, C=c, edge_BA=k1, edge_BC=k2, theta=th,
                         theta_tan=ang(tan[(k1, b)], tan[(k2, b)]),
                         len_BA=elen[k1], len_BC=elen[k2], d_BA=dab, d_BC=dcb, d_AC=dac,
                         deg_B=len(lst), T1_topo=(a, c) in adj,
                         route_AC_km=route if np.isfinite(route) and route < BIG else np.nan)
                r["route_AC_hops"] = len(route_edges(a, c)) - 1 if np.isfinite(r["route_AC_km"]) else -1
                # previous (topological) definitions, kept for comparison
                r["T2_topo"] = r["T1_topo"] or bool(route <= 1.3 * dac and route < via)
                # shape of the loops
                h1 = h2 = np.inf
                if r["T1_topo"]:
                    h1 = triangle_deviation(loop([k1], [eidx[(a, c)]], [k2], a, c), xy[b], xy[a], xy[c])
                loops01 = {}
                if r["T1_topo"]:
                    loops01[h1] = loop([k1], [eidx[(a, c)]], [k2], a, c)
                per0 = dab + dcb + dac
                if np.isfinite(route) and route < via and route <= dac + PREFILTER_SLACK * per0:
                    lp2 = loop([k1], route_edges(a, c), [k2], a, c)
                    h2 = triangle_deviation(lp2, xy[b], xy[a], xy[c])
                    loops01[h2] = lp2
                # T3 candidates: any junctions A' on side 1, C' on side 2
                cands = []
                for i, (ai, si, pi) in enumerate(sides[k1]):
                    for j, (cj, sj, pj) in enumerate(sides[k2]):
                        if ai == cj:
                            continue
                        dd = np.hypot(*(xy[ai] - xy[cj]))
                        rt = D[row_of[ai], cj]
                        per = np.hypot(*(xy[ai] - xy[b])) + np.hypot(*(xy[cj] - xy[b])) + dd
                        if (i or j) and rt < si + sj and rt <= dd + PREFILTER_SLACK * per:
                            cands.append((per, i, j, ai, cj, si, sj, pi, pj, rt, dd))
                cands.sort(key=lambda t: t[0])
                r["n_T3_candidates"] = len(cands)
                r["T3_candidates_capped"] = len(cands) > MAX_CANDIDATES
                h3 = {L: np.inf for L in LMAXS}
                best = (min(h1, h2), loops01.get(min(h1, h2)), a, c)
                tri_b = {L: None for L in LMAXS}
                for per, i, j, ai, cj, si, sj, pi, pj, rt, dd in cands[:MAX_CANDIDATES]:
                    lp = loop(pi, route_edges(ai, cj), pj, ai, cj)
                    h = triangle_deviation(lp, xy[b], xy[ai], xy[cj])
                    if h < best[0]:
                        best = (h, lp, ai, cj)
                    for L in LMAXS:
                        if ((si <= L) or i == 0) and ((sj <= L) or j == 0) and h < h3[L]:
                            h3[L] = h
                            if h <= TOL_MAIN and tri_b[L] is None:  # smallest passing triangle
                                tri_b[L] = (ai, cj)
                r["T3_topo"] = r["T2_topo"] or any(
                    (t[5] <= 50 or t[1] == 0) and (t[6] <= 50 or t[2] == 0) and t[9] <= 1.3 * t[10]
                    for t in cands)
                r["dev_T1"], r["dev_T2"] = h1, min(h1, h2)
                for L in LMAXS:
                    r[f"dev_T3_L{int(L)}"] = min(r["dev_T2"], h3[L])
                for tol in TOLS:
                    r[f"T1_tol{tol}"] = bool(h1 <= tol)
                    r[f"T2_tol{tol}"] = bool(r["dev_T2"] <= tol)
                    for L in LMAXS:
                        r[f"T3_tol{tol}_L{int(L)}"] = bool(r[f"dev_T3_L{int(L)}"] <= tol)
                # angle at B of the closing triangle (smallest passing one, main settings)
                tb = tri_b[max(LMAXS)]
                if r["dev_T2"] <= TOL_MAIN:
                    tb = (a, c)
                if tb is not None:
                    va, vc = xy[tb[0]] - xy[b], xy[tb[1]] - xy[b]
                    r["theta_triangle"] = ang(va / np.hypot(*va), vc / np.hypot(*vc))
                    r["triangle_perimeter_km"] = (np.hypot(*va) + np.hypot(*vc)
                                                  + np.hypot(*(xy[tb[0]] - xy[tb[1]])))
                else:
                    r["theta_triangle"] = r["triangle_perimeter_km"] = np.nan
                # shape of the best-fitting loop of a wedge that has any loop
                if best[1] is not None:
                    per = (np.hypot(*(xy[best[2]] - xy[b])) + np.hypot(*(xy[best[3]] - xy[b]))
                           + np.hypot(*(xy[best[2]] - xy[best[3]])))
                    r["best_loop_corners"] = count_corners(best[1], TOL_MAIN * per)
                else:
                    r["best_loop_corners"] = -1
                r["n_side_junctions_BA"] = len(sides[k1]) - 1
                r["n_side_junctions_BC"] = len(sides[k2]) - 1
                rows.append(r)
        if b % 1000 == 0 and verbose:
            print(f"  node {b}/{N}, wedges {len(rows):,}", flush=True)

    w = pd.DataFrame(rows)
    if verbose:
        print(f"wedges: {len(w):,}", flush=True)

    # --- terrain along straight A-C
    chords = shapely.linestrings(np.stack([xy[w.A], xy[w.C]], axis=1))
    prof = line_profiles(chords, STEP_KM)
    sea, barrier, slope, tdir = [], [], [], []
    for (z, s), a, c in zip(prof, w.A, w.C):
        inner = z[1:-1] if len(z) > 2 else z
        sea.append(float((inner < 0).mean()))
        barrier.append(float(max(0.0, z.max() - max(node_z[a], node_z[c]))))
        slope.append(float(np.mean(np.abs(np.diff(z) / np.maximum(s * 1000, MIN_SLOPE_RUN_M)))) if len(s) else 0.0)
        tdir.append(tobler_time_h(z, s))
    w["sea_frac"], w["barrier_m"], w["mean_abs_slope"], w["t_direct_h"] = sea, barrier, slope, tdir
    w["z_A"], w["z_B"], w["z_C"] = node_z[w.A], node_z[w.B], node_z[w.C]
    w["t_via_b_h"] = t_edge[w.edge_BA] + t_edge[w.edge_BC]
    w["gain_flat"] = 1 - w.d_AC / (w.len_BA + w.len_BC)
    w["gain_terrain"] = 1 - w.t_direct_h / w.t_via_b_h
    w["T1"], w["T2"], w["T3"] = w[f"T1_tol{TOL_MAIN}"], w[f"T2_tol{TOL_MAIN}"], w[f"T3_tol{TOL_MAIN}_L50"]
    return w


def main():
    nodes, edges = common.load_roman()
    lines = common.load_lines("roman")  # equal-area km, row-aligned with edges
    nid = {n: i for i, n in enumerate(nodes.node_id)}
    xy = np.c_[common.laea(nodes.lon.values, nodes.lat.values)]
    N = len(nodes)
    eu, ev = edges.u.map(nid).to_numpy(), edges.v.map(nid).to_numpy()
    elen = edges.len_km.to_numpy()

    # --- edge Tobler times along the road lines
    prof = line_profiles(lines, 0.2)
    t_edge = np.array([tobler_time_h(z, s) for z, s in prof])
    # rescale step lengths: line km are planar-LAEA km, len_km is the network's length;
    # Tobler time scales with length on the same slope, so use len_km as the distance basis
    t_edge = t_edge * np.where(shapely.length(lines) > 0, elen / np.maximum(shapely.length(lines), 1e-9), 1)
    node_z = dem.elevation(nodes.lon.values, nodes.lat.values)
    pd.DataFrame({"edge_id": pd.read_csv(common.EDGES).edge_id, "u": edges.u, "v": edges.v,
                  "len_km": elen, "t_tobler_h": t_edge,
                  "flat_2kmh_h": elen / 2.0}).to_csv(OUT / "data/edge_terrain.csv", index=False)
    print(f"edges: Tobler time / flat time median {np.median(t_edge / np.maximum(elen / 5.0, 1e-9)):.2f} "
          f"(relative to 5 km/h on flat)", flush=True)

    w = compute_wedges(xy, eu, ev, elen, lines, t_edge, node_z)
    for c in ("A", "B", "C"):
        w[f"{c}_node_id"] = nodes.node_id.values[w[c]]
        w[f"{c}_lon"], w[f"{c}_lat"] = nodes.lon.values[w[c]], nodes.lat.values[w[c]]
    w = w[[c for c in w if c not in ("T1", "T2", "T3")] + ["T1", "T2", "T3"]]
    w = w.drop(columns=["A", "B", "C"])
    w.to_csv(OUT / "data/wedges.csv", index=False)
    print(w[["T1_topo", "T2_topo", "T3_topo", "T1", "T2", "T3"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
