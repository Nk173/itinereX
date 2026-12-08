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

Closure, three nested levels (each includes the ones before):
  T1  three-edge triangle: an edge A-C exists.
  T2  triangular circuit with junctions on the A-C side: a road route A -> C that avoids B,
      is near-straight (route length <= RHO * straight A-C distance) and is shorter than
      the route through B (len BA + len BC).
  T3  triangular circuit with junctions on all three sides: as T2, but the corners may lie
      further along the two sides. A side is followed from B along its straight
      continuation (at each junction the edge pair deflecting least, <= 30 deg, greedily
      paired = the "stroke"), up to LMAX road-km from B; the corners A', C' are any
      junctions on the two sides, and the A'-C' route must avoid B, be near-straight
      relative to |A'C'| and shorter than the route A' -> B -> C' along the sides.
  RHO = 1.2, 1.3 (main), 1.5; LMAX = 25, 50 (main) km.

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
RHOS = (1.2, 1.3, 1.5)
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
        """Junctions along the straight continuation from B via edge k: [(node, road km)]."""
        out, s, prev, cur, seen = [(first, elen[k])], elen[k], b, first, {b, first}
        while (cur, k) in cont and s < max(LMAXS):
            k = cont[(cur, k)]
            nxt = eu[k] if ev[k] == cur else ev[k]
            if nxt in seen:
                break
            s += elen[k]
            seen.add(nxt)
            if s > max(LMAXS):
                break
            out.append((nxt, s))
            cur = nxt
        return out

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
        srcs = sorted({n for s in sides.values() for n, _ in s})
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

        def hops(i, j):
            p, h = P[row_of[i]], 0
            while p[j] != i and p[j] >= 0:
                j, h = p[j], h + 1
            return h

        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                (k1, a), (k2, c) = lst[x], lst[y]
                ua, uc = xy[a] - xy[b], xy[c] - xy[b]
                dab, dcb = np.hypot(*ua), np.hypot(*uc)
                th = ang(ua / (dab or 1), uc / (dcb or 1)) if dab > 0 and dcb > 0 else np.nan
                dac = np.hypot(*(xy[a] - xy[c]))
                r = dict(B=b, A=a, C=c, edge_BA=k1, edge_BC=k2, theta=th,
                         theta_tan=ang(tan[(k1, b)], tan[(k2, b)]),
                         len_BA=elen[k1], len_BC=elen[k2], d_BA=dab, d_BC=dcb, d_AC=dac,
                         deg_B=len(lst), T1=(a, c) in adj)
                route = D[row_of[a], c]
                r["route_AC_km"] = route if np.isfinite(route) and route < BIG else np.nan
                r["route_AC_hops"] = hops(a, c) if np.isfinite(r["route_AC_km"]) else -1
                via = elen[k1] + elen[k2]
                for rho in RHOS:
                    r[f"T2_rho{rho}"] = r["T1"] or bool(route <= rho * dac and route < via)
                n1, s1 = map(np.array, zip(*sides[k1]))
                n2, s2 = map(np.array, zip(*sides[k2]))
                I, J = np.meshgrid(np.arange(len(n1)), np.arange(len(n2)), indexing="ij")
                ai, cj = n1[I], n2[J]
                si, sj = s1[I], s2[J]
                dd = np.hypot(*(xy[ai] - xy[cj]).transpose(2, 0, 1))
                rt = D[[row_of[x] for x in n1]][:, n2]
                ok_base = (ai != cj) & (rt < si + sj)
                for L in LMAXS:
                    inside = ((si <= L) | (I == 0)) & ((sj <= L) | (J == 0))
                    for rho in RHOS:
                        hit = (ok_base & inside & (rt <= rho * dd)).any()
                        r[f"T3_rho{rho}_L{int(L)}"] = bool(r[f"T2_rho{rho}"] or hit)
                r["n_side_junctions_BA"] = len(sides[k1]) - 1
                r["n_side_junctions_BC"] = len(sides[k2]) - 1
                rows.append(r)
        if b % 1000 == 0:
            print(f"  node {b}/{N}, wedges {len(rows):,}", flush=True)

    w = pd.DataFrame(rows)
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
    for c in ("A", "B", "C"):
        w[f"{c}_node_id"] = nodes.node_id.values[w[c]]
        w[f"{c}_lon"], w[f"{c}_lat"] = nodes.lon.values[w[c]], nodes.lat.values[w[c]]
    w = w.drop(columns=["A", "B", "C"])
    w.to_csv(OUT / "data/wedges.csv", index=False)
    print(w[["T1", "T2_rho1.3", "T3_rho1.3_L50"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
