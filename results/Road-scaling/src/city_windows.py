"""City-centred fixed-area windows for Barthelemy (2011) Fig 20: N, E, l_T per window.

Following Cardillo et al. (2006), whose samples are 1-square-mile squares cut
from individual cities, each sample here is an L x L km square (equal-area
projection) centred on a Roman city from Hanson (2016) (data/OxREP_data.xlsx).

City selection: cities are taken largest first (known area, then Barrington
Atlas rank), skipping any whose window would overlap one already chosen; then
one window per Hanson province is kept (its largest city with >= 3 Roman nodes).
The modern network (build_modern_network.py) is measured in the same windows.

Window edge: N counts the nodes inside the window. A road with both end nodes
inside counts as one edge; a road crossing the window edge counts as half, so
E/N equals <k>/2 of the nodes inside, each with its full degree, and the window
edge adds no bias. Only the length inside the window counts towards l_T (roads
treated as straight between their end nodes for the cut).

Writes data/city_windows_L{L}km.csv and data/city_windows_modern_L{L}km.csv;
the figure is drawn by fig_edges_vs_nodes.py. Run from this folder:
    python city_windows.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import OUT, ROOT, laea, load_roman

L_KM = 50
ONE_PER_PROVINCE = True  # one window per Hanson province: its largest city
RANK_ORDER = {"1": 1, "2": 2, "3": 3, "4 or 5": 4, "-": 5}


def select_cities(L: float) -> pd.DataFrame:
    xl = ROOT / "data/OxREP_data.xlsx"
    c = pd.read_excel(xl, sheet_name="Cities")
    a = pd.read_excel(xl, sheet_name="Areas").groupby("Primary Key").Area.max()
    c["area_ha"] = c["Primary Key"].map(a)
    c["rank"] = c["Barrington Atlas Rank"].astype(str).map(RANK_ORDER).fillna(5)
    c = c.sort_values(["area_ha", "rank"], ascending=[False, True], na_position="last")
    c["x"], c["y"] = laea(c["Longitude (X)"].values, c["Latitude (Y)"].values)
    chosen_x, chosen_y, keep = [], [], []
    for i, x, y in zip(c.index, c.x, c.y):
        if chosen_x and np.any((np.abs(np.array(chosen_x) - x) < L) &
                               (np.abs(np.array(chosen_y) - y) < L)):
            continue
        chosen_x.append(x); chosen_y.append(y); keep.append(i)
    out = c.loc[keep, ["Primary Key", "Ancient Toponym", "Modern Toponym", "Province",
                       "area_ha", "Barrington Atlas Rank", "x", "y"]]
    return out.reset_index(drop=True)


def clip_fraction(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    """Liang-Barsky: fraction of each straight segment inside the box (vectorised)."""
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = np.zeros_like(x0), np.ones_like(x0)
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = q / p
        par = p == 0
        out = par & (q < 0)
        t0 = np.where(out, 1, t0); t1 = np.where(out, 0, t1)
        t0 = np.where(~par & (p < 0), np.maximum(t0, r), t0)
        t1 = np.where(~par & (p > 0), np.minimum(t1, r), t1)
    return np.clip(t1 - t0, 0, 1)


def city_window_stats(nodes, edges, cities, L) -> pd.DataFrame:
    nx_, ny_ = laea(nodes.lon.values, nodes.lat.values)
    pos = pd.DataFrame({"x": nx_, "y": ny_}, index=nodes.node_id.values)
    x0, y0 = pos.x.reindex(edges.u).values, pos.y.reindex(edges.u).values
    x1, y1 = pos.x.reindex(edges.v).values, pos.y.reindex(edges.v).values
    length = edges.len_km.values
    rows = []
    for key, cx, cy in zip(cities["Primary Key"], cities.x, cities.y):
        xmin, xmax, ymin, ymax = cx - L / 2, cx + L / 2, cy - L / 2, cy + L / 2
        near = ~((np.maximum(x0, x1) < xmin) | (np.minimum(x0, x1) > xmax) |
                 (np.maximum(y0, y1) < ymin) | (np.minimum(y0, y1) > ymax))
        if not near.any():
            rows.append((key, 0, 0.0, 0.0)); continue
        a0, b0, a1, b1, ln = x0[near], y0[near], x1[near], y1[near], length[near]
        f = clip_fraction(a0, b0, a1, b1, xmin, ymin, xmax, ymax)
        in0 = (a0 >= xmin) & (a0 < xmax) & (b0 >= ymin) & (b0 < ymax)
        in1 = (a1 >= xmin) & (a1 < xmax) & (b1 >= ymin) & (b1 < ymax)
        hit = (f > 0) | in0 | in1
        n_in = int(((pos.x >= xmin) & (pos.x < xmax) & (pos.y >= ymin) & (pos.y < ymax)).sum())
        e = float((in0 & in1).sum() + 0.5 * (in0 ^ in1).sum())  # crossing roads count 1/2
        rows.append((key, n_in, e, float((f * ln)[hit].sum())))
    return pd.DataFrame(rows, columns=["cell", "N", "E", "lT_km"]).assign(L_km=L)


def main():
    nodes, edges = load_roman()
    cities = select_cities(L_KM)
    roman = city_window_stats(nodes, edges, cities, L_KM)
    if ONE_PER_PROVINCE:
        # largest city per Hanson province whose window holds >= 3 Roman nodes
        ok = (roman.N >= 3).values
        pick = cities[ok].drop_duplicates("Province").index
        cities, roman = cities.loc[pick].reset_index(drop=True), roman.loc[pick].reset_index(drop=True)
    cities.join(roman.drop(columns="cell")).to_csv(OUT / f"data/city_windows_L{L_KM}km.csv", index=False)
    gn, ge = OUT / "data/grip_nodes.csv", OUT / "data/grip_edges.csv"
    if gn.exists() and ge.exists():
        modern = city_window_stats(pd.read_csv(gn), pd.read_csv(ge), cities, L_KM)
        modern.to_csv(OUT / f"data/city_windows_modern_L{L_KM}km.csv", index=False)
    print(f"{len(cities)} city windows of {L_KM} km")

if __name__ == "__main__":
    main()
