"""Step 1 of the modern comparison network: filter GRIP4 (Meijer et al. 2018, CC0).

Reads GRIP4 regions 3 (Africa), 4 (Europe), 5 (Middle East & Central Asia),
keeps highways and primary roads (GP_RTP 1, 2) in the 200 km grid cells holding
Roman roads plus one ring of neighbours, and writes
data/grip_hw_primary_roman_cells.gpkg. The network itself is built by
build_modern_network.py.

(An earlier version cleaned this with the Roman settings, 240 m snapping and
noding at every crossing; on modern data that snaps dual carriageways and slip
roads onto each other and turns flyovers into junctions, giving a median edge of
18 m, so it was replaced.)

GRIP4 shapefiles (~2.8 GB unzipped) live outside the repo; set GRIP_DIR.
Run from the repo root:  python results/Road-scaling/src/build_modern_grip.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).parent))
from common import laea, load_roman  # noqa: E402

GRIP_DIR = Path(os.environ.get("GRIP_DIR", "C:/Users/ha2222/data/GRIP4"))
OUT = ROOT / "results/Road-scaling/data"
ROAD_TYPES = (1, 2)            # 1 highways, 2 primary
CELL_KM = 200


def roman_cells() -> set[tuple[int, int]]:
    nodes, _ = load_roman()
    x, y = laea(nodes.lon.values, nodes.lat.values)
    cells = set(zip(np.floor(x / CELL_KM).astype(int), np.floor(y / CELL_KM).astype(int)))
    return {(i + di, j + dj) for i, j in cells for di in (-1, 0, 1) for dj in (-1, 0, 1)}


def load_grip(cells) -> gpd.GeoDataFrame:
    nodes, _ = load_roman()
    pad = 4.0  # degrees around the Roman extent, trimmed by the cell test below
    bbox = (nodes.lon.min() - pad, nodes.lat.min() - pad, nodes.lon.max() + pad, nodes.lat.max() + pad)
    parts = []
    for r in (3, 4, 5):
        t0 = time.perf_counter()
        g = pyogrio.read_dataframe(GRIP_DIR / f"region{r}/GRIP4_region{r}.shp",
                                   bbox=bbox, columns=["GP_RTP"],
                                   where=f"GP_RTP IN {tuple(ROAD_TYPES)}")
        print(f"region {r}: {len(g):,} lines in bbox ({time.perf_counter() - t0:.0f}s)")
        parts.append(g)
    g = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4326")
    # keep a line if either endpoint lies in an allowed cell
    keep = np.zeros(len(g), bool)
    for which in (0, -1):
        pts = g.geometry.apply(lambda ls: ls.geoms[0].coords[which] if ls.geom_type == "MultiLineString"
                               else ls.coords[which])
        lon = np.array([p[0] for p in pts]); lat = np.array([p[1] for p in pts])
        x, y = laea(lon, lat)
        ci, cj = np.floor(x / CELL_KM).astype(int), np.floor(y / CELL_KM).astype(int)
        keep |= np.array([(a, b) in cells for a, b in zip(ci, cj)])
    g = g[keep].reset_index(drop=True)
    print(f"kept {len(g):,} lines in Roman cells (+1 ring)")
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    load_grip(roman_cells()).to_file(OUT / "grip_hw_primary_roman_cells.gpkg", driver="GPKG")


if __name__ == "__main__":
    main()
