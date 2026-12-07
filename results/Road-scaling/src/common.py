"""Shared helpers for the Road-scaling analysis: paths, projection, Roman network loader."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EDGES = ROOT / "data_cleaning/cleaned_data/G_clean_weighted_edges_with_province.csv"
NODES = ROOT / "data_cleaning/cleaned_data/rrn_nodes.geojson"
OUT = ROOT / "results/Road-scaling"
R_EARTH_KM = 6371.0088
LON0, LAT0 = 15.0, 40.0  # projection centre, roughly the middle of the empire


def laea(lon, lat, lon0=LON0, lat0=LAT0):
    """Spherical Lambert azimuthal equal-area projection, km."""
    lam, phi = np.radians(lon) - np.radians(lon0), np.radians(lat)
    phi0 = np.radians(lat0)
    k = np.sqrt(2 / (1 + np.sin(phi0) * np.sin(phi)
                     + np.cos(phi0) * np.cos(phi) * np.cos(lam)))
    x = R_EARTH_KM * k * np.cos(phi) * np.sin(lam)
    y = R_EARTH_KM * k * (np.cos(phi0) * np.sin(phi)
                          - np.sin(phi0) * np.cos(phi) * np.cos(lam))
    return x, y


def load_roman():
    """Nodes (node_id, lon, lat) and edges (u, v, len_km) of the cleaned Roman network.

    `dist_m` is a planar EPSG:3395 (Mercator) length, inflated by sec(lat); each
    edge is rescaled by cos(lat) at the mean latitude of its end nodes.
    """
    feats = json.loads(NODES.read_text())["features"]
    nodes = pd.DataFrame({
        "node_id": [f["properties"]["node_id"] for f in feats],
        "lon": [f["geometry"]["coordinates"][0] for f in feats],
        "lat": [f["geometry"]["coordinates"][1] for f in feats],
    })
    e = pd.read_csv(EDGES)
    lat = nodes.set_index("node_id").lat
    mean_lat = (e.u_id.map(lat) + e.v_id.map(lat)) / 2
    edges = pd.DataFrame({"u": e.u_id, "v": e.v_id,
                          "len_km": e.dist_m * np.cos(np.radians(mean_lat)) / 1000})
    used = set(edges.u) | set(edges.v)
    return nodes[nodes.node_id.isin(used)], edges
