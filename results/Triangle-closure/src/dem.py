"""Elevation from AWS Terrain Tiles (Terrarium PNG, public, no key), zoom 8
(~610 m * cos(lat) per pixel, ~470 m at 40 N). Tiles are fetched on demand and cached in
results/Triangle-closure/dem_tiles/ (git-ignored). Sea pixels carry bathymetry (< 0 m).

elevation(lon, lat) -> metres, bilinear within the tile mosaic.
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

Z = 8
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CACHE = Path(__file__).resolve().parents[1] / "dem_tiles"
_tiles: dict[tuple[int, int], np.ndarray] = {}


def _tile(x: int, y: int) -> np.ndarray:
    if (x, y) in _tiles:
        return _tiles[(x, y)]
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{Z}_{x}_{y}.png"
    if not f.exists():
        with urllib.request.urlopen(URL.format(z=Z, x=x, y=y), timeout=60) as r:
            tmp = f.with_suffix(".part")
            tmp.write_bytes(r.read())
            tmp.replace(f)
    a = np.asarray(Image.open(io.BytesIO(f.read_bytes())).convert("RGB"), dtype=float)
    _tiles[(x, y)] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    return _tiles[(x, y)]


def _pixel(lon, lat):
    n = 2 ** Z * 256
    px = (np.asarray(lon) + 180) / 360 * n
    lat = np.radians(np.asarray(lat))
    py = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n
    return px - 0.5, py - 0.5  # pixel centres


def elevation(lon, lat) -> np.ndarray:
    px, py = _pixel(lon, lat)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = px - x0, py - y0

    def at(X, Y):
        out = np.empty(X.shape)
        tx, ty = X // 256, Y // 256
        for key in set(zip(tx.tolist(), ty.tolist())):
            m = (tx == key[0]) & (ty == key[1])
            out[m] = _tile(*key)[Y[m] % 256, X[m] % 256]
        return out

    return ((1 - fx) * (1 - fy) * at(x0, y0) + fx * (1 - fy) * at(x0 + 1, y0)
            + (1 - fx) * fy * at(x0, y0 + 1) + fx * fy * at(x0 + 1, y0 + 1))


def tobler_s_per_m(slope: np.ndarray) -> np.ndarray:
    """Tobler's hiking function as pace (s/m), the form used in the repo's HAC rebuild:
    0.6 * exp(3.5 * |slope + 0.05|), slope = dz/dx (signed, direction of travel)."""
    return 0.6 * np.exp(3.5 * np.abs(slope + 0.05))
