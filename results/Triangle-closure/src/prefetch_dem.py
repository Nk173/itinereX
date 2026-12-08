"""Download (in parallel) every DEM tile the analysis touches: points along all road lines
and along the straight line between every pair of neighbours of every junction.
Run once before build_wedges.py:  python prefetch_dem.py"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np, shapely
import dem
from build_wedges import common, to_lonlat

nodes, edges = common.load_roman()
lines = common.load_lines("roman")
xy = np.c_[common.laea(nodes.lon.values, nodes.lat.values)]
nid = {n: i for i, n in enumerate(nodes.node_id)}
eu, ev = edges.u.map(nid).to_numpy(), edges.v.map(nid).to_numpy()
nb = {}
for a, b in zip(eu, ev):
    nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
segs = [shapely.get_coordinates(shapely.segmentize(l, 2.0)) for l in lines]
for b, l in nb.items():
    for i, a in enumerate(l):
        for c in l[i + 1:]:
            segs.append(np.linspace(xy[a], xy[c], int(np.hypot(*(xy[a] - xy[c])) / 2) + 2))
lon, lat = to_lonlat(np.vstack(segs))
px, py = dem._pixel(lon, lat)
tiles = set()
for dx in (0, 1):
    for dy in (0, 1):
        tiles |= set(zip(((px + dx) // 256).astype(int).tolist(), ((py + dy) // 256).astype(int).tolist()))
print(len(tiles), "tiles")
def get(t):
    f = dem.CACHE / f"{dem.Z}_{t[0]}_{t[1]}.png"
    try:
        dem._tile(*t)
    except Exception:
        f.unlink(missing_ok=True); dem._tiles.pop(t, None); dem._tile(*t)
with ThreadPoolExecutor(32) as ex:
    list(ex.map(get, sorted(tiles)))
print("done", len(list(dem.CACHE.glob("*.png"))))
