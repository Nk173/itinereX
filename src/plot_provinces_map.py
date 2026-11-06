"""Static map of the Roman provinces (reference/provinces/provinces.shp).

Each province is filled with a colour chosen so that neighbouring provinces
never share a colour (greedy graph colouring on the adjacency graph), labelled,
and drawn over the itiner-e road network for context.

Outputs: maps/roman_provinces.png and maps/roman_provinces.pdf
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.patheffects as pe

ROOT = Path(__file__).resolve().parents[1]
PROV = ROOT / "reference/provinces/provinces.shp"
ROADS = ROOT / "data_cleaning/raw/itinere_roads.gpkg"
OUT = ROOT / "maps/roman_provinces"

CRS = "EPSG:3035"  # Lambert azimuthal equal-area (Europe)

# Muted, distinguishable pastel fills.
PALETTE = ["#8dd3c7", "#fdd9a0", "#bebada", "#f4a69a", "#a6c8e0",
           "#c7e29b", "#f6c6dc", "#e3d7b8"]

# Manual label nudges (metres in EPSG:3035) where labels collide.
LABEL_OFFSET = {
    "Pannonia Inferior": (60_000, -90_000),
    "Pannonia Superior": (30_000, 20_000),
    "Alpes Poeninae": (0, 25_000),
    "Alpes Maritimae": (0, -15_000),
}


def colour_provinces(gdf: gpd.GeoDataFrame) -> list[str]:
    # Neighbours = provinces within 5 km (tolerates slivers/gaps in the linework).
    geoms = gdf.geometry.reset_index(drop=True)
    left, right = geoms.sindex.query(geoms, predicate="dwithin", distance=5_000)
    G = nx.Graph()
    G.add_nodes_from(gdf.index)
    G.add_edges_from((gdf.index[a], gdf.index[b]) for a, b in zip(left, right) if a != b)
    # Greedy, but pick the least-used colour among those free of neighbours,
    # so the whole palette is spread across the map.
    col: dict = {}
    used = [0] * len(PALETTE)
    for n in sorted(G.nodes, key=G.degree, reverse=True):
        taken = {col[m] for m in G[n] if m in col}
        c = min((k for k in range(len(PALETTE)) if k not in taken), key=lambda k: used[k])
        col[n] = c
        used[c] += 1
    return [PALETTE[col[i]] for i in gdf.index]


def short_label(name: str) -> str:
    # Italian regiones: show only the numeral ("Regio VII") to avoid clutter.
    m = re.search(r"\(Regio ([IVX]+)\)", name)
    return m.group(1) if m else name.replace(" et ", " et\n", 1) if len(name) > 16 else name


def main() -> None:
    prov = gpd.read_file(PROV).to_crs(CRS)
    # Source has ~3.4M vertices; 1 km simplification is invisible at this scale.
    prov["geometry"] = prov.geometry.simplify(1_000)
    prov["fill"] = colour_provinces(prov)

    roads = gpd.read_file(ROADS, columns=[]).to_crs(CRS)

    fig, ax = plt.subplots(figsize=(16, 10.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#eef3f7")

    prov.plot(ax=ax, color=prov["fill"], edgecolor="white", linewidth=0.8, zorder=1)
    roads.plot(ax=ax, color="#555555", linewidth=0.25, alpha=0.45, zorder=2)
    prov.boundary.plot(ax=ax, color="#4a4a4a", linewidth=0.5, zorder=3)

    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for _, r in prov.iterrows():
        p = r.geometry.representative_point()
        label = short_label(r["province"])
        small = "(Regio" in r["province"]  # Italian regio numerals
        dx, dy = LABEL_OFFSET.get(r["province"], (0, 0))
        ax.text(p.x + dx, p.y + dy, label, ha="center", va="center",
                fontsize=6.5 if small else 7.5,
                fontweight="bold" if small else "normal",
                color="#1a1a1a", path_effects=halo, zorder=4)

    xmin, ymin, xmax, ymax = prov.total_bounds
    pad = 80_000
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_axis_off()
    ax.set_title("Roman provinces with the itiner-e road network", fontsize=14, pad=10)
    ax.text(0.01, 0.01,
            "Italian regiones labelled by number (I Latium et Campania … XI Transpadana).\n"
            "Fill colours only distinguish neighbouring provinces.",
            transform=ax.transAxes, fontsize=8, color="#444444", va="bottom")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print("Saved", OUT.with_suffix(".png"), "and .pdf")


if __name__ == "__main__":
    main()
