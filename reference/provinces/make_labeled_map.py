"""
make_labeled_map.py
Static map of the Roman provinces (reference/provinces/provinces.shp) with
each province's name labeled at its representative point.

Outputs:
  maps/roman_provinces_labeled.png
  maps/roman_provinces_labeled.pdf   (vector, zoomable — useful where labels
                                       crowd, e.g. the small Alpine provinces)

Usage (from repo root):
  python reference/provinces/make_labeled_map.py
"""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from pathlib import Path
import numpy as np

gdf = gpd.read_file("reference/provinces/provinces.shp")

matplotlib.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 20,
})

fig, ax = plt.subplots(figsize=(24, 20))

rng = np.random.default_rng(42)  # shuffled so adjacent provinces contrast
cmap = plt.get_cmap("tab20")
colors = [cmap(i % 20) for i in rng.permutation(len(gdf))]

gdf.plot(ax=ax, color=colors, edgecolor="white", linewidth=0.5, alpha=0.85)

for _, row in gdf.iterrows():
    pt = row.geometry.representative_point()
    ax.annotate(
        row["province"],
        xy=(pt.x, pt.y),
        ha="center", va="center",
        fontsize=7.5, color="black", weight="bold",
        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
    )

ax.set_title('Roman Provinces (AWMC "Roman Empire AD 200", corrected by A. Pažout)', loc="left")
ax.set_axis_off()
plt.tight_layout()

out = Path("maps/roman_provinces_labeled.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
plt.close()
print(f"Saved -> {out} and {out.with_suffix('.pdf')}")
