"""
province_alignment_curve_nmi.py
Same figure as province_alignment_curve.py, but NMI vs. threshold instead of
ARI -- a separate picture, not a replacement. See
results/HAC/network0-average/src/nmi_threshold_search.py and
results/HAC/README.md for why NMI is the more appropriate peak-selection
criterion here: it does not penalize HAC for cleanly splitting a province
into several pure sub-clusters the way ARI's pair-counting does.

Reuses data/province_alignment.csv (already has an nmi_coarse column;
province_alignment_curve.py computes it, just never plots it) -- no need to
redo the threshold sweep.

Outputs:
  maps/province_alignment_curve_nmi.png

Usage (from repo root):
  python results/HAC/network0-average/src/province_alignment_curve_nmi.py
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / "data/province_alignment.csv"
OUT_PNG = ROOT / "maps/province_alignment_curve_nmi.png"

SNAPSHOT_HOURS = [6, 12, 24, 48, 168, 288]

df = pd.read_csv(IN_CSV)
pk = df.loc[df.nmi_coarse.idxmax()]
print(f"Peak NMI (coarse): {pk.nmi_coarse:.3f} at {pk.threshold_h:.1f} h "
      f"({pk.threshold_h/24:.2f} d), {int(pk.n_clusters)} clusters")

fig, ax = plt.subplots(figsize=(11, 5.5))
x = df.threshold_h
ax.plot(x, df.nmi_coarse, color="#2980b9", lw=2.0)
ax.set_xscale("log")
ax.set_xlabel("Travel-time threshold (hours)")
ax.set_ylabel("Normalized Mutual Information")
ax.set_ylim(0, 1)
for h in SNAPSHOT_HOURS:
    ax.axvline(h, color="#ccc", lw=.8, ls="--", alpha=.7)
    ax.text(h * 1.03, .98, f"{h}h" if h < 48 else f"{h//24}d", color="#999",
            fontsize=13, va="top", transform=ax.get_xaxis_transform())
ax.axvline(pk.threshold_h, color="#2980b9", lw=1.0, alpha=.4)
ax.annotate(f"peak NMI {pk.nmi_coarse:.2f}  @ {pk.threshold_h:.0f} h ({pk.threshold_h/24:.1f} d)",
            xy=(pk.threshold_h, pk.nmi_coarse), xytext=(pk.threshold_h * 1.6, pk.nmi_coarse - .10),
            fontsize=14, color="#2980b9",
            arrowprops=dict(arrowstyle="->", color="#2980b9", lw=.8))
ax.set_title("HAC travel-time clusters vs. Roman provinces (AWMC AD 200) — NMI")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150)
plt.close()
print(f"Plot -> {OUT_PNG}")
