"""OxREP databases: data availability and geographical coverage (no statistics).

Sources (downloaded to ../oxrep_raw/, 2026-12-08):
  mines       oxrep_mines_3.0_-_20250408.xlsx (Wilson 2025, v3.0)
  shipwrecks  oxrep_shipwrecks_database_2.1_march_2017.xlsx (Strauss, Wilson & Flohr 2017)
  presses     CSV export of the old-site Olive Oil and Wine Presses database (Wilson & Marzano 2015)
  quarries    CSV export of the old-site Stone Quarries database (Russell 2013); the export has
              no coordinates, so they are taken from the old-site map gazetteer by site name.

Writes data/oxrep_availability.csv, data/oxrep_by_province.csv, data/oxrep_sites.gpkg and
maps/oxrep_coverage.png. The road network is only read (distance to the nearest road edge).
Run from this folder:  python oxrep_assessment.py
"""
from __future__ import annotations

import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mazzamurro as mz

warnings.filterwarnings("ignore")
RAW = mz.OUT / "oxrep_raw"
ROMAN = (-100, 500)  # dates overlapping 100 BC - AD 500 count as Roman-period


def overlaps(lo, hi):
    lo, hi = pd.to_numeric(lo, errors="coerce"), pd.to_numeric(hi, errors="coerce")
    return lo.notna() & hi.notna() & (lo <= ROMAN[1]) & (hi >= ROMAN[0])


def mines():
    d = pd.read_excel(RAW / "mines.xlsx", sheet_name=0)
    metals = [c for c in d if c.startswith("metalMined")]
    lo = d[["notBeforeOpeningDate", "notAfterOpeningDate"]].apply(pd.to_numeric, errors="coerce").min(1)
    hi = d[["notBeforeClosingDate", "notAfterClosingDate"]].apply(pd.to_numeric, errors="coerce").max(1)
    cls = d[metals].astype(str).apply(lambda r: ",".join(c[10:] for c, v in r.items()
                                                          if str(v).strip().lower() in ("true", "1", "1.0", "yes", "x", "y")), axis=1)
    return pd.DataFrame(dict(db="mines", name=d.site, lat=d.latitude, lon=d.longitude, date_lo=lo, date_hi=hi,
                             dated_text=d.inUseDate, cls=cls.replace("", np.nan),
                             accuracy=d.coordinateAccuracy, volume=np.nan))


def shipwrecks():
    d = pd.read_excel(RAW / "shipwrecks.xlsx", sheet_name="Shipwrecks")
    cargo = np.where(d.Amphorae == True, "amphorae", "")  # noqa: E712
    cargo = pd.Series(cargo) + np.where(d.Marble == True, ",marble", "")  # noqa: E712
    cargo = cargo.str.strip(",").replace("", np.nan).where(cargo.str.strip(",") != "", d["Other cargo"].notna().map({True: "other", False: np.nan}))
    return pd.DataFrame(dict(db="shipwrecks", name=d["Wreck Name"], lat=d.Latitude, lon=d.Longitude,
                             date_lo=d["Earliest Date"], date_hi=d["Latest Date"], cls=cargo,
                             accuracy="deliberately imprecise", volume=pd.to_numeric(d["Estimated tonnage"], errors="coerce")))


def presses():
    d = pd.read_csv(RAW / "olive_oil_and_wine_presses_database.csv", encoding="latin-1")
    lo = d.post_0.where(d.post_0 != -999)
    hi = d[["ante_1", "ante_0"]].where(lambda x: x != 999).max(1)
    return pd.DataFrame(dict(db="presses", name=d.sitename.str.strip(), lat=d.loclat, lon=d.loclong,
                             date_lo=lo, date_hi=hi, cls=np.nan, accuracy=np.nan, volume=d.presses))


def quarries():
    d = pd.read_csv(RAW / "stone_quarries_database.csv", encoding="latin-1")
    g = pd.read_csv(RAW / "oxrep_map_gazetteer.csv")
    g = g[g.type == "Quarry"].assign(name=lambda x: x.name.str.strip()).drop_duplicates("name")
    d["name"] = d.sitename.str.strip()
    d = d.merge(g[["name", "lat", "lon"]], on="name", how="left")
    return pd.DataFrame(dict(db="quarries", name=d.name, lat=d.lat, lon=d.lon, date_lo=np.nan, date_hi=np.nan,
                             cls=d.fs_material, accuracy="several km (Russell 2013)", volume=np.nan))


def main():
    sites = pd.concat([mines(), shipwrecks(), presses(), quarries()], ignore_index=True)
    sites["has_xy"] = sites.lat.notna() & sites.lon.notna() & ~((sites.lat == 0) & (sites.lon == 0))
    g = gpd.GeoDataFrame(sites, geometry=gpd.points_from_xy(sites.lon, sites.lat), crs=4326)
    prov = mz.provinces()
    pm = prov.to_crs(mz.LAEA)
    gm = g[g.has_xy].to_crs(mz.LAEA)
    near = gpd.sjoin_nearest(gm[["geometry"]], pm, how="left", distance_col="d_prov_m")
    near = near[~near.index.duplicated()]
    g["province"] = near.province.where(near.d_prov_m < 50_000)
    g["in_empire_50km"] = g.province.notna()
    roads = gpd.read_file(mz.REPO / "data_cleaning/cleaned_data/rrn_edges.geojson").to_crs(mz.LAEA)
    dr = gpd.sjoin_nearest(gm[["geometry"]], roads[["geometry"]], how="left", distance_col="d")
    g["dist_road_km"] = dr[~dr.index.duplicated()].d / 1000
    g["roman_dated"] = overlaps(g.date_lo, g.date_hi)

    rows = []
    for db, d in g.groupby("db", sort=False):
        rows.append(dict(database=db, records=len(d), with_coordinates=int(d.has_xy.sum()),
                         in_empire_50km=int(d.in_empire_50km.sum()),
                         with_numeric_dates=int((d.date_lo.notna() & d.date_hi.notna()).sum()),
                         dated_overlapping_100BC_AD500=int(d.roman_dated.sum()),
                         with_classification=int(d.cls.notna().sum()),
                         with_volume_indicator=int(d.volume.notna().sum()),
                         provinces_covered=int(d.province.nunique()),
                         median_dist_road_km=d.dist_road_km.median(),
                         share_within_10km_road=(d.dist_road_km <= 10).mean()))
    a = pd.DataFrame(rows)
    a.to_csv(mz.OUT / "data/oxrep_availability.csv", index=False)
    print(a.T.to_string())
    bp = g[g.in_empire_50km].pivot_table(index="province", columns="db", values="name", aggfunc="count", fill_value=0)
    bp.to_csv(mz.OUT / "data/oxrep_by_province.csv")
    print("\ntop provinces per database:")
    for db in bp:
        print(f"  {db}: " + ", ".join(f"{p} {n}" for p, n in bp[db].sort_values(ascending=False).head(6).items()))
    print("\nmine coordinate accuracy:", g[g.db == "mines"].accuracy.value_counts(dropna=False).to_dict())
    print("mine metals:", g[g.db == "mines"].cls.str.split(",").explode().value_counts().to_dict())
    print("wreck cargo:", g[g.db == "shipwrecks"].cls.value_counts(dropna=False).to_dict())
    print("presses per site:", g[g.db == "presses"].volume.describe().round(1).to_dict())
    print("press sites by country:", pd.read_csv(RAW / "olive_oil_and_wine_presses_database.csv",
                                                 encoding="latin-1").country.value_counts().to_dict())
    g.drop(columns="geometry").to_csv(mz.OUT / "data/oxrep_sites.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, db in zip(axes.flat, ["mines", "quarries", "presses", "shipwrecks"]):
        prov.boundary.plot(ax=ax, lw=0.3, color="0.6")
        d = g[(g.db == db) & g.has_xy]
        ax.scatter(d.lon, d.lat, s=4, color="black")
        ax.set(xlim=(-12, 45), ylim=(22, 57), xticks=[], yticks=[])
        ax.set_title(f"{db}: {len(d):,} located of {int((g.db == db).sum()):,}", loc="left", fontsize=10)
    fig.tight_layout()
    (mz.OUT / "maps").mkdir(exist_ok=True)
    fig.savefig(mz.OUT / "maps/oxrep_coverage.png", dpi=200)


if __name__ == "__main__":
    main()
