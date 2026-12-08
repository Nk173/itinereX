"""Phase 2: city-level occupational dataset.

Cities: Hanson (2016), 1,388 urban sites with Hanson & Ortman population estimates
(roman_ECI/data/economic_complexity/roman_cities_pop.csv, the same file the authors use).
Inscriptions: the authors' inscription file (LIST, 511,973 Latin inscriptions; 8,339 with
occupations), occupations standardised exactly as in their Rmd (mazzamurro.standardise).

Assignment, for radius R in (5, 10, 20) km: each geolocated inscription goes to its
NEAREST Hanson city (equal-area LAEA distance) if that city is within R; otherwise it is
unassigned. Nearest-city assignment means an inscription is never counted twice, and a
city's catchment is its Voronoi cell clipped to a disc of radius R. Provinces are not
used for assignment.

Urban / rural: inscription coordinates are settlement-level gazetteer points (511,973
inscriptions on 21,276 distinct coordinates), not find-spots, so this only separates
inscriptions geocoded to the city itself from those geocoded to another place (village,
villa, sanctuary) in its catchment. An inscription is "urban" if it lies within max(1 km, radius of the city's
built-up area) of the city point, where the built-up radius is sqrt(Area / pi) from
Hanson's area in ha (missing for 503 cities -> the 1 km floor). The 1 km floor allows for
the precision of inscription find-spot coordinates. Everything else in the catchment is
"rural" (hinterland). The authors' own 5 km "urban_context" label is kept for comparison.

Catchment populations (used by the bias corrections in city_eci.py, the authors'
assumptions transferred to catchments): urban = the city's pop_est; rural = the authors'
rural density of the catchment's province (their macroregion rural population spread
evenly by area, provinces_macroregions_full_info.csv, min and max) times the land area
of the catchment (Voronoi cell n disc n Roman provinces).

Writes
  data/city_inscriptions_R{R}.parquet  one row per assigned occupation inscription: LIST-ID,
                                       coordinates, city, distance, urban flag, occupations
  data/city_dataset.csv                one row per city per radius
Run from this folder:  python build_city_dataset.py
"""
from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

import mazzamurro as mz

warnings.filterwarnings("ignore")
RADII_KM = (5, 10, 20)
URBAN_FLOOR_KM = 1.0


def load_cities() -> gpd.GeoDataFrame:
    c = pd.read_csv(mz.DATA / "roman_cities_pop.csv")
    g = gpd.GeoDataFrame(c[["Primary Key", "Ancient Toponym", "Modern Toponym", "Province", "Country",
                            "Area", "Civic Status", "num_of_structures", "pop_est"]],
                         geometry=gpd.GeoSeries.from_wkt(c.geometry), crs=4326)
    g = g.rename(columns={"Primary Key": "city_id", "Ancient Toponym": "city", "Modern Toponym": "modern",
                          "Province": "hanson_province", "Country": "country", "Area": "area_ha"})
    g["lon"], g["lat"] = g.geometry.x, g.geometry.y
    g["urban_radius_km"] = np.maximum(URBAN_FLOOR_KM, np.sqrt(g.area_ha.fillna(0) * 1e4 / np.pi) / 1000)
    return g


def catchment_populations(cities_m: gpd.GeoDataFrame, R_km: float) -> pd.DataFrame:
    """Land area, rural population (min/max) of each city's catchment (Voronoi n disc n provinces)."""
    prov = mz.provinces().to_crs(mz.LAEA)
    prov["geometry"] = shapely.simplify(prov.geometry.values, 200)  # areas only; 200 m is negligible here
    info = pd.read_csv(mz.RES / "provinces_macroregions_full_info.csv").set_index("province")
    dens_min = (info.rural_pop_min / info.area).reindex(prov.province).values  # people per m2
    dens_max = (info.rural_pop_max / info.area).reindex(prov.province).values
    pts = cities_m.geometry.values
    vor = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(pts)))
    owner = shapely.STRtree(vor).query(pts, predicate="within")  # (point idx, cell idx)
    cell = np.empty(len(pts), dtype=object)
    cell[owner[0]] = vor[owner[1]]
    catch = shapely.intersection(cell, shapely.buffer(pts, R_km * 1000, quad_segs=32))
    tree = shapely.STRtree(prov.geometry.values)
    ci, pi = tree.query(catch, predicate="intersects")
    a = shapely.area(shapely.intersection(catch[ci], prov.geometry.values[pi]))
    df = pd.DataFrame({"c": ci, "a": a, "rmin": a * dens_min[pi], "rmax": a * dens_max[pi]})
    s = df.groupby("c").sum().reindex(range(len(pts)), fill_value=0)
    # province polygons overlap slightly: cap the land area at the catchment's area
    f = np.minimum(1, shapely.area(catch) / s.a.replace(0, np.nan).values)
    s = s.mul(np.nan_to_num(f, nan=0), axis=0)
    return pd.DataFrame({"land_km2": s.a.values / 1e6, "rural_pop_min": s.rmin.values,
                         "rural_pop_max": s.rmax.values}, index=cities_m.index)


def assign(xy_insc: np.ndarray, xy_city: np.ndarray, R_km: float):
    d, k = cKDTree(xy_city).query(xy_insc, k=1)
    d = d / 1000
    return np.where(d <= R_km, k, -1), d


def shannon(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum()) if len(p) else np.nan


def rarefied_richness(counts: np.ndarray, n: int) -> float:
    """Expected number of distinct occupations in a random subsample of n mentions (Hurlbert)."""
    N = counts.sum()
    if N < n:
        return np.nan
    from scipy.special import gammaln
    lc = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)  # noqa: E731
    c = counts[counts > 0]
    keep = (N - c) >= n
    p0 = np.zeros_like(c, dtype=float)
    p0[keep] = np.exp(lc(N - c[keep], n) - lc(N, n))
    return float((1 - p0).sum())


def main():
    cities = load_cities()
    cm = cities.to_crs(mz.LAEA)
    xy_city = np.c_[cm.geometry.x, cm.geometry.y]
    occ = mz.occupations_all()
    insc = mz.load_inscriptions()
    geo = insc.dropna(subset=["Longitude", "Latitude"]).reset_index(drop=True)
    gx = gpd.GeoSeries(gpd.points_from_xy(geo.Longitude, geo.Latitude), crs=4326).to_crs(mz.LAEA)
    xy_all = np.c_[gx.x, gx.y]
    is_occ = (geo.occups_N > 0).values
    w = geo[is_occ].copy()
    w["occups_std"] = mz.standardise(w, occ).values
    harris = occ.drop_duplicates("std_spelling").set_index("std_spelling").Harris_Category
    print(f"inscriptions: {len(insc):,}; geolocated {len(geo):,}; with occupations {is_occ.sum():,}")

    rows = []
    for R in RADII_KM:
        k_all, d_all = assign(xy_all, xy_city, R)
        k, d = k_all[is_occ], d_all[is_occ]
        a = w.assign(city_idx=k, dist_km=d)
        a = a[a.city_idx >= 0].copy()
        a["city_id"] = cities.city_id.values[a.city_idx]
        a["city"] = cities.city.values[a.city_idx]
        a["urban"] = a.dist_km <= cities.urban_radius_km.values[a.city_idx]
        a["n_mentions"] = a.occups_std.apply(lambda o: sum(x is not None for x in o))
        a = a[a.n_mentions > 0]  # occupation terms missing from the dictionary only
        a[["LIST-ID", "Longitude", "Latitude", "city_id", "city", "dist_km", "urban", "urban_context",
           "urban_context_city", "type_of_inscription_auto", "occups", "occups_std", "n_mentions"]] \
            .to_parquet(mz.OUT / f"data/city_inscriptions_R{R}.parquet")
        pops = catchment_populations(cm, R)
        n_all = pd.Series(k_all[k_all >= 0]).value_counts()
        print(f"R = {R} km: {len(a):,} occupation inscriptions assigned to {a.city_idx.nunique()} cities "
              f"({len(a) / is_occ.sum():.0%}); all geolocated inscriptions assigned: {(k_all >= 0).mean():.0%}")
        for ci, g in a.groupby("city_idx"):
            terms = pd.Series([x for o in g.occups_std for x in o if x is not None])
            counts = terms.value_counts().to_numpy()
            rows.append(dict(
                radius_km=R, city_idx=ci,
                n_occ_inscriptions=len(g), n_occ_inscriptions_urban=int(g.urban.sum()),
                n_occ_inscriptions_rural=int((~g.urban).sum()), n_mentions=int(g.n_mentions.sum()),
                n_distinct_occupations=int(terms.nunique()),
                n_harris_categories=int(terms.map(harris).nunique()),
                shannon_occupations=shannon(counts),
                rarefied_richness_10=rarefied_richness(counts, 10),
                rarefied_richness_20=rarefied_richness(counts, 20),
                top_occupation_share=counts.max() / counts.sum(),
                singleton_occupations=int((counts == 1).sum()),
                n_find_locations=int(g[["Longitude", "Latitude"]].drop_duplicates().shape[0]),
                median_dist_km=g.dist_km.median(), max_dist_km=g.dist_km.max(),
                share_epitaphs=(g.type_of_inscription_auto == "epitaph").mean()))
        last = pd.DataFrame([r for r in rows if r["radius_km"] == R]).set_index("city_idx")
        for c in pops:
            cities.loc[:, f"{c}_R{R}"] = pops[c].values
        cities.loc[:, f"n_all_inscriptions_R{R}"] = n_all.reindex(range(len(cities)), fill_value=0).values

    per = pd.DataFrame(rows)
    out = []
    for R in RADII_KM:
        base = cities.drop(columns="geometry").copy()
        base["radius_km"] = R
        base["n_all_latin_inscriptions"] = base[f"n_all_inscriptions_R{R}"]
        for c in ("land_km2", "rural_pop_min", "rural_pop_max"):
            base[c] = base[f"{c}_R{R}"]
        base = base.drop(columns=[c for c in base if c.endswith(("_R5", "_R10", "_R20"))])
        m = base.join(per[per.radius_km == R].drop(columns="radius_km").set_index("city_idx"))
        cnt = [c for c in m if c.startswith(("n_occ", "n_mentions", "n_distinct", "n_harris", "singleton", "n_find"))]
        m[cnt] = m[cnt].fillna(0).astype(int)
        m["occ_share_of_inscriptions"] = m.n_occ_inscriptions / m.n_all_latin_inscriptions.replace(0, np.nan)
        m["tot_pop_min"] = m.pop_est + m.rural_pop_min
        m["tot_pop_max"] = m.pop_est + m.rural_pop_max
        m["rural_share_min"] = m.rural_pop_min / m.tot_pop_min
        m["rural_share_max"] = m.rural_pop_max / m.tot_pop_max
        for t in (10, 20, 50, 100):
            m[f"eligible_{t}"] = m.n_occ_inscriptions >= t
        out.append(m)
    out = pd.concat(out).rename_axis("city_idx").reset_index()
    out.to_csv(mz.OUT / "data/city_dataset.csv", index=False)
    s = out.groupby("radius_km").agg(
        cities_with_any=("n_occ_inscriptions", lambda x: (x > 0).sum()),
        **{f"cities_ge_{t}": ("n_occ_inscriptions", lambda x, t=t: (x >= t).sum()) for t in (10, 20, 50, 100)},
        inscriptions_assigned=("n_occ_inscriptions", "sum"), mentions=("n_mentions", "sum"),
        urban_share=("n_occ_inscriptions_urban", "sum"))
    s["urban_share"] = s.urban_share / s.inscriptions_assigned
    print(s.to_string())


if __name__ == "__main__":
    main()
