"""Python port of the data preparation and bias corrections in Mazzamurro et al. (2026),
roman_ECI/scripts/economic_complexity/economic_complexity.Rmd (conservative version,
`all_but_language_bias_eci_df`). Each function names the Rmd chunk it translates.

Only the random draws cannot be reproduced bit-for-bit: R's rtri() after set.seed(123)
uses R's RNG. Here the same triangular distributions are sampled with numpy.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.ops
from pyproj import Geod

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ECI = HERE.parent / "roman_ECI"
DATA = ECI / "data/economic_complexity"
RES = ECI / "results/economic_complexity"
OUT = HERE.parent
PROVINCES_SHP = REPO / "reference/provinces/provinces.shp"  # same layer as theirs (areas agree <0.7%)
LAEA = "EPSG:3035"
GEOD = Geod(ellps="WGS84")

# Harris categories sorted alphabetically, elite flags exactly as in the Rmd ("status and occupations")
ELITE = [True, False, False, True, False, False, False, False, False, True, True, True, False,
         True, False, False, False, True, True, True]


# ---------------------------------------------------------------- inputs
def load_inscriptions() -> pd.DataFrame:
    return pd.read_parquet(DATA / "LIST_occupsorgs_industry_simple_20231206.parquet")


def occupations_all() -> pd.DataFrame:
    """occupations.csv with Term_full and std_spelling ("standardise occupation spelling")."""
    occ = pd.read_csv(DATA / "occupations.csv", sep=";", encoding="utf-8-sig")
    merge = pd.read_csv(DATA / "occupations_to_merge.csv", sep=";", encoding="utf-8-sig")
    alt = (merge[["Main_term", "To_be_merged"]].dropna()
           .assign(To_be_merged=lambda d: d.To_be_merged.str.split(", "))
           .explode("To_be_merged"))
    alt["To_be_merged"] = alt.To_be_merged.str.strip()
    first = alt.drop_duplicates("To_be_merged").set_index("To_be_merged").Main_term
    occ["Term"] = occ.Term.str.strip()
    occ["Term_full"] = np.where(occ.Term2.notna(), occ.Term + " " + occ.Term2.astype(str), occ.Term)
    occ["std_spelling"] = occ.Term_full.map(first).fillna(occ.Term_full)
    return occ


def standardise(insc: pd.DataFrame, occ: pd.DataFrame) -> pd.Series:
    """occups_std per inscription (list); terms missing from the dictionary become NA
    and are dropped later by table(), as in R."""
    d = occ.drop_duplicates(["Term_full", "std_spelling"]).groupby("Term_full").std_spelling.apply(list)
    return insc.occups.apply(lambda ts: [s for t in ts for s in d.get(t, [None])])


def status_sets(occ: pd.DataFrame, columns) -> list[str]:
    cats = sorted(occ.Harris_Category.dropna().unique())
    elite = dict(zip(cats, ELITE))
    st = occ[["std_spelling", "Harris_Category"]].drop_duplicates()
    st = st[st.std_spelling.isin(columns)]
    return st.std_spelling[st.Harris_Category.map(elite) == False].tolist()  # noqa: E712 (NA -> not non-elite)


def gender_ratio_params() -> tuple[float, float, float]:
    """(min, mode, max) of the male/female ratio in EDH epitaphs."""
    e = pd.read_csv(DATA / "EDH_people_2021.csv", usecols=["type_of_inscription_clean", "gender"],
                    low_memory=False, encoding="latin-1")
    g = e.loc[e.type_of_inscription_clean == "epitaph", "gender"]
    c, na = g.value_counts(), g.isna().sum()
    unc = c["M?"] + c["W?"] + na
    return c["male"] / (c["female"] + unc), c["male"] / c["female"], (c["male"] + unc) / c["female"]


# ---------------------------------------------------------------- geography
def provinces() -> gpd.GeoDataFrame:
    return gpd.read_file(PROVINCES_SHP)[["province", "geometry"]]


def assign_provinces(lon, lat, prov: gpd.GeoDataFrame) -> np.ndarray:
    """inscriptions_to_province_f: inside polygon, else nearest province if < 50 km, and
    any unassigned point whose nearest province is one of the island provinces goes
    there regardless of distance; the rest are dropped (NaN)."""
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    j = gpd.sjoin(pts, prov, how="left", predicate="intersects")
    out = j[~j.index.duplicated()].province.reindex(pts.index).to_numpy(dtype=object)
    un = pd.isna(out)
    if un.any():
        loc = pd.DataFrame({"x": np.asarray(lon)[un], "y": np.asarray(lat)[un]})
        uniq = loc.drop_duplicates().reset_index(drop=True)
        upts = gpd.GeoSeries(gpd.points_from_xy(uniq.x, uniq.y), crs=4326)
        provm = prov.to_crs(LAEA)
        k = provm.sindex.nearest(upts.to_crs(LAEA).values, return_all=False)[1]
        uniq["closest"] = prov.province.values[k]
        # geodesic distance to the nearest point of that province's boundary
        npts = [shapely.ops.nearest_points(prov.geometry.values[i], p)[0]
                for i, p in zip(k, upts.values)]
        _, _, dist = GEOD.inv(uniq.x.values, uniq.y.values,
                              [q.x for q in npts], [q.y for q in npts])
        uniq["dist"] = dist
        m = loc.merge(uniq, on=["x", "y"], how="left")
        islands = m.closest.isin(["Hispania Citerior", "Achaia", "Creta", "Sicilia", "Asia"])
        out[un] = np.where((m.dist < 50_000) | islands, m.closest, None)
    return out


# ---------------------------------------------------------------- tables
def occupation_table(units, occups_std, all_units=()) -> pd.DataFrame:
    """table_of_occupations: units x std occupation counts, zero rows for empty units,
    rows and columns sorted by decreasing sums."""
    long = pd.DataFrame({"u": np.asarray(units), "o": list(occups_std)}).explode("o", ignore_index=True).dropna()
    t = pd.crosstab(long.u, long.o)
    t = t.reindex(t.index.union(pd.Index(all_units)), fill_value=0)
    return sort_table(t)


def sort_table(t: pd.DataFrame) -> pd.DataFrame:
    return t.loc[t.sum(1).sort_values(ascending=False, kind="stable").index,
                 t.sum(0).sort_values(ascending=False, kind="stable").index]


# ---------------------------------------------------------------- bias corrections
def rtri(rng, n, lo, hi, mode):
    return rng.triangular(lo, mode, hi, n)


def status_bias(t, factor, non_elite):
    t = t.astype(float).copy()
    cols = t.columns.intersection(non_elite)
    t[cols] *= factor
    return t


def gender_bias(t, ratio, female):
    t = t.copy()
    cols = t.columns.intersection(female)
    t[cols] *= ratio
    return t


def agricola_correction(t, p, s, rural: pd.DataFrame, other_food, non_food):
    """rural: index unit, columns min/max rural share."""
    t = t.copy()
    f = t[t.columns.intersection(other_food)].sum(1)
    d = t[t.columns.intersection(non_food)].sum(1)
    r = (1 - s) * rural.loc[t.index, "min"] + s * rural.loc[t.index, "max"]
    obs = t["agricola"] if "agricola" in t else 0.0
    t["agricola"] = np.maximum(d * p * r / (1 - p * r) - f, obs)
    return sort_table(t)


def research_correction(t, p, pop: pd.DataFrame):
    """pop: index unit, columns tot_pop_min/tot_pop_max."""
    target = (1 - p) * pop.loc[t.index, "tot_pop_min"] + p * pop.loc[t.index, "tot_pop_max"]
    return sort_table(t.div(np.maximum(t.sum(1), 1), axis=0).mul(target, axis=0))


def correction_sets(occ):
    female = occ.std_spelling[occ.gender == "female"].tolist()
    food = occ.std_spelling[occ.Harris_Category == "Food-Production"]
    other_food = food[food != "agricola"].tolist()
    non_food = occ.std_spelling[~occ.std_spelling.isin(food)].tolist()
    return female, other_food, non_food


def all_but_language_bias_tables(t, occ, rural, pop, status_f, gender_r, status_it=2, gender_it=2,
                                 agricola_it=5, research_it=5):
    """Yields ((s_it, g_it, a_it, r_it), corrected table) in the Rmd's loop order.
    status_f, gender_r: the sampled factors (length >= status_it, gender_it)."""
    t = t[t.sum(1) > 0]
    female, other_food, non_food = correction_sets(occ)
    non_elite = status_sets(occ, t.columns)
    for si in range(status_it):
        ts = sort_table(status_bias(t, status_f[si], non_elite))
        for gi in range(gender_it):
            tg = gender_bias(ts, gender_r[gi], female)
            for ai, s in enumerate(np.linspace(0, 1, agricola_it)):
                ta = agricola_correction(tg, 0.95, s, rural, other_food, non_food)
                for ri, p in enumerate(np.linspace(0, 1, research_it)):
                    yield (si + 1, gi + 1, ai + 1, ri + 1), research_correction(ta, p, pop)
