"""Phase 1: reproduce the provincial ECI of Mazzamurro et al. (2026), conservative version
(provinces with > 1000 geolocated Latin inscriptions, all corrections but language).

Checks, in order:
 (a) ECI function on their stored corrected tables vs their stored ECI (exact test).
 (b) Raw province x occupation table rebuilt from the inscriptions here, vs the raw
     table implied by their stored corrected tables (same provinces, same counts?).
 (c) Full correction chain run here on our raw table, with the status / gender
     factors of each of their 100 draws recovered from their tables (R's RNG cannot
     be replayed in Python), vs their stored ECI.
 (d) Same chain with fresh numpy draws from the same triangular distributions:
     per-province mean ECI vs theirs.

Writes data/provincial_eci_reproduction.csv (per province) and prints a summary.
Run from this folder:  python reproduce_provincial_eci.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import rdata

import mazzamurro as mz
from eci import economic_complexity

warnings.filterwarnings("ignore")


def stored_tables():
    x = rdata.read_rds(mz.RES / "filtered_province_all_but_language_bias_tbs.rds")
    out = {}
    for k, v in x.items():
        a, b = v.dims
        out[str(k)] = pd.DataFrame(v.values, index=v.coords[a].values, columns=v.coords[b].values)
    return out


def key(t):
    return "s_it_{}_g_it_{}_a_it_{}_r_it_{}".format(*t)


def main():
    occ = mz.occupations_all()
    prov = mz.provinces()
    insc = mz.load_inscriptions()
    ref = pd.read_csv(mz.RES / "filtered_province_all_but_language_bias_eci_df.csv", index_col=0)
    ref["key"] = [key(r) for r in ref[["s_it", "g_it", "a_it", "r_it"]].itertuples(index=False)]
    tbs = stored_tables()

    # (a) ECI function
    da = max(np.abs(economic_complexity(t)[0] - ref[ref.key == k].set_index("province").eci
                    .reindex(t.index)).max() for k, t in tbs.items())
    print(f"(a) ECI function on their 100 corrected tables: max |dECI| = {da:.1e}")

    # (b) raw table
    cache = mz.OUT / "data/n_latin_inscriptions_by_province.csv"  # ~20 min to rebuild
    if cache.exists():
        n_latin = pd.read_csv(cache, index_col=0).iloc[:, 0]
    else:
        geo = insc.dropna(subset=["Longitude", "Latitude"])
        geo_prov = mz.assign_provinces(geo.Longitude.values, geo.Latitude.values, prov)
        n_latin = pd.Series(geo_prov).value_counts().rename("n_latin_inscriptions")
        n_latin.to_csv(cache)
    filtered = sorted(n_latin.index[n_latin > 1000])
    w = insc[insc.occups_N > 0].copy()
    w["province"] = mz.assign_provinces(w.Longitude.values, w.Latitude.values, prov)
    w = w.dropna(subset=["province"])
    w["occups_std"] = mz.standardise(w, occ)
    table = mz.occupation_table(w.province, w.occups_std, prov.province)
    ft = table.loc[filtered]
    ft = ft[ft.sum(1) > 0]
    theirs = set(ref.province)
    print(f"(b) provinces with >1000 Latin inscriptions: {len(filtered)} here, {len(theirs)} theirs; "
          f"same set: {set(ft.index) == theirs}")
    print(f"    occupation inscriptions assigned: {len(w):,} of {int((insc.occups_N > 0).sum()):,}; "
          f"mentions in filtered table: {int(ft.values.sum()):,}; occupations: {(ft.sum(0) > 0).sum()}")

    # recover raw table implied by their draw (1,1,1,1) up to row scale, and their factors
    female, other_food, non_food = mz.correction_sets(occ)
    non_elite = mz.status_sets(occ, ft.columns)
    t0 = tbs[key((1, 1, 1, 1))]
    cols = t0.columns.intersection(ft.columns).difference(["agricola"])
    print(f"    occupations: {len(ft.columns)} here, {len(t0.columns)} theirs, "
          f"{len(ft.columns.symmetric_difference(t0.columns))} differ")
    elite_c = [c for c in cols if c not in non_elite and c not in female]
    ne_c = [c for c in cols if c in non_elite and c not in female]
    fem_c = [c for c in cols if c in female]

    def factors(t):
        s = (t[ne_c].sum(1) / t[elite_c].sum(1)) / (ft.loc[t.index, ne_c].sum(1) / ft.loc[t.index, elite_c].sum(1))
        g = (t[fem_c].sum(1) / t[ne_c].sum(1)) / (ft.loc[t.index, fem_c].sum(1) / ft.loc[t.index, ne_c].sum(1))
        return s.median(), g.dropna().median() if fem_c else 1.0

    # compare row-normalised non-agricola cells after undoing the factors
    def undo(t, s, g):
        u = t[cols].copy()
        u[[c for c in cols if c in non_elite]] /= s
        u[fem_c] /= g
        return u.div(u.sum(1), axis=0)
    s11, g11 = factors(t0)
    mine = ft[cols].div(ft[cols].sum(1), axis=0).loc[t0.index]
    db = (undo(t0, s11, g11) - mine).abs().to_numpy().max()
    print(f"    raw shares (their draw 1, factors undone) vs ours: max |d share| = {db:.1e}")

    # (c) chain with their factors
    pop = pd.read_csv(mz.RES / "provinces_population.csv", index_col=0).set_index("province")
    rural = pd.DataFrame({"min": pop.rural_pop_min / pop.tot_pop_min,
                          "max": pop.rural_pop_max / pop.tot_pop_max})
    sf = [factors(tbs[key((s, 1, 1, 1))])[0] for s in (1, 2)]
    gr = [factors(tbs[key((1, g, 1, 1))])[1] / 1 for g in (1, 2)]
    lo, mode, hi = mz.gender_ratio_params()
    print(f"    recovered status factors {np.round(sf, 3)} (triangular 15-22.5-30); "
          f"gender ratios {np.round(gr, 3)} (triangular {lo:.3f}-{mode:.3f}-{hi:.3f})")
    dc, dtab, rows = 0.0, 0.0, []
    for k, t in mz.all_but_language_bias_tables(ft, occ, rural, pop, sf, gr):
        e = economic_complexity(t)[0]
        r = ref[ref.key == key(k)].set_index("province").eci
        dc = max(dc, (e - r.reindex(e.index)).abs().max())
        T = tbs[key(k)]
        dtab = max(dtab, ((t.loc[T.index, T.columns] - T).abs() / T.where(T > 0)).max().max())
        rows.append(e.rename(key(k)))
    print(f"(c) full chain, their draws: max rel |d cell| = {dtab:.1e}, max |dECI| = {dc:.1e}")

    # (d) fresh draws
    rng = np.random.default_rng(123)
    sf2 = mz.rtri(rng, 2, 15, 30, 22.5)
    gr2 = mz.rtri(rng, 1000, lo, hi, mode)
    fresh = pd.concat([economic_complexity(t)[0].rename(key(k)) for k, t in
                       mz.all_but_language_bias_tables(ft, occ, rural, pop, sf2, gr2)], axis=1)
    theirs_mean = ref.groupby("province").eci.mean()
    res = pd.DataFrame({"eci_theirs_mean": theirs_mean,
                        "eci_ours_their_draws_mean": pd.concat(rows, axis=1).mean(1),
                        "eci_ours_fresh_draws_mean": fresh.mean(1),
                        "eci_theirs_sd": ref.groupby("province").eci.std(),
                        "eci_ours_fresh_sd": fresh.std(1),
                        "n_latin_inscriptions": n_latin,
                        "n_occupation_mentions": ft.sum(1)}).loc[sorted(theirs)]
    res = res.sort_values("eci_theirs_mean", ascending=False)
    rho = res.eci_theirs_mean.corr(res.eci_ours_fresh_draws_mean, method="spearman")
    print(f"(d) fresh numpy draws: max |d mean ECI| = "
          f"{(res.eci_theirs_mean - res.eci_ours_fresh_draws_mean).abs().max():.3f}, Spearman = {rho:.4f}")
    (mz.OUT / "data").mkdir(exist_ok=True)
    res.to_csv(mz.OUT / "data/provincial_eci_reproduction.csv")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
