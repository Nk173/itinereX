"""Phase 3: city ECI with the bias corrections and RCA / eigenvector method of
Mazzamurro et al. (2026), and tests of whether the numbers mean anything.

For each catchment radius R (5, 10, 20 km) and eligibility threshold T (>= 10, 20, 50,
100 occupation-bearing inscriptions), the eligible cities form one city x occupation
matrix (occupation mentions, standardised spelling). ECI is computed on it as in the
paper, conservative version (all corrections but language):
  status  x2 draws, triangular(15, 22.5, 30) on non-elite occupations
  gender  x2 draws, triangular(EDH epitaph male/female ratio min, mode, max)
  agricola x5 (s = 0..1, p = 0.95), r = the catchment's rural share (build_city_dataset.py)
  research x5 (p = 0..1), rows rescaled to the catchment's total population
= 100 ECI values per city; the reported ECI is their mean, as in the paper.

Tests (B = 200 each):
  bootstrap  resample each city's inscriptions with replacement + random correction draw;
             a city is "reliable" if the 90 % bootstrap interval of its percentile rank
             among the eligible cities spans <= 0.5. (Sign / z-score intervals are not
             used: with Rome included the eigenvector localises on Rome, which takes
             ECI ~ (n-1)/sqrt(n) and leaves every other city near -1/sqrt(n).)
  localisation  participation n_eff = (sum z^2)^2 / sum z^4 of the ECI vector
             (~1 when one city carries the whole eigenvector).
  Every configuration is run with Rome included and excluded.
  equal-n    cap every city at n = T inscriptions (random subsample); Spearman with the full
             ECI. Low values mean ECI ranks are driven by how many inscriptions survive.
  null       shuffle inscriptions among the eligible cities, keeping each city's count;
             Spearman(ECI, log n) under the null vs observed.
  radius     Spearman of ECI between radii over common cities (same T).
  no Rome    ECI recomputed without Rome (36 % of all assigned inscriptions).

Writes data/city_eci_R{R}_T{T}.csv (per city), data/city_eci_summary.csv.
Run from this folder:  python city_eci.py
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import mazzamurro as mz
from eci import economic_complexity

warnings.filterwarnings("ignore")
RADII = (5, 10, 20)
THRESHOLDS = (10, 20, 50, 100)
B = 200
SEED = 123
ROME = "Hanson2016_992"


class Corrector:
    def __init__(self, occ, cities: pd.DataFrame):
        self.occ = occ
        self.female, self.other_food, self.non_food = mz.correction_sets(occ)
        self.rural = pd.DataFrame({"min": cities.rural_share_min, "max": cities.rural_share_max})
        self.pop = cities[["tot_pop_min", "tot_pop_max"]]
        self.g_lo, self.g_mode, self.g_hi = mz.gender_ratio_params()

    def one(self, t, sf, gr, s, p):
        t = mz.status_bias(t, sf, mz.status_sets(self.occ, t.columns))
        t = mz.gender_bias(t, gr, self.female)
        t = mz.agricola_correction(t, 0.95, s, self.rural, self.other_food, self.non_food)
        return mz.research_correction(t, p, self.pop)

    def random(self, t, rng):
        return self.one(t, rng.triangular(15, 22.5, 30), rng.triangular(self.g_lo, self.g_mode, self.g_hi),
                        rng.uniform(), rng.uniform())

    def all_100(self, t, rng):
        sf = rng.triangular(15, 22.5, 30, 2)
        gr = rng.triangular(self.g_lo, self.g_mode, self.g_hi, 2)
        return [tb for _, tb in mz.all_but_language_bias_tables(t, self.occ, self.rural, self.pop, sf, gr)]


def eci_of(t):
    t = t.loc[:, t.sum(0) > 0]
    return economic_complexity(t, pci=False)[0]


def table_from(X, city_of_row, cities, columns):
    M = np.zeros((len(cities), X.shape[1]))
    np.add.at(M, city_of_row, X)
    return pd.DataFrame(M, index=cities, columns=columns)


def run(R, T, data, insc, corr, rng, drop_rome=False):
    elig = data[(data.radius_km == R) & (data.n_occ_inscriptions >= T)].set_index("city_id")
    if drop_rome:
        elig = elig.drop(ROME, errors="ignore")
    if len(elig) < 3:
        return None, None
    a = insc[insc.city_id.isin(elig.index)].reset_index(drop=True)
    long = a[["city_id", "occups_std"]].explode("occups_std").dropna()
    cols = sorted(long.occups_std.unique())
    X = pd.crosstab(long.index, long.occups_std).reindex(index=a.index, columns=cols, fill_value=0).to_numpy(float)
    cities = list(elig.index)
    cpos = pd.Series(range(len(cities)), index=cities)
    row_city = cpos[a.city_id].to_numpy()
    full = table_from(X, row_city, cities, cols)

    eci_draws = pd.concat([eci_of(tb) for tb in corr.all_100(full, rng)], axis=1)
    eci = eci_draws.mean(1)
    n = elig.n_occ_inscriptions.reindex(eci.index)
    rows_by_city = [np.flatnonzero(row_city == i) for i in range(len(cities))]

    boot = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(r, len(r)) for r in rows_by_city])
        boot.append(eci_of(corr.random(table_from(X[idx], row_city[idx], cities, cols), rng)))
    boot = pd.concat(boot, axis=1).reindex(eci.index)
    sign_agree = (np.sign(boot).eq(np.sign(eci), axis=0)).mean(1)
    lo, hi = boot.quantile(0.05, axis=1), boot.quantile(0.95, axis=1)
    pct = eci.rank(pct=True)
    bpct = boot.rank(pct=True)
    plo, phi = bpct.quantile(0.05, axis=1), bpct.quantile(0.95, axis=1)
    boot_rho = [spearmanr(eci, boot[c]).statistic for c in boot]

    eq = []
    for _ in range(B // 4):
        idx = np.concatenate([rng.choice(r, min(T, len(r)), replace=False) for r in rows_by_city])
        e = eci_of(corr.random(table_from(X[idx], row_city[idx], cities, cols), rng))
        eq.append(spearmanr(eci, e.reindex(eci.index)).statistic)

    null = []
    for _ in range(B // 4):
        perm = rng.permutation(row_city)
        e = eci_of(corr.random(table_from(X, perm, cities, cols), rng))
        null.append(spearmanr(e.reindex(eci.index), np.log(n)).statistic)

    no_rome = np.nan
    if ROME in cities and len(cities) > 3:
        keep = [c for c in cities if c != ROME]
        e = pd.concat([eci_of(tb) for tb in corr.all_100(full.loc[keep], rng)[:25]], axis=1).mean(1)
        no_rome = spearmanr(eci.drop(ROME), e.reindex(keep)).statistic

    reliable = (phi - plo) <= 0.5  # 90 % bootstrap interval of percentile rank spans <= half the cities
    out = pd.DataFrame({"city": elig.city, "hanson_province": elig.hanson_province, "lon": elig.lon,
                        "lat": elig.lat, "pop_est": elig.pop_est, "n_occ_inscriptions": n,
                        "n_mentions": elig.n_mentions, "n_distinct_occupations": elig.n_distinct_occupations,
                        "rarefied_richness_10": elig.rarefied_richness_10,
                        "eci": eci, "eci_sd_corrections": eci_draws.std(1),
                        "eci_boot_q05": lo, "eci_boot_q95": hi, "eci_boot_sign_agreement": sign_agree,
                        "eci_pct_rank": pct, "pct_rank_boot_q05": plo, "pct_rank_boot_q95": phi,
                        "reliable": reliable}).sort_values("eci", ascending=False)
    z = eci.to_numpy()
    s = dict(rome="excluded" if drop_rome else "included", radius_km=R, threshold=T,
             n_cities=len(eci), n_occupations=len(cols),
             n_reliable=int(reliable.sum()),
             n_rank_interval_le_033=int(((phi - plo) <= 1 / 3).sum()),
             median_rank_interval=float((phi - plo).median()),
             max_eci=float(z.max()), max_possible_single_outlier=float((len(z) - 1) / np.sqrt(len(z))),
             participation_n_eff=float((z ** 2).sum() ** 2 / (z ** 4).sum()),
             boot_spearman_median=float(np.median(boot_rho)),
             equal_n_spearman_median=float(np.median(eq)),
             rho_eci_logn=float(spearmanr(eci, np.log(n)).statistic),
             rho_eci_logn_null_median=float(np.median(null)),
             rho_eci_logn_null_q95=float(np.quantile(null, 0.95)),
             rho_eci_richness10=float(spearmanr(eci, elig.rarefied_richness_10.reindex(eci.index),
                                                nan_policy="omit").statistic),
             rho_eci_logpop=float(spearmanr(eci, np.log(elig.pop_est.reindex(eci.index))).statistic),
             rho_with_without_rome=no_rome)
    return out, s


def main():
    data = pd.read_csv(mz.OUT / "data/city_dataset.csv")
    occ = mz.occupations_all()
    rng = np.random.default_rng(SEED)
    summaries, ecis = [], {}
    for R in RADII:
        insc = pd.read_parquet(mz.OUT / f"data/city_inscriptions_R{R}.parquet")
        insc["occups_std"] = insc.occups_std.apply(lambda o: [x for x in o if x is not None])
        corr = Corrector(occ, data[data.radius_km == R].set_index("city_id"))
        for drop in (False, True):
            for T in THRESHOLDS:
                out, s = run(R, T, data, insc, corr, rng, drop)
                if out is None:
                    continue
                out.to_csv(mz.OUT / f"data/city_eci_R{R}_T{T}{'_noRome' if drop else ''}.csv")
                ecis[(s["rome"], R, T)] = out.eci
                summaries.append(s)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}, flush=True)
    S = pd.DataFrame(summaries)
    for v in ("included", "excluded"):
        for T in THRESHOLDS:
            for r1, r2 in ((5, 10), (5, 20), (10, 20)):
                if (v, r1, T) in ecis and (v, r2, T) in ecis:
                    e1, e2 = ecis[(v, r1, T)], ecis[(v, r2, T)]
                    common = e1.index.intersection(e2.index)
                    m = (S.rome == v) & (S.threshold == T) & (S.radius_km == r2)
                    S.loc[m, f"rho_vs_R{r1}"] = spearmanr(e1[common], e2[common]).statistic
                    S.loc[m, f"n_common_vs_R{r1}"] = len(common)
        for R in RADII:
            for t1, t2 in ((10, 20), (20, 50)):
                if (v, R, t1) in ecis and (v, R, t2) in ecis:
                    common = ecis[(v, R, t2)].index
                    S.loc[(S.rome == v) & (S.radius_km == R) & (S.threshold == t2), f"rho_vs_T{t1}"] =                         spearmanr(ecis[(v, R, t1)][common], ecis[(v, R, t2)][common]).statistic
    S.to_csv(mz.OUT / "data/city_eci_summary.csv", index=False)
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    main()
