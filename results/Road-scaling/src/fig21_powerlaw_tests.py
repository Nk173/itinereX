"""Is the Fig 21 tail really a power law? Tests of Clauset, Shalizi & Newman (2009),
SIAM Review 51:661, "Power-law distributions in empirical data".

For each network (segments >= L_MIN_KM, as in fig21_segment_lengths.py):
 1. Fit alpha and x_min (MLE + minimum KS distance).
 2. Goodness of fit: semi-parametric bootstrap (CSN sec. 4.1). Synthetic sets
    draw the body from the data and the tail from the fitted power law; x_min and
    alpha are refitted each time. p = fraction with KS >= observed KS.
    CSN rule: p <= 0.1 rules the power law out.
 3. Alternatives (CSN sec. 5): normalised log-likelihood ratio R (Vuong test)
    against lognormal, exponential, stretched exponential, and power law with
    exponential cut-off, fitted over the same tail. R > 0 favours the power law,
    R < 0 the alternative; the sign means something only if p_LR < 0.1.

Writes data/fig21_powerlaw_tests.csv. Run from this folder:
    python fig21_powerlaw_tests.py [N_BOOT=500]
London (Masucci et al. 2009 extent, OSM) is included if london_osm.py has been run.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import powerlaw

from common import OUT, load_roman
from fig21_segment_lengths import L_MIN_KM

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
ALTS = ["lognormal", "exponential", "stretched_exponential", "truncated_power_law"]
rng = np.random.default_rng(0)


def fit_tail(x: np.ndarray, n_cand: int = 200):
    """CSN fit on sorted x: returns xmin, alpha, KS, n_tail."""
    x = np.sort(x)
    N = len(x)
    cands = np.unique(np.searchsorted(x, np.quantile(x, np.linspace(0.3, 0.97, n_cand))))
    logx = np.log(x)
    tail_logsum = np.cumsum(logx[::-1])[::-1]  # sum of log x[i:]
    best = (np.inf, None, None, None)
    for i in cands:
        n, xmin = N - i, x[i]
        alpha = 1 + n / (tail_logsum[i] - n * np.log(xmin))
        cdf = 1 - (x[i:] / xmin) ** (1 - alpha)
        emp = np.arange(n) / n
        ks = max(np.max(np.abs(emp - cdf)), np.max(np.abs(emp + 1 / n - cdf)))
        if ks < best[0]:
            best = (ks, xmin, alpha, n)
    ks, xmin, alpha, n = best
    return xmin, alpha, ks, n


def bootstrap_p(x, xmin, alpha, ks_obs, n_boot):
    body, N = x[x < xmin], len(x)
    p_tail = np.mean(x >= xmin)
    hits = 0
    for _ in range(n_boot):
        n_t = rng.binomial(N, p_tail)
        tail = xmin * (1 - rng.random(n_t)) ** (-1 / (alpha - 1))
        synth = np.concatenate([rng.choice(body, N - n_t, replace=True), tail])
        hits += fit_tail(synth)[2] >= ks_obs
    return hits / n_boot if n_boot else np.nan


def main():
    _, roman = load_roman()
    modern = pd.read_csv(OUT / "data/grip_empire_edges.csv")
    # (name, lengths, minimum length kept); London (london_osm.py) is not cut at
    # 240 m since its mean street segment is ~100 m; only zero-length artefacts go
    nets = [("Roman", roman.len_km.values, L_MIN_KM), ("Modern", modern.len_km.values, L_MIN_KM)]
    london = OUT / "data/london_osm_edges.csv"
    if london.exists():
        nets.append(("London (OSM)", pd.read_csv(london).len_km.values, 0.001))
    rows = []
    for name, l, lmin in nets:
        l = l[l >= lmin]
        xmin, alpha, ks, n = fit_tail(l)
        p = bootstrap_p(l, xmin, alpha, ks, N_BOOT)
        row = dict(network=name, n=len(l), xmin_km=xmin, n_tail=n, alpha=alpha,
                   alpha_se=(alpha - 1) / np.sqrt(n), ks=ks, p_gof=p, n_boot=N_BOOT)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = powerlaw.Fit(l, xmin=xmin, verbose=False)
            for alt in ALTS:
                R, p_lr = f.distribution_compare("power_law", alt, normalized_ratio=True,
                                                 nested=alt == "truncated_power_law")
                row[f"R_{alt}"], row[f"p_{alt}"] = R, p_lr
            row["cutoff_km"] = 1 / f.truncated_power_law.Lambda
            row["lognormal_mu"], row["lognormal_sigma"] = f.lognormal.mu, f.lognormal.sigma
            # head to head: lognormal vs truncated power law (R > 0 favours lognormal),
            # on the tail and on the whole distribution (l1 >= lmin)
            for scope, fx in (("tail", f), ("full", powerlaw.Fit(l, xmin=lmin, verbose=False))):
                R, p_lr = fx.distribution_compare("lognormal", "truncated_power_law",
                                                  normalized_ratio=True)
                row[f"R_LN_vs_TPL_{scope}"], row[f"p_LN_vs_TPL_{scope}"] = R, p_lr
                row[f"TPL_alpha_{scope}"] = fx.truncated_power_law.alpha
                row[f"TPL_cutoff_km_{scope}"] = 1 / fx.truncated_power_law.Lambda
        rows.append(row)
        print(f"{name}: alpha={alpha:.2f}  xmin={xmin:.1f} km  n_tail={n}  p_gof={p:.3f}")
        for alt in ALTS:
            print(f"   vs {alt:22s} R={row[f'R_{alt}']:+7.2f}  p={row[f'p_{alt}']:.3g}")
        for scope in ("tail", "full"):
            print(f"   lognormal vs trunc. PL ({scope}): R={row[f'R_LN_vs_TPL_{scope}']:+7.2f}"
                  f"  p={row[f'p_LN_vs_TPL_{scope}']:.3g}"
                  f"  [TPL alpha={row[f'TPL_alpha_{scope}']:.2f},"
                  f" cutoff={row[f'TPL_cutoff_km_{scope}']:.3g} km]")
    pd.DataFrame(rows).to_csv(OUT / "data/fig21_powerlaw_tests.csv", index=False)


if __name__ == "__main__":
    main()
