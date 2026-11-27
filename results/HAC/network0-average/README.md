# network0-average/

Self-contained re-run of the itinereX HAC / travel-time percolation analysis on
the **exact network analysed in the manuscript**

> Pažout A., Brughmans T., de Soto P., Mazzamurro M., Coto-Sarmiento M., Filet C.,
> Herrera Malatesta E., Nielsen M. L., Ølgaard G. E., Vahlstrup P. B.
> *Network Science reveals the structure and lasting impact of the Roman road system.*
> (Sci. Data, resubmission 2025)

Nothing here touches the top-level `src/`, `data/`, `notebooks/` or `maps/`. This
folder is additive.

## Why

The main repo builds its own cleaned network from the raw Itiner-e linework with a
flat 2 km/h travel-time model. To make the HAC / percolation results directly
comparable to (and citable alongside) the manuscript, this folder rebuilds the
graph the way the manuscript does and re-runs the same method on top.

| | main repo (`../src`) | here (`network0-average`) |
|---|---|---|
| Network | own cleaning of raw Itiner-e (8,460 n / 12,849 e / 12 comp) | manuscript's Itiner-e export, endpoint-noded (10,506 n / 14,770 e / 13 comp) |
| Travel time | flat 2 km/h on Mercator planar length | **Tobler's hiking function** on `Avg_Slope`, `LENGTH_GEO` (geodesic) |
| Europe↔Asia | none | Bosporus + Dardanelles ferry links (already in the export) |
| Provinces | `provinces/provinces.shp` | AWMC "Roman Empire AD 200" (+ regiones), from the cloned repo |
| Method | HAC per component → threshold sweep → percolation curve / ARI | *identical* |

## Contents

```
roman-road-networks/      git clone of github.com/MatteoMazzamurro/roman-road-networks (untouched)
src/build_network.py      raw shapefile -> network_paper.pkl / .gpkg
src/hac_percolation.py    HAC + threshold sweep + percolation curve + province ARI/NMI + bootstrap CI
data/                     build + analysis outputs (git-ignored large files)
maps/                     figures
```

## Environment

Runs under the `MIR` conda env (geopandas 1.1.3, networkx 3.4.2, scipy, scikit-learn):

```
/Users/nk821/opt/anaconda3/envs/MIR/bin/python network0-average/src/build_network.py
/Users/nk821/opt/anaconda3/envs/MIR/bin/python network0-average/src/hac_percolation.py
```

`build_network.py` runs in seconds. `hac_percolation.py` takes ~10–15 min (the
all-pairs travel-time distance matrix for the 9,132-node continental component
plus the bootstrap over merge-height thresholds).

## Travel-time model (matches `network-analysis.Rmd`)

```
slope  = Avg_Slope / 100                       # segment mean slope, fraction
pace   = 0.6 * exp(3.5 * |slope + 0.05|)        # seconds per metre (Tobler)
time_s = LENGTH_GEO * pace                      # LENGTH_GEO = geodesic length, m
```

This is Tobler's *pedestrian hiking* function (≈5 km/h on flat ground, slope=0),
not a cart/animal-drawn speed — same choice the manuscript makes, not something
added here. `time_s` is continuous, non-stop travel time: a "24h" threshold means
24 hours of uninterrupted walking, not one calendar day of real travel (which
would include rest, meals, and overnight stops).

## Network reconciliation

| | manuscript | this build |
|---|--:|--:|
| segments (edges) | 14,901 | 14,770 |
| nodes | 10,516 | 10,506 |
| connected components | 13 | 13 |
| giant component | Europe–Asia–Africa | 9,132 nodes, lon [−9.4, 41.6], lat [22.7, 52.2] |

Deltas: 2 zero-length segments dropped; ~129 parallel segments between the same
node pair collapsed to the fastest one (HAC uses shortest-path distance, so this
is lossless for the analysis). Endpoint snapping at 1 cm (EPSG:3395) — this only
deduplicates floating-point-coincident points; it is not a near-miss tolerance.
Real gap-closing already happened upstream, in the manuscript's own export (this
differs from itinereX's own cleaning in `data_cleaning/`, which snaps at 240 m).

## Headline results (average linkage, Tobler travel time)

Average linkage, not single/min linkage — it does not have the
single-linkage-equals-percolation equivalence the rest of this repo relies on
(see `results/HAC/README.md`); treat "percolation" below loosely.

- **Critical threshold** ( $t^* = \arg\min_t\, d\ln n(t)/d\ln t$, the steepest
  local slope of cluster count vs. threshold in log–log space, $t>1$h) ≈ **14 h**.
- **Scaling law** `S_max ∝ t^0.96` (95% CI [0.92, 1.00], R² 0.98) over the 6 h–4000 h
  regime, fitted with equal weight per log-decade — the largest travel-time cluster
  grows ~linearly with the tolerated trip length. (An earlier `t^1.15` was an OLS
  artefact of merge-height density at low t; `plot_combined.py`'s log-grid gives 0.93.)
- **Emergent regions vs. Roman provinces** (Adjusted Rand Index / NMI vs. AWMC AD 200,
  10,430 nodes with a known province):

  | snapshot | clusters | ARI | NMI |
  |---|--:|--:|--:|
  | 24 h | 514 | 0.20 | 0.73 |
  | 2 d  | 154 | 0.52 | 0.80 |
  | 7 d  | 22  | 0.49 | 0.78 |

  Exhaustive search over every merge height peaks sharply at **≈ 77 h ≈ 3.2 days**,
  **ARI 0.70** (bootstrap 95% CI on ARI [0.68, 0.71]; the best-threshold estimate is
  a hard peak — every bootstrap resample selects the same 77 h merge height).
  Peak selected by **NMI instead of ARI** lands on the *same* 77 h threshold —
  **NMI 0.833** (bootstrap 95% CI [0.831, 0.838]) — confirmed not to be
  chance-level drift by checking Adjusted Mutual Information (chance-corrected)
  on the top NMI candidates, which agrees exactly. NMI is the more appropriate
  selection criterion when a province may legitimately contain more than one
  travel-time-coherent sub-region: it does not penalize HAC for cleanly
  splitting a province into several pure sub-clusters the way ARI's
  pair-counting does. See `src/nmi_threshold_search.py` and
  `data/threshold_sweep_ari_nmi.csv`.

  Both ARI and NMI are node-weighted (a 1,000-node province outweighs a
  10-node one 100:1), which hides the opposite failure: several small
  provinces (the four Alpine provinces) sharing one dominant cluster that is
  mostly a larger neighbour's territory. Giving every province one vote
  instead of every node one vote — mean per-province F1 of the province's
  dominant cluster, macro-averaged across all 47 provinces — peaks at
  **0.64 at ≈ 74 h**, bootstrap 95% CI on the threshold **[63, 75.5] h** — the
  same travel-time regime as the ARI/NMI peak, so the two disagreement modes
  (node-weighted vs. province-weighted) select essentially the same
  threshold even though they're sensitive to different failure cases. See
  `src/macro_f1_threshold_search.py` and `data/macro_f1_sweep.csv`.

  A fourth, independent check: Meilă's Variation of Information (VI =
  H(clusters|provinces) + H(provinces|clusters), normalised as NVI = VI /
  log N) is an information distance, not a pair-counting or mutual-
  information-normalised measure, so it doesn't share NMI's derivation.
  NVI bottoms out at **0.13 at ≈ 90 h**, matching the NMI peak at 78 h to
  within ~15% on the threshold axis — see `src/variation_of_information_curve.py`,
  `data/variation_of_information.csv`, `maps/nmi_nvi_combined.png`.

  All four checks above still compare the clustering *to the provinces*.
  A genuinely **province-free** check — does the network's own merge
  structure concentrate activity near this threshold, with no reference to
  administrative boundaries at all? — is implemented in
  `src/intrinsic_merge_entropy.py`. Because HAC only merges as the
  threshold grows, the partition at any t is a strict refinement of the
  partition at t' > t, which collapses the two-sided Variation of
  Information between adjacent thresholds to a single term:
  VI(t, t') = H(partition_t) − H(partition_t'), the drop in Shannon
  entropy of the cluster-size distribution. Each individual merge then has
  an exact, closed-form entropy cost that depends only on the two cluster
  sizes being joined, not on grid resolution or on merge order elsewhere:

  ```
  H(partition) = ln N − S/N,     S = Σ_k n_k ln n_k
  merging (a, b) → (a+b):  dH = [(a+b) ln(a+b) − a ln a − b ln b] / N
  ```

  So all ~10,500 real merge events are read straight off the linkage trees
  with no resampling anywhere. (`src/intrinsic_vi_curve.py` /
  `data/intrinsic_vi.csv` compute the same quantity the slower way, by
  resampling onto a 400-point log-spaced threshold grid; it is kept as a
  cross-check — the two agree to within 0.2% on the entropy destroyed
  between 10 h and 100 h — but the grid version is resolution-dependent
  where the exact one is not.)

  Binning those events into log-spaced bins gives a rate curve `dH/d ln t`
  whose local maxima sit at **16, 27, 41, 71, 138 and 222 h**
  (`N_BINS = 300`). **The heights of those peaks should not be
  over-read.** A sweep from 58 to 700 bins bounds the defensible bin
  count from both sides: at Scott's rule (58 bins) the ~70–92 h feature
  nearest the alignment peak is erased entirely, while above ~450 bins it
  does not sharpen but *fragments* into sub-peaks
  (63.8/73.0/95.6/109.4 h), the signature of over-resolving into
  per-event noise. Freedman-Diaconis (95 bins) sits near the lower bound
  and shows it only as the smallest surviving peak. N_BINS = 300 is a
  reasoned mid-window choice, not a unique correct one. Separately, peak
  *density* grows steadily toward high t (up to ~7.8 nats/log-h near
  700 h) purely mechanically: dH per merge is maximised when two large,
  comparably-sized clusters join, and past ~300 h almost everything has
  already merged, so the few remaining merges are individually huge and
  land in otherwise-empty bins.

  The bin-independent measure is the one to rely on: sum the exact
  per-merge dH of every event inside a fixed interval of real travel time.
  Using equal-ratio windows (the same ratio at every centre, not tuned
  per-candidate), the **province-alignment window holds more total entropy
  than any other window tested, at every window size tested** — at a 1.5×
  half-ratio, **1.21 nats across 97 real merge events** (52–117 h), vs.
  1.04 nats / 33 events at 138 h, 0.97 / 14 at 222 h, and declining
  monotonically out to 0.32 nats / 1 event at 1300 h. It wins on breadth
  (many real merges contributing modest amounts each) rather than on one
  outsized merger — which is the more meaningful signature of a sustained
  structural transition. **Reading**: measured by total information
  destroyed rather than by peak height, the province-alignment regime is
  the most merge-active part of the entire dendrogram, which is not
  something the comparison to the AWMC map could have produced by
  construction. One caveat in the other direction: the ~14 h
  percolation-slope critical point quoted at the top of these results does
  *not* appear as a standout feature of the entropy curve at any bin
  count — it was never bootstrapped the way ARI/NMI/macro-F1 were, and it
  does not survive being re-asked in entropy rather than cluster-count
  terms. See `data/merge_entropy_events.csv`,
  `data/merge_entropy_binned.csv`, `data/merge_entropy_window_totals.csv`,
  `maps/merge_entropy_curve.png`.

  Node- vs. province-weighted matching also disagree on *how good* the fit
  is, not just on which small provinces fail: classifying each province by
  its dominant-cluster recall/precision (strong correspondence / cross-
  provincial merge / internal fragmentation — see Figures below) gives
  18 clean, 11 merged, 18 fragmented provinces (38%/23%/38%, unweighted),
  but weighting by node count the fragmented group alone holds **47%** of
  all 10,430 known-province nodes against 41% clean — fragmentation is not
  confined to a handful of small provinces. Separately, node-weighted
  recall (the fraction of all nodes sitting in their own province's
  dominant cluster, ignoring the clean/merged/fragmented split) is **71%**,
  well above a third and much closer to the ARI/NMI headline, because
  merged-but-intact provinces (the Alps/Narbonensis-type cases) still
  contribute their nodes to that sum even though their province isn't a
  clean 1:1 match.

  Two further robustness notes on that A/B/C split:

  - **The choice between the two candidate thresholds is immaterial to
    it.** The macro-F1 peak (74.11 h) and the ARI/NMI peak (78.2 h) give
    *identical* recall, precision and F1 for all 47 provinces, and hence
    an identical A/B/C classification — the 69-vs-66 difference in cluster
    count between them lies entirely in clusters holding no
    province-labelled nodes. Both sets of artefacts are kept in `data/`
    and `maps/` (suffixed `74.11h` and `78.2h`) precisely to document
    that they coincide.
  - **74 h is also the node-weighted optimum, not just the
    province-weighted one.** Sweeping the A/B/C classification across
    every threshold in the 52–117 h province-alignment window
    (`src/scenario_node_weighted_sweep.py` →
    `data/scenario_node_weighted_sweep.csv`) shows the node-weighted
    share of scenario A peaks at **41.3%**, on a plateau running from
    ~74 h to ~78 h, and nothing in the window beats it. Fragmentation (C)
    does fall further out — down to 27.4% at 114 h — but only by moving
    provinces into B (52.4% there), not into A, so the apparent
    improvement is provinces merging with their neighbours rather than
    being cleanly recovered.
- Interpretation: at a ~3-day travel-time budget the road network's spontaneous
  regions align strongly with the imperial provincial map — a quantitative handle
  on the manuscript's argument that road-system planning operated at the provincial
  level, and the starting point for the resilience / targeted-attack analysis the
  manuscript flags but does not perform.

## Figures

- `maps/hac_percolation_curve.png` – percolation curve + power-law fit
- `maps/hac_percolation_combined.pdf` / `.png` – curve (a) + snapshot maps.
  Regenerate the snapshot set without re-running the whole analysis:
  `python src/plot_combined.py 24 48 77.14 120`   (hours; default = 24 48 77 120)
- `maps/hac_dendrogram_comp{0..7}.png` – per-component dendrograms
- `maps/province_alignment_curve.png` – ARI / NMI / homogeneity / completeness of the
  clusters vs. the AWMC AD 200 provinces **at every travel-time threshold**
  (`src/province_alignment_curve.py`, → `data/province_alignment.csv`).
  ARI rises from ~0, peaks at **0.69 at ~78 h (3.3 d), ~66 clusters**, then falls as
  clusters outgrow province scale. Homogeneity (clusters inside one province) and
  completeness (provinces kept whole) cross near the peak — that crossing is the
  travel-time scale at which cluster granularity ≈ province granularity. The fine
  (regiones separate) and coarse (Italia merged) ARI curves are near-identical.
- `maps/province_alignment_curve_nmi.png` – same figure, NMI instead of ARI
  (`src/province_alignment_curve_nmi.py`, reuses `data/province_alignment.csv`
  rather than re-sweeping). Peak NMI **0.83 at the same ~78 h** as the ARI
  peak — see the "headline results" NMI entry above for why NMI is the more
  appropriate selection criterion here.
- `maps/province_alignment_curve_macrof1.png` – same comparison, but
  province-weighted instead of node-weighted: mean per-province F1 of each
  province's dominant cluster, averaged one-vote-per-province rather than
  one-vote-per-node (`src/macro_f1_threshold_search.py`, →
  `data/macro_f1_sweep.csv`). Peaks at **0.64 at ≈ 74 h**, the same regime as
  the ARI/NMI peak — see the "headline results" entry above.
- `maps/province_cluster_sankey_<t>h_nested.png` – bipartite/alluvial view of
  provinces vs. their dominant cluster at threshold t, restricted to the
  clusters shared by >= 2 provinces (`src/province_cluster_sankey.py`,
  `--full` for every province). Makes the merging itself visible instead of
  collapsing it into one F1 number per province: e.g. Narbonensis and all
  four Alpine provinces converge on the same cluster, as do
  Lugdunensis/Belgica/Germania Superior and three other pairs.
- `maps/province_scenario_scatter_<t>h.png` – each province's dominant-
  cluster recall vs. precision at threshold t, classified into three
  scenarios (`src/province_scenario_classification.py`, →
  `data/province_scenario_<t>h.csv`): **A** strong correspondence
  (recall & precision ≥ 0.7, administrative divisions track transport
  geography), **B** cross-provincial integration (recall ≥ 0.7, precision
  < 0.7 — the province stays whole but its cluster also absorbs
  neighbours), **C** internal fragmentation (recall < 0.7 — the province's
  own nodes split across several clusters). At 74.11 h: 18 A / 11 B / 18 C
  provinces (38%/23%/38%); node-weighted, 41% A / 12% B / 47% C — see the
  "headline results" entry above for the full node-weighted breakdown.
- `maps/nmi_nvi_combined.png` – NMI (maximised) and Normalized Variation of
  Information (minimised) plotted together across the same threshold sweep
  (`src/variation_of_information_curve.py`, →
  `data/variation_of_information.csv`). NVI is a genuinely independent
  derivation (information distance, not pair-counting or MI-normalised) —
  its minimum at ≈ 90 h next to NMI's peak at 78 h is a fourth criterion
  converging on the same travel-time regime as ARI, NMI and macro-F1.
- `maps/merge_entropy_curve.png` – the province-free check, two panels
  sharing one log x-axis across the full ~1–1300 h merge-height range.
  **(top)** the binned rate curve (`N_BINS = 300`, chosen between the
  Freedman-Diaconis floor (95) and the ~450-bin fragmentation ceiling) —
  its peak density visibly keeps growing toward high t, up to a single
  isolated spike of 7.8 nats/log-h at 698 h. Shaded on top of it are the
  equal-ratio comparison windows: the NMI/NVI alignment window (78 h) in
  green, every later binned-curve feature out to 1300 h in grey, each
  drawn at its true boundaries — the green window is annotated directly
  with its bin-independent total (1.21 nats, 97 events, highest of all
  windows checked); the number comparison against each grey window (1.04
  at 138 h, 0.97 at 222 h, declining further out) is in the "headline
  results" entry above, not redrawn here. **(bottom)** NMI/NVI vs.
  provinces for reference. The point of showing both: the growing peaks
  in the top panel are the known density artefact (isolated, late-
  dendrogram merges landing in near-empty bins), while the window
  shading is the actual, bin-independent evidence that the green window
  is where real information-theoretic activity concentrates. See
  `data/merge_entropy_binned.csv`, `data/merge_entropy_window_totals.csv`.

See `hac_run.log` for the full console output.
