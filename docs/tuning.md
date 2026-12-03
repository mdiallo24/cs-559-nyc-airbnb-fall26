# Phase 4: Hyperparameter tuning and model selection

Phase 4 tunes the nine model families on the saved development folds, runs
information-set and outlier-cap ablations, and records one selected
configuration per family. It reads only the development partition. The test
partition is never opened, and no test score is used to choose anything.

## Reproduce

Use the prepared configuration from your own passed Phase 1 run.

```bash
# Quick profile (about 40 minutes on a 20-core laptop; checks the pipeline, not the final numbers)
python -m airbnb_ml.tune --config artifacts/runs/phase1-local/prepared_config.json --run-id phase4-quick --profile quick --workers 4
python -m airbnb_ml.select --config artifacts/runs/phase1-local/prepared_config.json --runs phase4-quick --run-id phase4-quick-selection --rehearsal

# Standard profile, three batches of families (each family exactly once overall), all with --workers 18
python -m airbnb_ml.tune --config artifacts/runs/phase1-local/prepared_config.json --run-id phase4-linear --families dummy ols ridge lasso polynomial_ridge --workers 18
python -m airbnb_ml.tune --config artifacts/runs/phase1-local/prepared_config.json --run-id phase4-boosting-2 --families gradient_boosting xgboost --workers 18
python -m airbnb_ml.tune --config artifacts/runs/phase1-local/prepared_config.json --run-id phase4-trees --families decision_tree random_forest --workers 18
python -m airbnb_ml.select --config artifacts/runs/phase1-local/prepared_config.json --runs phase4-linear phase4-boosting-2 phase4-trees --run-id phase4-selection
```

Run IDs cannot be reused. A failed run keeps its directory and a
`failure.json`; retry under a new `--run-id`.

`--workers N` runs up to N parallel processes. It parallelises the candidates
of each search and, separately, the six ablation variants of a family (so
ablations use at most 6 processes; `ablate(..., workers=)`). `tune` pins
numerical libraries (BLAS/OpenMP) to one thread per process, in the main
process and in every worker, so that
results do not depend on `--workers`: multi-threaded and single-threaded OLS
differ by about 1e-4 dollars, which would otherwise break the reproduction
check below. The pin is released when `tune` returns. A test runs the CLI with
`--workers 1` and `--workers 2` and requires identical summary tables
(except `fit_seconds`).

### Outputs of `tune`

`artifacts/runs/<run-id>/` contains:

- `tuning/<case_id>.json`: best candidate, fold scores and every candidate tried, per search.
- `ablation/<family>.json`: the six ablation records of a non-dummy family.
- `tuning_summary.csv`, `geography_comparison.csv`, `ablation_summary.csv`.
- `development_inputs.json`: SHA-256 of each development input file, re-checked at the end of the run.
- `result.json` (`stage: "phase4_tuning"`, `profile`, `families`, SHA-256 of every output),
  plus the usual `manifest.json`, `config.json`, `source.json`, `environment.json`.

### Outputs of `select`

`selection.json` (the per-family selected record, `ranking`,
`within_one_se_of_best`, `freezable`, `source_runs`, `team_approved: false`),
the three merged CSVs, and `result.json` (`stage: "phase4_selection"`, including the
`data_sha256` and `split_manifest_sha256` of the dataset and split the selection was made on).

Before merging, `select` verifies every source run and refuses (exit code 2, no
run directory created) unless:

- `result.json` says `status: passed`, `stage: phase4_tuning`, and, without
  `--rehearsal`, `profile: standard`;
- the run used the same dataset and split-manifest hashes as the prepared configuration;
- the files actually present in the run directory are exactly `result.json` plus
  the files in `outputs_sha256` (an added or deleted file is refused), and each
  listed file still matches its SHA-256;
- the set of `model` values in the tuning records equals `result.json`'s
  `families`, and every record's `profile` matches `result.json`'s (`standard`
  for a standard run, `smoke` for a quick run).

## Protocol

- Cases: `dummy` is scored once (`location`, raw target). Every other family is
  tuned on `{location, geo} x {raw, log1p}`, i.e. four searches, with no outlier cap.
- Each search is a seeded random search (`ParameterSampler`, seed from the
  configuration) of `search_iterations` candidates (20 in the standard profile,
  2 in the quick profile), scored by mean 5-fold dollar MAE on the saved
  development folds. Candidates that raise a convergence warning are excluded;
  the first sampled candidate wins ties.
- Ablations, per non-dummy family, use the better of the two tuned `location`
  cases (raw or log1p) and hold its target and tuned parameters fixed. The six
  variants run in up to 6 parallel processes when `--workers > 1`. They refit
  `basic`, `location`, `location_reviews`, `location_availability`, `full`
  without a cap, plus `location` with a 0.99 train-quantile cap. This is an
  approximation: parameters tuned on `location` are reused for the other
  feature sets rather than re-tuned. Deltas are fold-by-fold against the
  uncapped `location` ablation record.
- The uncapped `location` ablation record must reproduce the tuned case's fold
  scores (`rtol=atol=1e-9`); otherwise the run fails.
- Quick profile: 2 candidates per search and small ensembles (32 trees for
  random forest). The search-space parameters override the profile where they
  overlap (for example gradient boosting and XGBoost `n_estimators`), so quick
  runs shrink only some families. Quick runs verify the pipeline only.

### Search spaces

| Family | Parameters sampled |
| --- | --- |
| dummy, ols | none (single candidate) |
| ridge, polynomial_ridge | `alpha` log-uniform 1e-3 to 1e3 |
| lasso | `alpha` log-uniform 1e-4 to 1e1 |
| decision_tree | `max_depth` in {4, 6, 8, 10, 12, 16, 20, None}; `min_samples_leaf` 1 to 100; `max_features` in {None, sqrt, 0.5} |
| random_forest | `max_depth` in {None, 10, 20, 30}; `min_samples_leaf` 1 to 20; `max_features` in {sqrt, 0.33, 0.5, 1.0} |
| gradient_boosting | `n_estimators` 100 to 400; `learning_rate` log-uniform 0.01 to 0.2; `max_depth` 2 to 5; `min_samples_leaf` 1 to 50; `subsample` uniform 0.6 to 1.0 |
| xgboost | `n_estimators` 200 to 1000; `learning_rate` log-uniform 0.01 to 0.2; `max_depth` 3 to 10; `min_child_weight` log-uniform 1 to 20; `subsample` uniform 0.6 to 1.0; `colsample_bytree` uniform 0.5 to 1.0; `reg_lambda` log-uniform 0.01 to 10; `reg_alpha` log-uniform 1e-4 to 1 |

## Selection rule

> Per family: lowest mean 5-fold development MAE among converged, uncapped cases whose
> feature set uses only information available when a listing is created
> (basic, location, geo). Review and availability sets are reported as
> ablations and are not selectable; capped-target cases are likewise reported as an
> ablation and are not selectable. First record wins ties. Test data is not used.

`ranking` orders the selected families by mean MAE. `within_one_se_of_best`
lists families whose mean MAE is within one standard error (`std / sqrt(folds)`)
of the best family. Treat these as statistically indistinguishable and prefer
the simpler or cheaper one when the team decides.

Each family's selected MAE is the minimum over many tuned candidates, all
scored on the same five folds, with no nested cross-validation, so it is
optimistically biased. The held-out MAE from Phase 5 is the performance
estimate to report; a gap between the two is expected. The folds are also
split by listing, not by host, which makes cross-validated MAE optimistic for
hosts not seen in training (see `docs/evaluation.md`).

Only records with `outlier_policy: none` are selectable, so the primary policy
(uncapped training prices) always holds. The capped `location` ablation record
is reported but never selected. Ablation records of the uncapped listing-time
feature sets (`basic`, `location`) are candidates alongside the four tuned cases.

## Geography comparison

`geography_comparison.csv` has one row per non-dummy family and target
transform. `location_mean_mae` and `geo_mean_mae` are the tuned mean MAEs of the
two feature sets. `mean_delta_geo_minus_location` is the mean over folds of
`geo fold MAE - location fold MAE` (negative means the geographic features
help) and `folds_improved` counts folds with a negative delta (out of 5).

### Sanity check of the geographic features (Task 2, development data only)

```
                               count  mean   std    min   25%   50%    75%    max
dist_times_square_km         39107.0  7.11  4.43   0.07  3.82  6.37   9.42  35.90
dist_wall_street_km          39107.0  7.88  4.56   0.02  4.78  6.84  10.10  30.10
dist_nearest_subway_km       39107.0  0.43  0.56   0.00  0.20  0.31   0.47   8.06
subway_stations_within_500m  39107.0  1.82  1.84   0.00  1.00  1.00   2.00  15.00
rot45_u_km                   39107.0 -0.29  5.28 -35.51 -3.38 -1.20   3.21  19.60
rot45_v_km                   39107.0 -4.27  4.90 -27.55 -7.79 -3.74  -0.48   7.33

                     dist_times_square_km  dist_wall_street_km  dist_nearest_subway_km  subway_stations_within_500m  rot45_u_km  rot45_v_km
neighbourhood_group
Bronx                               13.75                19.48                    0.43                          1.0       13.57        1.27
Brooklyn                             8.66                 6.05                    0.33                          1.0       -2.98       -7.65
Manhattan                            3.58                 6.47                    0.27                          2.0        0.31       -0.34
Queens                               8.87                11.28                    0.47                          1.0        4.53       -7.39
Staten Island                       18.38                12.64                    0.97                          0.0      -17.84       -4.07

Correlation with log price:
dist_times_square_km          -0.458
dist_wall_street_km           -0.362
dist_nearest_subway_km        -0.108
subway_stations_within_500m    0.205
rot45_u_km                    -0.100
rot45_v_km                     0.283
```

No NaN values; Manhattan has the smallest median Times Square distance; the
nearest-subway median is under 1 km everywhere and largest in Staten Island.

## Time for the standard run

An earlier estimate of about 3 hours assumed serial ablations and 16 workers,
before thread pinning, so it no longer applies. The real standard run was
executed with `--workers 18` in three batches (measured wall-clock time):

| Batch | Families | Time |
| --- | --- | --- |
| 1 | `dummy ols ridge lasso polynomial_ridge` | about 9 minutes |
| 2 | `gradient_boosting xgboost` | about 21 minutes |
| 3 | `decision_tree random_forest` | to be recorded |

The boosting batch was run under run id `phase4-boosting-2` after an interrupted first attempt (the
interrupted attempt is not merged).

## Batch, merge and freeze procedure

1. Each person runs `tune` for a disjoint set of families with `--profile standard`
   (the default). Nobody tunes a family twice; `select` rejects duplicates.
2. Merging is same-machine only: `select` checks that every source run used the
   same dataset and split-manifest hashes as the prepared configuration, and
   that the run directory holds exactly the recorded output files, none changed
   after the run finished (hash check), and that `result.json` agrees with the
   records (families and profile). The
   split-manifest hash depends on local files, so runs from another machine are
   not mergeable. Teammates who want to check results reproduce the runs.
3. `select` without `--rehearsal` requires all nine families, each exactly once,
   and every source run `passed` with `profile == "standard"`. `--rehearsal`
   allows partial or quick runs and writes `freezable: false`.
4. Review `selection.json` with the team (`ranking`, `within_one_se_of_best`,
   `outlier_policy`, and the geography and ablation tables). Only a selection
   with `freezable: true` can be frozen. `team_approved` stays `false` until
   the team signs off. Freezing is a manual procedure, described in
   `docs/evaluation.md` ("Freezing the selection"); it is not part of these
   two commands.
