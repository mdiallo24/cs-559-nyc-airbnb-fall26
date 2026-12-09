# Phase 2: Development EDA and shared preprocessing

Phase 1 was confirmed complete using its passed completion record, recorded
configuration/metadata hashes, five data CSV hashes, and regression tests. Its
data and membership remain unchanged. Phase 2 uses the verified development
snapshot; it never opens `test.csv` or fits an Airbnb price model.

## Reproduce

After preparing data with either Phase 1 mode, use that run's configuration:

```bash
python -m airbnb_ml.explore --config artifacts/runs/phase1-20261122/prepared_config.json
python -m pytest -q
```

An optional unique `--run-id` controls the label. Existing run IDs fail. The
verified Phase 2 run is `artifacts/runs/phase2-20261122/`. On a clean checkout,
first run `python -m airbnb_ml.prepare --rebuild-from-raw`, then pass its generated
`prepared_config.json`. The legacy `configs/default.json` is not a prepared
Phase 2 input and is rejected with an explanatory error.

## Development figures and tables

Four figures cover full-range, display-limited, and log1p price histograms;
borough/room-type medians and interquartile ranges; missingness before
preprocessing; and listing coordinates colored by price on a log color scale.
All summaries use the 39,107 development listings. The $500 display limit is
labeled with its omitted count and does not remove rows from any other summary
or modeling input. The geographic plot uses no external map service.

Outputs live in `figures/` and `tables/` inside the new run. Version-controlled
copies of these figures and summary tables are under
[`reports/phase2/`](../reports/phase2/). There is no test EDA, model selection,
model ranking, or accuracy result in this phase.

## Shared feature and preprocessing contract

`features/definitions.py` defines six sets: the five from the roadmap (`basic`,
`location`, `location_reviews`, `location_availability`, and `full`) and `geo`. Every set
omits IDs, free text, the price target, fold/partition labels, and `last_review`.
`ListingFeatures` selects these columns explicitly even if a caller supplies a
complete listing frame. New missing required columns fail instead of silently
changing the feature set. Input frames are copied before transformation.

`build_preprocessor(feature_set, scale_numeric=...)` constructs a cloneable
`Pipeline` containing that selection and a `ColumnTransformer`:

- Missing `reviews_per_month` becomes zero only when recorded review count is
  zero, consistent with the audited dataset. Missing activity with a positive
  or missing review count remains missing. This rule uses no learned statistic.
- Numeric predictors use a training median and missing indicators. All-missing
  training columns are retained with a zero fill and an indicator. Indicators
  are added only for columns missing during fit; a new validation missing value
  still receives the training fill even if no indicator was learned for it.
- Categorical missing values use the fixed `__MISSING__` label. One-hot encoding
  learns categories from training rows and ignores unknown validation categories.
  All category levels are retained (`drop=None`); OLS coefficient interpretation
  must account for the redundant indicator basis in later analysis.
- Linear models receive numeric scaling fitted after numeric imputation; tree
  models receive the same feature definitions without scaling. Category columns
  are not scaled. Transformed feature names are preserved.
- Outputs use sparse storage where beneficial. `to_dense()` checks a default
  128 MiB allocation budget before converting for an estimator that needs dense
  input. Dense conversion is not applied globally to the neighborhood matrix.

The workflow independently fits five folds for every feature set and both
scaling choices: **50 checks**. With the `geo` set added in Phase 4 this is 60
checks; the recorded Phase 2 evidence predates it. It verifies finite, aligned training/validation
matrices, training-only imputation medians, scaler training-row counts, feature
names, sparse storage estimates, and bounded small dense conversions. It saves
`preprocessing_checks.csv`, `preprocessing_summary.json`, and per-fold names.
Fitted diagnostic transformers are discarded; model searches must fit fresh
pipeline clones inside their CV folds.

### Geographic features

The Phase 4 `geo` feature set has the same raw columns as `location` and adds
six outputs from `GeographicFeatures` (`features/geographic.py`), prefixed
`geographic__` after the median imputer (with missing indicators) and, for
linear models, scaling:

- `dist_times_square_km`, `dist_wall_street_km`: haversine distance (Earth
  radius 6371.0088 km) to Times Square (40.7580, -73.9855) and Wall Street
  (40.7069, -74.0113).
- `dist_nearest_subway_km`: haversine distance to the nearest of 496 MTA subway
  stops (BallTree, haversine metric).
- `subway_stations_within_500m`: count of stops within 0.5 km.
- `rot45_u_km`, `rot45_v_km`: east and north offsets from Times Square (local
  equirectangular, km) rotated 45 degrees: `(east + north)/sqrt 2` and
  `(north - east)/sqrt 2`.

The station table is the MTA Subway Stations dataset (data.ny.gov 39hk-dx4f),
stored with a pinned SHA-256 that is verified on every load (see
`features/resources/README.md`). Nothing is learned from listings or prices:
landmarks and stations are constants, so `fit` stores only a tree over the
fixed stations and outputs are identical whichever rows a fold trains on. A
row with a missing coordinate yields all-NaN outputs, which the fold-local
imputer then fills. The 2026 station snapshot describing 2019 listings is a
stated limitation.

The underlying tools are documented in scikit-learn's
[`SimpleImputer`](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)
and [`OneHotEncoder`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
references. Tests cover unseen categories, empty columns, feature exclusion,
unmodified input data, and validation values that would change leaked statistics.

## Targets and Phase 3 handoff

`PriceRegressor` wraps a supplied estimator with
[`TransformedTargetRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html).
It supports raw dollars or `log1p` with inverse `expm1`. Predictions always return
dollars and are floored at zero, so ordinary MAE/RMSE/R² scorers evaluate original
dollar targets. There is no log-bias correction; raw/log alternatives will be
compared empirically under the same scoring policy.

The primary policy leaves training prices uncapped. The optional configured
99th-percentile cap is estimated from the current fit's training target, applied
before the log transform, and never changes the caller's target array or any
validation/test target. CV clones have independent cap thresholds. The median
reference is restricted to raw dollars and no cap.

`build_regression_pipeline(estimator, config)` composes the selected preprocessing
with a caller-supplied model and the target wrapper. It chooses numeric scaling
from the configured family. Nested search parameters use
`regressor__model__<parameter>`; the fitted inner pipeline is
`fitted.estimator_.regressor_`. Tests verify estimator cloning, dollar-scale CV
scores, training-only caps, and save/reload predictions on synthetic fixtures.

Phase 3 now supplies the [nine-family registry and smoke workflow](models.md),
including restricted polynomial expansion and the bounded XGBoost dense adapter.
Search spaces and full searches remain Phase 4 work. Continue using the Phase 1
prepared configuration and `development_cv()` for identical row/fold membership.
Phase 2 does not save globally fitted preprocessing for later CV. The test
partition remains `previously_evaluated` for the later frozen comparison.

Verification: [`reports/phase2/verification.json`](../reports/phase2/verification.json),
[`result.json`](../reports/phase2/result.json), and
[`preprocessing_summary.json`](../reports/phase2/preprocessing_summary.json).
