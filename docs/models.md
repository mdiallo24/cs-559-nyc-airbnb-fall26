# Phase 3: Model registry and shared smoke workflow

Phase 2 was confirmed complete using its passed completion record, evidence
hashes, and the existing regression suite. Phase 3 implements all nine planned
model families and checks their prediction/persistence contracts on development
data. It does not tune hyperparameters, run full comparative CV, inspect the
held-out partition, or establish a model ranking.

## Run the common smoke workflow

```bash
python -m airbnb_ml.smoke --config artifacts/runs/phase1-20261122/prepared_config.json
python -m pytest -q
```

Use the configuration from your own successful Phase 1 preparation run. Add a
unique `--run-id` if desired; existing IDs are rejected. The verified local run
is `artifacts/runs/phase3-20261122-v2/`. Its compact evidence is under
[`reports/phase3/`](../reports/phase3/), including
[`verification.json`](../reports/phase3/verification.json).

The default smoke uses saved development fold 0 for validation, with at most
2,048 training rows and 512 validation rows. Sampling uses seed 42 and does not
use prices for selection. Every case receives exactly the same listing IDs and
row order. `--training-rows`, `--validation-rows`, and `--fold` are explicit
recorded controls; each subset must contain at least two rows.

There are **17 cases**: raw and log1p targets for eight model families, plus one
raw-dollar, uncapped median reference. An inherited cap configuration applies
only to non-baseline cases. The default prepared configuration leaves all
training prices uncapped. The workflow opens only the verified development
CSV and structural membership metadata, never `test.csv`.

## Model factory

`models.registry.build_model(config, profile="standard")` returns the same
`PriceRegressor` interface for every family. Each model includes its own fresh
preprocessing and target wrapper. Estimators can be cloned and searched with
parameters named `regressor__model__<parameter>`. Phase 4 will supply search
spaces and execute searches inside the saved folds.

| Family | Estimator / standard initial settings |
| --- | --- |
| `dummy` | Median `DummyRegressor`, raw dollars and no cap |
| `ols` | `LinearRegression`, bounded `n_jobs` |
| `ridge` | `Ridge`, alpha 1, sparse-compatible LSQR solver |
| `lasso` | `Lasso`, alpha 1, cyclic selection, up to 20,000 iterations |
| `polynomial_ridge` | Ridge with the restricted degree-two preprocessing branch |
| `decision_tree` | Seeded tree, minimum leaf size 2 |
| `random_forest` | 200 seeded trees, minimum leaf size 2 |
| `gradient_boosting` | 200 trees, learning rate .05, depth 3, row subsampling .8 |
| `xgboost` | 300 histogram trees on CPU, squared-error objective, learning rate .05, depth 4, row/column subsampling .8, L2 penalty 1 |

These are transparent initial settings, not selected best parameters. The
`smoke` profile reduces ensemble sizes to 32 trees and bounds tree depths for
quick compatibility checks. It is recorded in each case's parameters and must
not be mistaken for the standard profile or a tuned result. One outer workflow
job and `threadpoolctl` bound estimator/native-library parallelism using the
configured positive `n_jobs` (verified with one thread).

Scikit-learn tree estimators retain sparse inputs. XGBoost uses a checked dense
adapter after encoding, with a 128 MiB allocation limit during both fit and
prediction. This preserves genuine numeric and indicator zeros instead of
giving implicit sparse entries missing-value semantics, as described in the
[XGBoost 3.2 FAQ](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html).
The [scikit-learn estimator interface](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
is used with no `eval_set` or early stopping. No held-out observations influence
the number of fitted trees.

## Restricted polynomial features

The polynomial branch expands only the available columns among `latitude`,
`longitude`, and `minimum_nights`. On the location-based sets, three variables
produce nine terms: three degree-one terms, three squares, and three pairwise
interactions. On `basic`, only minimum nights is available, producing two terms.
There is no constant bias term; Ridge supplies the intercept.

Numeric imputation and input scaling fit on training rows before
[`PolynomialFeatures(degree=2)`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html).
The expanded terms are scaled again for comparable regularization. Other
numeric predictors retain their existing branch. Neighborhood indicators and
missing indicators are never polynomial-expanded. Every expanded variable has
a separate binary missing flag, including a constant-zero flag when complete
in training. This avoids empty sparse branches and keeps their layout stable.
Full fitted feature names
and counts are saved for each smoke case.

## Evidence and failure behavior

Every case saves effective configuration, estimator class/parameters, fitted
feature names, fit/predict/repeat timings, dollar MAE/RMSE/R², cap threshold,
validation predictions/residuals, warnings, and its fitted model. Predictions
must be finite, one-dimensional, nonnegative dollars. Repeating a seeded fit
must agree within `rtol=atol=1e-8`; a save/reload must agree within `1e-10`.
Only newly created local models are loaded; legacy model objects are not used.

`smoke_summary.csv` is in fixed family/target order, not ranked by accuracy.
Its scores verify the evaluation plumbing on a small development subset and
are not final generalization estimates. `smoke_membership.csv` records the
shared subset; listing-level predictions and model files remain outside Git.

Failures are recorded and remaining cases still execute. Convergence warnings
make the affected case fail; other warnings are retained with category and
message. `result.json` reports success only if all 17 cases from all nine
families pass; otherwise the CLI exits nonzero. An unexpected workflow failure
leaves `failure.json`. No case is silently dropped. Tests explicitly inject
fit failures and convergence warnings and block attempts to open held-out data.

Phase 4 can now use `build_model(..., profile="standard")`, the Phase 1 prepared
configuration, and `development_cv()` for five-fold searches and focused
ablations. Keep the test-exposure status `previously_evaluated`; do not use the
smoke results as a substitute for the planned development CV comparison.
