**CS 559 — Machine Learning Fundamentals and Applications | Stevens Institute of Technology | Fall 2026**

**Team:**

- Mamadou Diallo
- Anthony Nielsen
- Wenxue Wu

**Professor:** Nikhil Muralidhar

# Predicting New York City Airbnb Prices

**A Comparative Study of Regularized and Tree-Based Regression**

This project investigates how listing characteristics and geographic location
relate to nightly Airbnb prices in New York City. We will compare interpretable
linear and regularized regression models with nonlinear tree-based models to
assess whether added model complexity improves prediction. The study emphasizes
reproducibility, prevention of data leakage, and error analysis across boroughs
and room types.

The goal is to estimate nightly listed prices for comparable properties and
explore how these estimates could inform pricing decisions.

## Results

All nine model families were tuned with 5-fold cross-validation on the
development set. The team then froze one configuration per family
([`configs/frozen-selection.json`](configs/frozen-selection.json)) before the
held-out test set (20%, seed 42) was evaluated exactly once.

| Model | Test MAE ($) | 95% CI | RMSE ($) | R² |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 56.90 | 53.69 to 60.41 | 177.28 | 0.215 |
| Random forest | 57.57 | 54.28 to 61.32 | 184.14 | 0.153 |
| Gradient boosting | 58.34 | 55.01 to 62.10 | 184.65 | 0.148 |
| Decision tree | 59.88 | 56.55 to 63.69 | 186.86 | 0.128 |
| Polynomial Ridge | 60.57 | 57.07 to 64.59 | 188.80 | 0.110 |
| Ridge | 60.76 | 57.26 to 64.75 | 188.78 | 0.110 |
| Lasso | 60.87 | 57.37 to 64.86 | 188.89 | 0.109 |
| OLS | 60.77 | 57.26 to 64.76 | 188.60 | 0.112 |
| Median baseline | 82.73 | 78.69 to 87.25 | 205.10 | -0.051 |

XGBoost had the lowest held-out MAE, 31% below the median-price
baseline. Every model beat the baseline and the tree ensembles had lower error
than the linear models, though the gaps among the top three are small. Intervals
are host-clustered bootstrap intervals (2,000 replicates); paired differences
are in [`reports/phase5/paired_differences.csv`](reports/phase5/paired_differences.csv).
Errors by borough, room type and price band, and the figures, are in
[`reports/phase5/`](reports/phase5/). The test partition had been evaluated
by earlier legacy code; see the [experiment protocol](docs/experiment-protocol.md).

## Dataset

We use the [New York City Airbnb Open Data dataset by D. Gomonov on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data),
which contains **48,895 listings and 16 attributes from 2019**. The downloaded
listings file is stored locally at `data/raw/nyc-airbnb.csv` and is excluded from
Git.

The prediction target is **nightly listed price in U.S. dollars**. Candidate
predictors include borough, neighborhood, latitude, longitude, room type,
minimum nights, review activity, availability, and host listing counts.
Identifier fields (`id`, `host_id`) and free-text fields (`name`, `host_name`)
will be excluded from the initial models.

Data preparation will address missing review information, zero-priced listings,
outliers, and the right-skewed price distribution. Review and availability
features will be evaluated separately because they may be unavailable when
pricing a new listing.

## Planned methodology

- **Preprocessing:** Impute missing values, one-hot encode categorical features,
  and scale features for models that need it. Fit all learned preprocessing and
  feature selection exclusively within training folds.
- **Feature comparisons:** Compare basic listing features with a location-enriched
  set, and examine the contribution of review and availability information.
- **Targets:** Compare raw price with `log1p(price)`, converting predictions back
  to dollars for final evaluation. Select outlier thresholds using training data
  only.
- **Models:** Compare a median-price dummy baseline, ordinary least squares,
  Ridge, Lasso, degree-two polynomial Ridge on selected numerical features,
  decision tree, random forest, scikit-learn's `GradientBoostingRegressor`, and
  XGBoost. PCA followed by Ridge is an optional secondary experiment.
- **Validation:** Use a reproducible 80% development / 20% held-out test split
  with a fixed random seed. Use the same split and comparable five-fold
  cross-validation for all models, with randomized hyperparameter search within
  the development set. Keep the test set separate from model and preprocessing
  choices.

## Planned evaluation

The primary metric is **mean absolute error (MAE)** in dollars, supported by
**root mean squared error (RMSE)** and **R²**. We will report cross-validation
variability, held-out test scores, training cost, and residual plots, including
error summaries by borough and room type.

Coefficient analysis and permutation importance will help interpret predictions
without treating predictive associations as causal relationships. Ablation
studies will compare geographic feature sets and raw versus log-transformed
targets.

## Team responsibilities and deliverables

| Team member | Initial area of responsibility |
| --- | --- |
| Mamadou Diallo | Shared preprocessing pipeline and dummy, OLS, Ridge, Lasso, and polynomial experiments |
| Anthony Nielsen | Dataset auditing, exploratory data analysis, and geographic feature construction |
| Wenxue Wu | Decision tree, random forest, and gradient boosting experiments |

All members will review the evaluation protocol, interpret results, contribute
report sections, and prepare the presentation. The plan is to complete data
preparation, modeling, and tuning during November, then finalize the comparative
analysis, five-page report, and five-minute video before **December 18, 2026**.

## Setup

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.
Copy `.env.example` to `.env` if local configuration is needed. Environment
variables are placeholders; application code must explicitly load and use them.

Dependencies and package configuration live in `pyproject.toml`.
`requirements.txt` installs the local package, development tools, and notebooks.
The editable installation makes `airbnb_ml` importable from scripts and notebooks.
To use the exact dependency constraints verified in Phase 0 (Python 3.11.5,
macOS arm64), install with:

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
```

Dataset contents, generated artifacts, and generated figures are ignored by Git.
New run outputs go under `artifacts/runs/`. Keep credentials in `.env`.

## Development

```bash
python -m pytest
jupyter lab
```

Phase 0 configuration, provenance, and preflight checks are implemented. Run
the preflight from the repository root:

```bash
python -m airbnb_ml.preflight --config configs/default.json
```

It records a fresh run with the validated configuration, source and input
hashes, legacy inventory, package versions, and synthetic CPU checks. Existing
run IDs are never overwritten. Tuning and evaluation are documented in
[docs/tuning.md](docs/tuning.md) and [docs/evaluation.md](docs/evaluation.md).

The [experiment protocol](docs/experiment-protocol.md) documents the audit,
configuration contract, and evaluation limitation: the existing test partition
was previously evaluated. Keep its seed **42** and membership; use development
data for new decisions and describe eventual test results accordingly.
See [Phase 0 evidence](reports/phase0/README.md) for the verified environment
and audit summary. Legacy outputs remain preserved and excluded from new model
selection until their source can be recovered and reproduced.

## AI-assistance declaration

We have used AI-Codex and Claude-Code to help understand some machine-learning concepts, assist in proofreading the codes and rewrite some of our analysis. The submitted implementation was fully reviewed, ran, and validated by our team.
