# Phase 0: Starting point and experiment protocol

Established November 22, 2026 from the repository and its local artifacts. This
is the working protocol for subsequent phases; team review can refine it using
development data. No independent teammate sign-off is implied.

## Starting-point audit

The starting commit is `e2e5ff7` (`adding project scaffolding`). Its tracked
Python source consists of nine package `__init__.py` placeholders. There are no
tracked training entry points, experiment configurations, or test source files
at that commit. Local bytecode caches and editable-package metadata refer to an
older implementation that is not present in either available Git commit. Those
caches are not accepted as recovered, reviewable source.

The audit found 8 data files, 1,053 artifact files, and 143 figures. They are
preserved in place. Eight development-run manifests contain seeds, environment
versions, source fingerprints, and references to the split. These metadata can
verify file consistency, but an opaque source fingerprint cannot establish
reproducibility without the source and its hashing procedure. **Legacy fitted
models, predictions, metrics, and plots are excluded from new model selection**
until their source is recovered and their results reproduced. Saved models were
not deserialized, and old metric values were not used to choose new settings.

The raw dataset and saved development/test/membership files match all four
SHA-256 values in `data/splits/manifest.json`. This establishes byte consistency,
not correctness of the old cleaning or fold construction. The subsequently
completed [Phase 1 audit](data-preparation.md) independently verifies eligibility,
ID uniqueness, disjoint membership, folds, and the relationship between raw rows
and saved partitions; legacy model results remain unverified.

## Test exposure and split decision

`artifacts/final_evaluation.json` records a completed final evaluation and links
to the same split manifest. A final comparison file, listing-level predictions,
and diagnostic figures also exist. Its saved selection file matches the
recorded selection hash. This is evidence that evaluation has already occurred;
the history of human inspection or model changes after it is unknown.

Use the explicit status **`previously_evaluated`**. Preserve the saved split and
its seed **42**, 20% test fraction, and five development CV folds. The README's
earlier seed 559 was a proposal, not an implemented split. Changing seeds now
would not undo exposure to the dataset and would unnecessarily discard verified
membership continuity.

All new model/feature/transform/search decisions use development data only.
Do not open legacy test-score tables to guide those decisions. Freeze the new
configurations before the eventual common test comparison. Label that comparison
as evaluation on a **previously evaluated held-out partition**, not an untouched
independent test. Report this limitation in the paper. A stronger independent
generalization claim would require genuinely new external observations, outside
the current core scope. Do not silently reshuffle existing rows to claim one.

The old manifest reports 39,107 development rows, 9,777 test rows, and 2,144
hosts shared across partitions. Phase 1 independently verified these metadata.
A random listing split does not demonstrate unseen-host or future-year
generalization. Identifier columns remain membership/audit fields, never inputs.

## Configuration contract

[`configs/default.json`](../configs/default.json) is the default JSON schema-v1
configuration. `ExperimentConfig.load()` rejects missing, unknown, duplicate,
ill-typed, and unsupported settings. Paths are relative to the repository root;
absolute paths, traversal, and symlink escapes are rejected. Environment
variables and `.env` do not silently override recorded settings.

| Setting | Default / policy |
| --- | --- |
| `seed` | 42, consistent with saved split membership |
| `data_path` | `data/raw/nyc-airbnb.csv` |
| `split_manifest_path` | `data/splits/manifest.json` |
| `output_dir` | `artifacts/runs`; new runs must stay under this directory |
| `feature_set` | `location`; alternatives: `basic`, `location_reviews`, `location_availability`, `full`, `geo` |
| `target_transform` | `raw`; alternative: `log1p`, with `expm1` dollar predictions |
| `outlier_policy` | `none`; alternative: `train_quantile_cap` with `outlier_quantile=0.99` |
| `model` | `ridge`; one of the nine families named in the roadmap |
| `search_iterations` | 20 as the default maximum sampled configurations for a tunable family/target; no search for dummy/OLS |
| `cv_folds`, `test_size` | 5 and 0.2, matching the saved protocol |
| `primary_metric` | `mae_dollars`; RMSE and R² are secondary |
| `prediction_floor` | 0.0; apply `maximum(0, prediction)` after inverse transformation, in both CV and final scoring |
| `n_jobs` | 1 by default; positive bounded parallelism, with no nested all-core searches |
| `test_set_status` | `previously_evaluated`; cannot be relabeled untouched |

The configuration describes a future experiment; preflight does not implement
Airbnb preprocessing, target capping, model tuning, or final evaluation. Later
workflows must honor these settings rather than merely save them. The cap is
estimated from each training fold only and never alters validation/test targets.
The median baseline stays a raw-dollar training median. Use identical membership
and dollar-scale scoring for every family. Pipeline fitting, feature selection,
and stopping decisions stay inside training data.

## Run records and legacy preservation

Run the following from the repository root after activating `.venv`:

```bash
python -m airbnb_ml.preflight --config configs/default.json
```

The default run ID contains a UTC timestamp with microseconds. An explicit
`--run-id` is supported for a reproducible label; an existing ID fails instead
of overwriting. No existing raw/split file, legacy artifact, or figure is
modified. Dataset bytes are hashed without calculating target summaries.

Each new `artifacts/runs/<run-id>/` contains:

- `config.json`: the complete validated configuration.
- `manifest.json`: run ID, UTC timestamp, input/config/source-manifest hashes,
  stage, and explicit test-exposure status.
- `source.json`: Git revision, working-tree status, and per-file hashes of
  current source, tests, configs, protocol docs, and dependency declarations,
  including uncommitted new implementation files. Secrets and datasets are not
  copied. The working source fingerprint distinguishes changes beyond HEAD.
- `legacy_inventory.json`: paths, byte sizes, and SHA-256 values of all legacy
  data/artifacts/figures, excluding new `artifacts/runs` directories.
- `legacy_audit.json`: compact provenance, split-hash checks, and exposure evidence.
- `environment.json`: Python/platform/package versions, import results,
  `pip check`, warnings, and synthetic CPU smoke results.
- `result.json`: passed/failed completion state. Unexpected failures leave
  `failure.json`; the initial manifest alone never implies success.

Future training entry points should call `initialize_run()` before computation
and save training logs/metrics/models into that reserved directory. Source hashes
identify the working files; exact recovery still requires committing or archiving
that source before reported experiments. The old untraceable outputs are not
silently promoted into this new run format.

## Environment and verification

The verified local environment uses CPython 3.11.5 on macOS arm64. Broad bounded
dependencies are declared in `pyproject.toml`, including XGBoost. Exact observed
runtime, development, and notebook versions are captured in
[`requirements-lock.txt`](../requirements-lock.txt). This is a constraints
snapshot for the verified environment, not a universal platform/hash lock or a
promise that every version combination in the declared bounds was tested.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pip check
python -m pytest -q
python -m airbnb_ml.preflight --config configs/default.json
```

On another Python version or platform, dependency resolution may require a
separate verified snapshot. Do not silently change the recorded environment for
a published run. The [XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html)
describes platform wheels, and its [regressor API](https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor)
documents the estimator used for the CPU check.

Preflight imports all declared runtime tools plus pytest, JupyterLab and
IPykernel. It fits scikit-learn gradient boosting and XGBoost on 64 synthetic
rows, using three trees and a fixed seed, then checks finite predictions and
repeatability. This establishes local CPU/library compatibility, not Airbnb
prediction quality. Matplotlib uses a temporary writable cache and the Agg
backend during these checks.

The version-controlled evidence is in [`reports/phase0/`](../reports/phase0/).
The full inventory and source/config snapshots remain under the recorded local
run directory, outside Git. Phase 1 has completed the substantive data/split
audit and saved raw-feature snapshots and exact reconstruction instructions in
the [data preparation contract](data-preparation.md).
