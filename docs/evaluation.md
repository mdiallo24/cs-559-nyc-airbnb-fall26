# Phase 5 evaluation

`airbnb_ml.evaluate` scores the frozen Phase 4 model configurations. It has two modes that share all
analysis code: a rehearsal on a development fold, and the single final evaluation on the held-out test
partition. Always run it from the repository root.

## Commands

Rehearsal (never opens the test partition; repeatable):

```
python -m airbnb_ml.evaluate --config artifacts/runs/<phase1>/prepared_config.json \
    --rehearsal --selection artifacts/runs/<selection run>/selection.json [--quick] [--run-id ID]
```

It fits each family on development folds 1-4 and scores on fold 0. `--quick` uses the small `smoke`
estimators and fewer permutation repeats; use it only to check that the pipeline runs. Stage:
`phase5_rehearsal`. Rehearsal runs never count as the final evaluation.

Final evaluation (once):

```
python -m airbnb_ml.evaluate --config artifacts/runs/<phase1>/prepared_config.json [--run-id ID]
```

It fits each frozen family on all development rows with the `standard` profile and scores on the test
partition. Stage: `phase5_final_evaluation`. `--rehearsal`, `--selection` and `--quick` are rejected
here (exit code 2).

## Freezing the selection

The final run reads only committed evidence, never `artifacts/`. After the team has reviewed the Phase 4
selection (`docs/tuning.md`), freeze it by hand. `<sel>` is the passed, non-rehearsal selection run
(`artifacts/runs/<sel>/`):

1. Copy the selection run's evidence unchanged (byte for byte; do not reformat or re-save the JSON):
   `reports/phase4/selection.json` and `reports/phase4/result.json`.
2. Compute the hash of the copied `result.json`:
   `python -c "import hashlib; print(hashlib.sha256(open('reports/phase4/result.json','rb').read()).hexdigest())"`
3. Create `configs/frozen-selection.json`. The gate below reads exactly these fields; extra fields
   (such as who approved it) are ignored:

   ```json
   {
     "team_approved": true,
     "freezable": true,
     "phase4_result_sha256": "<hash from step 2>",
     "families": { "<copy the whole \"families\" object of reports/phase4/selection.json>": {} }
   }
   ```

   `families` must be identical to the `families` in `reports/phase4/selection.json`. Set
   `team_approved` to `true` only once the team has approved the selection.
4. Commit `reports/phase4/` and the frozen file in one pull request, with the team's approval
   recorded in the pull request. Line-ending conversion would change the hash, so after merging check
   the hash again on a fresh checkout (a mismatch makes the gate refuse the run, which is safe).

## Gate rules for the final run

The final run starts only if all of these hold; otherwise it exits with code 2 before creating a run
directory:

- `configs/frozen-selection.json` is `team_approved` and `freezable`, and has a non-empty `families` map.
- `reports/phase4/result.json` hashes to the frozen file's `phase4_result_sha256`, has status `passed`,
  stage `phase4_selection` and `freezable: true`.
- `reports/phase4/selection.json` exists, hashes to `outputs_sha256["selection.json"]` in that result,
  has `freezable: true`, and its `families` equal the frozen file's. Editing the recorded selection
  after the run is therefore detected.
- Every family entry (frozen or, in a rehearsal, selected) names a known model family and has `feature_set`,
  `target_transform`, `outlier_policy`, `outlier_quantile`, `params` and `mean_mae`; a malformed entry stops the
  run with exit code 2 before any run directory is created or the test partition is read. Each model is also
  built and given its frozen parameters at this point, so an unknown parameter name or transform is refused
  the same way.
- No final evaluation exists yet: no run (every `manifest.json` at any depth under `artifacts/runs`, plus
  the configured output directory if it is elsewhere) with stage `phase5_final_evaluation` that contains
  `result.json`, `metrics.csv` or `predictions.csv`, and no committed `reports/phase5/result.json`. An
  unreadable run manifest stops the run with a clear error.
- The test partition matches the passed Phase 1 record (hash and row count), checked by `load_test`.

### Crashed final runs

A final run writes `metrics.csv` only after every model is fitted and scored. A run that crashed
before that point (only a manifest, `failure.json` or models) produced no results, so it does not
count and may be retried; any such retry must be disclosed in the report. A run that crashed after
writing `metrics.csv` or `predictions.csv` has already produced test-set results, so it counts as
the final evaluation and blocks further runs.

## After the final run

`artifacts/` is git-ignored, so the final run's own directory exists only on the machine that ran it.
The committed `reports/phase5/result.json` is the only thing that stops a second final run from
another clone. Immediately after the single final run succeeds:

1. Copy the run's `result.json` to `reports/phase5/result.json`, and copy the tables and figures intended
   for the report (`metrics.csv`, `paired_differences.csv`, `errors_by_*.csv`, `figures/*.png`, and any
   others you cite) into `reports/phase5/`.
2. Commit and push that directory before doing anything else with the test results.
3. Do not run the final evaluation again, and do not change the frozen selection afterwards. A retry after
   a crash that produced no `metrics.csv` or `predictions.csv` is allowed but must be disclosed.

## Outputs

Both modes write to the run directory: `metrics.csv` (MAE, RMSE, median AE, R2, bootstrap MAE
interval, fit time, cross-validated MAE and the frozen choices), `paired_differences.csv` (bootstrap
MAE differences against the dummy baseline and the CV-selected model), `errors_by_neighbourhood_group.csv`,
`errors_by_room_type.csv`, `errors_by_price_band.csv` (CV-selected model), `importance_<family>.csv`
(CV-selected model and the best linear model), `coefficients_<family>.csv` (linear models),
`predictions.csv`, `models/<family>.joblib`, `figures/*.png` and `result.json` (with SHA-256 hashes of
all outputs). A failure writes `failure.json` instead of `result.json`.

### Which model is analysed in depth

The held-out partition is never used to choose a model. `metrics.csv` lists every family with its
held-out scores, sorted by `cv_mean_mae` (the pre-registered ranking: development cross-validation MAE of
the frozen configuration; ties go to the order in `MODEL_ORDER`). The model analysed in depth (paired
differences, grouped-error tables, permutation importance, figures) is the first row, the family with the
lowest `cv_mean_mae`. The linear model analysed is the linear family with the lowest `cv_mean_mae`.
`result.json` records this as `cv_selected_model`; `lowest_heldout_mae_model` is the family with the lowest
held-out MAE and is descriptive only. The two can differ, and if they do the report says so rather than
switching models. The final line the CLI prints names the CV-selected model and its held-out MAE.

## Interpretation caveats

- Coefficients and permutation importances describe associations in this data, not causes.
- Permutation importance is computed on raw input columns on the scored partition; correlated columns
  share importance, so a low value does not mean a feature is unrelated to price.
- Linear coefficients are on the preprocessed (encoded, scaled) feature space and the transformed target.
- Price-band errors use fixed bands `[0,50)`, `[50,100)`, `[100,200)`, `[200,500)`, `500+` by actual price.
- Bootstrap intervals are host-clustered: each of the 2,000 replicates resamples whole `host_id` groups with
  replacement and keeps every listing of a drawn host, because listings of one host are not independent.
  They apply to `metrics.csv` (MAE interval) and `paired_differences.csv`, and `result.json` records the
  method as `interval_method`. They are wider than listing-level intervals when errors cluster by host.

## Reading the numbers

- The selected configuration's cross-validated MAE (`cv_mean_mae`) is the minimum over many tuned
  candidates evaluated on the same five folds, with no nested cross-validation, so it is optimistically
  biased. The held-out MAE is the performance estimate to report; a gap between the two is expected.
- Paired differences are model minus reference, in dollars of MAE: a negative value means the model has
  the lower error. The reference is the dummy median baseline or the CV-selected model (a row's `reference`
  column); the interval is the host-clustered bootstrap interval of that mean difference.
- The one-hot encoding keeps every category level, so OLS coefficients are not uniquely identified
  (the encoded columns are collinear with the intercept and with each other); read them as
  associations of combinations, and prefer the regularised models' coefficients. Coefficients of models
  fitted on `log1p` price are on the log scale (roughly proportional changes), not in dollars.
- Predictions of `log1p`-target models are back-transformed with `expm1` without a retransformation bias
  correction (so they tend to understate the mean price), and every prediction is floored at $0.

## Limitations

- The test partition was previously evaluated (`test_set_status`: `previously_evaluated`), so the final
  numbers are not a fresh untouched estimate and the report must say so.
- 2,144 hosts appear in both development and test data, and the split and the cross-validation folds are
  both made by listing, not by host. Both the cross-validated MAE and the held-out MAE are therefore
  optimistic for hosts never seen in training; the host-clustered intervals account for dependence in the
  scored sample but not for this train/test host overlap.
- The rehearsal score on development fold 0 is a pipeline check, not an accuracy estimate.
