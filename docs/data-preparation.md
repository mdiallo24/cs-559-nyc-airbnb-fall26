# Phase 1: Audited data and frozen membership

Completed November 22, 2026. Phase 0 verification passed before this work began.
This phase implements fixed eligibility, data-integrity checks, and reproducible
partition/CV membership. Detailed EDA, learned preprocessing, and model fitting
remain later work.

## Reproduce preparation

From the repository root, with `.venv` activated and the raw CSV in place:

```bash
python -m airbnb_ml.prepare --config configs/default.json
```

This mode audits and preserves the existing `data/splits/` reference files. It
rejects inconsistent files rather than repairing or overwriting them. Every run
uses a fresh directory under `artifacts/runs/`; explicit repeated run IDs fail.

On a clean checkout, the ignored legacy split files will be absent. Use:

```bash
python -m airbnb_ml.prepare --config configs/default.json --rebuild-from-raw
```

This mode requires only `data/raw/nyc-airbnb.csv` and the committed configuration
files. It uses [`configs/split-reference.json`](../configs/split-reference.json)
to verify the raw-file hash and reconstruct **exactly the same** membership and
folds. The generated membership CSV must match the frozen SHA-256 digest; a
mismatch fails. It does not select a new split or change the test-exposure status.

The partition algorithm is scikit-learn's
[`train_test_split`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
on eligible IDs sorted in ascending order, with `test_size=0.2`, `shuffle=True`,
and `random_state=42`. Each partition is then sorted by ID. Development folds
are zero-based validation labels from
[`KFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html)
with five folds, shuffling, and seed 42 on that development row order. Saved
membership is development rows followed by test rows; test fold labels are -1.

## Fixed data rules

- Require exactly the 16 declared raw columns; reject empty data, duplicate CSV
  headers, and duplicate listing IDs. Do not silently deduplicate.
- Require positive integer listing/host IDs. Parse numeric predictors explicitly;
  reject nonnumeric/nonfinite values, fractional counts, and negative counts or
  review activity. Missing predictors remain available for later imputation.
- Check fixed broad NYC coordinate bounds (latitude 40-42, longitude -75 to -73),
  availability in 0-365, known borough/room categories, and valid review dates.
  These checks are sanity rules, not inferred neighborhood boundaries.
- Exclude only missing, nonnumeric, nonfinite, or nonpositive target prices.
  Log source record number (one-based data-record position), listing ID,
  original price, and a reason. Record positions are not physical file line
  numbers when a quoted CSV field spans multiple lines.
- Keep every finite positive price, including the upper tail. No target cap,
  scaling, encoding, review imputation, or feature selection is learned here.
- Report proposal-count discrepancies without forcing observed counts to agree.
  Numeric round-trip comparisons allow only small floating-point serialization
  differences; integer-valued raw columns require exact numeric equality.

The source metadata in [`configs/dataset-source.json`](../configs/dataset-source.json)
attributes the 2019 dataset to the Kaggle source identified in the proposal.
The original download filename and date were not recorded with the local copy;
both are explicitly `null`, with an explanation. Neither is inferred from a
filesystem timestamp or invented. The local filename and exact file hash are
recorded independently.

## Verified findings

| Check | Result |
| --- | --- |
| Raw dimensions | 48,895 listings, 16 columns |
| Duplicate listing IDs / exact duplicate rows | 0 / 0 |
| Zero-price exclusions | 11; no other target exclusions |
| Eligible rows | 48,884 |
| Prices above $1,000 | 239, retained |
| Raw missing `last_review` / `reviews_per_month` | 10,052 each |
| Eligible missing `last_review` / `reviews_per_month` | 10,051 each, preserved |
| Development / test | 39,107 / 9,777 |
| Development validation-fold sizes, folds 0-4 | 7,822; 7,822; 7,821; 7,821; 7,821 |
| Hosts shared across development and test | 2,144 |
| Proposal counts, raw/split hashes, seeded partition and folds | All match |

Every raw missing review-activity/date value corresponds to zero recorded
reviews in this snapshot. The legacy processed/split CSVs had already filled
10,051 eligible missing activity values with zero and added a deterministic
`has_reviews` flag. The audit independently verifies those changes (8,012
development zero fills and 2,039 test zero fills), along with every other raw
column, host, listing ID, and fold. This verifies those data transformations;
it does not validate legacy models, metrics, or their missing source code.

The new snapshots restore the original review missingness and omit
`has_reviews`. Phase 2 can implement and justify those decisions inside its
shared preprocessing design. Split IDs, row order, and CV fold assignments stay
identical; changed feature-file hashes reflect restored raw values, not a new
partition.

## Outputs and the handoff to Phase 2

Each new run contains:

- `audit.json`, `source_metadata.json`: schema, missingness, quality/eligibility
  rules, proposal checks, exclusions, and source provenance.
- `split_audit.json`: validation of legacy inputs or frozen-reference rebuild.
- `data/processed/listings.csv`, `data/processed/excluded_prices.csv`: eligible
  raw-feature rows and the reasoned exclusion log.
- `data/splits/development.csv`, `test.csv`, `membership.csv`, `manifest.json`:
  validated raw-feature snapshots, development fold labels, identical membership,
  version-two feature policy, input/output hashes, and exposure status.
- `snapshot_validation.json`: independent validation of the newly written CSVs
  against raw eligible data, IDs, hosts, and seeded partition/fold algorithms.
- `prepared_config.json`: a complete experiment configuration pointing to this
  run's new split manifest. Use this configuration for Phase 2 and later runs.
- `config.json`, `source.json`, `manifest.json`, `environment.json`, `result.json`:
  the run's configuration, source/input provenance, versions, and completion
  state. A failed run has `failure.json`; only `result.json` with `status=passed`
  establishes successful preparation.

The verified existing-data run is `artifacts/runs/phase1-20261122/`; its
`prepared_config.json` is the local handoff. Rebuilding with a generated run ID
produces another valid handoff with the same data CSVs. No existing file under
`data/processed/` or `data/splits/` is overwritten. The default configuration
continues to identify the legacy reference so it remains an auditable starting
point; the generated configuration selects the new raw-feature snapshots.

`development_cv(development)` returns a `PredefinedSplit` over saved fold labels
for the exact row order passed to it. Predictors must exclude `id`, `host_id`,
`fold`, and the target, as well as the free-text fields omitted by the proposal.
Read test features/prices only for fixed integrity checks in this phase; do not
perform test EDA, choose features from it, or use it for tuning or early stopping.
The partition remains **previously evaluated** and includes shared hosts. It
does not support claims of untouched-test, unseen-host, or future-year accuracy.

Compact evidence and verification are in [`reports/phase1/`](../reports/phase1/).
