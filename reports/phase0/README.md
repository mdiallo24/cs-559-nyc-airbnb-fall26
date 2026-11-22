# Phase 0 verification evidence

Implementation date: November 22, 2026. See the
[working experiment protocol](../../docs/experiment-protocol.md) for decisions
and limitations. This directory contains compact, version-controlled evidence;
large generated inventories and run outputs remain outside Git.

## Reproduce the checks

From the repository root, with the verified virtual environment activated:

```bash
python -m pip check
python -m pytest -q
python -m airbnb_ml.preflight --config configs/default.json
```

The default command always creates a new run. The recorded verification run is
`artifacts/runs/phase0-20261122/`; repeating that explicit ID must fail to protect
its evidence. Use the default generated ID when checking again.

## Recorded checks

- 23 targeted tests pass for schema validation, path boundaries, split/data
  conflicts, source fingerprints, audit behavior, and overwrite protection.
- `pip check` reports no broken requirements.
- All project/runtime, test, and notebook imports pass.
- Scikit-learn gradient boosting and XGBoost train on synthetic data on CPU
  and produce finite, repeatable predictions with a fixed seed.
- All four legacy input/split hashes match. Legacy results remain excluded
  because the original modeling source is unavailable.
- The test partition has already been evaluated. Human inspection history is
  unknown; no new claim of an untouched test set is made.
- No Airbnb model was fitted and no old test metric values were read in Phase 0.

## Evidence files

- [`legacy_audit.json`](legacy_audit.json): baseline commit and source hashes,
  legacy file counts, run provenance checks, and test-exposure evidence.
- [`environment.json`](environment.json): installed package versions, import,
  dependency, and synthetic CPU checks from the recorded run.
- [`result.json`](result.json): machine-readable preflight completion status.
- [`verification.json`](verification.json): run metadata and hashes linking the
  compact evidence to its complete local inventory/config/source snapshots.

The full inventory hashes every legacy file without opening serialized models
or parsing metric values. Hash agreement establishes integrity, not that old
preprocessing or reported results were correct. Substantive data/split validation
remains Phase 1 work.
