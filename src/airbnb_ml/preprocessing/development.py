"""Open verified Phase 1 development data without opening test features/targets."""

import json
from pathlib import Path

import numpy as np

from airbnb_ml.config import project_path
from airbnb_ml.preprocessing.data_audit import DataValidationError, RAW_COLUMNS, read_csv
from airbnb_ml.preprocessing.splits import development_cv
from airbnb_ml.provenance import sha256


def load_development(root: Path, config):
    manifest_path = project_path(root, config.split_manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 2 or manifest.get("feature_policy") != "raw_missing_preserved":
        raise DataValidationError("Phase 2 requires a passed Phase 1 prepared_config.json with raw-feature snapshots")
    if manifest_path.parent.name != "splits" or manifest_path.parent.parent.name != "data":
        raise DataValidationError("Expected a Phase 1 data/splits manifest")
    parent = manifest_path.parents[2]
    completion_path = parent / "result.json"
    completion = json.loads(completion_path.read_text())
    if (completion.get("status") != "passed" or completion.get("stage") != "phase1_data_audit"
            or not completion.get("raw_feature_snapshots_verified") or not completion.get("seeded_membership_verified")):
        raise DataValidationError("Phase 1 has not completed successfully")
    paths = {"data/splits/manifest.json": manifest_path,
             "data/splits/development.csv": manifest_path.parent / "development.csv",
             "data/splits/membership.csv": manifest_path.parent / "membership.csv"}
    for name, path in paths.items():
        if sha256(path) != completion.get("outputs_sha256", {}).get(name):
            raise DataValidationError(f"Phase 1 completion hash mismatch: {name}")
    reference_path = root / "configs/split-reference.json"
    reference = json.loads(reference_path.read_text())
    if any(reference.get(key) != value for key, value in (
        ("seed", config.seed), ("folds", config.cv_folds), ("test_size", config.test_size),
        ("test_set_status", config.test_set_status),
    )):
        raise DataValidationError("Configuration disagrees with the frozen Phase 1 reference")
    for key, value in (("seed", config.seed), ("folds", config.cv_folds), ("test_size", config.test_size),
                       ("test_set_status", config.test_set_status), ("source_sha256", reference["source_sha256"]),
                       ("membership_sha256", reference["membership_sha256"])):
        if manifest.get(key) != value:
            raise DataValidationError(f"Prepared snapshot disagrees with frozen {key}")
    development = read_csv(paths["data/splits/development.csv"])
    membership = read_csv(paths["data/splits/membership.csv"])
    members = membership.loc[membership.partition.eq("development")]
    if set(development.columns) != set(RAW_COLUMNS) | {"fold"}:
        raise DataValidationError("Unexpected development schema")
    if (len(development) != manifest["development_rows"] or development.id.duplicated().any()
            or not development.id.is_monotonic_increasing
            or development.id.tolist() != members.id.tolist()
            or development.host_id.tolist() != members.host_id.tolist()
            or development.fold.tolist() != members.fold.tolist()):
        raise DataValidationError("Development rows/IDs/hosts/folds disagree with frozen membership")
    if not np.isfinite(development.price).all() or not development.price.gt(0).all():
        raise DataValidationError("Development prices violate Phase 1 eligibility")
    development_cv(development, config.cv_folds)
    hashes = {str(path.relative_to(root)): sha256(path)
              for path in [*paths.values(), completion_path, reference_path]}
    return development, hashes
