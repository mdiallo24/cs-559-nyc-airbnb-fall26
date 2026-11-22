"""Validate frozen listing/fold membership without choosing new partitions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, PredefinedSplit, train_test_split

from airbnb_ml.config import ExperimentConfig, project_path
from airbnb_ml.preprocessing.data_audit import (
    DataValidationError, RAW_COLUMNS, integer_values, read_csv,
)
from airbnb_ml.provenance import sha256


def development_cv(development: pd.DataFrame, folds: int = 5) -> PredefinedSplit:
    """Use saved validation-fold labels on this exact development row order."""
    labels = integer_values(development["fold"], "development fold")
    if set(labels) != set(range(folds)):
        raise DataValidationError("Development must contain every configured fold and no other labels")
    return PredefinedSplit(test_fold=labels.to_numpy())


def _same_values(left: pd.Series, right: pd.Series) -> np.ndarray:
    left, right = left.reset_index(drop=True), right.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(left):
        numeric = pd.to_numeric(right, errors="coerce")
        if (right.notna() & numeric.isna()).any():
            return np.zeros(len(left), dtype=bool)
        if pd.api.types.is_integer_dtype(left):
            return left.eq(numeric).to_numpy()
        return np.isclose(left.to_numpy(dtype=float), numeric.to_numpy(dtype=float),
                          rtol=1e-12, atol=1e-12, equal_nan=True)
    return (left.eq(right).fillna(False) | (left.isna() & right.isna())).to_numpy(dtype=bool)


def _validate_partition(frame: pd.DataFrame, eligible: pd.DataFrame, label: str,
                        *, allow_legacy_review_fill: bool) -> dict:
    expected = set(RAW_COLUMNS) | ({"fold"} if label == "development" else set())
    if set(frame.columns) not in (expected, expected | {"has_reviews"}):
        raise DataValidationError(f"{label}: unexpected partition schema")
    frame["id"] = integer_values(frame.id, f"{label} id")
    if frame.id.duplicated().any():
        raise DataValidationError(f"{label}: duplicate listing IDs")
    if not frame.id.is_monotonic_increasing:
        raise DataValidationError(f"{label}: expected ascending listing-ID order")
    if not frame.id.isin(eligible.id).all():
        raise DataValidationError(f"{label}: contains excluded or unknown listing IDs")
    aligned = eligible.set_index("id", drop=False).loc[frame.id].reset_index(drop=True)
    filled = 0
    for column in RAW_COLUMNS:
        same = _same_values(aligned[column], frame[column])
        if column == "reviews_per_month" and allow_legacy_review_fill:
            justified_fill = (aligned[column].isna() & aligned.number_of_reviews.eq(0)
                              & pd.to_numeric(frame[column], errors="coerce").eq(0))
            filled = int((~same & justified_fill).sum())
            same |= justified_fill.to_numpy()
        if not same.all():
            raise DataValidationError(f"{label}: {column} differs from raw eligible data ({int((~same).sum())} rows)")
    if "has_reviews" in frame:
        if not _same_values(aligned.number_of_reviews.gt(0).astype(int), frame.has_reviews).all():
            raise DataValidationError(f"{label}: has_reviews differs from deterministic raw-data flag")
    return {"raw_columns_match": True, "legacy_no_review_zero_fills_verified": filled,
            "has_reviews_verified": "has_reviews" in frame}


def validate_existing_splits(
    root: Path, config: ExperimentConfig, eligible: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Verify hashes, raw values, IDs, sizes, hosts, and seeded fold membership.

    Existing files are never rewritten. The only tolerated legacy feature change
    is missing review activity set to zero for listings with no recorded reviews.
    New schema-v2 snapshots require exact preservation of raw missing values.
    """
    manifest_path = project_path(root, config.split_manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for key, expected in (("seed", config.seed), ("folds", config.cv_folds), ("test_size", config.test_size)):
        if manifest.get(key) != expected:
            raise DataValidationError(f"Split manifest conflicts with configured {key}")
    paths = {name: manifest_path.parent / f"{name}.csv" for name in ("development", "test", "membership")}
    hashes = {name: sha256(path) for name, path in paths.items()}
    if manifest.get("source_sha256") != sha256(project_path(root, config.data_path)):
        raise DataValidationError("Split source hash differs from raw dataset")
    for name, digest in hashes.items():
        if manifest.get(f"{name}_sha256") != digest:
            raise DataValidationError(f"{name} hash does not match split manifest")
    development, test, membership = (read_csv(paths[name]) for name in ("development", "test", "membership"))
    legacy_policy = manifest.get("policy_version") == 1 and "schema_version" not in manifest
    if not legacy_policy and manifest.get("feature_policy") != "raw_missing_preserved":
        raise DataValidationError("Unrecognized saved feature-preparation policy")
    if not legacy_policy and manifest.get("test_set_status") != config.test_set_status:
        raise DataValidationError("Snapshot test-exposure status conflicts with the protocol")
    partition_checks = {
        "development": _validate_partition(development, eligible, "development", allow_legacy_review_fill=legacy_policy),
        "test": _validate_partition(test, eligible, "test", allow_legacy_review_fill=legacy_policy),
    }
    if set(membership.columns) != {"id", "host_id", "fold", "partition"}:
        raise DataValidationError("Unexpected membership schema")
    for name in ("id", "host_id"):
        membership[name] = integer_values(membership[name], f"membership {name}")
    labels = pd.to_numeric(membership.fold, errors="coerce")
    if labels.isna().any() or not np.isfinite(labels).all() or not labels.eq(np.floor(labels)).all():
        raise DataValidationError("Membership fold labels must be finite integers")
    membership["fold"] = labels.astype(int)
    if membership.id.duplicated().any() or not membership.partition.isin({"development", "test"}).all():
        raise DataValidationError("Duplicate IDs or invalid membership partition labels")
    if set(membership.id) != set(eligible.id) or len(membership) != len(eligible):
        raise DataValidationError("Membership does not cover every eligible row exactly once")
    if set(development.id) & set(test.id) or set(development.id) | set(test.id) != set(eligible.id):
        raise DataValidationError("Development/test IDs overlap or do not cover eligible rows")
    if not _same_values(eligible.set_index("id").loc[membership.id, "host_id"], membership.host_id).all():
        raise DataValidationError("Membership host IDs disagree with raw data")
    for name, frame in (("development", development), ("test", test)):
        rows = membership.loc[membership.partition.eq(name)]
        if rows.id.tolist() != frame.id.tolist():
            raise DataValidationError(f"{name}: membership row order/IDs differ from partition file")
        if manifest.get(f"{name}_rows") != len(frame):
            raise DataValidationError(f"{name}: row count differs from manifest")
        expected_folds = frame.fold if name == "development" else pd.Series(-1, index=frame.index)
        if not np.array_equal(rows.fold.to_numpy(), expected_folds.to_numpy()):
            raise DataValidationError(f"{name}: fold labels disagree with membership")
    # Freeze the seeded algorithm on sorted eligible IDs, not incidental CSV order.
    reference = eligible.sort_values("id", kind="stable").reset_index(drop=True)
    dev_ids, test_ids = train_test_split(reference.id.to_numpy(), test_size=config.test_size,
                                         shuffle=True, random_state=config.seed)
    if set(dev_ids) != set(development.id) or set(test_ids) != set(test.id):
        raise DataValidationError("Saved partition IDs do not reproduce from configured seed")
    expected = np.full(len(development), -1, dtype=int)
    for fold, (_, validation) in enumerate(KFold(config.cv_folds, shuffle=True, random_state=config.seed).split(development)):
        expected[validation] = fold
    if not np.array_equal(expected, development.fold.to_numpy()):
        raise DataValidationError("Saved CV fold membership does not reproduce from configured seed")
    development_cv(development, config.cv_folds)
    shared_hosts = len(set(development.host_id) & set(test.host_id))
    if manifest.get("shared_hosts_across_partitions") != shared_hosts:
        raise DataValidationError("Shared-host count differs from manifest")
    checks = {
        "schema_version": 1, "input_hashes": hashes,
        "partition_checks": partition_checks,
        "eligible_rows": len(eligible), "development_rows": len(development), "test_rows": len(test),
        "membership_ids_unique": True, "partitions_disjoint": True, "eligible_coverage_complete": True,
        "membership_hosts_match_raw": True, "partition_membership_order_matches": True,
        "seeded_partition_reproduced": True, "seeded_cv_reproduced": True,
        "seed": config.seed, "test_size": config.test_size, "cv_folds": config.cv_folds,
        "validation_fold_counts": {str(k): int(v) for k, v in development.fold.value_counts().sort_index().items()},
        "shared_hosts_across_partitions": shared_hosts,
        "test_set_status": config.test_set_status,
        "test_data_access": "fixed eligibility, raw-value and membership integrity checks only",
        "test_metrics_read": False, "detailed_eda_performed": False,
    }
    return development, test, membership, checks


def materialize_raw_partitions(eligible: pd.DataFrame, membership: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restore raw features by frozen ID membership, keeping predictor missingness."""
    lookup = eligible.set_index("id", drop=False)
    rows = []
    for partition in ("development", "test"):
        members = membership.loc[membership.partition.eq(partition)]
        frame = lookup.loc[members.id].reset_index(drop=True).copy()
        if partition == "development":
            frame["fold"] = members.fold.to_numpy()
        rows.append(frame)
    return tuple(rows)


def reconstruct_membership(eligible: pd.DataFrame, config: ExperimentConfig, reference: dict) -> pd.DataFrame:
    """Rebuild frozen IDs/folds on a clean checkout; reject any hash mismatch."""
    ordered = eligible.sort_values("id", kind="stable").reset_index(drop=True)
    dev_ids, test_ids = train_test_split(ordered.id.to_numpy(), test_size=config.test_size,
                                        shuffle=True, random_state=config.seed)
    development = ordered.loc[ordered.id.isin(dev_ids), ["id", "host_id"]].copy().reset_index(drop=True)
    test = ordered.loc[ordered.id.isin(test_ids), ["id", "host_id"]].copy().reset_index(drop=True)
    development["fold"] = -1
    for fold, (_, valid) in enumerate(KFold(config.cv_folds, shuffle=True, random_state=config.seed).split(development)):
        development.loc[valid, "fold"] = fold
    development["partition"] = "development"
    test["fold"] = -1
    test["partition"] = "test"
    membership = pd.concat([development, test], ignore_index=True)
    digest = hashlib.sha256(membership.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()
    for key, observed in (("seed", config.seed), ("test_size", config.test_size), ("folds", config.cv_folds),
                          ("eligible_rows", len(eligible)), ("development_rows", len(development)),
                          ("test_rows", len(test)), ("membership_sha256", digest),
                          ("shared_hosts_across_partitions", len(set(development.host_id) & set(test.host_id))),
                          ("test_set_status", config.test_set_status)):
        if reference.get(key) != observed:
            raise DataValidationError(f"Reconstructed membership conflicts with frozen reference {key}")
    return membership
