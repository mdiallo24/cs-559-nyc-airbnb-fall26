"""Data corruption, leakage boundaries, and reproducible snapshot integration."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, train_test_split

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.prepare import load_source_metadata, main
from airbnb_ml.preprocessing.data_audit import DataValidationError, audit_dataset, read_csv
from airbnb_ml.preprocessing.splits import development_cv, reconstruct_membership, validate_existing_splits
from airbnb_ml.provenance import sha256


@pytest.fixture
def raw_frame():
    n = 40
    no_reviews = np.arange(n) % 3 == 0
    return pd.DataFrame({
        "id": np.arange(100, 100 + n), "name": [f"Listing {i}" for i in range(n)],
        "host_id": np.arange(n) % 9 + 1, "host_name": "Host",
        "neighbourhood_group": "Manhattan", "neighbourhood": "Harlem",
        "latitude": 40.8, "longitude": -73.95, "room_type": "Private room",
        "price": np.arange(n, dtype=float) + 70,
        "minimum_nights": 1, "number_of_reviews": np.where(no_reviews, 0, 5),
        "last_review": np.where(no_reviews, None, "2019-06-01"),
        "reviews_per_month": np.where(no_reviews, np.nan, 0.4),
        "calculated_host_listings_count": 2, "availability_365": 100,
    })


@pytest.fixture
def saved_repository(tmp_path, raw_frame):
    root = tmp_path / "project"
    (root / "data/raw").mkdir(parents=True)
    (root / "data/splits").mkdir()
    (root / "configs").mkdir()
    (root / "src").mkdir()
    (root / "src/placeholder.py").write_text('"""Test project."""\n')
    (root / ".gitignore").write_text("data/\nartifacts/\n")
    project = Path(__file__).parents[1]
    for name in ("default.json", "dataset-source.json"):
        (root / "configs" / name).write_bytes((project / "configs" / name).read_bytes())
    raw_frame.loc[len(raw_frame) - 1, "price"] = 0
    # Deliberately unsort input to exercise the declared canonical ordering.
    raw_frame = raw_frame.sample(frac=1, random_state=17).reset_index(drop=True)
    raw_path = root / "data/raw/nyc-airbnb.csv"
    raw_frame.to_csv(raw_path, index=False)
    eligible, _, _ = audit_dataset(read_csv(raw_path))
    dev_ids, test_ids = train_test_split(eligible.id, test_size=0.2, random_state=42)
    development = eligible[eligible.id.isin(dev_ids)].copy().reset_index(drop=True)
    test = eligible[eligible.id.isin(test_ids)].copy().reset_index(drop=True)
    for frame in (development, test):
        frame["has_reviews"] = frame.number_of_reviews.gt(0).astype(float)
        frame["reviews_per_month"] = frame.reviews_per_month.fillna(0)
    development["fold"] = -1
    for fold, (_, valid) in enumerate(KFold(5, shuffle=True, random_state=42).split(development)):
        development.loc[valid, "fold"] = fold
    members_dev = development[["id", "host_id", "fold"]].assign(partition="development")
    members_test = test[["id", "host_id"]].assign(fold=-1, partition="test")
    membership = pd.concat([members_dev, members_test], ignore_index=True)
    manifest = {
        "source_sha256": sha256(raw_path), "seed": 42, "folds": 5, "test_size": 0.2,
        "policy_version": 1, "development_rows": len(development), "test_rows": len(test),
        "shared_hosts_across_partitions": len(set(development.host_id) & set(test.host_id)),
    }
    for name, frame in (("development", development), ("test", test), ("membership", membership)):
        path = root / "data/splits" / f"{name}.csv"
        # Fixed line endings: the frozen membership digest is defined on LF text.
        frame.to_csv(path, index=False, lineterminator=chr(10))
        manifest[f"{name}_sha256"] = sha256(path)
    (root / "data/splits/manifest.json").write_text(json.dumps(manifest))
    reference = {key: manifest[key] for key in (
        "source_sha256", "seed", "folds", "test_size", "development_rows", "test_rows",
        "membership_sha256", "shared_hosts_across_partitions",
    )}
    reference.update(schema_version=1, eligible_rows=len(eligible), test_set_status="previously_evaluated")
    (root / "configs/split-reference.json").write_text(json.dumps(reference))
    for args in (["init", "-q"], ["add", "src", "configs", ".gitignore"],
                 ["-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                  "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    config = ExperimentConfig.load(root / "configs/default.json", root)
    return root, config, eligible


def test_price_exclusions_are_fixed_and_logged(raw_frame):
    frame = raw_frame.copy()
    frame["price"] = frame.price.astype(object)
    invalid = [None, "free", np.inf, -np.inf, 0, -10]
    for index, value in enumerate(invalid):
        frame.loc[index, "price"] = value
    eligible, excluded, audit = audit_dataset(frame)
    assert len(eligible) == len(frame) - len(invalid)
    assert excluded.source_record.tolist() == list(range(1, 7))
    assert excluded.reason.tolist() == ["missing_price", "nonnumeric_price", "nonfinite_price",
                                        "nonfinite_price", "nonpositive_price", "nonpositive_price"]
    assert audit["excluded_rows"] == 6


@pytest.mark.parametrize(("column", "value", "message"), [
    ("id", 101, "Duplicate listing"), ("host_id", None, "host_id"),
    ("number_of_reviews", -1, "number_of_reviews"), ("minimum_nights", 1.5, "minimum_nights"),
    ("minimum_nights", "many", "nonnumeric"),
    ("reviews_per_month", -0.5, "reviews_per_month"), ("latitude", 20.0, "latitude"),
    ("longitude", np.inf, "longitude"), ("availability_365", 366, "availability_365"),
    ("last_review", "2019-02-30", "last_review"), ("room_type", "Hotel room", "room_type"),
])
def test_invalid_data_fails_instead_of_silent_cleaning(raw_frame, column, value, message):
    frame = raw_frame.copy()
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(DataValidationError, match=message):
        audit_dataset(frame)


def test_missingness_and_positive_tail_are_preserved(raw_frame):
    raw_frame.loc[0, "price"] = 10000
    raw_frame.loc[1, "minimum_nights"] = np.nan
    eligible, excluded, audit = audit_dataset(raw_frame)
    assert excluded.empty
    assert eligible.loc[eligible.id.eq(100), "price"].item() == 10000
    assert eligible.reviews_per_month.isna().sum() == raw_frame.reviews_per_month.isna().sum()
    assert eligible.minimum_nights.isna().sum() == 1
    assert "has_reviews" not in eligible
    assert audit["proposal_discrepancies"]  # Different sample sizes are reported, never forced.


def test_schema_and_duplicate_csv_headers_are_rejected(raw_frame, tmp_path):
    with pytest.raises(DataValidationError, match="schema"):
        audit_dataset(raw_frame.drop(columns="host_name"))
    path = tmp_path / "duplicate.csv"
    path.write_text("id,id\n1,2\n")
    with pytest.raises(DataValidationError, match="duplicate CSV header"):
        read_csv(path)


def test_legacy_splits_and_saved_cv_are_verified(saved_repository):
    root, config, eligible = saved_repository
    development, test, membership, audit = validate_existing_splits(root, config, eligible)
    assert audit["seeded_partition_reproduced"] and audit["seeded_cv_reproduced"]
    assert set(development.id).isdisjoint(test.id)
    assert set(membership.id) == set(eligible.id)
    assert audit["partition_checks"]["development"]["legacy_no_review_zero_fills_verified"] > 0
    seen = np.zeros(len(development), dtype=int)
    for train, valid in development_cv(development).split():
        assert not set(train) & set(valid)
        seen[valid] += 1
    assert (seen == 1).all()


@pytest.mark.parametrize("kind", ["file_hash", "raw_price", "membership_id", "host_id"])
def test_tampering_is_detected_even_with_updated_hashes(saved_repository, kind):
    root, config, eligible = saved_repository
    manifest_path = root / config.split_manifest_path
    manifest = json.loads(manifest_path.read_text())
    name = "membership" if kind in {"membership_id", "host_id"} else "development"
    path = manifest_path.parent / f"{name}.csv"
    frame = read_csv(path)
    column = {"file_hash": "price", "raw_price": "price", "membership_id": "id", "host_id": "host_id"}[kind]
    frame.loc[0, column] += 999
    frame.to_csv(path, index=False)
    if kind != "file_hash":
        manifest[f"{name}_sha256"] = sha256(path)
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DataValidationError):
        validate_existing_splits(root, config, eligible)


def test_coordinated_fold_changes_do_not_bypass_seed_check(saved_repository):
    root, config, eligible = saved_repository
    path = root / config.split_manifest_path
    manifest = json.loads(path.read_text())
    for name in ("development", "membership"):
        csv_path = path.parent / f"{name}.csv"
        frame = read_csv(csv_path)
        mask = frame.fold.ge(0)
        frame.loc[mask, "fold"] = (frame.loc[mask, "fold"] + 1) % 5
        frame.to_csv(csv_path, index=False)
        manifest[f"{name}_sha256"] = sha256(csv_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(DataValidationError, match="CV fold membership"):
        validate_existing_splits(root, config, eligible)


def test_config_seed_and_metadata_types_are_checked(saved_repository):
    root, config, eligible = saved_repository
    with pytest.raises(DataValidationError, match="seed"):
        validate_existing_splits(root, replace(config, seed=559), eligible)
    path = root / "configs/dataset-source.json"
    source = json.loads(path.read_text())
    assert load_source_metadata(path, config)["downloaded_at"] is None
    source["downloaded_at"] = 2019
    path.write_text(json.dumps(source))
    with pytest.raises(DataValidationError, match="ISO date"):
        load_source_metadata(path, config)


def test_preparation_roundtrip_preserves_inputs_and_refuses_overwrite(saved_repository, monkeypatch):
    root, config, eligible = saved_repository
    monkeypatch.chdir(root)
    old_files = {p: sha256(p) for p in (root / "data").rglob("*") if p.is_file()}
    assert main(["--run-id", "phase1-test"]) == 0
    directory = root / "artifacts/runs/phase1-test"
    assert json.loads((directory / "manifest.json").read_text())["stage"] == "phase1_data_audit"
    result = json.loads((directory / "result.json").read_text())
    assert result["status"] == "passed" and not result["models_trained"]
    assert not result["test_metrics_read"] and result["test_set_status"] == "previously_evaluated"
    assert old_files == {p: sha256(p) for p in old_files}
    prepared = ExperimentConfig.load(directory / "prepared_config.json", root)
    development, _, _, audit = validate_existing_splits(root, prepared, eligible)
    assert development.reviews_per_month.isna().any()
    assert not audit["partition_checks"]["development"]["has_reviews_verified"]
    before = {p: sha256(p) for p in directory.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as error:
        main(["--run-id", "phase1-test"])
    assert error.value.code == 2
    assert before == {p: sha256(p) for p in before}
    assert main(["--run-id", "phase1-second"]) == 0
    second = root / "artifacts/runs/phase1-second"
    for path in (directory / "data").rglob("*"):
        if path.is_file():
            assert sha256(path) == sha256(second / path.relative_to(directory))
    # A new raw-feature snapshot must not inherit the legacy zero-imputation rule.
    new_manifest_path = root / prepared.split_manifest_path
    new_manifest = json.loads(new_manifest_path.read_text())
    csv_path = new_manifest_path.parent / "development.csv"
    altered = read_csv(csv_path)
    altered["reviews_per_month"] = altered.reviews_per_month.fillna(0)
    altered.to_csv(csv_path, index=False)
    new_manifest["development_sha256"] = sha256(csv_path)
    new_manifest_path.write_text(json.dumps(new_manifest))
    with pytest.raises(DataValidationError, match="reviews_per_month differs"):
        validate_existing_splits(root, prepared, eligible)


def test_rebuild_on_clean_checkout_needs_only_raw_csv(saved_repository, monkeypatch):
    root, _, _ = saved_repository
    monkeypatch.chdir(root)
    expected_membership = (root / "data/splits/membership.csv").read_bytes()
    for path in (root / "data/splits").iterdir():
        path.unlink()  # Remove only disposable fixture files, never real project data.
    assert main(["--rebuild-from-raw", "--run-id", "clean-rebuild"]) == 0
    directory = root / "artifacts/runs/clean-rebuild"
    assert (directory / "data/splits/membership.csv").read_bytes() == expected_membership
    result = json.loads((directory / "result.json").read_text())
    assert result["mode"] == "reconstructed_from_frozen_reference"
    assert result["raw_feature_snapshots_verified"]
    assert not list((root / "data/splits").iterdir())


def test_rebuild_rejects_different_membership_digest(saved_repository):
    root, config, eligible = saved_repository
    reference = json.loads((root / "configs/split-reference.json").read_text())
    reference["membership_sha256"] = "0" * 64
    with pytest.raises(DataValidationError, match="membership_sha256"):
        reconstruct_membership(eligible, config, reference)
