"""Audit data and save raw-feature snapshots using verified existing membership.

Usage: python -m airbnb_ml.prepare --config configs/default.json
"""

import argparse
from dataclasses import replace
from datetime import date
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import pandas as pd

from airbnb_ml.config import ExperimentConfig, project_path
from airbnb_ml.preprocessing.data_audit import DataValidationError, audit_dataset, read_csv
from airbnb_ml.preprocessing.splits import materialize_raw_partitions, reconstruct_membership, validate_existing_splits
from airbnb_ml.provenance import initialize_run, sha256, write_json


def load_source_metadata(path: Path, config: ExperimentConfig) -> dict:
    source = json.loads(path.read_text())
    expected = {"schema_version", "title", "publisher", "source_url", "snapshot_year",
                "local_filename", "original_download_filename", "downloaded_at", "acquisition_note"}
    if (not isinstance(source, dict) or set(source) != expected
            or type(source["schema_version"]) is not int or source["schema_version"] != 1):
        raise DataValidationError("Invalid dataset-source metadata schema")
    for key in ("title", "publisher", "source_url", "acquisition_note"):
        if not isinstance(source[key], str) or not source[key].strip():
            raise DataValidationError(f"Dataset-source {key} must be a nonempty string")
    if source["local_filename"] != Path(config.data_path).name:
        raise DataValidationError("Dataset-source local filename differs from configured data path")
    if type(source["snapshot_year"]) is not int or source["snapshot_year"] != 2019:
        raise DataValidationError("Expected the declared 2019 snapshot")
    original = source["original_download_filename"]
    if original is not None and (not isinstance(original, str) or not original.strip()):
        raise DataValidationError("Original filename must be null or a nonempty string")
    if source["downloaded_at"] is not None:
        if not isinstance(source["downloaded_at"], str):
            raise DataValidationError("Download date must be null or an ISO date string")
        date.fromisoformat(source["downloaded_at"])
    return source


def prepare_dataset(
    root: Path, config: ExperimentConfig, directory: Path, source_path: Path,
    *, rebuild_from_raw: bool = False,
) -> dict:
    """Write only inside a newly reserved run; preserve all existing source data."""
    source = load_source_metadata(source_path, config)
    old_manifest_path = project_path(root, config.split_manifest_path)
    input_paths = [project_path(root, config.data_path), old_manifest_path, source_path]
    if not rebuild_from_raw:
        input_paths += [old_manifest_path.parent / f"{name}.csv" for name in ("development", "test", "membership")]
    before = {str(path.relative_to(root)): sha256(path) for path in input_paths}
    raw = read_csv(project_path(root, config.data_path))
    eligible, excluded, audit = audit_dataset(raw)
    if rebuild_from_raw:
        reference = json.loads(old_manifest_path.read_text())
        membership = reconstruct_membership(eligible, config, reference)
        split_audit = {
            "mode": "reconstructed_from_frozen_reference",
            "membership_sha256_matches_reference": True,
            "shared_hosts_across_partitions": reference["shared_hosts_across_partitions"],
            "test_set_status": config.test_set_status,
        }
    else:
        _, _, membership, split_audit = validate_existing_splits(root, config, eligible)
    development, test = materialize_raw_partitions(eligible, membership)
    source["data_sha256"] = sha256(project_path(root, config.data_path))
    write_json(directory / "source_metadata.json", source)
    write_json(directory / "audit.json", audit)
    write_json(directory / "split_audit.json", split_audit)
    write_json(directory / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
    })
    processed = directory / "data/processed"
    splits = directory / "data/splits"
    processed.mkdir(parents=True, exist_ok=False)
    splits.mkdir(parents=True, exist_ok=False)
    for frame, path in ((eligible, processed / "listings.csv"), (excluded, processed / "excluded_prices.csv"),
                        (development, splits / "development.csv"), (test, splits / "test.csv")):
        frame.to_csv(path, index=False, mode="x", encoding="utf-8", lineterminator="\n")
    with (splits / "membership.csv").open("xb") as stream:
        if rebuild_from_raw:
            stream.write(membership.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        else:
            stream.write((old_manifest_path.parent / "membership.csv").read_bytes())
    write_json(splits / "manifest.json", {
        "schema_version": 2, "feature_policy": "raw_missing_preserved",
        "source_name": Path(config.data_path).name, "source_sha256": source["data_sha256"],
        "seed": config.seed, "test_size": config.test_size, "folds": config.cv_folds,
        "development_rows": len(development), "test_rows": len(test),
        "development_sha256": sha256(splits / "development.csv"),
        "test_sha256": sha256(splits / "test.csv"),
        "membership_sha256": sha256(splits / "membership.csv"),
        "shared_hosts_across_partitions": split_audit["shared_hosts_across_partitions"],
        "test_set_status": config.test_set_status,
        "parent_split_manifest_sha256": sha256(old_manifest_path),
        "source_metadata_sha256": sha256(directory / "source_metadata.json"),
        "eligible_sha256": sha256(processed / "listings.csv"),
        "exclusion_log_sha256": sha256(processed / "excluded_prices.csv"),
        "partition_algorithm": "train_test_split on ascending eligible IDs, shuffle=True",
        "cv_algorithm": "KFold on ascending development IDs, shuffle=True, zero-based validation labels",
        "membership_action": "reconstructed with exact frozen hash" if rebuild_from_raw else "reused exactly; no repartitioning",
    })
    prepared_config = replace(config, split_manifest_path=(splits / "manifest.json").relative_to(root).as_posix())
    write_json(directory / "prepared_config.json", prepared_config.to_dict())
    _, _, restored_membership, roundtrip = validate_existing_splits(root, prepared_config, eligible)
    pd.testing.assert_frame_equal(read_csv(processed / "listings.csv"), eligible,
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    if restored_membership.id.tolist() != membership.id.tolist():
        raise DataValidationError("New membership snapshot does not preserve frozen row order")
    write_json(directory / "snapshot_validation.json", roundtrip)
    if before != {str(path.relative_to(root)): sha256(path) for path in input_paths}:
        raise DataValidationError("Source inputs changed during preparation")
    outputs = {path.relative_to(directory).as_posix(): sha256(path)
               for path in sorted(directory.rglob("*")) if path.is_file()}
    result = {
        "status": "passed", "stage": "phase1_data_audit",
        "eligible_rows": len(eligible), "excluded_rows": len(excluded),
        "development_rows": len(development), "test_rows": len(test),
        "mode": "reconstructed_from_frozen_reference" if rebuild_from_raw else "verified_existing_splits",
        "proposal_counts_match": not audit["proposal_discrepancies"],
        "existing_inputs_unchanged": True, "seeded_membership_verified": True,
        "raw_feature_snapshots_verified": True,
        "test_set_status": config.test_set_status, "test_metrics_read": False,
        "detailed_eda_performed": False, "models_trained": False,
        "source_inputs_sha256": before, "outputs_sha256": outputs,
    }
    write_json(directory / "result.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--source", type=Path, default=Path("configs/dataset-source.json"))
    parser.add_argument("--run-id", help="Unique label; existing runs are never overwritten")
    parser.add_argument("--rebuild-from-raw", action="store_true",
                        help="Reconstruct exact membership from configs/split-reference.json; no legacy split files needed")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        config = ExperimentConfig.load(args.config, root)
        if args.rebuild_from_raw:
            config = replace(config, split_manifest_path="configs/split-reference.json")
        source_path = project_path(root, args.source.as_posix())
        load_source_metadata(source_path, config)
        directory = initialize_run(root, config, args.run_id, stage="phase1_data_audit")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Preparation could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    try:
        result = prepare_dataset(root, config, directory, source_path, rebuild_from_raw=args.rebuild_from_raw)
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1
    print(f"Phase 1 passed: {result['eligible_rows']} eligible, {result['excluded_rows']} excluded; membership preserved.")
    if not result["proposal_counts_match"]:
        print("Dataset differs from proposal counts; see audit.json (observations were not forced).")
    print(f"Prepared configuration: {(directory / 'prepared_config.json').relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
