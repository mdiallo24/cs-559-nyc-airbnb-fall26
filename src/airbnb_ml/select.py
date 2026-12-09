"""Phase 4: verify and merge tuning runs, then record one selected configuration per family."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from airbnb_ml.config import ExperimentConfig, project_path
from airbnb_ml.models.registry import MODEL_ORDER
from airbnb_ml.provenance import initialize_run, sha256, write_json
from airbnb_ml.training.selection import select

MERGED_TABLES = ("tuning_summary.csv", "geography_comparison.csv", "ablation_summary.csv")

# tune.py maps --profile quick to the "smoke" estimator profile and standard to "standard"; records carry the latter.
RECORD_PROFILE = {"standard": "standard", "quick": "smoke"}


def load_tuning_run(source: Path, data_hash: str, split_hash: str, *, rehearsal: bool):
    result = json.loads((source / "result.json").read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    if result.get("status") != "passed" or result.get("stage") != "phase4_tuning":
        raise ValueError(f"{source.name}: not a passed Phase 4 tuning run")
    if not rehearsal and result.get("profile") != "standard":
        raise ValueError(f"{source.name}: quick-profile runs can only be merged with --rehearsal")
    if manifest.get("data_sha256") != data_hash or manifest.get("split_manifest_sha256") != split_hash:
        raise ValueError(f"{source.name}: run used different data or split membership")
    expected = set(result["outputs_sha256"]) | {"result.json"}
    present = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if present != expected:
        raise ValueError(f"{source.name}: files do not match the recorded outputs "
                         f"(unexpected: {sorted(present - expected)}, missing: {sorted(expected - present)})")
    for name, digest in result["outputs_sha256"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"{source.name}: {name} changed after the run completed")
    records = [json.loads(p.read_text()) for p in sorted((source / "tuning").glob("*.json"))]
    for path in sorted((source / "ablation").glob("*.json")):
        records += json.loads(path.read_text())
    if not isinstance(result.get("profile"), str) or result["profile"] not in RECORD_PROFILE:
        raise ValueError(f"{source.name}: unknown profile {result.get('profile')!r} in result.json; "
                         f"allowed: {sorted(RECORD_PROFILE)}")
    expected_profile = RECORD_PROFILE[result["profile"]]
    if any(r.get("profile") != expected_profile for r in records):
        raise ValueError(f"{source.name}: record profiles disagree with result.json profile {result.get('profile')!r}")
    found = {r["model"] for r in records}
    if found != set(result["families"]):
        raise ValueError(f"{source.name}: result.json families {sorted(result['families'])} "
                         f"disagree with the records' families {sorted(found)}")
    return [f for f in result["families"] if f in found], records


def check_families(families, *, require_all: bool):
    if len(families) != len(set(families)):
        raise ValueError("A model family appears in more than one tuning run")
    unexpected = sorted(set(families) - set(MODEL_ORDER))
    if unexpected:
        raise ValueError(f"Unexpected families: {unexpected}")
    if require_all and set(families) != set(MODEL_ORDER):
        raise ValueError(f"Missing families: {sorted(set(MODEL_ORDER) - set(families))}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--runs", nargs="+", required=True, help="Phase 4 tuning run IDs to merge")
    parser.add_argument("--run-id")
    parser.add_argument("--rehearsal", action="store_true", help="Allow partial families and quick runs; never freezable")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        config = ExperimentConfig.load(args.config, root)
        runs = project_path(root, config.output_dir)
        data_hash = sha256(project_path(root, config.data_path))
        split_hash = sha256(project_path(root, config.split_manifest_path))
        families, records = [], []
        for run in args.runs:
            run_families, run_records = load_tuning_run(runs / run, data_hash, split_hash, rehearsal=args.rehearsal)
            families += run_families
            records += run_records
        check_families(families, require_all=not args.rehearsal)
        selection = select(records)
        directory = initialize_run(root, config, args.run_id, stage="phase4_selection")
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Selection could not start: {exc}\n")
    try:
        selection.update(freezable=not args.rehearsal, source_runs=list(args.runs))
        write_json(directory / "selection.json", selection)
        for name in MERGED_TABLES:
            pd.concat([pd.read_csv(runs / run / name) for run in args.runs], ignore_index=True).to_csv(
                directory / name, index=False, mode="x")
        outputs = {p.relative_to(directory).as_posix(): sha256(p) for p in sorted(directory.rglob("*")) if p.is_file()}
        write_json(directory / "result.json", {
            "status": "passed", "stage": "phase4_selection", "freezable": not args.rehearsal,
            "data_sha256": data_hash, "split_manifest_sha256": split_hash,
            "families": [f for f in MODEL_ORDER if f in families], "source_runs": list(args.runs),
            "selected_ranking": [r["model"] for r in selection["ranking"]],
            "test_features_read": False, "test_targets_read": False, "test_metrics_read": False,
            "test_set_status": config.test_set_status, "outputs_sha256": outputs})
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Phase 4 selection failed: {exc}", file=sys.stderr)
        return 1
    print("Selection recorded. Review it with the team before freezing (docs/tuning.md).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
