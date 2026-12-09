"""Run Phase 3's nine-family smoke checks on a shared development subset."""

import argparse
from importlib import metadata
from pathlib import Path
import platform
import sys

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.preprocessing.development import load_development
from airbnb_ml.provenance import initialize_run, sha256, write_json
from airbnb_ml.training.smoke import run_smoke


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Passed Phase 1 prepared_config.json")
    parser.add_argument("--run-id", help="Unique label; existing runs cannot be overwritten")
    parser.add_argument("--training-rows", type=int, default=2048)
    parser.add_argument("--validation-rows", type=int, default=512)
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args(argv)
    if args.training_rows < 2 or args.validation_rows < 2 or args.fold not in range(5):
        parser.error("Require at least two rows per partition and a fold in 0..4")
    root = Path.cwd()
    try:
        config = ExperimentConfig.load(args.config, root)
        development, inputs = load_development(root, config)
        directory = initialize_run(root, config, args.run_id, stage="phase3_model_smoke")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Model smoke could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    try:
        write_json(directory / "development_inputs.json", inputs)
        write_json(directory / "smoke_protocol.json", {
            "seed": config.seed, "validation_fold": args.fold,
            "requested_training_rows": args.training_rows, "requested_validation_rows": args.validation_rows,
            "sampling": "fixed seeded subsamples of saved training/validation fold IDs; no target stratification",
            "profile": "smoke", "purpose": "compatibility verification; not model selection or final accuracy",
            "repeat_tolerance": {"rtol": 1e-8, "atol": 1e-8},
            "reload_tolerance": {"rtol": 1e-10, "atol": 1e-10},
        })
        write_json(directory / "environment.json", {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
        })
        records = run_smoke(development, config, directory, training_rows=args.training_rows,
                            validation_rows=args.validation_rows, fold=args.fold)
        if inputs != {name: sha256(root / name) for name in inputs}:
            raise ValueError("Phase 1 development inputs changed during smoke training")
        outputs = {p.relative_to(directory).as_posix(): sha256(p)
                   for p in sorted(directory.rglob("*")) if p.is_file()}
        passed = sum(item["status"] == "passed" for item in records)
        ok = passed == len(records) == 17 and len({item["model"] for item in records}) == 9
        write_json(directory / "result.json", {
            "status": "passed" if ok else "failed", "stage": "phase3_model_smoke",
            "model_families": 9, "cases": len(records), "passed_cases": passed,
            "warnings": sum(item["warnings"] for item in records),
            "convergence_warnings": sum(item["convergence_warnings"] for item in records),
            "training_rows": records[0]["training_rows"], "validation_rows": records[0]["validation_rows"],
            "profile": "smoke", "hyperparameters_tuned": False, "full_cv_performed": False,
            "test_features_read": False, "test_targets_read": False, "test_metrics_read": False,
            "test_set_status": config.test_set_status, "outputs_sha256": outputs,
        })
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Model smoke failed: {exc}", file=sys.stderr)
        return 1
    print(f"Phase 3 {'passed' if ok else 'failed'}: {passed}/17 cases; see smoke_summary.csv and per-case warnings.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
