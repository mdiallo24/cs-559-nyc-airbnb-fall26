"""The only code path that may read the held-out partition, behind a frozen-selection gate."""

import json
from pathlib import Path

import numpy as np

from airbnb_ml.config import project_path
from airbnb_ml.preprocessing.data_audit import DataValidationError, RAW_COLUMNS, read_csv
from airbnb_ml.provenance import sha256


def _read_object(path: Path, label: str) -> dict:
    """Read a JSON file that must hold an object; any other shape is a ValueError naming the file."""
    if not path.is_file():
        raise ValueError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{label} is not readable JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must hold a JSON object")
    return payload


def load_frozen_selection(root: Path) -> dict:
    frozen = _read_object(root / "configs/frozen-selection.json", "configs/frozen-selection.json")
    if frozen.get("team_approved") is not True:
        raise ValueError("Frozen selection is not team-approved")
    if frozen.get("freezable") is not True:
        raise ValueError("Frozen selection is not marked freezable")
    if not isinstance(frozen.get("families"), dict) or not frozen["families"]:
        raise ValueError("Frozen selection has no model families")
    result_path = root / "reports/phase4/result.json"
    if not result_path.is_file():
        raise ValueError("reports/phase4/result.json is missing")
    if sha256(result_path) != frozen.get("phase4_result_sha256"):
        raise ValueError("reports/phase4/result.json does not match the frozen selection")
    result = _read_object(result_path, "reports/phase4/result.json")
    if result.get("status") != "passed":
        raise ValueError("reports/phase4/result.json status is not 'passed'; it is not a passed Phase 4 selection")
    if result.get("stage") != "phase4_selection":
        raise ValueError("reports/phase4/result.json stage is not 'phase4_selection'; it is not a Phase 4 selection")
    outputs = result.get("outputs_sha256")
    if not isinstance(outputs, dict):
        raise ValueError("reports/phase4/result.json outputs_sha256 must be an object")
    selection_path = root / "reports/phase4/selection.json"
    if not selection_path.is_file():
        raise ValueError("reports/phase4/selection.json is missing")
    if sha256(selection_path) != outputs.get("selection.json"):
        raise ValueError("reports/phase4/selection.json does not match the recorded Phase 4 result")
    recorded = _read_object(selection_path, "reports/phase4/selection.json")
    if recorded.get("freezable") is not True:
        raise ValueError("The recorded Phase 4 selection.json is not freezable")
    if result.get("freezable") is not True:
        raise ValueError("The recorded Phase 4 result.json is not freezable")
    if frozen["families"] != recorded.get("families"):
        raise ValueError("Frozen configurations differ from the recorded Phase 4 selection")
    return frozen


def final_evaluation_done(root: Path, output_dir: str) -> list[str]:
    """Runs that produced final-evaluation results, even if they crashed afterwards, plus the committed report.

    Every manifest under ``<root>/artifacts/runs`` (at any depth) and under the configured output directory is
    checked, so a final run written to a different or nested output directory is still found.
    """
    done, seen = [], set()
    for base in dict.fromkeys([root / "artifacts/runs", root / output_dir]):
        for manifest in sorted(base.rglob("manifest.json")):
            run = manifest.parent
            if run.resolve() in seen:
                continue
            seen.add(run.resolve())
            label = run.relative_to(base).as_posix()
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"Unreadable run manifest in {label}: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"Unreadable run manifest in {label}: expected a JSON object")
            if payload.get("stage") == "phase5_final_evaluation" and any(
                    (run / name).exists() for name in ("result.json", "metrics.csv", "predictions.csv")):
                done.append(label)
    if (root / "reports/phase5/result.json").exists():
        done.append("reports/phase5")
    return done


def load_test(root: Path, config):
    manifest_path = project_path(root, config.split_manifest_path)
    manifest = json.loads(manifest_path.read_text())
    completion = json.loads((manifest_path.parents[2] / "result.json").read_text())
    path = manifest_path.parent / "test.csv"
    if completion.get("status") != "passed" or sha256(path) != completion.get("outputs_sha256", {}).get("data/splits/test.csv"):
        raise DataValidationError("Test partition does not match the passed Phase 1 record")
    test = read_csv(path)
    if (set(test.columns) != set(RAW_COLUMNS) or len(test) != manifest["test_rows"] or test.id.duplicated().any()
            or not np.isfinite(test.price).all() or not test.price.gt(0).all()):
        raise DataValidationError("Unexpected test partition contents")
    return test, {str(path.relative_to(root)): sha256(path)}
