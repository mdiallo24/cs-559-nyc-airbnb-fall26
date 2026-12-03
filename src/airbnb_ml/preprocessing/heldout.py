"""The only code path that may read the held-out partition, behind a frozen-selection gate."""

import json
from pathlib import Path

import numpy as np

from airbnb_ml.config import project_path
from airbnb_ml.preprocessing.data_audit import DataValidationError, RAW_COLUMNS, read_csv
from airbnb_ml.provenance import sha256


def load_frozen_selection(root: Path) -> dict:
    frozen = json.loads((root / "configs/frozen-selection.json").read_text())
    if frozen.get("team_approved") is not True or frozen.get("freezable") is not True:
        raise ValueError("Frozen selection is not a team-approved, freezable Phase 4 selection")
    result_path = root / "reports/phase4/result.json"
    if sha256(result_path) != frozen.get("phase4_result_sha256"):
        raise ValueError("reports/phase4/result.json does not match the frozen selection")
    result = json.loads(result_path.read_text())
    if result.get("status") != "passed" or result.get("stage") != "phase4_selection":
        raise ValueError("reports/phase4 does not hold a passed Phase 4 selection")
    recorded = json.loads((root / "reports/phase4/selection.json").read_text())
    if frozen.get("families") != recorded.get("families"):
        raise ValueError("Frozen configurations differ from the recorded Phase 4 selection")
    return frozen


def final_evaluation_done(root: Path, output_dir: str) -> list[str]:
    done = [m.parent.name for m in sorted((root / output_dir).glob("*/manifest.json"))
            if json.loads(m.read_text()).get("stage") == "phase5_final_evaluation" and (m.parent / "result.json").exists()]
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
