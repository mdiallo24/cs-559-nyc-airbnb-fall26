"""Phase 5 gates, metrics, grouped errors, interpretation, rehearsal and single-shot final run."""

from dataclasses import replace
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from airbnb_ml.preprocessing.heldout import final_evaluation_done, load_frozen_selection

from test_data_preparation import raw_frame, saved_repository  # noqa: F401


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def freeze(root, recorded, **overrides):
    """Create committed-style Phase 4 evidence and an approved frozen selection."""
    write(root / "reports/phase4/selection.json", {"families": recorded, "freezable": True})
    write(root / "reports/phase4/result.json", {"status": "passed", "stage": "phase4_selection"})
    digest = hashlib.sha256((root / "reports/phase4/result.json").read_bytes()).hexdigest()
    frozen = {"families": recorded, "freezable": True, "team_approved": True, "phase4_result_sha256": digest}
    frozen.update(overrides)
    write(root / "configs/frozen-selection.json", frozen)


def test_frozen_selection_accepts_an_approved_matching_record(tmp_path):
    freeze(tmp_path, {"ridge": {"params": {"alpha": 1.0}}})
    assert "ridge" in load_frozen_selection(tmp_path)["families"]


@pytest.mark.parametrize("overrides", [
    {"team_approved": False}, {"freezable": False}, {"phase4_result_sha256": "0" * 64},
    {"families": {"ridge": {"params": {"alpha": 999.0}}}},       # edited after approval
])
def test_frozen_selection_gates(tmp_path, overrides):
    freeze(tmp_path, {"ridge": {"params": {"alpha": 1.0}}}, **overrides)
    with pytest.raises(ValueError):
        load_frozen_selection(tmp_path)


def test_final_evaluation_done_sees_completed_runs_and_committed_reports(tmp_path):
    write(tmp_path / "artifacts/runs/a/manifest.json", {"stage": "phase5_final_evaluation"})
    write(tmp_path / "artifacts/runs/a/result.json", {"status": "passed"})
    write(tmp_path / "artifacts/runs/b/manifest.json", {"stage": "phase5_final_evaluation"})   # crashed
    write(tmp_path / "artifacts/runs/c/manifest.json", {"stage": "phase5_rehearsal"})
    write(tmp_path / "artifacts/runs/c/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a"]
    write(tmp_path / "reports/phase5/result.json", {"status": "passed"})
    assert final_evaluation_done(tmp_path, "artifacts/runs") == ["a", "reports/phase5"]
