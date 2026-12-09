"""Guard the Phase 0 boundaries: configuration, provenance, and non-overwrite."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess

import pytest

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.provenance import audit_legacy, initialize_run, sha256, source_snapshot


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repository"
    root.mkdir()
    (root / "src").mkdir()
    (root / "src/module.py").write_text("value = 1\n")
    (root / "data").mkdir()
    data = root / "data/raw.csv"
    data.write_text("id,price\n1,100\n")
    split = root / "data/manifest.json"
    split.write_text(json.dumps({"seed": 42, "folds": 5, "test_size": 0.2, "source_sha256": sha256(data)}))
    for args in (["init", "-q"], ["add", "src"],
                 ["-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                  "-c", "commit.gpgsign=false", "commit", "-qm", "fixture"]):
        subprocess.run(["git", "-C", str(root), *args], check=True)
    config_data = json.loads((Path(__file__).parents[1] / "configs/default.json").read_text())
    config_data.update(data_path="data/raw.csv", split_manifest_path="data/manifest.json")
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config_data))
    return root, config_path, ExperimentConfig.load(config_path, root)


@pytest.mark.parametrize("changes", [
    {"seed": True}, {"seed": -1}, {"cv_folds": 3}, {"search_iterations": 0},
    {"n_jobs": -1}, {"model": "ridgge"}, {"feature_set": "typo"},
    {"test_set_status": "untouched"}, {"target_transform": "log"},
    {"prediction_floor": float("nan")}, {"test_size": 0.3},
    {"outlier_policy": "none", "outlier_quantile": 0.99},
    {"outlier_policy": "train_quantile_cap", "outlier_quantile": None},
    {"data_path": "../secret.csv"}, {"data_path": "/tmp/data.csv"},
    {"output_dir": "artifacts/metrics"},
])
def test_reject_invalid_protocol(repository, changes):
    root, _, config = repository
    with pytest.raises(ValueError):
        replace(config, **changes).validate(root)


def test_reject_unknown_and_duplicate_json_keys(repository):
    root, path, _ = repository
    path.write_text(path.read_text()[:-1] + ', "unexpected": 1}')
    with pytest.raises(ValueError, match="fields"):
        ExperimentConfig.load(path, root)
    path.write_text('{"seed": 42, "seed": 559}')
    with pytest.raises(ValueError, match="Duplicate"):
        ExperimentConfig.load(path, root)


def test_reject_symlink_escape(repository, tmp_path):
    root, _, config = repository
    try:
        (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks needs elevated privileges on this platform")
    with pytest.raises(ValueError, match="escapes"):
        replace(config, data_path="outside/data.csv").validate(root)


def test_fresh_run_records_configuration_and_refuses_overwrite(repository):
    root, _, config = repository
    directory = initialize_run(root, config, "test-run")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert json.loads((directory / "config.json").read_text()) == config.to_dict()
    assert manifest["data_sha256"] == sha256(root / config.data_path)
    assert manifest["test_set_status"] == "previously_evaluated"
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(FileExistsError):
        initialize_run(root, config, "test-run")
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}


def test_split_or_data_conflict_fails_before_output(repository):
    root, _, config = repository
    with pytest.raises(ValueError, match="split seed"):
        initialize_run(root, replace(config, seed=559), "wrong-seed")
    (root / config.data_path).write_text("changed dataset")
    with pytest.raises(ValueError, match="Raw dataset"):
        initialize_run(root, config, "wrong-data")
    assert not (root / config.output_dir).exists()


def test_source_hash_captures_dirty_and_new_code_but_not_secrets(repository):
    root, _, _ = repository
    first = source_snapshot(root)
    (root / ".env").write_text("SECRET=never_record_this\n")
    assert source_snapshot(root)["source_sha256"] == first["source_sha256"]
    (root / "src/module.py").write_text("value = 2\n")
    second = source_snapshot(root)
    assert first["source_sha256"] != second["source_sha256"]
    (root / "src/new.py").write_text("new = True\n")
    third = source_snapshot(root)
    assert third["source_sha256"] != second["source_sha256"]
    assert ".env" not in third["files_sha256"]


def test_audit_detects_prior_evaluation_without_parsing_scores(repository):
    root, _, config = repository
    split_path = root / config.split_manifest_path
    split = json.loads(split_path.read_text())
    for name in ("development", "test", "membership"):
        path = root / "data" / f"{name}.csv"
        path.write_text("content is hashed, never parsed as model scores")
        split[f"{name}_sha256"] = sha256(path)
    split_path.write_text(json.dumps(split))
    selection = root / "artifacts/selections/example.json"
    selection.parent.mkdir(parents=True)
    selection.write_text('{}')
    final_scores = root / "artifacts/metrics/final-example/comparison.csv"
    final_scores.parent.mkdir(parents=True)
    final_scores.write_bytes(b"\xffnot valid csv or utf8")
    (root / "artifacts/final_evaluation.json").write_text(json.dumps({
        "status": "complete", "selection_id": "example",
        "selection_sha256": sha256(selection), "split_manifest_sha256": sha256(split_path),
    }))
    excluded = root / "artifacts/runs/new-output"
    excluded.mkdir(parents=True)
    (excluded / "future.txt").write_text("new outputs must not enter legacy inventory")
    before = sha256(final_scores)
    audit, inventory = audit_legacy(root, config)
    assert all(audit["split_checks"].values())
    assert audit["test_exposure"]["status"] == "previously_evaluated"
    assert audit["test_exposure"]["selection_hash_matches"]
    assert not audit["test_exposure"]["metric_values_read"]
    assert not any(item["path"].startswith("artifacts/runs/") for item in inventory)
    assert sha256(final_scores) == before
    (root / "data/test.csv").write_text("corruption")
    assert not audit_legacy(root, config)[0]["split_checks"]["test_sha256"]


def test_run_id_cannot_escape_output_directory(repository):
    root, _, config = repository
    with pytest.raises(ValueError, match="run_id"):
        initialize_run(root, config, "../../outside")
    assert not (root / config.output_dir).exists()
