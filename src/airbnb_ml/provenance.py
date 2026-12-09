"""Run isolation, source fingerprints, and a read-only legacy artifact audit."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess

from airbnb_ml.config import ExperimentConfig, project_path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict | list) -> None:
    """Create a new metadata file; never replace an earlier record."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def source_snapshot(root: Path) -> dict:
    """Hash working source, including uncommitted files, without copying secrets."""
    paths = git(root, "ls-files", "-c", "-o", "--exclude-standard", "-z").split("\0")
    files = {}
    names = {"README.md", "pyproject.toml", "requirements.txt", "requirements-lock.txt",
             ".gitignore", ".env.example"}
    for name in sorted(set(paths)):
        p = Path(name)
        if name and (name in names or p.parts[0] in {"src", "scripts", "tests", "configs", "docs"}):
            path = project_path(root, name)
            if path.is_file():
                files[name] = sha256(path)
    fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {
        "git_commit": git(root, "rev-parse", "HEAD").strip(),
        "worktree_status": git(root, "status", "--porcelain=v1").splitlines(),
        "source_sha256": fingerprint,
        "files_sha256": files,
    }


def initialize_run(
    root: Path, config: ExperimentConfig, run_id: str | None = None,
    *, stage: str = "phase0_preflight",
) -> Path:
    """Reserve a fresh directory and record inputs before any computation."""
    config.validate(root)
    run_id = run_id or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("run_id must be 1-80 letters, digits, underscores or hyphens")
    data_path = project_path(root, config.data_path)
    split_path = project_path(root, config.split_manifest_path)
    split = json.loads(split_path.read_text())
    # Reuse the recorded partition; never silently regenerate or relabel it.
    for field, expected in (("seed", config.seed), ("folds", config.cv_folds),
                            ("test_size", config.test_size)):
        if split.get(field) != expected:
            raise ValueError(f"Configuration conflicts with existing split {field}")
    data_hash = sha256(data_path)
    if split.get("source_sha256") != data_hash:
        raise ValueError("Raw dataset does not match the existing split manifest")
    directory = project_path(root, config.output_dir) / run_id
    # mkdir(exist_ok=False) is also the race-safe overwrite guard.
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", config.to_dict())
    write_json(directory / "source.json", source_snapshot(root))
    write_json(directory / "manifest.json", {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "data_sha256": data_hash,
        "split_manifest_sha256": sha256(split_path),
        "config_sha256": sha256(directory / "config.json"),
        "source_manifest_sha256": sha256(directory / "source.json"),
        "test_set_status": config.test_set_status,
        "test_scores_used_for_selection": False,
    })
    return directory


def audit_legacy(root: Path, config: ExperimentConfig) -> tuple[dict, list]:
    """Inspect hashes/manifests, never metric values or serialized model objects."""
    inventory = []
    for directory in ("data", "artifacts", "figures"):
        for path in sorted((root / directory).rglob("*")):
            relative = path.relative_to(root)
            if relative.is_relative_to("artifacts/runs") or not path.is_file():
                continue
            if path.is_symlink():
                raise ValueError(f"Legacy audit refuses a symlink: {relative}")
            inventory.append({"path": relative.as_posix(), "bytes": path.stat().st_size,
                              "sha256": sha256(path)})
    counts = Counter(Path(item["path"]).parts[0] for item in inventory)
    split_path = project_path(root, config.split_manifest_path)
    split = json.loads(split_path.read_text())
    checks = {}
    for key, path in (
        ("source_sha256", project_path(root, config.data_path)),
        ("development_sha256", split_path.parent / "development.csv"),
        ("test_sha256", split_path.parent / "test.csv"),
        ("membership_sha256", split_path.parent / "membership.csv"),
    ):
        checks[key] = path.is_file() and sha256(path) == split.get(key)
    runs = []
    for path in sorted((root / "artifacts/metrics").glob("*/run.json")):
        payload = json.loads(path.read_text())
        runs.append({
            "path": path.relative_to(root).as_posix(),
            "run_id": payload.get("run_id"),
            "recorded_status": payload.get("status"),
            "seed": payload.get("seed"),
            "recorded_source_code_sha256": payload.get("source_code_sha256"),
            "recorded_git_commit": payload.get("git_commit"),
            "split_manifest_matches": payload.get("split_manifest_sha256") == sha256(split_path),
            "has_recorded_environment": isinstance(payload.get("environment"), dict),
            "comparison_hash_matches": (
                (path.parent / "comparison.csv").is_file()
                and sha256(path.parent / "comparison.csv") == payload.get("comparison_sha256")
            ),
            "reuse_status": "unverified_source_unavailable",
        })
    final_path = root / "artifacts/final_evaluation.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else {}
    selection_path = root / "artifacts/selections" / f"{final.get('selection_id', '')}.json"
    final_metrics = root / "artifacts/metrics" / f"final-{final.get('selection_id', '')}" / "comparison.csv"
    evaluated = (final.get("status") == "complete" and final_metrics.is_file()
                 and final.get("split_manifest_sha256") == sha256(split_path))
    # Baseline tracked source is separated from new Phase 0 working-tree files.
    baseline = {}
    for name in git(root, "ls-tree", "-r", "--name-only", "HEAD", "src", "scripts", "tests").splitlines():
        baseline[name] = hashlib.sha256(
            subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{name}"])
        ).hexdigest()
    summary = {
        "schema_version": 1,
        "baseline_git_commit": git(root, "rev-parse", "HEAD").strip(),
        "baseline_files_sha256": baseline,
        "legacy_file_counts": dict(counts),
        "legacy_total_bytes": sum(item["bytes"] for item in inventory),
        "inventory_scope": "data, artifacts except artifacts/runs, figures; hashes only",
        "split_checks": checks,
        "split_metadata": {k: split.get(k) for k in (
            "seed", "test_size", "folds", "development_rows", "test_rows",
            "shared_hosts_across_partitions",
        )},
        "legacy_runs": runs,
        "test_exposure": {
            "status": "previously_evaluated" if evaluated else "unknown",
            "final_manifest": "artifacts/final_evaluation.json" if final else None,
            "completed_final_evaluation_matches_split": evaluated,
            "selection_hash_matches": selection_path.is_file() and sha256(selection_path) == final.get("selection_sha256"),
            "metric_values_read": False,
            "limitation": "Human inspection history is unknown; do not claim an untouched test set.",
        },
        "legacy_result_reuse": "Excluded from new model selection until source is recovered and reproduced.",
    }
    return summary, inventory
