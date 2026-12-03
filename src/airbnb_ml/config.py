"""Validated JSON configuration shared by subsequent experiment workflows."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


MODELS = frozenset({
    "dummy", "ols", "ridge", "lasso", "polynomial_ridge", "decision_tree",
    "random_forest", "gradient_boosting", "xgboost",
})
FEATURE_SETS = frozenset({
    "basic", "location", "location_reviews", "location_availability", "full", "geo",
})


def project_path(root: Path, value: str) -> Path:
    """Resolve a repository-relative path, rejecting escapes including symlinks."""
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a nonempty repository-relative path: {value!r}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the repository: {value!r}")
    return resolved


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int
    seed: int
    data_path: str
    split_manifest_path: str
    output_dir: str
    feature_set: str
    target_transform: str
    outlier_policy: str
    outlier_quantile: float | None
    model: str
    search_iterations: int
    cv_folds: int
    test_size: float
    primary_metric: str
    prediction_floor: float
    n_jobs: int
    test_set_status: str

    @classmethod
    def load(cls, path: Path, root: Path) -> "ExperimentConfig":
        def unique_keys(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate configuration key: {key}")
                result[key] = value
            return result

        payload = json.loads(path.read_text(), object_pairs_hook=unique_keys)
        if not isinstance(payload, dict):
            raise ValueError("Configuration must be a JSON object")
        try:
            config = cls(**payload)
        except TypeError as exc:
            raise ValueError(f"Invalid configuration fields: {exc}") from exc
        config.validate(root)
        return config

    def validate(self, root: Path) -> None:
        for name in ("schema_version", "seed", "search_iterations", "cv_folds", "n_jobs"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.schema_version != 1 or not 0 <= self.seed < 2**32:
            raise ValueError("Unsupported schema version or seed outside uint32 range")
        if self.search_iterations < 1 or self.cv_folds != 5 or self.n_jobs < 1:
            raise ValueError("Require positive search_iterations/n_jobs and five CV folds")
        for name in ("test_size", "prediction_floor"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.test_size != 0.2 or self.prediction_floor != 0:
            raise ValueError("Protocol requires a 20% test split and zero prediction floor")
        choices = {
            "model": MODELS, "feature_set": FEATURE_SETS,
            "target_transform": {"raw", "log1p"},
            "outlier_policy": {"none", "train_quantile_cap"},
            "primary_metric": {"mae_dollars"},
            "test_set_status": {"previously_evaluated"},
        }
        for name, allowed in choices.items():
            value = getattr(self, name)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(f"Invalid {name}: {value!r}")
        q = self.outlier_quantile
        if self.outlier_policy == "none":
            if q is not None:
                raise ValueError("outlier_quantile must be null when policy is none")
        elif type(q) not in (int, float) or not math.isfinite(q) or q != 0.99:
            raise ValueError("The planned cap ablation requires outlier_quantile=0.99")
        for name in ("data_path", "split_manifest_path", "output_dir"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a path string")
            project_path(root, value)
        output = project_path(root, self.output_dir)
        if not output.is_relative_to((root / "artifacts/runs").resolve()):
            raise ValueError("New output_dir must be under artifacts/runs")

    def to_dict(self) -> dict:
        return asdict(self)
