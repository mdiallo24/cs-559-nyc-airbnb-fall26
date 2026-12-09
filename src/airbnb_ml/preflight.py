"""Run Phase 0 checks without fitting to Airbnb data or opening test scores.

Usage: python -m airbnb_ml.preflight --config configs/default.json
"""

import argparse
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import warnings

from airbnb_ml.config import ExperimentConfig
from airbnb_ml.provenance import audit_legacy, initialize_run, write_json


IMPORTS = (
    "airbnb_ml", "numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn",
    "joblib", "dotenv", "xgboost", "pytest", "jupyterlab", "ipykernel",
)


def check_environment(seed: int) -> dict:
    """Check imports and tiny deterministic CPU fits on synthetic data only."""
    result = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {d.metadata["Name"]: d.version for d in metadata.distributions()},
        "imports": {},
        "synthetic_cpu_training": {},
        "warnings": [],
    }
    checked = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    result["pip_check"] = {"ok": checked.returncode == 0, "output": checked.stdout.strip()}
    # Isolate plotting caches in a writable temporary directory, even in a sandbox.
    with tempfile.TemporaryDirectory(prefix="airbnb-phase0-") as temporary:
        previous = {k: os.environ.get(k) for k in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "MPLBACKEND")}
        os.environ.update(MPLCONFIGDIR=temporary, XDG_CACHE_HOME=temporary, MPLBACKEND="Agg")
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                for module in IMPORTS:
                    try:
                        import_module(module)
                        result["imports"][module] = {"ok": True}
                    except Exception as exc:
                        result["imports"][module] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                try:
                    import numpy as np
                    from sklearn.base import clone
                    from sklearn.datasets import make_regression
                    from sklearn.ensemble import GradientBoostingRegressor
                    from xgboost import XGBRegressor

                    x, y = make_regression(n_samples=64, n_features=4, random_state=seed)
                    estimators = {
                        "gradient_boosting": GradientBoostingRegressor(n_estimators=3, max_depth=2, random_state=seed),
                        "xgboost": XGBRegressor(n_estimators=3, max_depth=2, random_state=seed,
                                                n_jobs=1, tree_method="hist", device="cpu",
                                                objective="reg:squarederror"),
                    }
                    for name, estimator in estimators.items():
                        try:
                            estimator.fit(x, y)
                            prediction = estimator.predict(x[:8])
                            repeated = clone(estimator).fit(x, y).predict(x[:8])
                            valid = prediction.shape == (8,) and bool(np.isfinite(prediction).all())
                            deterministic = bool(np.allclose(prediction, repeated, rtol=0, atol=1e-12))
                            result["synthetic_cpu_training"][name] = {
                                "ok": valid and deterministic, "finite_predictions": valid,
                                "deterministic_repeat": deterministic, "rows": 64, "trees": 3,
                            }
                        except Exception as exc:
                            result["synthetic_cpu_training"][name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                except Exception as exc:
                    result["synthetic_cpu_training"]["setup"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                result["warnings"] = sorted({str(item.message) for item in captured})
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    result["ok"] = result["pip_check"]["ok"] and all(check["ok"] for check in result["imports"].values()) and all(
        check["ok"] for check in result["synthetic_cpu_training"].values()
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--run-id", help="Unique identifier; existing runs are never overwritten")
    args = parser.parse_args(argv)
    root = Path.cwd()
    try:
        config = ExperimentConfig.load(args.config, root)
        directory = initialize_run(root, config, args.run_id)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"Preflight could not start: {exc}\n")
    print(f"Run directory: {directory.relative_to(root)}", flush=True)
    try:
        audit, inventory = audit_legacy(root, config)
        write_json(directory / "legacy_audit.json", audit)
        write_json(directory / "legacy_inventory.json", inventory)
        environment = check_environment(config.seed)
        write_json(directory / "environment.json", environment)
        ok = environment["ok"] and all(audit["split_checks"].values())
        write_json(directory / "result.json", {
            "status": "passed" if ok else "failed",
            "environment_ok": environment["ok"],
            "legacy_split_hashes_ok": all(audit["split_checks"].values()),
            "legacy_results_reused": False,
            "airbnb_models_trained": False,
            "test_metrics_read": False,
        })
    except Exception as exc:
        write_json(directory / "failure.json", {"error": f"{type(exc).__name__}: {exc}"})
        print(f"Preflight failed; diagnostic saved in {directory.relative_to(root)}", file=sys.stderr)
        return 1
    print(f"Preflight {'passed' if ok else 'failed'}. Legacy results remain unverified.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
