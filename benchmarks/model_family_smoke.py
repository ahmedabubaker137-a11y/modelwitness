"""Exercise every documented CPU model factory without omitting failures."""

import json
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor


def run():
    X, y = make_classification(n_samples=240, n_features=5, n_informative=3, random_state=42)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    rows = []
    dependencies = {}
    for package in ["scikit-learn", "xgboost", "xgboost-cpu", "lightgbm", "catboost", "interpret-core"]:
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    for family in [
        "logistic",
        "random_forest",
        "extra_trees",
        "hist_gradient",
        "svm",
        "mlp",
        "xgboost",
        "lightgbm",
        "catboost",
        "ebm",
    ]:
        clock = time.perf_counter()
        try:
            auditor = ModelAuditor(model_families=[family], n_reference=4, n_perturbations=4).fit(
                X, y
            )
            result = auditor.verify(auditor.X_test_.head(1))
            rows.append(
                {
                    "family": family,
                    "status": "passed",
                    "performance": auditor.evaluate(),
                    "audit_status": result["status"],
                    "probability": result["probability"],
                    "wall_seconds": time.perf_counter() - clock,
                }
            )
        except Exception as exc:  # noqa: BLE001 - smoke matrix must retain every failed factory
            rows.append(
                {
                    "family": family,
                    "status": "failed",
                    "error": type(exc).__name__,
                    "detail": str(exc),
                    "wall_seconds": time.perf_counter() - clock,
                }
            )
        print(family, rows[-1]["status"], flush=True)
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "seed": 42,
        "dependencies": dependencies,
        "runs": rows,
        "scope": "Single small CPU compatibility smoke per factory; not comparative model performance.",
    }


if __name__ == "__main__":
    result = run()
    Path("benchmarks/model_family_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if any(r["status"] == "failed" for r in result["runs"]):
        raise SystemExit(1)
