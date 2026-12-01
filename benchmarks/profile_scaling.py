"""Measured CPU scaling on a small prespecified one-factor-at-a-time grid."""

import gc
import json
import platform
import time
import tracemalloc
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor


def fit(rows, features, families, perturbations, seed):
    X, y = make_classification(
        n_samples=rows,
        n_features=features,
        n_informative=max(2, features // 2),
        n_redundant=0,
        random_state=seed,
    )
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(features)])
    auditor = ModelAuditor(
        model_families=families, n_reference=4, n_perturbations=perturbations, random_state=seed
    ).fit(X, y)
    return auditor


def run():
    families = ["logistic", "random_forest", "extra_trees"]
    configurations = [
        (100, 6, 3, 8),
        (300, 6, 3, 8),
        (1000, 6, 3, 8),
        (300, 3, 3, 8),
        (300, 12, 3, 8),
        (300, 6, 1, 8),
        (300, 6, 3, 16),
        (1000, 12, 3, 16),
    ]
    warm = fit(100, 3, families, 2, 997)
    warm.verify(warm.X_test_.head(1))
    del warm
    measurements = []
    for rows, features, count, perturbations in configurations:
        for repeat in range(3):
            gc.collect()
            tracemalloc.start()
            clock = time.perf_counter()
            auditor = fit(rows, features, families[:count], perturbations, 42 + repeat)
            fit_seconds = time.perf_counter() - clock
            clock = time.perf_counter()
            audit = auditor.verify(auditor.X_test_.head(1))
            verify_seconds = time.perf_counter() - clock
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            measurements.append(
                {
                    "rows": rows,
                    "features": features,
                    "model_count": count,
                    "families": families[:count],
                    "perturbations": perturbations,
                    "reference_rows": 4,
                    "repeat": repeat,
                    "seed": 42 + repeat,
                    "fit_seconds": fit_seconds,
                    "verify_seconds": verify_seconds,
                    "python_current_traced_bytes": current,
                    "python_peak_traced_bytes": peak,
                    "audit_status": audit["status"],
                }
            )
            print(
                rows,
                features,
                count,
                perturbations,
                repeat,
                round(fit_seconds, 3),
                round(verify_seconds, 3),
                flush=True,
            )
            del auditor, audit
    return {
        "started_profile_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name) for name in ["numpy", "scipy", "pandas", "scikit-learn"]
            },
        },
        "warmup": "One 100-row/3-feature/all-three-family fit and verification before timing.",
        "design": "Eight prespecified cells: one-factor-at-a-time rows/features/families/perturbations plus one combined cell; three repeats each.",
        "measurements": measurements,
        "limitations": [
            "tracemalloc omits some native NumPy/BLAS/model allocations and is not RSS or a hard memory bound",
            "Tracing itself adds overhead; these are instrumented warm-process measurements, not service latency SLAs",
            "Single machine, one query per fitted model collection, synthetic numeric data; no large-scale or concurrent-load claim",
            "Model count changes family composition, so the count effect includes architecture cost",
            "The small grid does not estimate all scaling interactions or extrapolate to larger datasets",
        ],
    }


if __name__ == "__main__":
    started = datetime.now(UTC).isoformat()
    result = run()
    result["started_profile_utc"] = started
    result["finished_profile_utc"] = datetime.now(UTC).isoformat()
    path = Path(__file__).parent / "scaling_results.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
