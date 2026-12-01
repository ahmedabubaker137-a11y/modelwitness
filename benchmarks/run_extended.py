"""Run prespecified public-data repeats and complete six-factor experiment."""

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from public_datasets import load
from sklearn.datasets import load_breast_cancer

from modelwitness.benchmark import statistical_experiments
from modelwitness.experiments import (
    crossed_retraining_experiment,
    exact_support_selection_study,
    repeated_dataset_experiment,
    risk_coverage_experiment,
    safeguard_ablations,
    shift_detection_experiment,
)


def run(args):
    start = time.perf_counter()
    output = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "profile": vars(args).copy(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in ["numpy", "scipy", "pandas", "scikit-learn", "shap", "lime"]
            },
        },
        "datasets": {},
        "failures": [],
    }
    output["profile"]["output"] = str(args.output)
    for name in args.datasets:
        print(f"Running {name}: seeds={args.seeds}, max_rows={args.max_rows}", flush=True)
        try:
            if name == "breast_cancer":
                data = load_breast_cancer(as_frame=True)
                X, y = data.data, data.target.to_numpy()
                source = {
                    "source": "scikit-learn bundled UCI Wisconsin Diagnostic dataset",
                    "page": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
                    "citation": "Wolberg et al. (1993), DOI:10.24432/C5DW2B",
                    "license": "CC-BY-4.0",
                    "target": "class 1 means benign in scikit-learn encoding",
                }
            else:
                X, y, source = load(name)
            result = repeated_dataset_experiment(
                X,
                y,
                seeds=args.seeds,
                max_rows=args.max_rows,
                queries=args.queries,
                native_baselines=not args.skip_native,
            )
            output["datasets"][name] = {"source": source, **result}
        except Exception as exc:  # noqa: BLE001 - preserve failed experiments and exit unsuccessfully
            output["failures"].append(
                {"dataset": name, "type": type(exc).__name__, "detail": str(exc)}
            )
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if not args.skip_crossed:
        output["crossed_retraining"] = crossed_retraining_experiment()
    output["statistical_validation"] = statistical_experiments()
    output["exact_support_selection"] = exact_support_selection_study()
    output["safeguard_ablations"] = safeguard_ablations()
    output["risk_coverage"] = risk_coverage_experiment(repeats=100)
    output["shift_detection"] = shift_detection_experiment(repeats=100)
    output["elapsed_seconds"] = time.perf_counter() - start
    output["limitations"] = [
        "Resource-capped CPU study, not a deployment validation or proof of superiority",
        "Final cases are held out within each repeat; repeat splits overlap on the same fixed source dataset",
        "Few seed blocks yield imprecise conditional bootstrap summaries",
        "Mixed-schema native SHAP/LIME adapter limitations are recorded rather than silently encoding categories",
        "Real-data explanations have no known correctness labels",
        "Default empirical model collections deliberately provide zero formal verification coverage",
        "Numerical integer-coded categories in default credit require domain-aware perturbations for actionable use",
    ]
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["german_credit", "adult", "credit_default", "breast_cancer"],
        choices=["german_credit", "adult", "credit_default", "breast_cancer"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    parser.add_argument("--max-rows", type=int, default=1200)
    parser.add_argument("--queries", type=int, default=4)
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--skip-crossed", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/extended_results.json"))
    args = parser.parse_args()
    result = run(args)
    print(
        f"Saved {args.output}; {len(result['failures'])} failed datasets; {result['elapsed_seconds']:.1f}s",
        flush=True,
    )
    if result["failures"]:
        raise SystemExit(1)

