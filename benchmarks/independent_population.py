"""Heterogeneous, frozen model-generation experiment on three fixed final cases.

The global .05 budget is allocated across all three predeclared queries, all
three sampling stages, and both four-feature bound families. No query is chosen
because its explanation happened to verify. This is conditional model-generation
inference, not a confidence guarantee over the complete theoretical Rashomon set.
"""

import argparse
import json
import platform
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from modelwitness import EREConfig, ModelAuditor
from modelwitness.sampling import ModelProposal

QUERY_POSITIONS = (0, 1, 2)
STAGES = (30, 60, 120)
GLOBAL_ALPHA = 0.05
SEED = 61003
CHOICES = (
    ("logistic", "C", (0.3, 1.0, 3.0)),
    ("random_forest", "max_depth", (3, 5, None)),
    ("random_forest", "min_samples_leaf", (2, 4)),
    ("extra_trees", "max_features", (0.75, 1.0)),
    ("extra_trees", "min_samples_leaf", (2, 4)),
)


def run():
    start = time.perf_counter()
    started = datetime.now(UTC).isoformat()
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(
        rng.normal(size=(600, 4)), columns=["signal", "noise_a", "noise_b", "noise_c"]
    )
    labels = (frame.signal.to_numpy() + 0.08 * rng.normal(size=len(frame)) > 0).astype(int)
    query_alpha = GLOBAL_ALPHA / len(QUERY_POSITIONS)
    config = EREConfig(top_k=1, confidence_level=1 - query_alpha)
    families = ("logistic", "random_forest", "extra_trees")
    auditor = ModelAuditor(
        config=config,
        random_state=SEED,
        model_families=list(families),
        n_reference=4,
        n_perturbations=16,
        performance_tolerance=0.03,
    ).fit(frame, labels)
    queries = {position: auditor.X_test_.iloc[[position]].copy() for position in QUERY_POSITIONS}
    assert not set(auditor.split_indices_["test"]) & (
        set(auditor.split_indices_["train"])
        | set(auditor.split_indices_["validation"])
        | set(auditor.split_indices_["calibration"])
        | set(auditor.split_indices_["audit_policy"])
    )
    output = {
        "execution_started_utc": started,
        "algorithm": "ERE-0.1",
        "seed": SEED,
        "dataset": {
            "rows": len(frame),
            "features": list(frame),
            "dataset_sha256": auditor.dataset_sha256_,
            "generating_rule": "Independent standard normal features; Y=1{signal+0.08*independent standard normal noise>0}",
            "scope": "Known structural label generator does not identify the support probability of every fitted explanation",
        },
        "frozen_pilot": {
            "experiment_id": auditor.experiment_id_,
            "config": asdict(config),
            "models": auditor.compare_models(),
            "deployed_model": auditor.deployed_name_,
            "performance_tolerance": 0.03,
            "minimum_validation_accuracy": max(
                r["validation"]["accuracy"] for r in auditor.model_results_
            )
            - 0.03,
            "split_indices": auditor.split_indices_,
            "reference_indices": auditor.reference_indices_,
            "fidelity_reference_indices": auditor.fidelity_reference_indices_,
        },
        "global_error_budget": {
            "alpha": GLOBAL_ALPHA,
            "confidence_level": 1 - GLOBAL_ALPHA,
            "query_positions_in_final_test": list(QUERY_POSITIONS),
            "queries": len(QUERY_POSITIONS),
            "alpha_per_query": query_alpha,
            "stages": list(STAGES),
            "alpha_per_stage_per_query": query_alpha / len(STAGES),
            "alpha_per_feature_per_family_per_stage": query_alpha
            / (len(STAGES) * 2 * len(frame.columns)),
            "scope": "Union-bound family over three fixed queries, three predeclared stages and both feature bound families; no independence across queries is required",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "packages": {
                p: version(p) for p in ["modelwitness", "numpy", "scipy", "pandas", "scikit-learn"]
            },
        },
        "queries": [],
        "limitations": [
            "Conditional on fixed data, pilot, reference distribution, query points, proposal and eligibility rule",
            "Uniform proposal-family probabilities become nonuniform after eligibility and decision rejection",
            "Only this finite family/hyperparameter law is targeted; no complete model-space guarantee",
            "Operational deletion fidelity and donor robustness are not causal explanation truth",
            "Three fixed cases do not estimate population verification coverage or false verification rate",
            "Finite stages are not an anytime confidence sequence; repeating this study until success requires a new global budget",
        ],
    }
    for position in QUERY_POSITIONS:
        query = queries[position]
        proposal = ModelProposal(
            families=families, hyperparameter_choices=CHOICES, seed=SEED + 1000 + position
        )
        sampler = auditor.independent_sampler(proposal)
        clock = time.perf_counter()
        assessment = sampler.verify_until(
            query,
            stages=STAGES,
            max_proposals_per_draw=20,
            perturbation_draws=128,
            perturbation_severity=0.04,
        )
        records = assessment["sampling"]["records"]
        attempts = Counter(r["family"] for r in records)
        accepted = Counter(r["family"] for r in records if r["accepted"])
        details = {
            "test_position": position,
            "query": query.to_dict(orient="records")[0],
            "source_row_index": auditor.split_indices_["test"][position],
            "proposal": asdict(proposal),
            "attempted_family_counts": dict(attempts),
            "accepted_family_counts": dict(accepted),
            "distinct_accepted_families": len(accepted),
            "accepted_hyperparameter_configurations": len(
                {
                    json.dumps(
                        {
                            "family": r["family"],
                            "parameters": {
                                key: value
                                for key, value in r["parameters"].items()
                                if key not in {"random_state", "random_seed"}
                            },
                        },
                        sort_keys=True,
                    )
                    for r in records
                    if r["accepted"]
                }
            ),
            "wall_seconds": time.perf_counter() - clock,
            "assessment": assessment,
        }
        output["queries"].append(details)
        print(
            f"case {position}: {assessment['status']}; accepted {dict(accepted)}; verified {assessment['verified_reasons']}",
            flush=True,
        )
    covered = sum(bool(q["assessment"]["verified_reasons"]) for q in output["queries"])
    output["observed_fixed_case_coverage"] = {
        "verified_cases": covered,
        "cases": len(QUERY_POSITIONS),
        "fraction": covered / len(QUERY_POSITIONS),
        "scope": "Descriptive fraction of the three predeclared cases only; not population coverage",
    }
    output["execution_finished_utc"] = datetime.now(UTC).isoformat()
    output["elapsed_seconds"] = time.perf_counter() - start
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "independent_population_results.json"
    )
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output, flush=True)
