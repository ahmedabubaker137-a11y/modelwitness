"""Reproducible small CPU benchmark with known-reference statistical experiments."""

import platform
import time
import tracemalloc
from importlib.metadata import version

import numpy as np
from scipy.stats import binom

from .engine import EREConfig, ExplanationReliabilityEngine
from .stats import calibrate_abstention, crossed_decomposition, lower_bound


def statistical_experiments(seed=42):
    rng = np.random.default_rng(seed)
    coverage = []
    for n in [10, 30, 100]:
        for p in [.2, .5, .8, .95]:
            covered = sum(binom.pmf(k, n, p) for k in range(n+1) if lower_bound(k, n) <= p)
            coverage.append({"n": n, "p": p, "exact_one_sided_coverage": float(covered)})
    dependence = []
    for p in [.5, .8, .95]:
        # Repeating one cluster n times illustrates invalid pseudo-replication.
        n = 100
        invalid_coverage = sum(prob for k, prob in [(0, 1-p), (n, p)] if lower_bound(k,n) <= p)
        dependence.append({"p": p, "nominal": .95, "duplicated_draw_coverage": invalid_coverage})
    engine = ExplanationReliabilityEngine(EREConfig(top_k=1))
    contract = {"independent_draws": True, "frozen_eligibility": True,
                "independent_perturbations": True, "description": "Known synthetic iid feature-support draws"}
    rows = []
    for n in [10, 30, 100, 300]:
        for p in [.5, .8, .95, 1.]:
            a = np.where((rng.random(n) < p)[:,None], [1., .1], [.1, 1.])
            perturb = np.tile([1., .1], (300, 1))
            result = engine.verify(a, [1., .1], ['signal','proxy'], perturbations=perturb,
                                    fidelity=[.3,.01], inference='iid', sampling_contract=contract)
            support = float((a[:,0] == 1).mean())
            rows.append({"n":n,"true_support":p,"observed_support":support,
                         "majority_selects":support>=.5,"threshold_selects":support>=.8,
                         "ere_verifies":'signal' in result['verified_reasons'],
                         "incorrect_verification":bool(p<.8 and 'signal' in result['verified_reasons']),
                         "model_lower_bound":result['features'][0]['model_lower_bound']})
    scores = rng.random(1000)
    failures = rng.random(1000) < .2*(1-scores)
    calibration = calibrate_abstention(scores, failures, [.0,.25,.5,.75,.9], risk=.08)
    grid = np.array([-1,1])
    decomposition = crossed_decomposition(2*grid[:,None]+3*grid[None,:]+4*grid[:,None]*grid[None,:], ['model','perturbation'])
    return {"exact_coverage":coverage, "dependence_counterexample":dependence,
            "sample_size_support":rows, "calibration":calibration, "interaction_recovery":decomposition}


def run_benchmarks(seed=42):
    import pandas as pd
    from sklearn.datasets import load_breast_cancer, make_classification

    from .auditor import ModelAuditor
    from .experiments import (
        risk_coverage_experiment,
        safeguard_ablations,
        shift_detection_experiment,
    )
    start = time.perf_counter()
    tracemalloc.start()
    datasets = {}
    cancer = load_breast_cancer(as_frame=True)
    synthetic_X, synthetic_y = make_classification(n_samples=400, n_features=6, n_informative=3,
        n_redundant=2, shuffle=False, random_state=seed)
    for name, X, y in [("breast_cancer", cancer.data, cancer.target),
                         ("controlled_correlated", pd.DataFrame(synthetic_X, columns=[f'x{i}' for i in range(6)]), synthetic_y)]:
        clock = time.perf_counter()
        auditor = ModelAuditor(random_state=seed).fit(X,y)
        test_X = auditor.X_test_
        audits = [auditor.verify(test_X.iloc[[i]]) for i in range(min(8,len(test_X))) ]
        datasets[name] = {"n":len(X), "features":len(X.columns), "performance":auditor.evaluate(),
                         "models":auditor.compare_models(), "audits":audits,
                         "formal_verification_coverage":float(np.mean([bool(a['verified_reasons']) for a in audits])),
                         "empirical_support_coverage":float(np.mean([bool(a['empirically_supported_reasons']) for a in audits])),
                         "wall_seconds":time.perf_counter()-clock,
                         "ground_truth_explanation_correctness":"unavailable; no incorrect-verification rate claimed"}
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"seed":seed, "algorithm":"ERE-0.1", "datasets":datasets,
            "statistical_validation":statistical_experiments(seed),
            "safeguard_ablations":safeguard_ablations(seed),
            "risk_coverage":risk_coverage_experiment(seed),
            "shift_detection":shift_detection_experiment(seed),
            "elapsed_seconds":time.perf_counter()-start, "python_peak_traced_bytes":peak,
            "environment":{"python":platform.python_version(),"platform":platform.platform(),
                           "packages":{m:version(m) for m in ['numpy','scipy','pandas','scikit-learn']}},
            "limitations":["Small demonstration, not a comparative superiority study",
                           "No SHAP/LIME baselines in this benchmark yet",
                           "Fixed training collection is empirical; formal coverage is intentionally zero",
                           "tracemalloc excludes some native library allocations"]}
