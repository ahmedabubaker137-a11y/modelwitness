"""Reproduce independent sampling, heldout policy and crossed-source experiments.

Run from an installed checkout. Synthetic window names are controlled data slices,
not evidence of real historical model performance.
"""

import argparse
import json
import platform
import time
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from modelwitness import ModelAuditor
from modelwitness.engine import EREConfig
from modelwitness.longitudinal import collect_crossed_experiment
from modelwitness.sampling import ModelProposal


def run(seed=42):
    clock = time.perf_counter()
    started = datetime.now(UTC).isoformat()
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(400, 3)), columns=['signal', 'noise_a', 'noise_b'])
    y = (X.signal.to_numpy()+rng.normal(scale=.1, size=len(X)) > 0).astype(int)
    auditor = ModelAuditor(model_families=['logistic', 'extra_trees', 'random_forest'],
        config=EREConfig(top_k=1), n_reference=4, n_perturbations=16,
        performance_tolerance=.1, random_state=seed).fit(X, y)
    query = auditor.X_test_.sort_values('signal').tail(1)
    sampler = auditor.independent_sampler(ModelProposal(families=('logistic',),
        hyperparameter_choices=(('logistic', 'C', (.1, 1., 10.)),), seed=seed+1))
    sampling = sampler.verify_until(query, stages=(30, 60), perturbation_draws=64)
    policy = auditor.calibrate_policy(risk=.25, alpha=.05, challenge_draws=16, seed=seed+2)
    policy_test = policy.verify(auditor.X_test_.head(10))
    accepted = [row for row in policy_test if row['accepted']]
    midpoint = len(auditor.X_train_)//2
    windows = {'controlled_window_a': (auditor.X_train_.iloc[:midpoint], auditor.y_train_[:midpoint]),
               'controlled_window_b': (auditor.X_train_.iloc[midpoint:], auditor.y_train_[midpoint:])}
    crossed = collect_crossed_experiment(auditor, query, windows, repeats=3, seed=seed+3,
                                        bootstrap_repeats=500)
    return {'seed': seed, 'dataset': 'known signal/noise binary synthetic, 400 rows',
            'execution_started_utc': started, 'execution_finished_utc': datetime.now(UTC).isoformat(),
            'algorithm': 'ERE-0.1', 'config': asdict(auditor.config),
            'dataset_sha256': auditor.dataset_sha256_, 'experiment_id': auditor.experiment_id_,
            'sampling': sampling, 'policy_calibration': policy.calibration_,
            'policy_calibration_cases': policy.records_,
            'heldout_policy_evaluation': {'cases': len(policy_test), 'accepted': len(accepted),
                'coverage': len(accepted)/len(policy_test),
                'scope': 'Observed policy acceptance; no fresh challenge failure-rate estimate in this small demonstration'},
            'six_source_experiment': crossed,
            'split_counts': {name: len(indices) for name, indices in auditor.split_indices_.items()},
            'performance': auditor.evaluate(),
            'elapsed_seconds': time.perf_counter()-clock,
            'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                            'versions': {name: version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'shap']}},
            'limitations': ['Synthetic demonstration; not comparative superiority evidence',
                            'Independent-model guarantee is conditional on fixed training data/proposal',
                            'Audit policy controls an observed challenge event, not causal explanation truth',
                            'Three independent complete repeats give only approximate bootstrap uncertainty',
                            'Temporal windows are controlled slices, not actual longitudinal observations']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('benchmarks/advanced_results.json'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False), encoding='utf-8')
    print(args.output)
