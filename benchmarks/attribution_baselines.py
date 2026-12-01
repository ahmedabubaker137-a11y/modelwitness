"""Run: python benchmarks/attribution_baselines.py --output benchmarks/attribution_results.json.

Compares explanation diagnostics, not a superiority test or ground-truth causal
correctness. LIME coefficient rankings are descriptive and method-specific.
"""

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.explainers import lime_explain, shap_explain


def run(seed=42):
    X, y = make_classification(n_samples=300, n_features=4, n_informative=2,
                               n_redundant=1, random_state=seed)
    X = pd.DataFrame(X, columns=['feature_a', 'feature_b', 'feature_c', 'feature_d'])
    auditor = ModelAuditor(model_families=['logistic', 'extra_trees'], n_reference=8,
                           random_state=seed, performance_tolerance=.1).fit(X, y)
    query = auditor.X_test_.head(3)
    methods, raw = {}, {}
    adapters = {
        'marginal_replacement': lambda frame: {'attributions': auditor._attributions(auditor.deployed_model_, frame).tolist()},
        'shap_permutation': lambda frame: shap_explain(auditor.deployed_model_, frame, auditor.reference_, seed=seed),
        'lime_continuous': lambda frame: lime_explain(auditor.deployed_model_, frame, auditor.X_train_, num_samples=1000, seed=seed),
    }
    perturbed = pd.concat([auditor.perturb(query.iloc[[i]], n=1, severity=.1) for i in range(len(query))], ignore_index=True)
    for name, explain in adapters.items():
        clock = time.perf_counter()
        original, changed = explain(query), explain(perturbed)
        key = 'coefficients' if name == 'lime_continuous' else 'attributions'
        base, alternate = np.asarray(original[key]), np.asarray(changed[key])
        correlation = [float(spearmanr(abs(a), abs(b)).statistic) for a, b in zip(base, alternate, strict=True)]
        top_stable = np.argmax(abs(base), axis=1) == np.argmax(abs(alternate), axis=1)
        methods[name] = {'wall_seconds': time.perf_counter()-clock,
                         'mean_perturbation_rank_correlation': float(np.mean(correlation)),
                         'top_1_retention': float(top_stable.mean()),
                         'direction_retention': float((np.sign(base) == np.sign(alternate)).mean()),
                         'coefficient_not_contribution': name == 'lime_continuous'}
        raw[name] = {'original': original, 'perturbed': changed}
    deletion = np.asarray(raw['marginal_replacement']['original']['attributions'])
    for name, metrics in methods.items():
        key = 'coefficients' if name == 'lime_continuous' else 'attributions'
        values = np.asarray(raw[name]['original'][key])
        metrics['magnitude_rank_correlation_with_replacement'] = [
            float(np.corrcoef(rankdata(abs(a)), rankdata(abs(b)))[0, 1]) for a, b in zip(values, deletion, strict=True)]
    return {'seed': seed, 'dataset': 'synthetic classification, 300 rows, 4 features, one redundant',
            'query_count': len(query), 'deployed_model': auditor.deployed_name_,
            'performance': auditor.evaluate(), 'methods': methods, 'raw': raw,
            'environment': {'python': platform.python_version(), 'versions': {p: version(p) for p in ['numpy', 'scikit-learn', 'shap', 'lime']}},
            'limitations': ['Three queries are a demonstration, not an inferential sample',
                            'LIME slopes are not attribution contributions; cross-method ranks are descriptive only',
                            'No causal explanation ground truth; no superiority claim',
                            'Each method uses its native neighborhood/masking design; differences are not controlled causal method effects']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('benchmarks/attribution_results.json'))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False), encoding='utf-8')
    print(args.output)
