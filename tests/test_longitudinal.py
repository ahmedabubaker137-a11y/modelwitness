import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.longitudinal import collect_crossed_experiment, retrain_snapshots


def test_temporal_retraining_and_full_six_source_grid():
    pytest.importorskip('shap')
    X, y = make_classification(n_samples=160, n_features=3, n_informative=2,
                               n_redundant=0, random_state=12)
    X = pd.DataFrame(X, columns=['a', 'b', 'c'])
    auditor = ModelAuditor(model_families=['logistic'], n_reference=2,
        n_perturbations=2).fit(X, y)
    # These are deliberately controlled windows, not claimed real chronology.
    windows = {'earlier_controlled': (X.iloc[:80], y[:80]), 'later_controlled': (X.iloc[80:], y[80:])}
    snapshots = retrain_snapshots(windows, auditor_options={'model_families': ['logistic'],
                                  'n_reference': 2, 'n_perturbations': 2})
    temporal = auditor.verify_temporal(auditor.X_test_.head(1), snapshots)
    assert temporal['temporal_evidence_available']
    assert len(temporal['temporal_snapshots']) == 2
    result = collect_crossed_experiment(auditor, auditor.X_test_.head(1), windows,
        families=('logistic', 'extra_trees'), repeats=2, bootstrap_repeats=100)
    assert result['shape'] == [2]*6
    assert np.asarray(result['attribution_tensor']).shape == (2, 2, 2, 2, 2, 2, 2, 3)
    for feature in result['features']:
        decomposition = feature['repeat_decompositions'][0]
        assert len(decomposition['components']) == 63
        assert abs(sum(decomposition['components'].values())-decomposition['total_variance']) < 1e-12
        assert decomposition['reconstruction_error'] < 1e-12
        assert 'model:method:reference' in feature['component_uncertainty']
    # Retraining level is a common intervention across architectures.
    records = result['training_records']
    for repeat in range(2):
        subset = [r for r in records if r['repeat'] == repeat and r['retraining_level'] == 0 and r['temporal'] == 'earlier_controlled']
        assert len({r['training_seed'] for r in subset}) == 1
        assert len({r['bootstrap_sha256'] for r in subset}) == 1
