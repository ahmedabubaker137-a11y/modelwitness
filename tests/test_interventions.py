import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.interventions import InterventionPlan


@pytest.fixture
def auditor():
    x, y = make_classification(n_samples=240, n_features=4, n_redundant=0, random_state=183)
    return ModelAuditor(model_families=['logistic', 'extra_trees'], random_state=17,
        top_k=2, n_reference=4, n_perturbations=4,
        hyperparameters={'extra_trees':{'n_estimators':10}}).fit(pd.DataFrame(x, columns=list('abcd')), y)


def test_all_paired_model_interventions_preserve_evaluation_and_training_separation(auditor):
    before = auditor.deployed_model_.predict_proba(auditor.X_test_).copy()
    reference = auditor.reference_.copy()
    result = auditor.intervention_test(plan=InterventionPlan(kinds=('input', 'retraining',
        'hyperparameters', 'reference', 'temporal'), repeats=2, max_cases=3, verification_cases=2))
    assert result['scenarios']
    assert result['evaluation_rows'] == 3
    original_train = set(auditor.split_indices_['train'])
    untouched = set().union(*(set(v) for k, v in auditor.split_indices_.items() if k != 'train'))
    for kind, records in result['interventions'].items():
        assert len(records) == 2
        for record in records:
            assert record['evaluation_sha256'] == result['evaluation_sha256']
            assert record['after']['verification_cases'] == 2
            assert record['after']['performance']['accuracy'] is not None
            if record['training']:
                used = set(record['training']['original_row_indices'])
                assert used <= original_train and not used & untouched
            assert np.isfinite(list(record['comparison'].values())).all()
        if kind == 'hyperparameters':
            changes = records[0]['training']['parameter_changes']
            assert changes['logistic']['C'] == .1
            assert changes['extra_trees']['min_samples_leaf'] == 6
        if kind == 'temporal':
            assert records[0]['current_with_historical_gate']['verification_cases'] == 2
            assert len(records[0]['training']['original_row_indices']) < len(original_train)
    np.testing.assert_allclose(before, auditor.deployed_model_.predict_proba(auditor.X_test_))
    pd.testing.assert_frame_equal(reference, auditor.reference_)
    json.dumps(result, allow_nan=False)


def test_evaluation_labels_do_not_select_or_fit_intervention_models(auditor):
    plan = InterventionPlan(kinds=('retraining',), repeats=1, max_cases=3, verification_cases=1)
    x = auditor.X_test_.head(3)
    y = auditor.y_test_[:3]
    first = auditor.intervention_test(x, y, plan=plan)
    second = auditor.intervention_test(x, 1-y, plan=plan)
    np.testing.assert_allclose(first['interventions']['retraining'][0]['after']['probabilities'],
                               second['interventions']['retraining'][0]['after']['probabilities'])


def test_real_shap_and_lime_intervention_keeps_scales_separate(auditor):
    pytest.importorskip('shap')
    pytest.importorskip('lime')
    result = auditor.intervention_test(plan=InterventionPlan(kinds=('method',), repeats=1,
        max_cases=2, verification_cases=1))
    methods = result['interventions']['method']
    assert methods['shap_permutation']['status'] == 'completed'
    assert methods['lime_continuous']['status'] == 'completed'
    assert methods['shap_permutation']['ere_compatible']
    assert not methods['lime_continuous']['ere_compatible']
    assert methods['shap_permutation']['max_raw_prediction_mismatch'] < 1e-8


def test_plan_rejects_unbounded_or_ambiguous_experiments():
    for options in ({'kinds':()}, {'kinds':('input', 'input')}, {'kinds':('unknown',)},
                    {'max_cases':41}, {'repeats':0}, {'repeats':True}, {'seed':-1},
                    {'max_cases':2, 'verification_cases':3}):
        with pytest.raises(ValueError):
            InterventionPlan(**options)


def test_every_intervention_forwards_declared_feasibility_to_robustness(auditor, monkeypatch):
    original = ModelAuditor.verify
    observed = []
    def checked(self, rows, **options):
        assert options['immutable'] == ['a']
        assert options['actions'] == {'b':'increase'}
        assert options['dependencies'] == [{'left':'b', 'op':'>=', 'value':-100}]
        observed.append(True)
        return original(self, rows, **options)
    monkeypatch.setattr(ModelAuditor, 'verify', checked)
    query = auditor.X_train_.median(numeric_only=True).to_frame().T
    result = auditor.intervention_test(query, plan=InterventionPlan(kinds=('retraining', 'reference', 'method'),
        max_cases=2, verification_cases=1, repeats=1), immutable=['a'], actions={'b':'increase'},
        dependencies=[{'left':'b', 'op':'>=', 'value':-100}])
    assert len(observed) >= 3
    assert result['interventions']['method']['shap_permutation']['status'] == 'completed'


def test_infeasible_method_pair_is_not_padded_with_a_duplicate(auditor):
    query = auditor.X_train_.median(numeric_only=True).to_frame().T
    query['b'] = auditor.X_train_['b'].max()+10
    with pytest.raises(ValueError, match='genuinely feasible paired perturbation'):
        auditor.intervention_test(query, plan=InterventionPlan(kinds=('method',),
            repeats=1, max_cases=1, verification_cases=1), actions={'b':'increase'})
