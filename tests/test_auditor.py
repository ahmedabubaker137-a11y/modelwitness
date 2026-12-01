import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness.auditor import ModelAuditor
from modelwitness.ingestion import dataset_quality, load_dataset


@pytest.fixture(scope='module')
def auditor():
    X, y = make_classification(n_samples=160, n_features=4, n_informative=2, random_state=7)
    frame = pd.DataFrame(X, columns=['a', 'b', 'c', 'd'])
    frame['group'] = np.where(frame.a > 0, 'A', 'B')
    frame.loc[0, 'a'] = np.nan
    return ModelAuditor(model_families=['logistic', 'extra_trees'], n_perturbations=3,
                        n_reference=3, performance_tolerance=.5).fit(frame, y)


def test_disjoint_splits_and_references(auditor):
    splits = [set(v) for v in auditor.split_indices_.values()]
    assert sum(map(len, splits)) == len(set.union(*splits)) == 160
    assert not set(auditor.reference_indices_) & set(auditor.fidelity_reference_indices_)
    assert set(auditor.reference_indices_) <= set(auditor.split_indices_['train'])


def test_empirical_verification_never_fabricates_confidence(auditor):
    result = auditor.verify(auditor.X_test_.head(1))
    assert result['verified_reasons'] == []
    assert all(item['model_lower_bound'] is None for item in result['features'])
    assert 0 <= result['probability'] <= 1
    assert np.asarray(result['all_attributions']).shape == (2, 5)


def test_perturbation_constraints(auditor):
    row = auditor.X_test_.head(1)
    proposals = auditor.perturb(row, severity=.5, n=20, immutable=['a', 'group'],
                                bounds={'b': [0, .1]}, dependency_validator=lambda x: x.b >= 0)
    assert len(proposals)
    assert (proposals.a == row.a.iloc[0]).all()
    assert (proposals.group == row.group.iloc[0]).all()
    assert proposals.b.between(0, .1).all()


def test_real_explanation_and_evaluation(auditor):
    result = auditor.explain(auditor.X_test_.head(2))
    assert np.asarray(result['attributions']).shape == (2, 5)
    assert all(0 <= v['accuracy'] <= 1 for v in auditor.evaluate().values())
    with pytest.raises(ValueError):
        auditor.verify(pd.DataFrame({'wrong': [1]}))


def test_ingestion_limits_and_leakage(tmp_path):
    path = tmp_path / 'data.csv'
    frame = pd.DataFrame({'feature': [0, 1, 1], 'target': [0, 1, 1]})
    frame.to_csv(path, index=False)
    assert load_dataset(path).equals(frame)
    assert any('duplicates target' in item for item in dataset_quality(frame, target='target')['warnings'])
    with pytest.raises(ValueError):
        load_dataset(path, max_bytes=2)


def test_analytics_wrappers(auditor, tmp_path):
    X = auditor.X_test_.dropna()
    result = auditor.counterfactual(X.head(1), immutable=['a'])
    for candidate in result['candidates']:
        assert candidate['features']['a'] == X.a.iloc[0]
    assert isinstance(auditor.detect_drift(X)['shifted'], bool)
    fairness = auditor.evaluate_fairness(auditor.X_test_, auditor.classes_[0] + auditor.y_test_,
                                        auditor.X_test_.group)
    assert fairness
    assert auditor.stress_test(X.head(5), severity=.1)['scenarios']
    assert auditor.generate_report(tmp_path / 'report.json').exists()


def test_train_only_cv_works():
    X, y = make_classification(n_samples=100, n_features=4, random_state=2)
    auditor = ModelAuditor(model_families=['logistic'], optimize=True).fit(X, y)
    assert auditor.compare_models()[0]['cross_validation']['mean_cv_log_loss'] > 0


def test_missing_categorical_query_accepts_string_donors(auditor):
    row = auditor.X_test_.head(1).copy()
    row['group'] = np.nan
    assert auditor.verify(row)['probability'] >= 0
    proposals = auditor.perturb(row, severity=1., n=20)
    assert proposals.group.dtype == object


def test_default_model_selection_skips_expensive_svm_with_diagnostics():
    X, y = make_classification(n_samples=100, n_features=4, random_state=23)
    auditor = ModelAuditor(svm_max_train_rows=10, n_reference=2, n_perturbations=2).fit(X, y)
    assert 'svm' not in auditor.models_ and 'svm' not in auditor.model_families
    assert auditor.training_diagnostics_['skipped_models'][0]['family'] == 'svm'
    assert len(auditor.training_diagnostics_['active_models']) == 4
    with pytest.raises(ValueError, match='Explicit SVM'):
        ModelAuditor(model_families=['svm'], svm_max_train_rows=10).fit(X, y)


def test_dense_categorical_expansion_rejected_before_fit():
    frame = pd.DataFrame({'a': [f'category-{i%30}' for i in range(100)],
                          'b': [f'category-{i%25}' for i in range(100)]})
    auditor = ModelAuditor(model_families=['logistic'], max_dense_cells=100)
    with pytest.raises(ValueError, match='before fitting'):
        auditor.fit(frame, np.tile([0, 1], 50))
    assert auditor.training_diagnostics_['estimated_train_cells'] > 100
    assert not hasattr(auditor, 'models_')


def test_duplicate_or_empty_model_family_requests_are_rejected():
    for families in [[], ['logistic', 'logistic']]:
        with pytest.raises(ValueError, match='unique'):
            ModelAuditor(model_families=families)


def test_fitted_model_dense_prediction_budget_is_enforced(auditor):
    model = auditor.deployed_model_
    previous = model.max_dense_cells
    model.max_dense_cells = 1
    try:
        with pytest.raises(ValueError, match='Dense prediction'):
            model.predict_proba(auditor.X_test_)
    finally:
        model.max_dense_cells = previous
