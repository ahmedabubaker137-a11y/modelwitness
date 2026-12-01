import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.api import AuditRequest
from modelwitness.ingestion import dataset_quality
from modelwitness.tabular_methods import mlp_integrated_gradients


def test_mean_imputation_uses_training_only_with_passthrough_and_constant_category():
    X, y = make_classification(n_samples=160, n_features=3, n_redundant=0, random_state=8)
    frame = pd.DataFrame(X, columns=list('abc'))
    frame.loc[::7, 'a'] = np.nan
    frame['group'] = np.where(frame.b > 0, 'A', 'B').astype(object)
    frame.loc[::3, 'group'] = np.nan
    options = {'numeric_imputation': 'mean', 'scale_numeric': False,
               'categorical_imputation': 'constant', 'categorical_fill_value': 'UNOBSERVED'}
    auditor = ModelAuditor(model_families=['logistic'], preprocessing=options).fit(frame, y)
    preprocessor = auditor.deployed_model_.pipeline.named_steps['preprocess']
    numeric = preprocessor.named_transformers_['numeric']
    np.testing.assert_allclose(numeric.named_steps['impute'].statistics_, auditor.X_train_[list('abc')].mean())
    assert numeric.named_steps['scale'] == 'passthrough'
    assert not np.allclose(numeric.named_steps['impute'].statistics_, frame[list('abc')].mean())
    categorical = preprocessor.named_transformers_['categorical']
    assert categorical.named_steps['impute'].statistics_[0] == 'UNOBSERVED'
    assert 'UNOBSERVED' in categorical.named_steps['encode'].categories_[0]
    json.dumps(auditor.training_diagnostics_, allow_nan=False)
    sampler = auditor.independent_sampler()
    assert sampler.proposal_contract['preprocessing'] == options


@pytest.mark.parametrize('options', [{'arbitrary_transformer': 'package.callable'},
    {'numeric_imputation': 'custom'}, {'scale_numeric': 1},
    {'categorical_imputation': 'mean'}, {'categorical_fill_value': None}])
def test_unsafe_or_unknown_preprocessing_is_rejected(options):
    with pytest.raises(ValueError):
        ModelAuditor(preprocessing=options)
    with pytest.raises(ValueError):
        AuditRequest(dataset_id='a'*32, target='y', preprocessing=options)


def test_training_quality_contains_raw_class_imbalance():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(500, 2)), columns=['amount', 'income'])
    y = np.array(['negative']*480+['positive']*20)
    auditor = ModelAuditor(model_families=['logistic']).fit(X, y)
    assert set(auditor.quality_['class_counts']) == {'negative', 'positive'}
    assert sum(auditor.quality_['class_counts'].values()) == len(auditor.X_train_)
    assert auditor.quality_['minority_fraction'] < .1
    assert any('imbalance' in warning for warning in auditor.quality_['warnings'])


def test_value_equal_target_copy_and_narrow_identifier_warning():
    frame = pd.DataFrame({'target': [0, 1, 0, 1], 'target_copy': [0., 1., 0., 1.],
                           'income': [.14, 1.92, .43, .67], 'customer_id': ['A', 'B', 'C', 'D'],
                           'row_counter': [10, 11, 12, 13]})
    warnings = dataset_quality(frame, target='target')['warnings']
    assert any('target_copy: duplicates target' in warning for warning in warnings)
    assert any('customer_id: unique per row' in warning for warning in warnings)
    assert any('row_counter: unique per row' in warning for warning in warnings)
    assert not any('income' in warning for warning in warnings)


def test_unscaled_calibrated_mlp_gradient_matches_probability_and_completeness():
    X, y = make_classification(n_samples=160, n_features=4, random_state=4)
    auditor = ModelAuditor(model_families=['mlp'], preprocessing={'scale_numeric': False},
        hyperparameters={'mlp': {'activation': 'tanh', 'max_iter': 1500}}, random_state=4).fit(pd.DataFrame(X, columns=list('abcd')), y)
    query = auditor.X_test_.head(2)
    result = mlp_integrated_gradients(auditor, query, steps=512)
    np.testing.assert_allclose(result['probabilities'], auditor.models_['mlp'].predict_proba(query)[:, 1], atol=1e-9)
    assert max(abs(np.array(result['completeness_residual']))) < 1e-4


def test_unscaled_numeric_onnx_export_preserves_pipeline_and_probabilities(tmp_path):
    pytest.importorskip('skl2onnx')
    X, y = make_classification(n_samples=160, n_features=3, n_redundant=0, random_state=8)
    auditor = ModelAuditor(model_families=['logistic'], preprocessing={'scale_numeric': False}).fit(
        pd.DataFrame(X, columns=list('abc')), y)
    path = tmp_path / 'unscaled.onnx'
    exported = auditor.save_model(path)
    restored = auditor.load_model(path, trusted_sha256=exported['sha256'], backend='reference')
    np.testing.assert_allclose(restored.predict_proba(auditor.X_test_),
                               auditor.deployed_model_.predict_proba(auditor.X_test_), atol=2e-5)
    assert auditor.deployed_model_.pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale'] == 'passthrough'
