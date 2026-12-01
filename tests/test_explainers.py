import numpy as np
import pandas as pd
import pytest

from modelwitness.explainers import (
    global_permutation_importance,
    lime_explain,
    pdp_ice,
    shap_explain,
)


def additive_predictor(frame):
    p = .5 + .1*frame['positive'].to_numpy() - .05*frame['negative'].to_numpy()
    return np.column_stack([1-p, p])


@pytest.fixture
def design():
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.uniform(-1, 1, (100, 3)), columns=['positive', 'negative', 'unused'])


def test_shap_recovers_probability_additive_effects(design):
    pytest.importorskip('shap')
    query = pd.DataFrame([[.8, .6, .2]], columns=design.columns)
    result = shap_explain(additive_predictor, query, design, max_evals=7)
    values = np.asarray(result['attributions'])[0]
    expected = (.8-design.positive.mean())*.1, -(.6-design.negative.mean())*.05, 0.
    np.testing.assert_allclose(values, expected, atol=1e-7)
    np.testing.assert_allclose(values.sum()+result['base_values'][0], result['probabilities'][0])


def test_lime_direction_and_comparability(design):
    pytest.importorskip('lime')
    result = lime_explain(additive_predictor, design.head(1), design, num_samples=2000)
    coefficients = result['coefficients'][0]
    assert coefficients[0] > 0 and coefficients[1] < 0
    assert abs(coefficients[2]) < .001
    assert result['surrogate_r2'][0] > .95
    assert not result['ere_compatible']
    assert 'attributions' not in result


def test_adapters_reject_incompatible_feature_schema(design):
    with pytest.raises(ValueError, match='numeric'):
        shap_explain(additive_predictor, design.assign(unused='a').head(1), design.assign(unused='a'))
    with pytest.raises(ValueError, match='max_evals'):
        shap_explain(additive_predictor, design.head(1), design, max_evals=1)


def test_ice_and_permutation_have_known_behavior(design):
    result = pdp_ice(additive_predictor, design.head(20), 'positive', grid=[-.5, 0., .5])
    np.testing.assert_allclose(np.diff(result['pdp']), [.05, .05])
    labels = (additive_predictor(design)[:, 1] >= .5).astype(int)
    importance = global_permutation_importance(additive_predictor, design, labels, n_repeats=5)
    assert importance['mean'][0] > importance['mean'][2]
    assert importance['mean'][2] == 0
