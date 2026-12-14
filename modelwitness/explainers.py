"""Optional attribution adapters with explicit scale and comparability metadata.

SHAP uses its independent background masking game; LIME coefficients describe a
standardized local surrogate and are deliberately not accepted as ERE reasons.
Neither library implements the Explanation Reliability Engine.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.inspection import permutation_importance


def _numeric_frames(X, reference):
    X, reference = pd.DataFrame(X).copy(), pd.DataFrame(reference).copy()
    if X.empty or reference.empty or list(X.columns) != list(reference.columns):
        raise ValueError('Nonempty input and reference with identical ordered columns required')
    if X.columns.duplicated().any() or len(X) > 50 or len(reference) > 256 or X.shape[1] > 100:
        raise ValueError('Use unique columns, <=50 query rows, <=256 reference rows, <=100 features')
    if len(X.select_dtypes('number').columns) != X.shape[1] or len(reference.select_dtypes('number').columns) != X.shape[1]:
        raise ValueError('Initial optional adapters support numeric raw features only')
    if not np.isfinite(X.to_numpy(float)).all() or not np.isfinite(reference.to_numpy(float)).all():
        raise ValueError('Optional adapters require complete finite numerical data')
    return X, reference


def _probability_function(predict_proba, columns):
    function = predict_proba.predict_proba if hasattr(predict_proba, 'predict_proba') else predict_proba

    def predict(values):
        frame = pd.DataFrame(np.asarray(values), columns=columns)
        result = np.asarray(function(frame), dtype=float)
        if result.shape == (len(frame), 2):
            if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any() or not np.allclose(result.sum(axis=1), 1., atol=1e-7):
                raise ValueError('Predictor must return finite normalized binary probabilities')
            result = result[:, 1]
        if result.shape != (len(frame),) or not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
            raise ValueError('Predictor must return binary probabilities or a P(class=1) vector')
        return result

    return predict


def shap_explain(predict_proba, X, reference, *, max_evals=None, seed=42):
    """Probability-scale permutation SHAP; optional dependency ``modelwitness[explain]``.

    The evaluation budget counts masker evaluations per query, each of which can
    invoke up to ``len(reference)`` prediction rows. Numerical raw columns only.
    """
    X, reference = _numeric_frames(X, reference)
    minimum = 2*X.shape[1]+1
    budget = minimum*5 if max_evals is None else max_evals
    if not isinstance(budget, int) or not minimum <= budget <= 20_000:
        raise ValueError(f'max_evals must be an integer from {minimum} to 20000')
    import shap
    predict = _probability_function(predict_proba, X.columns)
    # Independent masker preserves the exact supplied reference rather than an
    # implicit 100-row subsample, so model-to-model reference scope is explicit.
    masker = shap.maskers.Independent(reference, max_samples=len(reference))
    explainer = shap.PermutationExplainer(predict, masker, seed=seed,
                                         feature_names=list(map(str, X.columns)))
    explanation = explainer(X, max_evals=budget, silent=True)
    return {'method': 'shap_permutation', 'scale': 'P(class=1)', 'features': list(map(str, X.columns)),
            'attributions': np.asarray(explanation.values).tolist(),
            'base_values': np.asarray(explanation.base_values).tolist(),
            'probabilities': predict(X).tolist(), 'seed': seed, 'max_evals': budget,
            'ere_compatible': True,
            'comparison_scope': 'Compare only SHAP with the same masker, raw features, class and reference rows',
            'limitations': ['Marginal masking may break dependencies; Shapley values are not causal effects',
                            'Monte Carlo approximation and method variability require their own analysis']}


def lime_explain(predict_proba, X, reference, *, num_samples=1000, seed=42):
    """LIME continuous surrogate coefficients; intentionally not ERE attributions."""
    X, reference = _numeric_frames(X, reference)
    if not isinstance(num_samples, int) or not 100 <= num_samples <= 20_000:
        raise ValueError('num_samples must be an integer from 100 to 20000')
    from lime.lime_tabular import LimeTabularExplainer
    predict = _probability_function(predict_proba, X.columns)
    explainer = LimeTabularExplainer(reference.to_numpy(float), mode='classification',
        feature_names=list(map(str, X.columns)), discretize_continuous=False,
        random_state=seed, feature_selection='none')

    def probabilities(values):
        p = predict(values)
        return np.column_stack([1-p, p])

    coefficients, intercepts, scores, local_predictions = [], [], [], []
    for row in X.to_numpy(float):
        explanation = explainer.explain_instance(row, probabilities, labels=(1,),
            num_features=X.shape[1], num_samples=num_samples)
        values = np.zeros(X.shape[1])
        for feature, coefficient in explanation.local_exp[1]:
            values[feature] = coefficient
        coefficients.append(values.tolist())
        intercepts.append(float(explanation.intercept[1]))
        scores.append(float(explanation.score))
        local_predictions.append(float(np.asarray(explanation.local_pred).reshape(-1)[0]))
    return {'method': 'lime_continuous', 'features': list(map(str, X.columns)),
            'coefficients': coefficients, 'intercepts': intercepts, 'surrogate_r2': scores,
            'local_predictions': local_predictions, 'probabilities': predict(X).tolist(),
            'seed': seed, 'num_samples': num_samples,
            'scale': 'probability change per standardized feature unit in a local linear surrogate',
            'ere_compatible': False,
            'comparison_scope': 'LIME coefficients are slopes, not signed contributions or SHAP values',
            'limitations': ['Gaussian neighborhoods may be off-manifold',
                            'High surrogate R2 does not establish explanation correctness',
                            'Do not feed these coefficients to ERE as comparable attributions']}


class _ProbabilityClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, predictor):
        self.predictor = predictor
        self.classes_ = np.array([0, 1])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p = self.predictor(X)
        return np.column_stack([1-p, p])

    def predict(self, X):
        return (self.predictor(X) >= .5).astype(int)


def global_permutation_importance(predict_proba, X, y, *, n_repeats=5, seed=42):
    """Accuracy decrease after permuting a raw column on labeled evaluation rows."""
    X = pd.DataFrame(X).copy()
    if X.empty or len(X) > 10_000 or X.shape[1] > 200 or not 1 <= n_repeats <= 100:
        raise ValueError('Use 1..10000 rows, <=200 features and 1..100 repeats')
    y = np.asarray(y)
    if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
        raise ValueError('Labels must be a matching binary vector')
    predictor = _probability_function(predict_proba, X.columns)
    estimator = _ProbabilityClassifier(predictor)
    result = permutation_importance(estimator, X, y, n_repeats=n_repeats,
                                    random_state=seed, scoring='accuracy', n_jobs=1)
    return {'method': 'global_permutation', 'metric': 'accuracy decrease',
            'features': list(map(str, X.columns)), 'mean': result.importances_mean.tolist(),
            'std': result.importances_std.tolist(), 'draws': result.importances.tolist(),
            'ere_compatible': False,
            'limitations': ['Global predictive sensitivity, not a local attribution',
                            'Permutation breaks feature dependencies; standard deviations are not confidence intervals']}


def pdp_ice(predict_proba, X, feature, *, grid=None, grid_size=20):
    """Brute-force raw-feature ICE and PDP on probability scale, without retraining."""
    X = pd.DataFrame(X).copy()
    if X.empty or len(X) > 1000 or feature not in X or not pd.api.types.is_numeric_dtype(X[feature]):
        raise ValueError('Use <=1000 rows and an existing numerical feature')
    if not 2 <= grid_size <= 100:
        raise ValueError('grid_size must be between 2 and 100')
    grid = np.asarray(grid if grid is not None else np.linspace(float(X[feature].quantile(.05)), float(X[feature].quantile(.95)), grid_size), float)
    if grid.ndim != 1 or not 1 <= len(grid) <= 100 or not np.isfinite(grid).all():
        raise ValueError('Provide 1..100 finite grid values')
    predict = _probability_function(predict_proba, X.columns)
    ice = np.column_stack([predict(X.assign(**{feature: value})) for value in grid])
    return {'method': 'pdp_ice', 'feature': str(feature), 'grid': grid.tolist(),
            'ice': ice.tolist(), 'pdp': ice.mean(axis=0).tolist(), 'scale': 'P(class=1)',
            'ere_compatible': False,
            'limitations': ['Replacing one feature can create implausible feature combinations; no causal interpretation']}
