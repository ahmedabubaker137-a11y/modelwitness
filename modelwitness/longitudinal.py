"""Temporal retraining and balanced crossed-source explanation experiments.

The six-factor decomposition is empirical functional ANOVA over a designed product
grid. Its sources are not assumed independent in observed production data; all
interaction cells are measured and retained. Repeat uncertainty is approximate.
"""

import hashlib
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from .auditor import ModelAuditor, _ProbabilityModel
from .stats import cluster_bootstrap_mean, crossed_decomposition


@dataclass
class TemporalSnapshot:
    name: str
    auditor: ModelAuditor
    trained_rows: int
    source: str


def retrain_snapshots(windows, *, auditor_options=None, seed=42):
    """Train separate chronological-window models supplied as ``name: (X,y)``.

    The caller defines chronological windows and protects final-evaluation rows.
    This routine never invents temporal ordering from shuffled observations.
    """
    if not isinstance(windows, dict) or not windows:
        raise ValueError('Provide named historical training windows')
    options = dict(auditor_options or {})
    options.pop('random_state', None)
    rng = np.random.default_rng(seed)
    snapshots = []
    for name, (X, y) in windows.items():
        auditor = ModelAuditor(random_state=int(rng.integers(0, 2**31-4)), **options).fit(X, y)
        snapshots.append(TemporalSnapshot(str(name), auditor, len(X), 'caller-defined chronological window'))
    return snapshots


def verify_temporal(auditor, X, snapshots, *, shifted=False, **kwargs):
    """Verify with previous deployed models on one frozen current reference."""
    frame = auditor._frame(X)
    if len(frame) != 1 or not snapshots:
        raise ValueError('Temporal verification requires one row and >=1 snapshot')
    values, metadata = [], []
    for snapshot in snapshots:
        historical = snapshot.auditor
        if historical.feature_names_ != auditor.feature_names_ or historical.classes_ != auditor.classes_:
            raise ValueError('Temporal comparison requires identical raw features and target-class semantics')
        values.append(auditor._attributions(historical.deployed_model_, frame, auditor.reference_)[0])
        metadata.append({'name': snapshot.name, 'experiment_id': historical.experiment_id_,
                          'probability': float(historical.deployed_model_.predict_proba(frame)[0, 1]),
                          'deployed_model': historical.deployed_name_, 'trained_rows': snapshot.trained_rows})
    result = auditor.verify(frame, shifted=shifted, temporal_attributions=np.stack(values), **kwargs)
    result['temporal_snapshots'] = metadata
    result['temporal_scope'] = 'Observed historical models at the fixed current query/reference; no future-time certificate'
    return result


def _fit_retrained(auditor, family, frame, y, bootstrap, seed):
    width = len(auditor.numeric_) + sum(max(1, frame[name].nunique()) for name in auditor.categorical_)
    if auditor.preprocessing['categorical_imputation'] == 'constant':
        fill = auditor.preprocessing['categorical_fill_value']
        width += int(sum(frame[name].isna().any() and fill not in frame[name].dropna().values
                         for name in auditor.categorical_))
    if len(bootstrap)*width > auditor.max_dense_cells:
        raise ValueError('Temporal retraining dense expansion exceeds max_dense_cells')
    estimator = auditor._estimator(family, training_rows=len(bootstrap))
    supported = estimator.get_params(deep=False)
    params = dict(auditor.hyperparameters.get(family, {}))
    if 'random_state' in supported:
        params['random_state'] = seed
    elif 'random_seed' in supported:
        params['random_seed'] = seed
    estimator.set_params(**params)
    preprocess = clone(auditor.deployed_model_.pipeline.named_steps['preprocess'])
    pipeline = Pipeline([('preprocess', preprocess), ('model', estimator)])
    pipeline.fit(frame.iloc[bootstrap], y[bootstrap])
    model = _ProbabilityModel(pipeline, max_dense_cells=auditor.max_dense_cells, encoded_width=width)
    if auditor.probability_calibration:
        model.calibrate(*auditor.splits_['calibration'])
    return model


def collect_crossed_experiment(auditor, X, temporal_data, *, families=('logistic', 'extra_trees'),
                               retrain_levels=2, input_levels=2,
                               methods=('marginal_replacement', 'shap_permutation'),
                               references=None, repeats=3, severity=.1, seed=952,
                               bootstrap_repeats=500):
    """Measure six crossed sources with all interactions, on a single fixed query.

    Axes: architecture, input, retraining, temporal training window, explanation
    method, reference distribution. At least two levels per source and two complete
    independent randomized repeats are required. Each repeat draws new stratified
    bootstrap training indices and constrained input perturbations. Fixed windows,
    families and reference levels are design constants. LIME slopes are rejected
    because they do not share the probability-contribution estimand.
    """
    query = auditor._frame(X)
    if len(query) != 1 or not 2 <= repeats <= 30 or not 2 <= retrain_levels <= 10 or not 2 <= input_levels <= 20:
        raise ValueError('Use one query, 2..30 repeats, 2..10 retraining and 2..20 input levels')
    if len(families) < 2 or len(set(families)) != len(families) or len(methods) < 2 or len(set(methods)) != len(methods):
        raise ValueError('At least two unique architecture and method levels required')
    if not set(methods).issubset({'marginal_replacement', 'shap_permutation'}):
        raise ValueError('Use compatible probability contributions: marginal_replacement and shap_permutation')
    if not isinstance(temporal_data, dict) or len(temporal_data) < 2:
        raise ValueError('Provide >=2 named temporal training windows, not inferred time labels')
    if references is None:
        references = {'training_reference': auditor.reference_, 'alternate_reference': auditor.fidelity_reference_}
    if len(references) < 2:
        raise ValueError('Provide >=2 named compatible reference distributions')
    refs = {str(name): auditor._frame(frame) for name, frame in references.items()}
    windows = {}
    for name, (frame, labels) in temporal_data.items():
        frame = auditor._frame(frame)
        labels = np.asarray(labels)
        if labels.shape != (len(frame),) or pd.isna(labels).any() or set(np.unique(labels)) != set(auditor.classes_):
            raise ValueError('Every window needs matching binary labels and identical class semantics')
        windows[str(name)] = (frame, (labels == auditor.classes_[1]).astype(int))
    shape = (len(families), input_levels, retrain_levels, len(windows), len(methods), len(refs))
    cells = int(np.prod(shape))
    if cells * repeats > 20_000:
        raise ValueError('Crossed experiment exceeds 20000 cells; reduce levels or repeats')
    factor_names = ['model', 'input', 'retraining', 'temporal', 'method', 'reference']
    rng = np.random.default_rng(seed)
    tensors, repeat_seeds, training_records = [], [], []
    window_names, reference_names = list(windows), list(refs)
    for repeat in range(repeats):
        repeat_seed = int(rng.integers(0, 2**31-1))
        repeat_seeds.append(repeat_seed)
        local_rng = np.random.default_rng(repeat_seed)
        retraining_seeds = local_rng.integers(0, 2**31-1, size=retrain_levels).tolist()
        method_seed = int(local_rng.integers(0, 2**31-1))
        # Each row is an independent donor-based draw conditional on the query.
        perturbations = auditor.perturb(query, n=input_levels, severity=severity,
                                        seed=int(local_rng.integers(0, 2**31-1)))
        values = np.zeros(shape + (len(auditor.feature_names_),))
        for architecture, retraining, temporal in product(range(len(families)), range(retrain_levels), range(len(windows))):
            frame, labels = windows[window_names[temporal]]
            training_seed = int(retraining_seeds[retraining])
            # A retraining level uses the same seed and bootstrap intervention
            # across architectures. Time windows retain their own row identities.
            training_rng = np.random.default_rng(training_seed)
            # Preserve both classes within bootstrap training, but make no iid
            # data-sampling inference from this designed retraining intervention.
            bootstrap = np.concatenate([training_rng.choice(np.flatnonzero(labels == klass),
                size=int((labels == klass).sum()), replace=True) for klass in (0, 1)])
            model = _fit_retrained(auditor, families[architecture], frame, labels, bootstrap, training_seed)
            training_records.append({'repeat': repeat, 'model': families[architecture],
                                      'retraining_level': retraining, 'temporal': window_names[temporal],
                                      'training_seed': training_seed, 'training_rows': len(bootstrap),
                                      'bootstrap_sha256': hashlib.sha256(bootstrap.tobytes()).hexdigest(),
                                      'window_sha256': hashlib.sha256(frame.to_csv(index=False).encode()+labels.tobytes()).hexdigest()})
            for method, reference in product(range(len(methods)), range(len(refs))):
                background = refs[reference_names[reference]]
                if methods[method] == 'marginal_replacement':
                    attribution = auditor._attributions(model, perturbations, background)
                else:
                    from .explainers import shap_explain
                    attribution = np.asarray(shap_explain(model, perturbations, background,
                        seed=method_seed)['attributions'])
                values[architecture, :, retraining, temporal, method, reference] = attribution
        tensors.append(values)
    tensor = np.stack(tensors)
    feature_results = []
    for j, feature in enumerate(auditor.feature_names_):
        decompositions = [crossed_decomposition(values[..., j], factor_names) for values in tensors]
        components = {}
        for component in decompositions[0]['components']:
            component_values = [d['components'][component] for d in decompositions]
            components[component] = cluster_bootstrap_mean(component_values, repeats=bootstrap_repeats,
                seed=seed+j, confidence_level=auditor.config.confidence_level)
        feature_results.append({'feature': feature, 'repeat_decompositions': decompositions,
                                'component_uncertainty': components})
    return {'factor_names': factor_names, 'shape': list(shape), 'repeats': repeats,
            'repeat_seeds': repeat_seeds, 'training_records': training_records,
            'levels': {'model': list(families), 'input': list(range(input_levels)),
                       'retraining': list(range(retrain_levels)), 'temporal': window_names,
                       'method': list(methods), 'reference': reference_names},
            'features': feature_results, 'attribution_tensor': tensor.tolist(),
            'scope': 'Designed complete six-factor product grid, empirical probability-scale attribution variability',
            'limitations': ['Functional ANOVA components describe this uniform product design, not causal sources',
                            'All interactions retained; observational sources need not be independent',
                            'Bootstrap intervals approximate repeat-mean uncertainty, not exact random-effects intervals',
                            'Few repeats yield unstable uncertainty estimates; increase repeats for substantive studies',
                            'Temporal windows must be defined by the caller and may overlap',
                            'SHAP and replacement use compatible units but different attribution functionals',
                            'Method randomness contributes to repeat variability and interactions']}
