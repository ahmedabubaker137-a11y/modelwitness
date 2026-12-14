"""Paired empirical interventions with frozen training/evaluation partitions."""

from __future__ import annotations

import hashlib
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone

from .auditor import _metrics, _ProbabilityModel

if TYPE_CHECKING:
    from .auditor import ModelAuditor

Intervention = Literal['input', 'retraining', 'hyperparameters', 'reference', 'method', 'temporal']
KINDS = ('input', 'retraining', 'hyperparameters', 'reference', 'method', 'temporal')


@dataclass(frozen=True)
class InterventionPlan:
    """Predeclared bounded experiments; evaluation results never select variants."""

    kinds: tuple[Intervention, ...] = ('input', 'retraining', 'hyperparameters', 'reference', 'method', 'temporal')
    repeats: int = 2
    max_cases: int = 8
    verification_cases: int = 4
    seed: int = 714

    def __post_init__(self) -> None:
        if not self.kinds or len(set(self.kinds)) != len(self.kinds) or set(self.kinds) - set(KINDS):
            raise ValueError('Choose unique supported intervention kinds')
        for name, value, high in [('repeats', self.repeats, 3), ('max_cases', self.max_cases, 40),
                                  ('verification_cases', self.verification_cases, self.max_cases)]:
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= high:
                raise ValueError(f'{name} must be in 1..{high}')
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= 2**31-1000:
            raise ValueError('Invalid intervention seed')


def _hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def _fit_variant(auditor: ModelAuditor, seed: int, kind: str,
                 repeat: int, repeats: int) -> tuple[ModelAuditor, dict[str, Any]]:
    variant = copy(auditor)
    variant.models_, variant.model_results_ = {}, []
    rng = np.random.default_rng(seed)
    indices = np.arange(len(auditor.X_train_))
    if kind == 'retraining':
        indices = np.concatenate([rng.choice(np.flatnonzero(auditor.y_train_ == label),
            int((auditor.y_train_ == label).sum()), replace=True) for label in (0, 1)])
    elif kind == 'temporal':
        order = np.argsort(auditor.split_indices_['train'])
        count = max(12, int(len(order)*(.6+.3*repeat/max(1, repeats-1))))
        indices = order[:count]
    if len(indices) < 12 or len(np.unique(auditor.y_train_[indices])) != 2:
        raise ValueError('Training window requires >=12 rows and both classes')
    changes: dict[str, dict[str, Any]] = {}
    for name, original in auditor.models_.items():
        pipeline = clone(original.pipeline)
        estimator = pipeline.named_steps['model']
        parameters = estimator.get_params(deep=False)
        update: dict[str, Any] = {}
        if 'random_state' in parameters:
            update['random_state'] = seed
        elif 'random_seed' in parameters:
            update['random_seed'] = seed
        if kind == 'hyperparameters':
            if 'C' in parameters:
                update['C'] = max(.001, float(parameters['C'])/10)
            elif 'min_samples_leaf' in parameters:
                update['min_samples_leaf'] = min(50, max(2, int(parameters['min_samples_leaf'])*2))
            elif 'alpha' in parameters:
                update['alpha'] = max(.001, float(parameters['alpha'])*10)
            elif 'max_leaf_nodes' in parameters:
                update['max_leaf_nodes'] = max(2, int(parameters['max_leaf_nodes'])//2)
            elif 'max_depth' in parameters:
                update['max_depth'] = max(1, int(parameters['max_depth'] or 4)-1)
            elif 'depth' in parameters:
                update['depth'] = max(1, int(parameters['depth'])-1)
            elif 'learning_rate' in parameters:
                update['learning_rate'] = max(.001, float(parameters['learning_rate'])/2)
            else:
                raise ValueError(f'No declared hyperparameter intervention for {name}')
        estimator.set_params(**update)
        changes[name] = update
        pipeline.fit(auditor.X_train_.iloc[indices], auditor.y_train_[indices])
        model = _ProbabilityModel(pipeline, max_dense_cells=auditor.max_dense_cells,
                                  encoded_width=auditor.encoded_width_)
        if auditor.probability_calibration:
            model.calibrate(*auditor.splits_['calibration'])
        variant.models_[name] = model
        xval, yval = auditor.splits_['validation']
        variant.model_results_.append({'name':name, 'validation':_metrics(yval, model.predict_proba(xval)[:, 1]),
                                       'cross_validation':None})
    variant.deployed_name_ = max(variant.model_results_, key=lambda r:r['validation']['accuracy'])['name']
    best = max(r['validation']['accuracy'] for r in variant.model_results_)
    variant.eligible_models_ = [r['name'] for r in variant.model_results_
        if r['validation']['accuracy'] >= best-auditor.performance_tolerance-1e-12]
    for row in variant.model_results_:
        row['eligible'], row['deployed'] = row['name'] in variant.eligible_models_, row['name'] == variant.deployed_name_
    variant.deployed_model_ = variant.models_[variant.deployed_name_]
    return variant, {'source_partition':'original train',
        'original_row_indices':[auditor.split_indices_['train'][int(i)] for i in indices],
        'calibration_partition':'original calibration', 'selection_partition':'original validation',
        'parameter_changes':changes, 'seed':seed}


def _summary(auditor: ModelAuditor, frame: pd.DataFrame, labels: np.ndarray | None,
             count: int, temporal: np.ndarray | None = None,
             verification_options: dict[str, Any] | None = None) -> dict[str, Any]:
    p = auditor.deployed_model_.predict_proba(frame)[:, 1]
    values = auditor._attributions(auditor.deployed_model_, frame)
    audits = [auditor.verify(frame.iloc[[i]], temporal_attributions=None if temporal is None else temporal[:, i, :],
              **(verification_options or {}))
              for i in range(min(len(frame), count))]
    return {'mean_probability':float(p.mean()), 'mean_confidence':float(np.maximum(p, 1-p).mean()),
        'probabilities':p.tolist(), 'attributions':values.tolist(),
        'feature_importance':dict(zip(auditor.feature_names_, abs(values).mean(axis=0).tolist(), strict=True)),
        'empirical_support_coverage':float(np.mean([bool(a['empirically_supported_reasons']) for a in audits])),
        'formal_verification_coverage':float(np.mean([bool(a['verified_reasons']) for a in audits])),
        'verification_cases':len(audits), 'verification':audits,
        'performance':None if labels is None else _metrics(labels, p),
        'deployed_model':auditor.deployed_name_, 'eligible_models':list(auditor.eligible_models_),
        'reference_sha256':_hash(auditor.reference_), 'explanation_scale':'P(class=1) marginal replacement effects'}


def _paired(before: dict[str, Any], after: dict[str, Any], top_k: int) -> dict[str, float]:
    a, b = np.asarray(before['attributions']), np.asarray(after['attributions'])
    top = np.argsort(-abs(a), axis=1, kind='stable')[:, :top_k]
    changed = np.argsort(-abs(b), axis=1, kind='stable')[:, :top_k]
    retention = [np.mean([j in changed[i] and a[i, j]*b[i, j] > 0 for j in features])
                 for i, features in enumerate(top)]
    correlations = []
    for first, second in zip(a, b, strict=True):
        x, y = rankdata(abs(first)), rankdata(abs(second))
        correlations.append(float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else 0.)
    return {'decision_change_rate':float(np.mean((np.asarray(before['probabilities']) >= .5) !=
                                                 (np.asarray(after['probabilities']) >= .5))),
        'signed_top_k_retention':float(np.mean(retention)), 'mean_magnitude_rank_correlation':float(np.mean(correlations)),
        'mean_absolute_attribution_change':float(np.mean(abs(a-b)))}


def run_interventions(auditor: ModelAuditor, X: Any = None, y: Any = None, *,
                      plan: InterventionPlan | None = None, severity: float = .1,
                      immutable: tuple[str, ...] | list[str] = (), bounds: Any = None,
                      categorical: Any = None, dependencies: Any = None, actions: Any = None) -> dict[str, Any]:
    """Evaluate declared variants on identical rows; preserve all native units.

    Temporal prefixes use original training-row order. Genuine chronological
    interpretation requires chronological source order, not a generated timestamp.
    """
    plan = plan or InterventionPlan()
    if X is None and y is None:
        y = np.asarray(auditor.classes_)[auditor.y_test_]
    frame = auditor._frame(auditor.X_test_ if X is None else X).head(plan.max_cases)
    labels = None
    if y is not None:
        raw = np.asarray(y)[:len(frame)]
        if len(raw) != len(frame) or pd.isna(raw).any() or set(np.unique(raw))-set(auditor.classes_):
            raise ValueError('Labels must match known evaluation classes and rows')
        labels = (raw == auditor.classes_[1]).astype(int)
    constraints = {'immutable':immutable, 'bounds':bounds, 'categorical':categorical,
                   'dependencies':dependencies, 'actions':actions}
    baseline = _summary(auditor, frame, labels, plan.verification_cases, verification_options=constraints)
    output: dict[str, Any] = {'severity':severity, 'baseline':baseline, 'scenarios':{}, 'interventions':{},
        'evaluation_sha256':_hash(frame), 'evaluation_rows':len(frame),
        'selection':'First declared max_cases rows; identical evaluation rows for every variant',
        'plan':{'kinds':list(plan.kinds), 'repeats':plan.repeats, 'seed':plan.seed},
        'scope':'Paired empirical sensitivity diagnostics; no causal, future-time or iid collection certificate'}
    if 'input' in plan.kinds:
        ordinary = auditor.stress_test(frame, None if labels is None else np.asarray(auditor.classes_)[labels],
            severity=severity, immutable=immutable, bounds=bounds, categorical=categorical, dependencies=dependencies, actions=actions,
            max_verifications=plan.verification_cases, max_explanations=plan.max_cases)
        output['scenarios'], output['input_stress'] = ordinary['scenarios'], ordinary
    for kind in ('retraining', 'hyperparameters', 'reference', 'temporal'):
        if kind not in plan.kinds:
            continue
        variants = []
        for repeat in range(plan.repeats):
            seed, training = plan.seed+repeat, None
            if kind == 'reference':
                variant = copy(auditor)
                positions = [i for i, row in enumerate(auditor.split_indices_['train'])
                             if row not in set(auditor.fidelity_reference_indices_)]
                chosen = np.random.default_rng(seed).choice(positions, min(auditor.n_reference, len(positions)), replace=False)
                variant.reference_ = auditor.X_train_.iloc[chosen].reset_index(drop=True)
            else:
                variant, training = _fit_variant(auditor, seed, kind, repeat, plan.repeats)
            after = _summary(variant, frame, labels, plan.verification_cases, verification_options=constraints)
            record = {'repeat':repeat, 'seed':seed, 'after':after, 'training':training,
                'comparison':_paired(baseline, after, auditor.config.top_k), 'evaluation_sha256':_hash(frame)}
            if kind == 'temporal':
                historical = variant._attributions(variant.deployed_model_, frame, auditor.reference_)
                record['current_with_historical_gate'] = _summary(auditor, frame, labels,
                    plan.verification_cases, temporal=historical[None, :, :], verification_options=constraints)
                record['window_scope'] = 'Ordered original training-row prefix; chronological only when source order is chronological'
            variants.append(record)
        output['interventions'][kind] = variants
    if 'method' in plan.kinds:
        from .constraints import constrained_perturbations
        from .experiments import native_method_diagnostics
        def paired_perturbation(row):
            return constrained_perturbations(row, auditor.X_train_, n=1, severity=severity,
                immutable=immutable, bounds={**auditor.bounds_, **(bounds or {})}, categorical=categorical,
                dependencies=dependencies, actions=actions, seed=plan.seed)
        output['interventions']['method'] = native_method_diagnostics(auditor, frame,
            queries=len(frame), seed=plan.seed, perturbation_factory=paired_perturbation)
        output['method_scope'] = 'SHAP/LIME retain native scales; heterogeneous coefficients are not pooled into probability-effect gates'
    return output
