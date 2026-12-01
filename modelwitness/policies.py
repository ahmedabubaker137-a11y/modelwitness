"""Independent case-level selective-risk calibration for observable audit failures."""

import hashlib
import json
from dataclasses import asdict

import numpy as np

from .engine import support_events
from .stats import calibrate_abstention


def _signature(auditor):
    payload = {'experiment_id': auditor.experiment_id_, 'config': asdict(auditor.config),
               'deployed': auditor.deployed_name_, 'eligible': auditor.eligible_models_,
               'reference': auditor.reference_.to_csv(index=False),
               'fidelity_reference': auditor.fidelity_reference_.to_csv(index=False),
               'models': {name: model.pipeline.get_params(deep=False).__repr__() for name, model in auditor.models_.items()}}
    payload['scoring_protocol'] = {'n_perturbations': auditor.n_perturbations,
        'random_state': auditor.random_state, 'bounds': auditor.bounds_,
        'numeric': auditor.numeric_, 'categorical': auditor.categorical_,
        'n_reference': auditor.n_reference, 'features': auditor.feature_names_,
        'classes': auditor.classes_, 'performance_tolerance': auditor.performance_tolerance,
        'model_families': auditor.model_families}
    payload['scoring_protocol']['preprocessing'] = auditor.preprocessing
    # Training-probe predictions detect common accidental fitted-state mutation.
    payload['training_predictions'] = {name: model.predict_proba(auditor.X_train_).tolist()
                                       for name, model in auditor.models_.items()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class AuditRiskPolicy:
    """Calibrate abstention using cases unseen by every model/selection procedure.

    The controlled event is a defined heldout challenge failure, or an explicitly
    provided binary failure rule. It is NOT ground-truth explanation correctness.
    Rows must be iid/exchangeable with deployment and model/scoring rules frozen.
    """

    def __init__(self, thresholds=(.0, .25, .5, .75, .9), *, risk=.1, alpha=.05,
                 challenge_draws=16, challenge_severity=.1, seed=728,
                 failure_rule=None, failure_description=None):
        grid = np.asarray(thresholds, float)
        if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or ((grid < 0) | (grid > 1)).any():
            raise ValueError('Predeclare a finite threshold grid within [0,1]')
        if not 0 < risk < 1 or not 0 < alpha < 1 or challenge_draws < 1 or not 0 <= challenge_severity <= 1:
            raise ValueError('Invalid risk/challenge configuration')
        if failure_rule is not None and (not callable(failure_rule) or not failure_description):
            raise ValueError('Custom failure_rule needs a callable and a precise failure_description')
        self.thresholds = tuple(float(v) for v in np.unique(grid))
        self.risk, self.alpha = risk, alpha
        self.challenge_draws, self.challenge_severity = challenge_draws, challenge_severity
        self.seed = seed
        self.failure_rule = failure_rule
        self.failure_description = failure_description or ('At least one offered reason fails an independent-reference signed deletion or independent donor-perturbation challenge')

    def _challenge(self, auditor, frame, audit, rng, reference):
        offered = audit['empirically_supported_reasons']
        if not offered:
            return False
        base = np.array([f['attribution'] for f in audit['features']])
        effects = auditor._attributions(auditor.deployed_model_, frame, reference)[0]
        perturbations = auditor.perturb(frame, severity=self.challenge_severity, n=self.challenge_draws,
                                        seed=int(rng.integers(0, 2**31-1)))
        support = support_events(auditor._attributions(auditor.deployed_model_, perturbations), base,
                                 auditor.config.top_k).mean(axis=0)
        for name in offered:
            j = auditor.feature_names_.index(name)
            if effects[j]*base[j] <= 0 or abs(effects[j]) < auditor.config.fidelity_threshold or support[j] < auditor.config.robustness_threshold:
                return True
        return False

    def fit(self, auditor):
        if getattr(auditor, 'policy_holdout_consumed_', False):
            raise ValueError('Audit-policy cases were already consumed; use fresh independent calibration data')
        if 'audit_policy' not in auditor.splits_:
            raise ValueError('Refit with an independent unstratified audit_policy holdout')
        X, y = auditor.splits_['audit_policy']
        if len(X) < 2:
            raise ValueError('At least two independent policy cases required')
        excluded = set(auditor.reference_indices_) | set(auditor.fidelity_reference_indices_)
        remaining = [i for i in auditor.split_indices_['train'] if i not in excluded]
        by_index = {original: position for position, original in enumerate(auditor.split_indices_['train'])}
        if self.failure_rule is None and len(remaining) < 2:
            raise ValueError('Need >=2 unused training reference rows for independent challenge')
        reference = auditor.X_train_.iloc[[by_index[i] for i in remaining[:auditor.n_reference]]]
        # Consume before evaluating to prevent silent retries after examining cases.
        auditor.policy_holdout_consumed_ = True
        self.auditor_ = auditor
        self.signature_ = _signature(auditor)
        self.protocol_signature_ = self._protocol_signature()
        rng = np.random.default_rng(self.seed)
        scores, failures = [], []
        self.records_ = []
        for position in range(len(X)):
            frame = X.iloc[[position]]
            result = auditor.verify(frame)
            score = result['summary_score']/100 if result['empirically_supported_reasons'] else -1.
            if self.failure_rule is not None:
                failed = self.failure_rule(auditor, frame, int(y[position]), result, rng)
                if not isinstance(failed, (bool, np.bool_)):
                    raise ValueError('Failure rule must return one binary Boolean case event')
            else:
                failed = self._challenge(auditor, frame, result, rng, reference)
            scores.append(score)
            failures.append(bool(failed))
            self.records_.append({'score': score, 'failure': bool(failed),
                                  'offered_reasons': result['empirically_supported_reasons']})
        self.calibration_ = calibrate_abstention(scores, failures, self.thresholds,
                                               risk=self.risk, alpha=self.alpha)
        self.calibration_.update({'failure_event': self.failure_description,
                                  'cases': len(X), 'policy_signature': self.signature_,
                                  'split': 'unstratified audit_policy; disjoint from probability calibration',
                                  'assumptions': ['Original cases iid and future cases follow the same distribution',
                                                  'Models, scores, failure rule and threshold grid frozen before policy cases',
                                                  'Per-case challenges use independent randomness conditional on fixed training reference'],
                                  'limitations': ['Challenge error is an observable operational event, not causal explanation truth',
                                                  'Covariate shift, adaptive reuse or model mutation invalidates the policy',
                                                  'Training-prediction fingerprint is a mutation diagnostic, not a cryptographic model-state proof']})
        return self

    def verify(self, X, *, shifted=False):
        if not hasattr(self, 'calibration_'):
            raise ValueError('Fit the policy before verification')
        auditor = self.auditor_
        if _signature(auditor) != self.signature_ or self._protocol_signature() != self.protocol_signature_:
            raise ValueError('Auditor changed after policy calibration; fresh calibration required')
        result = auditor.verify(X, shifted=shifted)
        if isinstance(result, list):
            return [self._apply(row, shifted) for row in result]
        return self._apply(result, shifted)

    def _protocol_signature(self):
        protocol = {'thresholds': self.thresholds, 'risk': self.risk, 'alpha': self.alpha,
                     'challenge_draws': self.challenge_draws, 'challenge_severity': self.challenge_severity,
                     'seed': self.seed, 'failure_description': self.failure_description,
                     'failure_rule_identity': None if self.failure_rule is None else id(self.failure_rule)}
        return hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _apply(self, result, shifted):
        threshold = self.calibration_['threshold']
        score = result['summary_score']/100 if result['empirically_supported_reasons'] else -1.
        accepted = not shifted and threshold is not None and score >= threshold
        return {'accepted': bool(accepted), 'status': 'risk_controlled_challenge_policy' if accepted else 'abstained',
                'audit': result, 'calibration': self.calibration_,
                'offered_reasons': result['empirically_supported_reasons'] if accepted else [],
                'reason': None if accepted else 'No calibrated threshold, insufficient support, or distribution shift'}
