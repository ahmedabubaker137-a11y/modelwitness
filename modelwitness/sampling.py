"""Explicit conditional model-generation distributions, separate from pilot grids.

All inference is conditional on fixed training, probability-calibration and
validation data, the pilot-selected deployment, and the frozen proposal. It is
about algorithmic model-generation randomness, never the theoretical Rashomon set.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline

from .auditor import _ProbabilityModel
from .engine import ExplanationReliabilityEngine


@dataclass(frozen=True)
class ModelProposal:
    """Uniform family/hyperparameter draws and independent training seeds.

    Hyperparameters are immutable triples ``(family, parameter, tuple(values))``.
    Each draw independently samples one value for each applicable parameter.
    The family distribution is uniform over the declared finite family names.
    """

    families: tuple[str, ...] = ('logistic', 'random_forest', 'extra_trees')
    hyperparameter_choices: tuple = (('logistic', 'C', (.1, 1., 10.)),)
    seed: int = 1349

    def __post_init__(self):
        if not isinstance(self.families, tuple) or not self.families or len(set(self.families)) != len(self.families):
            raise ValueError('Declare a nonempty tuple of unique model families')
        if not isinstance(self.hyperparameter_choices, tuple):
            raise TypeError('Hyperparameter distributions must be an immutable tuple')
        for family, parameter, values in self.hyperparameter_choices:
            if family not in self.families or not isinstance(parameter, str) or not isinstance(values, tuple) or not values:
                raise ValueError('Hyperparameter choices must declare family, parameter and a nonempty tuple')
            if any(not isinstance(value, (str, int, float, bool, type(None))) for value in values):
                raise ValueError('Hyperparameter choices must contain immutable scalar values')
        if len({(x[0], x[1]) for x in self.hyperparameter_choices}) != len(self.hyperparameter_choices):
            raise ValueError('Duplicate hyperparameter distribution')
        # Serializability is needed for an inspectable frozen proposal contract.
        json.dumps(asdict(self), allow_nan=False)


@dataclass
class ModelSample:
    """Accepted independent proposal draws; do not replace models after sampling."""

    models: list = field(repr=False)
    records: list[dict]
    proposal: dict
    threshold: float
    proposals_attempted: int
    complete: bool
    experiment_id: str
    query_sha256: str | None = None

    def metadata(self):
        return {key: value for key, value in self.__dict__.items() if key != 'models'}


class IndependentModelSampler:
    def __init__(self, auditor, proposal=None):
        if not hasattr(auditor, 'models_'):
            raise ValueError('Fit a pilot auditor before freezing the proposal')
        self.auditor = auditor
        self.proposal = proposal or ModelProposal()
        self.rng = np.random.default_rng(self.proposal.seed)
        self.experiment_id = auditor.experiment_id_
        self.config = auditor.config
        self.base_hyperparameters = deepcopy(auditor.hyperparameters)
        self.threshold = max(row['validation']['accuracy'] for row in auditor.model_results_) - auditor.performance_tolerance
        self.pilot = auditor.compare_models()
        self._issued = {}
        self._certificate_samples = []
        self.proposal_contract = asdict(self.proposal)
        self.proposal_contract['base_hyperparameters'] = self.base_hyperparameters
        self.proposal_contract['preprocessing'] = deepcopy(auditor.preprocessing)
        self.proposal_contract['eligibility'] = {'metric': 'validation_accuracy', 'minimum': self.threshold,
                                                 'pilot_experiment_id': self.experiment_id}

    def _draw_model(self):
        a = self.auditor
        family = str(self.rng.choice(self.proposal.families))
        seed = int(self.rng.integers(0, 2**31-1))
        params = dict(self.base_hyperparameters.get(family, {}))
        for source_family, parameter, values in self.proposal.hyperparameter_choices:
            if source_family == family:
                value = values[int(self.rng.integers(len(values)))]
                params[parameter] = value
        estimator = a._estimator(family)
        supported = estimator.get_params(deep=False)
        if 'random_state' in supported:
            params['random_state'] = seed
        elif 'random_seed' in supported:
            params['random_seed'] = seed
        estimator.set_params(**params)
        preprocess = clone(a.deployed_model_.pipeline.named_steps['preprocess'])
        pipeline = Pipeline([('preprocess', preprocess), ('model', estimator)])
        pipeline.fit(*a.splits_['train'])
        model = _ProbabilityModel(pipeline, max_dense_cells=a.max_dense_cells,
                                  encoded_width=a.encoded_width_)
        if a.probability_calibration:
            model.calibrate(*a.splits_['calibration'])
        score = float(accuracy_score(a.splits_['validation'][1], model.predict(a.splits_['validation'][0])))
        return model, {'family': family, 'training_seed': seed, 'parameters': params,
                       'validation_accuracy': score}

    def draw(self, n, *, max_proposals=None, query=None):
        """Reject against a frozen validation rule and optionally one fixed decision.

        A fixed accepted sample size is requested; exhausting the proposal budget
        returns incomplete evidence which ``verify`` never treats as a certificate.
        Rejected proposal records are retained so acceptance diagnostics are visible.
        """
        if self.auditor.experiment_id_ != self.experiment_id:
            raise ValueError('Pilot auditor was refitted; freeze a new sampler')
        if not isinstance(n, int) or not 1 <= n <= 1000:
            raise ValueError('Request 1..1000 accepted model draws')
        maximum = max_proposals if max_proposals is not None else 20*n
        if not isinstance(maximum, int) or not n <= maximum <= 100_000:
            raise ValueError('max_proposals must be between n and 100000')
        frame = None if query is None else self.auditor._frame(query)
        if frame is not None and len(frame) != 1:
            raise ValueError('Decision-conditioned sampling supports one fixed query')
        base_decision = self.auditor.deployed_model_.predict(frame)[0] if frame is not None else None
        digest = None if frame is None else hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
        models, records = [], []
        for attempt in range(maximum):
            model, record = self._draw_model()
            eligible = record['validation_accuracy'] >= self.threshold-1e-12
            agreement = frame is None or model.predict(frame)[0] == base_decision
            record.update({'proposal_index': attempt, 'eligible': bool(eligible),
                           'decision_agrees': bool(agreement), 'accepted': bool(eligible and agreement)})
            records.append(record)
            if eligible and agreement:
                models.append(model)
                if len(models) == n:
                    break
        sample = ModelSample(models, records, self.proposal_contract, self.threshold, len(records),
                             len(models) == n, self.experiment_id, digest)
        self._issued[id(sample)] = (tuple(id(model) for model in models), sample.complete, digest)
        return sample

    def verify(self, X, sample, *, perturbation_severity=.04, immutable=(), bounds=None,
               dependency_validator=None, shifted=False, temporal_attributions=None,
               perturbation_draws=None, _stage_config=None):
        a = self.auditor
        frame = a._frame(X)
        if len(frame) != 1 or sample.experiment_id != a.experiment_id_:
            raise ValueError('Use one query and a sample from the current pilot')
        if a.config != self.config:
            raise ValueError('Verification config changed after proposal freezing; start a new independent sampler')
        issued = self._issued.get(id(sample))
        if issued != (tuple(id(model) for model in sample.models), sample.complete, sample.query_sha256):
            raise ValueError('Sample was not issued by this sampler or its accepted draws were altered')
        digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
        if sample.query_sha256 is not None and digest != sample.query_sha256:
            raise ValueError('Decision-conditioned sample cannot be reused for another query')
        if sample.complete and any(previous is sample for previous in self._certificate_samples):
            raise ValueError('This sample already issued a formal assessment; predeclare stages instead of repeatedly checking new perturbations')
        if not sample.models:
            raise ValueError('No accepted models; increase the fixed proposal budget or revise a new pilot')
        base = a._attributions(a.deployed_model_, frame)[0]
        values = np.stack([a._attributions(model, frame)[0] for model in sample.models])
        decision = a.deployed_model_.predict(frame)[0]
        mask = np.array([model.predict(frame)[0] == decision for model in sample.models], bool)
        perturbation_seed = int(self.rng.integers(0, 2**31-1))
        perturbations = a.perturb(frame, severity=perturbation_severity, immutable=immutable,
                                 bounds=bounds, dependency_validator=dependency_validator,
                                 seed=perturbation_seed, n=perturbation_draws)
        perturb_values = a._attributions(a.deployed_model_, perturbations) if len(perturbations) else np.empty((0, len(base)))
        contract = {'independent_draws': True, 'frozen_eligibility': True,
                    'independent_perturbations': True,
                    'description': 'iid algorithmic proposal draws conditioned on frozen validation eligibility and deployed decision; fixed data, independent seeds',
                    'proposal': sample.proposal, 'perturbation_seed': perturbation_seed,
                    'conditioning': 'fixed pilot, train/calibration/validation data, reference and one query',
                    'scope': 'model-generation distribution; not a complete theoretical Rashomon set'}
        result = ExplanationReliabilityEngine(_stage_config or self.config).verify(
            values, base, a.feature_names_, decisions=mask, perturbations=perturb_values,
            fidelity=a._attributions(a.deployed_model_, frame, a.fidelity_reference_)[0],
            shifted=shifted, temporal_attributions=temporal_attributions,
            inference='iid' if sample.complete else 'empirical', sampling_contract=contract)
        result.update({'sampling': sample.metadata(), 'prediction': a.classes_[int(decision)],
                       'probability': float(a.deployed_model_.predict_proba(frame)[0, 1]),
                       'sampling_complete': sample.complete,
                       'incomplete_sampling_reason': None if sample.complete else 'Proposal budget exhausted; no formal certificate'})
        if sample.complete:
            self._certificate_samples.append(sample)
        return result

    def verify_until(self, X, *, stages=(30, 100, 300), max_proposals_per_draw=20,
                     perturbation_draws=128, **kwargs):
        """Bounded sequential sampling with a predeclared union-bound error budget.

        Each stage uses alpha/L, including both the engine's model and perturbation
        families. Stopping after any successful stage preserves the requested
        overall confidence for this one fixed query. Repeating this entire routine
        adaptively requires another error budget; this is not an anytime bound.
        """
        targets = tuple(stages)
        if (not targets or any(not isinstance(n, int) or not 1 <= n <= 1000 for n in targets)
                or sorted(set(targets)) != list(targets)
                or not isinstance(max_proposals_per_draw, int) or not 1 <= max_proposals_per_draw <= 100):
            raise ValueError('Predeclare strictly increasing accepted sample sizes within 1..1000')
        confidence = self.auditor.config.confidence_level
        stage_config = replace(self.auditor.config, confidence_level=1-(1-confidence)/len(targets))
        accepted: list[Any] = []
        records: list[dict[str, Any]] = []
        history = []
        final = None
        for target in targets:
            needed = target-len(accepted)
            new = self.draw(needed, max_proposals=needed*max_proposals_per_draw, query=X)
            offset = len(records)
            for record in new.records:
                records.append({**record, 'proposal_index': offset+record['proposal_index']})
            accepted.extend(new.models)
            sample = ModelSample(list(accepted), list(records), self.proposal_contract, self.threshold,
                                 len(records), len(accepted) == target, self.experiment_id, new.query_sha256)
            self._issued[id(sample)] = (tuple(id(model) for model in accepted), sample.complete, sample.query_sha256)
            final = self.verify(X, sample, perturbation_draws=perturbation_draws, _stage_config=stage_config, **kwargs)
            history.append({'target': target, 'accepted_draws': len(accepted),
                            'proposals_attempted': len(records), 'complete': sample.complete,
                            'verified_reasons': final['verified_reasons'],
                            'per_stage_confidence': stage_config.confidence_level})
            if final['verified_reasons'] or not sample.complete:
                break
        assert final is not None  # The validated stage grid is nonempty.
        final['sequential_design'] = {'predeclared_stages': list(targets),
                                     'global_confidence_level': confidence,
                                     'alpha_per_stage': (1-confidence)/len(targets),
                                     'completed_stages': history,
                                     'stopping_rule': 'first stage with a verified reason, proposal exhaustion, or final stage',
                                     'scope': 'One fixed query and predeclared finite stage grid; no repeated-query guarantee'}
        return final
