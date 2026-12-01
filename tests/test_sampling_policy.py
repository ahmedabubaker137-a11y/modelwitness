import pandas as pd
import pytest
from sklearn.datasets import make_classification

from modelwitness.auditor import ModelAuditor
from modelwitness.engine import EREConfig
from modelwitness.policies import AuditRiskPolicy
from modelwitness.sampling import ModelProposal


@pytest.fixture
def auditor():
    X, y = make_classification(n_samples=240, n_features=3, n_informative=2,
                               n_redundant=0, random_state=13)
    X = pd.DataFrame(X, columns=['a', 'b', 'c'])
    config = EREConfig(top_k=1, min_models=1, reliability_threshold=.1,
                        robustness_threshold=.1, fidelity_threshold=0)
    return ModelAuditor(model_families=['logistic'], n_reference=2, n_perturbations=3,
                        config=config, performance_tolerance=.5).fit(X, y)


def test_independent_frozen_sampling_and_complete_certificate(auditor):
    proposal = ModelProposal(families=('logistic',),
        hyperparameter_choices=(('logistic', 'C', (.1, 1., 10.)),), seed=59)
    sampler = auditor.independent_sampler(proposal)
    query = auditor.X_test_.head(1)
    sample = sampler.draw(5, max_proposals=50, query=query)
    assert sample.complete and len(sample.models) == 5
    assert len({r['training_seed'] for r in sample.records}) == len(sample.records)
    result = sampler.verify(query, sample)
    assert result['inference'] == 'iid'
    assert result['sampling_contract']['frozen_eligibility']
    assert result['features'][0]['model_lower_bound'] is not None
    with pytest.raises(ValueError, match='already issued'):
        sampler.verify(query, sample)
    with pytest.raises(ValueError, match='another query'):
        sampler.verify(auditor.X_test_.iloc[[1]], sample)
    auditor.fit(auditor.X_train_, auditor.y_train_)
    with pytest.raises(ValueError, match='refitted'):
        sampler.draw(2)


def test_incomplete_rejection_budget_never_certifies(auditor, monkeypatch):
    sampler = auditor.independent_sampler(ModelProposal(families=('logistic',), hyperparameter_choices=()))
    model = auditor.deployed_model_
    counts = iter([1., 0., 0.])
    monkeypatch.setattr(sampler, '_draw_model', lambda: (model, {'family': 'logistic', 'training_seed': 1,
        'validation_accuracy': next(counts), 'parameters': {}}))
    sample = sampler.draw(3, max_proposals=3)
    assert len(sample.models) == 1 and not sample.complete
    assert sampler.verify(auditor.X_test_.head(1), sample)['inference'] == 'empirical'


def test_policy_split_independent_and_not_reusable(auditor):
    sets = [set(i) for i in auditor.split_indices_.values()]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 240
    assert 'audit_policy' in auditor.splits_
    policy = AuditRiskPolicy(thresholds=(0.,), risk=.9, alpha=.1,
        failure_rule=lambda a, frame, label, result, rng: False,
        failure_description='Controlled test event identically false').fit(auditor)
    assert policy.calibration_['threshold'] == 0.
    result = policy.verify(auditor.X_test_.head(1))
    assert result['accepted']
    assert not policy.verify(auditor.X_test_.head(1), shifted=True)['accepted']
    with pytest.raises(ValueError, match='already consumed'):
        AuditRiskPolicy().fit(auditor)
    auditor.eligible_models_ = []
    with pytest.raises(ValueError, match='changed'):
        policy.verify(auditor.X_test_.head(1))


def test_default_policy_challenge_runs(auditor):
    policy = auditor.calibrate_policy(thresholds=(0., .5), risk=.8, alpha=.1, challenge_draws=3)
    assert len(policy.records_) == len(auditor.splits_['audit_policy'][0])
    assert all(isinstance(record['failure'], bool) for record in policy.records_)
    assert policy.calibration_['failure_event']


@pytest.mark.parametrize('mutation', ['budget', 'bounds', 'policy'])
def test_policy_rejects_routine_scoring_protocol_mutation(auditor, mutation):
    policy = AuditRiskPolicy(thresholds=(0.,), risk=.9, alpha=.1,
        failure_rule=lambda a, frame, label, result, rng: False,
        failure_description='Controlled false event').fit(auditor)
    if mutation == 'budget':
        auditor.n_perturbations += 1
    elif mutation == 'bounds':
        auditor.bounds_['a'] = (-1., 1.)
    else:
        policy.challenge_draws += 1
    with pytest.raises(ValueError, match='changed'):
        policy.verify(auditor.X_test_.head(1))


def test_frozen_proposal_validation():
    with pytest.raises(ValueError):
        ModelProposal(families=('logistic', 'logistic'))


def test_predeclared_sequential_alpha_spending(auditor):
    sampler = auditor.independent_sampler(ModelProposal(families=('logistic',), hyperparameter_choices=()))
    result = sampler.verify_until(auditor.X_test_.head(1), stages=(3, 5), perturbation_draws=20)
    design = result['sequential_design']
    assert design['predeclared_stages'] == [3, 5]
    assert design['global_confidence_level'] == .95
    assert design['alpha_per_stage'] == pytest.approx(.025)
    assert all(row['per_stage_confidence'] == .975 for row in design['completed_stages'])
