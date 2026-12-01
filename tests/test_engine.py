import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import binom

from modelwitness.engine import EREConfig, ExplanationReliabilityEngine, support_events
from modelwitness.stats import (
    binomial_bounds,
    calibrate_abstention,
    cluster_bootstrap_mean,
    crossed_decomposition,
    holm_adjust,
    lower_bound,
    upper_bound,
)


@given(st.integers(1, 200), st.floats(0.001, 0.999, allow_nan=False))
def test_exact_interval_coverage(n, p):
    # Exact enumeration, not a flaky Monte Carlo assertion.
    mass = 0.0
    for k in range(n+1):
        lo, hi = binomial_bounds(k, n)
        if lo <= p <= hi:
            mass += binom.pmf(k, n, p)
    assert mass >= 0.95 - 1e-10


def test_boundary_counts_and_inversion():
    assert binomial_bounds(0, 0) == (0, 1)
    assert lower_bound(0, 3) == 0
    assert upper_bound(3, 3) == 1
    assert lower_bound(10, 10) == pytest.approx(0.05**0.1)
    for k, n in [(4, 3), (-1, 3), (1.2, 3), (1, -1)]:
        with pytest.raises((ValueError, TypeError)):
            binomial_bounds(k, n)


def test_holm_monotone_and_empty():
    assert holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([]).size == 0


def test_full_factorial_keeps_interaction():
    a = np.array([-1, 1])[:, None]
    b = np.array([-1, 1])[None, :]
    decomposition = crossed_decomposition(2*a+3*b+4*a*b, ["model", "input"])
    assert decomposition["components"] == pytest.approx({"model": 4, "input": 9, "model:input": 16})
    assert decomposition["total_variance"] == pytest.approx(29)
    assert decomposition["reconstruction_error"] < 1e-12
    with pytest.raises(ValueError):
        crossed_decomposition([[1, float('nan')], [3, 4]], ["a", "b"])


def evidence(n=300):
    return np.tile([0.4, -0.2, 0.01], (n, 1))


CONTRACT = {"independent_draws": True, "frozen_eligibility": True,
            "independent_perturbations": True, "description": "Synthetic iid point-mass law"}


def test_empirical_cannot_claim_verified():
    engine = ExplanationReliabilityEngine(EREConfig(top_k=2))
    result = engine.verify(evidence(), evidence()[0], ['a','b','c'],
                           perturbations=evidence(), fidelity=evidence()[0])
    assert result['verified_reasons'] == []
    assert result['empirically_supported_reasons'] == ['a', 'b']
    assert result['features'][0]['model_lower_bound'] is None


def test_iid_bound_gate_and_shift_abstention():
    engine = ExplanationReliabilityEngine(EREConfig(top_k=2))
    kwargs = {'perturbations':evidence(), 'fidelity':evidence()[0],
              'inference':'iid', 'sampling_contract':CONTRACT}
    result = engine.verify(evidence(), evidence()[0], ['a','b','c'], **kwargs)
    assert result['verified_reasons'] == ['a', 'b']
    assert engine.verify(evidence(), evidence()[0], ['a','b','c'], shifted=True, **kwargs)['verified_reasons'] == []
    assert engine.verify(evidence(3), evidence()[0], ['a','b','c'], **kwargs)['verified_reasons'] == []


def test_direction_fidelity_missing_and_temporal_gates():
    engine = ExplanationReliabilityEngine(EREConfig(top_k=2))
    result = engine.verify(evidence(), evidence()[0], ['a','b','c'])
    assert result['empirically_supported_reasons'] == []
    result = engine.verify(evidence(), evidence()[0], ['a','b','c'],
        perturbations=evidence(), fidelity=[-0.4, -0.2, 0.01], temporal_attributions=-evidence(2))
    assert result['empirically_supported_reasons'] == []
    assert not support_events([[1, 0, 0]], [0, 1, 0], 2).any()


def test_iid_requires_contract_and_independent_perturbations():
    engine = ExplanationReliabilityEngine()
    with pytest.raises(ValueError):
        engine.verify(evidence(), evidence()[0], ['a','b','c'], inference='iid')
    c = dict(CONTRACT, independent_perturbations=False)
    result = engine.verify(evidence(), evidence()[0], ['a','b','c'], inference='iid',
                            sampling_contract=c, perturbations=evidence(), fidelity=evidence()[0])
    assert result['verified_reasons'] == []


def test_calibration_abstains_without_evidence_and_selects_valid_threshold():
    assert calibrate_abstention([], [], [0.5])['threshold'] is None
    result = calibrate_abstention(np.ones(300), np.zeros(300), [0.5, 0.9], risk=.05)
    assert result['threshold'] in [0.5, 0.9]
    assert all(row['risk_upper'] <= .05 for row in result['grid'])


def test_zero_models_and_nonfinite_rejected():
    engine = ExplanationReliabilityEngine()
    result = engine.verify(np.zeros((0, 2)), [1, 1], ['a', 'b'])
    assert result['status'] == 'insufficient_evidence'
    with pytest.raises(ValueError):
        engine.verify([[float('nan'), 1]], [1, 1], ['a', 'b'])


def test_invalid_config_and_empty_cluster_rejected():
    with pytest.raises(TypeError):
        EREConfig(top_k=1.5)
    with pytest.raises(TypeError):
        EREConfig(min_models=True)
    with pytest.raises(ValueError):
        cluster_bootstrap_mean(np.empty((2,0)), repeats=100)
    with pytest.raises(ValueError):
        crossed_decomposition(np.arange(8.).reshape(2,2,2),['a:b','a','b'])
