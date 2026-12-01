import json

import numpy as np
import pandas as pd
import pytest

from modelwitness.analytics import (
    counterfactual_search,
    discover_failures,
    drift_report,
    fairness_report,
    stress_scenarios,
)
from modelwitness.reporting import write_report


def test_fairness_rates_and_undefined_denominator():
    result = fairness_report([0, 1, 0, 1], [0, 1, 1, 1], ["a", "a", "b", "b"])
    assert result["demographic_parity"]["difference"] == 0.5
    assert result["equal_opportunity"]["difference"] == 0
    assert result["equalized_odds_difference"] == 1
    assert result["disparate_impact"] == 0.5
    assert all(g["small_sample"] for g in result["groups"])
    assert (
        fairness_report([1, 1], [1, 0], ["a", "b"])["false_positive_disparity"]["difference"]
        is None
    )


def test_fairness_invalid():
    with pytest.raises(ValueError):
        fairness_report([0, 1], [0, np.nan], ["a", "b"])
    with pytest.raises(ValueError):
        fairness_report([0, 1], [0, 1], ["a"])


def test_drift_numeric_categorical_missingness():
    rng = np.random.default_rng(3)
    reference = pd.DataFrame({"x": rng.normal(size=500), "c": ["a"] * 500})
    assert not drift_report(reference, reference)["shifted"]
    current = pd.DataFrame({"x": rng.normal(5, 1, 500), "c": ["b"] * 500})
    result = drift_report(reference, current)
    assert result["shifted"]
    assert result["features"][0]["wasserstein"] > 4
    assert result["features"][1]["unseen_categories"] == ["b"]
    current["x"] = np.nan
    assert drift_report(reference, current)["features"][0]["missing_adjusted_pvalue"] < 0.05


def test_counterfactual_respects_constraints():
    donors = pd.DataFrame(
        {"age": [20, 40, 60, 50], "income": [1, 3, 8, 9], "region": ["a", "a", "b", "a"]}
    )
    x = donors.iloc[[0]]

    def model(frame):
        return (frame["income"] / 10).to_numpy()

    result = counterfactual_search(
        model,
        x,
        donors,
        immutable=["age"],
        bounds={"income": (0, 9)},
        categorical={"region": ["a"]},
        dependency_validator=lambda row: row["income"] < 9,
    )
    assert not result["candidates"]
    result = counterfactual_search(
        model, x, donors, immutable=["age"], categorical={"region": ["a"]}
    )
    assert result["candidates"][0]["features"]["age"] == 20
    assert result["candidates"][0]["features"]["income"] == 9
    assert result["candidates"][0]["probability"] == 0.9
    robust = counterfactual_search(
        model, x, donors, comparison_predictors=[lambda frame: np.zeros(len(frame))]
    )
    assert not robust["candidates"]


def test_reports_escape_and_reject_nan(tmp_path):
    path = write_report({"name": "<script>alert(1)</script>", "x": [1, 2]}, tmp_path / "audit.html")
    assert "<script>" not in path.read_text()
    path = write_report({"x": np.int64(2)}, tmp_path / "audit.json")
    assert json.loads(path.read_text())["x"] == 2
    with pytest.raises(ValueError):
        write_report({"bad": float("nan")}, tmp_path / "bad.json")


def test_stress_and_failures():
    frame = pd.DataFrame({"x": np.arange(20, dtype=float), "c": ["a"] * 20})
    scenarios = stress_scenarios(frame, 0.5, 3)
    assert scenarios["missing_features"].isna().any().any()
    assert scenarios["broken_correlations"]["x"].sort_values().tolist() == frame["x"].tolist()
    findings = discover_failures([[0.2, 0.8], [0.9, 0.9]])
    assert {f["kind"] for f in findings} == {"uncertain_predictions", "model_decision_conflict"}


def test_constant_reference_has_nonzero_shift_histogram():
    result = drift_report(pd.DataFrame({"x": [0.0] * 100}), pd.DataFrame({"x": [1.0] * 100}))
    assert result["shifted"]
    assert result["features"][0]["psi"] > 0
    with pytest.raises(ValueError):
        drift_report(pd.DataFrame({"x": [0.0]}), pd.DataFrame({"x": [np.inf]}))
    with pytest.raises(ValueError):
        drift_report(pd.DataFrame({"x": [0.0]}), pd.DataFrame({"other": [1.0]}))


def test_intersectional_groups_and_coverage():
    groups = [("a", "x"), ("a", "x"), ("b", "y"), ("b", "y")]
    result = fairness_report([0, 1, 0, 1], [0, 1, 0, 1], groups, coverage=[1, 1, 0, 1])
    assert result["groups"][0]["verification_coverage"]["value"] == 1.0
    assert result["groups"][1]["verification_coverage"]["value"] == 0.5
    assert result["equalized_odds_difference"] == 0.0


def test_counterfactual_rejects_malformed_probability_matrices_and_bounds():
    x = pd.DataFrame({"x": [0.0]})
    donors = pd.DataFrame({"x": [0.0, 1.0]})
    for predictor in [
        lambda frame: np.tile([np.nan, 0.9], (len(frame), 1)),
        lambda frame: np.tile([0.8, 0.9], (len(frame), 1)),
    ]:
        with pytest.raises(ValueError):
            counterfactual_search(predictor, x, donors)
    with pytest.raises(ValueError):
        counterfactual_search(
            lambda frame: np.zeros(len(frame)), x, donors, bounds={"x": (0, np.nan)}
        )


def test_correlation_shift_handles_extreme_finite_values_without_overflow():
    from modelwitness.analytics import correlation_shift_test

    x = np.linspace(-1.0, 1.0, 40)
    reference = pd.DataFrame({"a": x * 1e308, "b": x * 1e308})
    current = pd.DataFrame({"a": x * 1e308, "b": -x * 1e308})
    with np.errstate(over="raise", invalid="raise"):
        result = correlation_shift_test(reference, current, permutations=99)
        ordinary = correlation_shift_test(reference / 1e308, current / 1e308, permutations=99)
    assert result["statistic"] == pytest.approx(4.0)
    assert result["statistic"] == pytest.approx(ordinary["statistic"])
    assert result["pvalue"] == ordinary["pvalue"]
