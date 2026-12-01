import json

import numpy as np
import pandas as pd
import pytest

from modelwitness.analytics import counterfactual_search, drift_report, stress_scenarios
from modelwitness.constraints import constrained_perturbations, validate_dependencies
from modelwitness.failures import failure_audit
from modelwitness.monitoring import MonitoringHistory, run_monitor_schedule
from modelwitness.reporting import assemble_audit_report


def test_joint_correlation_shift_with_identical_marginals():
    x = np.linspace(-2, 2, 200)
    reference = pd.DataFrame({"a": x, "b": x})
    current = pd.DataFrame({"a": x, "b": -x})
    result = drift_report(reference, current, joint_permutations=199, seed=4)
    assert all(not feature["shifted"] for feature in result["features"])
    assert result["joint_correlation"]["shifted"] and result["shifted"]
    assert result["joint_correlation"]["statistic"] == pytest.approx(4.0)
    assert result["joint_correlation"]["pvalue"] >= 1 / 200
    assert not drift_report(reference, reference)["shifted"]


def test_joint_missing_complete_cases_is_explicit():
    frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})
    assert drift_report(frame, frame)["joint_correlation"]["insufficient_data"]


def test_constrained_donor_proposals_and_rejection():
    x = pd.DataFrame({"age": [40], "income": [2.0], "debt": [1.0], "kind": ["a"]})
    donors = pd.DataFrame(
        {"age": [20, 60], "income": [4.0, 8.0], "debt": [2.0, 3.0], "kind": ["a", "b"]}
    )
    dependencies = [{"left": "debt", "op": "<=", "right": "income"}]
    result = constrained_perturbations(
        x,
        donors,
        n=20,
        severity=0.9,
        immutable=["age"],
        bounds={"income": (2, 8)},
        categorical={"kind": ["a"]},
        dependencies=dependencies,
        actions={"income": "increase"},
        seed=6,
    )
    assert len(result) == 20
    assert (result["age"] == 40).all()
    assert (result["debt"] <= result["income"]).all()
    assert (result["income"] >= 2).all() and set(result["kind"]) == {"a"}
    rejected = constrained_perturbations(x, donors, n=4, dependencies=lambda row: False)
    assert rejected.empty and rejected.attrs["requested"] == 4
    assert validate_dependencies(result.iloc[0], dependencies)
    with pytest.raises(ValueError):
        constrained_perturbations(x, donors, actions={"kind": "increase"})


def test_counterfactual_actions_integer_diversity_and_interpolation():
    x = pd.DataFrame({"age": [40], "income": [0.0], "kind": ["a"]})
    donors = pd.DataFrame(
        {"age": [20, 60, 50], "income": [10.0, 8.0, 6.0], "kind": ["a", "b", "a"]}
    )
    result = counterfactual_search(
        lambda f: (f["income"] / 10).to_numpy(),
        x,
        donors,
        immutable=["age"],
        actions={"income": "increase"},
        integer_features=["income"],
        interpolation_steps=10,
        min_diversity=0.3,
        max_results=3,
    )
    assert result["candidates"]
    assert result["candidates"][0]["features"]["income"] == 5.0
    assert all(c["features"]["age"] == 40 for c in result["candidates"])
    assert all(float(c["features"]["income"]).is_integer() for c in result["candidates"])
    impossible = counterfactual_search(
        lambda f: (f["income"] / 10).to_numpy(),
        x,
        donors,
        actions={"income": "decrease"},
        interpolation_steps=5,
    )
    assert not impossible["candidates"]


def test_stress_immutable_constraints_and_severity():
    frame = pd.DataFrame(
        {"age": np.arange(20), "income": np.linspace(1, 3, 20), "debt": np.ones(20)}
    )
    scenarios = stress_scenarios(
        frame,
        severity=0.9,
        immutable=["age"],
        bounds={"income": (1, 3)},
        dependencies=[{"left": "debt", "op": "<=", "right": "income"}],
    )
    for changed in scenarios.values():
        assert changed["age"].equals(frame["age"])
        assert changed["income"].between(1, 3).all()
        assert (changed["debt"] <= changed["income"]).all()
    weak = stress_scenarios(frame, 0.1)["numerical_noise"]
    strong = stress_scenarios(frame, 0.9)["numerical_noise"]
    assert (strong["income"] - frame["income"]).abs().mean() > (
        weak["income"] - frame["income"]
    ).abs().mean()


def test_monitor_persists_idempotence_and_all_diagnostics(tmp_path):
    n = 200
    frame = pd.DataFrame({"a": np.linspace(-1, 1, n), "b": np.linspace(2, 3, n)})
    truth = np.arange(n) % 2
    p = truth * 0.8 + 0.1
    store = MonitoringHistory(tmp_path / "monitor.sqlite")
    result = store.record(
        frame,
        frame.copy(),
        reference_probabilities=p,
        current_probabilities=1 - p,
        reference_labels=truth,
        current_labels=truth,
        reference_coverage=np.ones(n),
        current_coverage=np.zeros(n),
        reference_explanations=frame.to_numpy(),
        current_explanations=frame.to_numpy() + 2,
        window_id="first",
    )
    assert result["alert"] and result["window_alpha"] == 0.025
    assert any(r.get("deterioration") for r in result["diagnostics"] if r["kind"] == "error_rate")
    assert any(
        r.get("deterioration")
        for r in result["diagnostics"]
        if r["kind"] == "verification_coverage"
    )
    # Same explicit identifier cannot silently conceal changed measurements.
    with pytest.raises(ValueError):
        store.record(frame, frame, window_id="first")
    assert len(MonitoringHistory(tmp_path / "monitor.sqlite").history()) == 1


def test_monitor_budget_and_frozen_reference(tmp_path):
    frame = pd.DataFrame({"x": np.arange(20, dtype=float)})
    store = MonitoringHistory(tmp_path / "monitor.sqlite")
    a = store.record(frame, frame, window_id="one")
    assert store.record(frame, frame, window_id="one") == a
    b = store.record(frame, frame + 0.1, window_id="two")
    assert b["window_alpha"] == pytest.approx(0.05 / 6)
    with pytest.raises(ValueError):
        store.record(frame + 1, frame, window_id="three")
    with pytest.raises(ValueError):
        store.record(frame, frame, window_id="three", alpha=0.1)


def test_purged_monitoring_records_never_reuse_alpha_or_forget_reference(tmp_path):
    frame = pd.DataFrame({"x": np.arange(20, dtype=float)})
    path = tmp_path / "monitor.sqlite"
    store = MonitoringHistory(path)
    store.record(
        frame, frame, window_id="one", metadata={"reference_id": "ref", "current_id": "current1"}
    )
    store.record(
        frame,
        frame + 0.1,
        window_id="two",
        metadata={"reference_id": "ref", "current_id": "current2"},
    )
    assert store.purge_dataset("current1") == 1
    assert store.purge_dataset("ref") == 1
    assert store.history() == []
    resumed = MonitoringHistory(path)
    third = resumed.record(frame, frame + 0.2, window_id="three")
    assert third["window_index"] == 3 and third["window_alpha"] == pytest.approx(0.05 / 12)
    with pytest.raises(ValueError):
        resumed.record(frame + 1, frame, window_id="four")
    with pytest.raises(ValueError):
        resumed.record(frame, frame, window_id="four", alpha=0.1)


def test_monitor_connections_close_explicitly_after_all_operations(tmp_path, monkeypatch):
    import sqlite3

    from modelwitness import monitoring

    real_connect = sqlite3.connect
    opened = []

    class TrackedConnection(sqlite3.Connection):
        explicitly_closed = False

        def close(self):
            self.explicitly_closed = True
            return super().close()

    def connect(*args, **kwargs):
        connection = real_connect(*args, factory=TrackedConnection, **kwargs)
        opened.append(connection)
        return connection

    monkeypatch.setattr(monitoring.sqlite3, "connect", connect)
    path = tmp_path / "monitor.sqlite"
    store = MonitoringHistory(path)
    frame = pd.DataFrame({"x": np.arange(20, dtype=float)})
    store.record(frame, frame, metadata={"reference_id": "ref", "current_id": "current"})
    store.history()
    store.purge_dataset("current")
    assert opened and all(connection.explicitly_closed for connection in opened)
    path.unlink()
    assert not path.exists()


def test_csv_monitor_worker_once_and_resume(tmp_path):
    frame = pd.DataFrame(
        {"x": np.arange(40), "p": np.linspace(0.1, 0.9, 40), "label": np.arange(40) % 2}
    )
    frame.to_csv(tmp_path / "reference.csv", index=False)
    frame.to_csv(tmp_path / "window-1.csv", index=False)
    config = {
        "reference_csv": "reference.csv",
        "current_glob": "window-*.csv",
        "store_path": "history.sqlite",
        "feature_columns": ["x"],
        "probability_column": "p",
        "label_column": "label",
    }
    path = tmp_path / "monitor.json"
    path.write_text(json.dumps(config))
    first = run_monitor_schedule(path, once=True)
    assert len(first) == 1 and first[0]["window_index"] == 1
    assert run_monitor_schedule(path, once=True) == first


def test_failure_probes_use_real_loss_and_flag_subgroup(tmp_path):
    reference = pd.DataFrame({"x": np.linspace(0, 1, 200)})
    frame = reference.copy()
    y = (frame["x"].to_numpy() > 0.5).astype(int)
    result = failure_audit(
        lambda f: f["x"].to_numpy(), frame, y, reference=reference, repeats=99, seed=6
    )
    assert result["feature_probes"][0]["mean_effect"] > 0.05
    assert result["feature_probes"][0]["effect"] == "brier_loss_increase"
    assert any(f["kind"] == "feature_dependency_probe" for f in result["findings"])
    groups = np.where(y, "positive", "negative")
    result = failure_audit(lambda f: np.zeros(len(f)), frame, y, groups=groups, repeats=19)
    assert any(f["kind"] == "subgroup_error_disparity" for f in result["findings"])


def test_complete_report_sections_are_real_and_missing_groups_are_explicit():
    from modelwitness import ModelAuditor

    x = np.linspace(-2, 2, 120)
    frame = pd.DataFrame({"a": x, "b": np.sin(x)})
    auditor = ModelAuditor(model_families=["logistic"], n_reference=2, n_perturbations=2).fit(
        frame, (x > 0).astype(int)
    )
    report = assemble_audit_report(auditor, max_verifications=2)
    assert report["verification_coverage"]["audited_rows"] == 2
    assert report["verification_coverage"]["formal"] == 0
    assert report["fairness"]["status"] == "unavailable"
    assert report["performance"]["logistic"]["accuracy"] >= 0.5
    assert set(report) >= {
        "stress",
        "drift",
        "failure_discovery",
        "counterfactuals",
        "provenance",
        "monitoring_history",
    }
    json.dumps(report, allow_nan=False)
