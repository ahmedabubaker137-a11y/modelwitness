from modelwitness.experiments import risk_coverage_experiment, safeguard_ablations


def test_safeguards_and_small_sample_uncertainty():
    rows = {r["scenario"]: r for r in safeguard_ablations()["rows"]}
    assert rows["all_requirements_satisfied"]["ere_accepts"]
    assert all(
        not row["ere_accepts"] for name, row in rows.items() if name != "all_requirements_satisfied"
    )
    assert rows["small_sample"]["without_gate"]["uncertainty"]
    assert rows["detected_shift"]["without_gate"]["shift"]
    assert rows["unfaithful_method"]["without_gate"]["fidelity"]


def test_risk_experiment_uses_known_reference():
    result = risk_coverage_experiment(repeats=2)
    assert len(result["runs"]) == 2
    for run in result["runs"]:
        assert 0 <= run["coverage"] <= 1
        if run["threshold"] is not None:
            assert run["known_selective_risk"] == 0.15 * (1 - run["threshold"])


def test_repeated_public_protocol_preserves_heldout_cases():
    import pandas as pd
    from sklearn.datasets import make_classification

    from modelwitness.experiments import repeated_dataset_experiment

    X, y = make_classification(n_samples=120, n_features=4, random_state=17)
    result = repeated_dataset_experiment(
        pd.DataFrame(X),
        y,
        seeds=[11, 29],
        max_rows=100,
        queries=1,
        native_baselines=False,
        model_families=["logistic"],
    )
    assert result["rows_used"] == 100
    assert result["formal_verification_coverage"] == 0
    for run in result["runs"]:
        splits = run["split_indices"]
        assert len(set().union(*(set(v) for v in splits.values()))) == 100
        assert sum(map(len, splits.values())) == 100
        assert set(run["reference_indices"]).issubset(splits["train"])
        assert set(run["fidelity_reference_indices"]).issubset(splits["train"])
        assert not set(run["reference_indices"]) & set(run["fidelity_reference_indices"])
        assert run["audits"][0]["query_index_in_test"] == 0
        assert not run["audits"][0]["verification"]["verified_reasons"]


def test_exact_selection_respects_known_operational_violation():
    from modelwitness.experiments import exact_support_selection_study

    result = exact_support_selection_study()
    assert result["exact_enumeration"]
    for row in result["rows"]:
        assert 0 <= row["ere_verification_rate"] <= 1 + 1e-12
        if row["operational_violation"]:
            assert row["ere_verification_rate"] <= 0.05
