"""Controlled operational tests. These are not ground-truth causal explanations."""

from typing import Any

import numpy as np
import pandas as pd

from .analytics import drift_report
from .engine import EREConfig, ExplanationReliabilityEngine
from .stats import (
    binomial_bounds,
    calibrate_abstention,
    cluster_bootstrap_mean,
    crossed_decomposition,
)


def safeguard_ablations(seed=42):
    engine = ExplanationReliabilityEngine(EREConfig(top_k=1))
    ideal = np.tile([0.4, 0.01], (400, 1))
    opposite = np.tile([-0.4, 0.01], (400, 1))
    conflict = np.tile([0.01, 0.4], (400, 1))
    contract = {
        "independent_draws": True,
        "frozen_eligibility": True,
        "independent_perturbations": True,
        "description": "Controlled iid degenerate support distributions",
    }
    scenarios: dict[str, dict[str, Any]] = {
        "all_requirements_satisfied": {},
        "model_conflict": {"a": conflict},
        "input_sensitivity": {"p": conflict},
        "opposite_direction": {"a": opposite},
        "unfaithful_method": {"fidelity": [0.0, 0.01]},
        "temporal_instability": {"temporal": opposite},
        "detected_shift": {"shifted": True},
        "small_sample": {"a": ideal[:3]},
    }
    rows = []
    for name, change in scenarios.items():
        a, p = change.get("a", ideal), change.get("p", ideal)
        result = engine.verify(
            a,
            [0.4, 0.01],
            ["signal", "proxy"],
            perturbations=p,
            fidelity=change.get("fidelity", [0.3, 0.01]),
            shifted=change.get("shifted", False),
            temporal_attributions=change.get("temporal", ideal),
            inference="iid",
            sampling_contract=contract,
        )
        feature = result["features"][0]
        gates = {
            "model_consistency": feature["model_lower_bound"] >= 0.8,
            "perturbation": feature["perturbation_lower_bound"] >= 0.8,
            "fidelity": feature["fidelity_pass"],
            "temporal": feature["temporal_support"] >= 0.8,
            "shift": not result["shifted"],
        }
        ablations = {gate: bool(all(v for k, v in gates.items() if k != gate)) for gate in gates}
        # Statistical uncertainty ablation replaces lower bounds with observed rates.
        ablations["uncertainty"] = bool(
            feature["model_support"] >= 0.8
            and feature["perturbation_support"] >= 0.8
            and gates["fidelity"]
            and gates["temporal"]
            and gates["shift"]
        )
        rows.append(
            {
                "scenario": name,
                "ere_accepts": bool(result["verified_reasons"]),
                "single_model_topk_selects": True,
                "majority_signed_topk_selects": feature["model_support"] >= 0.5,
                "simple_stability_selects": feature["perturbation_support"] >= 0.8,
                "without_gate": ablations,
                "gates": gates,
            }
        )
    return {
        "rows": rows,
        "interpretation": "Gate unit experiment against known operational violations, not a causal-correctness or superiority benchmark",
    }


def risk_coverage_experiment(seed=42, repeats=30):
    rng = np.random.default_rng(seed)
    rows = []
    grid = [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.95]
    for run in range(repeats):
        scores = rng.random(600)
        failures = rng.random(600) < 0.3 * (1 - scores)
        policy = calibrate_abstention(scores, failures, grid, risk=0.1)
        threshold = policy["threshold"]
        evaluation_scores = rng.random(5000)
        evaluation_failures = rng.random(5000) < 0.3 * (1 - evaluation_scores)
        selected = (
            evaluation_scores >= threshold if threshold is not None else np.zeros(5000, dtype=bool)
        )
        # Analytic conditional mean for uniform scores and linear failure probability.
        true_risk = 0.15 * (1 - threshold) if threshold is not None else None
        rows.append(
            {
                "run": run,
                "threshold": threshold,
                "coverage": float(selected.mean()),
                "known_selective_risk": true_risk,
                "evaluated_error": float(evaluation_failures[selected].mean())
                if selected.any()
                else None,
                "true_risk_exceeds_target": bool(true_risk is not None and true_risk > 0.1),
            }
        )
    return {
        "runs": rows,
        "target": 0.1,
        "nominal_confidence": 0.95,
        "policy_violation_interval": binomial_bounds(
            sum(r["true_risk_exceeds_target"] for r in rows), repeats
        ),
        "scope": "iid synthetic fixed score/failure mechanism and predeclared threshold grid; final evaluation independent",
    }


def shift_detection_experiment(seed=42, repeats=30):
    rng = np.random.default_rng(seed)
    rows = []
    for severity in [0.0, 0.25, 0.5, 1.0]:
        alerts = []
        for _ in range(repeats):
            reference = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
            current = pd.DataFrame(
                rng.normal(size=(200, 3)) + [severity, 0, 0], columns=list("abc")
            )
            alerts.append(bool(drift_report(reference, current)["shifted"]))
        rows.append(
            {
                "mean_shift": severity,
                "trials": repeats,
                "alert_rate": float(np.mean(alerts)),
                "alert_rate_interval": binomial_bounds(int(sum(alerts)), repeats),
            }
        )
    return {"rows": rows, "scope": "Gaussian covariate shift detection; no concept drift claim"}


def exact_support_selection_study():
    """Exact operational selection rates, avoiding noisy simulation claims.

    Two independent binomial counts represent model and perturbation support for
    one fixed feature in a two-feature family. All other gates are satisfied.
    """
    from scipy.stats import binom

    from .stats import lower_bound

    rows = []
    for n in [10, 30, 100, 300]:
        counts = np.arange(n + 1)
        observed = counts / n
        bounds = np.array([lower_bound(int(s), n, 0.05 / 4) for s in counts])
        # The nonparametric bootstrap of iid Bernoulli rows has this exact
        # conditional count distribution; no Monte Carlo noise is necessary.
        bootstrap_lower = binom.ppf(0.05 / 4, n, observed) / n
        for p in [0.5, 0.7, 0.79, 0.8, 0.95, 1.0]:
            for r in [0.7, 0.95, 1.0]:
                model_mass = binom.pmf(counts, n, p)
                perturbation_mass = binom.pmf(counts, n, r)

                def probability(
                    model_rule,
                    perturbation_rule,
                    model_mass=model_mass,
                    perturbation_mass=perturbation_mass,
                ):
                    return float(
                        model_mass[model_rule].sum() * perturbation_mass[perturbation_rule].sum()
                    )

                violation = p < 0.8 or r < 0.8
                rows.append(
                    {
                        "draws_per_family": n,
                        "true_model_support": p,
                        "true_perturbation_support": r,
                        "operational_violation": violation,
                        "majority_selection_rate": float(model_mass[observed >= 0.5].sum()),
                        "empirical_threshold_selection_rate": probability(
                            observed >= 0.8, observed >= 0.8
                        ),
                        "ere_verification_rate": probability(bounds >= 0.8, bounds >= 0.8),
                        "percentile_bootstrap_selection_rate": probability(
                            bootstrap_lower >= 0.8, bootstrap_lower >= 0.8
                        ),
                        "simple_stability_selection_rate": float(
                            perturbation_mass[observed >= 0.8].sum()
                        ),
                    }
                )
    return {
        "rows": rows,
        "exact_enumeration": True,
        "threshold": 0.8,
        "familywise_alpha": 0.05,
        "scope": "Known Bernoulli support probabilities; wrong operational support proposition, not causal explanation truth.",
        "baseline_caution": "Baseline selection rates do not imply those methods claim statistical verification.",
        "bootstrap_scope": "Exact conditional percentile-bootstrap quantiles of iid Bernoulli support rows; an approximate uncertainty baseline, not a finite-sample coverage guarantee, especially at all-success boundaries.",
    }


def local_baselines(audit, eligible_mask, *, top_k=3, threshold=0.8):
    """Descriptive reason selectors on the same raw feature attribution matrix.

    None of these selectors implies a confidence statement. The fidelity overlap
    is a diagnostic against a separately sampled reference, not explanation truth.
    """
    from .engine import support_events

    features = audit["features"]
    base = np.array([f["attribution"] for f in features])
    names = [f["feature"] for f in features]
    matrix = np.asarray(audit["all_attributions"])
    mask = np.asarray(eligible_mask, bool)
    events = support_events(matrix, base, top_k)
    support = events[mask].mean(axis=0) if mask.any() else np.zeros(len(base))
    top = np.argsort(-abs(base), kind="stable")[:top_k]
    average = matrix[mask].mean(axis=0) if mask.any() else np.zeros(len(base))
    average_top = np.argsort(-abs(average), kind="stable")[:top_k]
    selectors = {
        "single_model_topk": [int(j) for j in top if base[j] != 0],
        "multi_model_average": [int(j) for j in average_top if average[j] != 0],
        "majority_signed_topk": [int(j) for j in top if support[j] >= 0.5],
        "simple_perturbation_stability": [
            int(j) for j in top if features[j]["perturbation_support"] >= threshold
        ],
        "ere_empirical": [
            j for j, f in enumerate(features) if f["status"] == "empirically_supported"
        ],
    }
    return {
        name: {
            "reasons": [names[j] for j in chosen],
            "coverage": bool(chosen),
            "independent_reference_fidelity_pass_fraction": float(
                np.mean([features[j]["fidelity_pass"] for j in chosen])
            )
            if chosen
            else None,
            "mean_signed_model_support": float(np.mean(support[chosen])) if chosen else None,
        }
        for name, chosen in selectors.items()
    }


def native_method_diagnostics(auditor, query, *, seed=42, queries=2, perturbation_factory=None):
    """Matched final query rows, method-native scales and explicit adapter limits."""
    import time

    from scipy.stats import spearmanr

    from .explainers import lime_explain, shap_explain
    from .tabular_methods import lime_mixed_explain, shap_mixed_explain

    if auditor.categorical_:
        lime_explain, shap_explain = lime_mixed_explain, shap_mixed_explain
    query = query.head(queries)
    proposed = [(perturbation_factory(query.iloc[[i]]) if perturbation_factory is not None else
        auditor.perturb(query.iloc[[i]], severity=0.1, n=1)) for i in range(len(query))]
    if any(len(row) != 1 for row in proposed):
        raise ValueError('Method intervention needs one genuinely feasible paired perturbation per query')
    perturbed = pd.concat(proposed, ignore_index=True)
    output: dict[str, dict[str, Any]] = {}
    for name, adapter, key in [
        (
            "shap_permutation",
            lambda frame: shap_explain(
                auditor.deployed_model_,
                frame,
                auditor.reference_,
                seed=seed,
                max_evals=2 * query.shape[1] + 1,
            ),
            "attributions",
        ),
        (
            "lime_continuous",
            lambda frame: lime_explain(
                auditor.deployed_model_,
                frame,
                auditor.X_train_.head(256),
                seed=seed,
                num_samples=500,
            ),
            "coefficients",
        ),
    ]:
        clock = time.perf_counter()
        try:
            original, changed = adapter(query), adapter(perturbed)
        except ImportError as exc:
            output[name] = {"status": "dependency_unavailable", "detail": str(exc)}
            continue
        a, b = np.asarray(original[key]), np.asarray(changed[key])
        ranks = []
        for first, second in zip(a, b, strict=True):
            correlation = spearmanr(abs(first), abs(second)).statistic
            ranks.append(float(correlation) if np.isfinite(correlation) else None)
        output[name] = {
            "status": "completed",
            "query_count": len(query),
            "wall_seconds": time.perf_counter() - clock,
            "native_scale": original["scale"],
            "ere_compatible": original["ere_compatible"],
            "top_1_retention": float(
                np.mean(np.argmax(abs(a), axis=1) == np.argmax(abs(b), axis=1))
            ),
            "direction_retention": float(np.mean(np.sign(a) == np.sign(b))),
            "rank_correlations": ranks,
            "original": original,
            "perturbed": changed,
        }
        mismatch = float(
            np.max(
                abs(
                    np.asarray(original["probabilities"])
                    - auditor.deployed_model_.predict_proba(query)[:, 1]
                )
            )
        )
        output[name]["max_raw_prediction_mismatch"] = mismatch
        if mismatch > 1e-8:
            raise ValueError(
                f"{name} transport changes the deployed query probabilities by {mismatch}"
            )
        if name == "shap_permutation":
            output[name]["max_additivity_residual"] = float(
                np.max(
                    abs(
                        np.asarray(original["base_values"])
                        + a.sum(axis=1)
                        - np.asarray(original["probabilities"])
                    )
                )
            )
        else:
            output[name]["mean_surrogate_r2"] = float(np.mean(original["surrogate_r2"]))
            output[name]["mean_local_prediction_error"] = float(
                np.mean(
                    abs(
                        np.asarray(original["local_predictions"])
                        - np.asarray(original["probabilities"])
                    )
                )
            )
    return output


def repeated_dataset_experiment(
    X,
    y,
    *,
    seeds=(11, 29, 47),
    max_rows=1200,
    queries=4,
    native_baselines=True,
    model_families=None,
):
    """CPU comparison with untouched final cases in every split repeat.

    All seeds and capped sample indices are saved. Repeats condition on the same
    public dataset; bootstrap uncertainty does not describe fresh populations.
    """
    import hashlib
    import time

    from sklearn.model_selection import train_test_split

    from .auditor import ModelAuditor

    X, y = pd.DataFrame(X).reset_index(drop=True), np.asarray(y)
    if queries < 1 or max_rows < 80 or len(seeds) < 2:
        raise ValueError("Need >=2 seeds, >=80 allowed rows and >=1 final query")
    subset = np.arange(len(X))
    if len(X) > max_rows:
        subset, _ = train_test_split(subset, train_size=max_rows, stratify=y, random_state=2026)
        subset = np.sort(subset)
    X, y = X.iloc[subset].reset_index(drop=True), y[subset]
    rows = []
    for seed in seeds:
        clock = time.perf_counter()
        auditor = ModelAuditor(
            random_state=int(seed),
            model_families=model_families or ["logistic", "random_forest", "extra_trees"],
            n_reference=4,
            n_perturbations=8,
        ).fit(X, y)
        query = auditor.X_test_.head(queries)
        audits = []
        for index in range(len(query)):
            audit = auditor.verify(query.iloc[[index]])
            decision = audit["probability"] >= 0.5
            agreement = np.array(
                [
                    bool(model.predict(query.iloc[[index]])[0]) == decision
                    for model in auditor.models_.values()
                ]
            )
            eligible = np.array([name in auditor.eligible_models_ for name in auditor.models_])
            baseline = local_baselines(audit, agreement & eligible, top_k=auditor.config.top_k)
            tolerances = []
            best = max(m["validation"]["accuracy"] for m in auditor.model_results_)
            for tolerance in [0.0, 0.02, 0.05, 0.1, 0.2]:
                mask = agreement & np.array(
                    [
                        m["validation"]["accuracy"] >= best - tolerance - 1e-12
                        for m in auditor.model_results_
                    ]
                )
                selected = local_baselines(audit, mask, top_k=auditor.config.top_k)
                tolerances.append(
                    {
                        "tolerance": tolerance,
                        "eligible_agreeing": int(mask.sum()),
                        "majority_reasons": selected["majority_signed_topk"]["reasons"],
                    }
                )
            audits.append(
                {
                    "query_index_in_test": index,
                    "verification": audit,
                    "baselines": baseline,
                    "tolerance_sensitivity": tolerances,
                }
            )
        performance = auditor.evaluate()
        group_column = next(
            (name for name in ["sex", "SEX", "personal_status_sex"] if name in auditor.X_test_),
            None,
        )
        fairness = (
            auditor.evaluate_fairness(
                auditor.X_test_,
                y[auditor.split_indices_["test"]],
                auditor.X_test_[group_column].fillna("<missing>").astype(str).to_numpy(),
            )
            if group_column
            else None
        )
        native = (
            native_method_diagnostics(auditor, query, seed=int(seed))
            if native_baselines
            else {"status": "disabled_by_profile"}
        )
        rows.append(
            {
                "seed": int(seed),
                "models": auditor.compare_models(),
                "performance": performance,
                "deployed_model": auditor.deployed_name_,
                "audits": audits,
                "native_methods": native,
                "fairness": fairness,
                "fairness_group_column": group_column,
                "fairness_scope": "Observed final-test group rates only; no ethical/legal fairness or causal claim; explanation coverage not estimated from four cases.",
                "split_indices": auditor.split_indices_,
                "reference_indices": auditor.reference_indices_,
                "fidelity_reference_indices": auditor.fidelity_reference_indices_,
                "wall_seconds": time.perf_counter() - clock,
            }
        )
    summary = {}
    for selector in [
        "single_model_topk",
        "multi_model_average",
        "majority_signed_topk",
        "simple_perturbation_stability",
        "ere_empirical",
    ]:
        per_seed = np.array(
            [np.mean([a["baselines"][selector]["coverage"] for a in r["audits"]]) for r in rows]
        )
        summary[selector] = cluster_bootstrap_mean(per_seed, repeats=2000, seed=2026)
    predictive_summary = {}
    for metric in ["accuracy", "auroc", "brier", "log_loss"]:
        values = [run["performance"][run["deployed_model"]][metric] for run in rows]
        if all(value is not None for value in values):
            predictive_summary[metric] = cluster_bootstrap_mean(values, repeats=2000, seed=2026)
    native_summary = {}
    for method in ["shap_permutation", "lime_continuous"]:
        completed = [
            run["native_methods"][method]
            for run in rows
            if run["native_methods"].get(method, {}).get("status") == "completed"
        ]
        if len(completed) >= 2:
            native_summary[method] = {
                metric: cluster_bootstrap_mean(
                    [r[metric] for r in completed], repeats=2000, seed=2026
                )
                for metric in ["top_1_retention", "direction_retention"]
            }
    return {
        "rows_used": len(X),
        "features": X.shape[1],
        "sample_indices_in_source": subset.tolist(),
        "normalized_sample_sha256": hashlib.sha256(
            X.to_csv(index=False).encode() + y.tobytes()
        ).hexdigest(),
        "runs": rows,
        "coverage_summary": summary,
        "predictive_summary": predictive_summary,
        "native_method_summary": native_summary,
        "formal_verification_coverage": 0.0,
        "uncertainty_scope": "Percentile resampling of the recorded split-repeat blocks conditional on fixed public data; few repeats are weak and intervals do not establish population coverage.",
        "explanation_correctness": "Unknown on real data; diagnostics are not causal explanation accuracy.",
        "selection_protocol": "Prespecified sample cap, seeds and first final-test query positions; no outcome-based case filtering.",
    }


def crossed_retraining_experiment(seed=42):
    """Actual six-factor 2-level experiment on known synthetic time cohorts.

    Time is a deliberately generated cohort, not fabricated historical activity.
    Retraining resamples data. Method units agree, but explanation games differ.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    from .explainers import shap_explain

    rng = np.random.default_rng(seed)
    query = pd.DataFrame([[1.0, -0.5, 0.2, 0.7], [1.03, -0.48, 0.2, 0.68]], columns=list("abcd"))
    references = [pd.DataFrame(rng.normal(size=(6, 4)), columns=list("abcd")) for _ in range(2)]
    tensor = np.empty((2, 2, 2, 2, 2, 2, 4))
    for architecture in range(2):
        for retrain in range(2):
            for period in range(2):
                # Pair architectures on identical data to keep that contrast clear.
                local = np.random.default_rng(seed + 10 * retrain + period)
                train = pd.DataFrame(
                    local.normal(size=(300, 4)) + [period * 0.5, 0, 0, 0], columns=list("abcd")
                )
                logits = train.to_numpy() @ np.array([1.5, -1.0, period * 0.5, 0.0])
                labels = local.random(len(train)) < 1 / (1 + np.exp(-logits))
                model = (
                    LogisticRegression(max_iter=500)
                    if architecture == 0
                    else RandomForestClassifier(
                        n_estimators=30, min_samples_leaf=3, random_state=retrain
                    )
                )
                model.fit(train, labels)
                for reference in range(2):
                    p = model.predict_proba(query)[:, 1]
                    deletion = np.empty((2, 4))
                    for j, name in enumerate(query.columns):
                        for i in range(2):
                            replaced = pd.concat([query.iloc[[i]]] * 6, ignore_index=True)
                            replaced[name] = references[reference][name].to_numpy()
                            deletion[i, j] = p[i] - model.predict_proba(replaced)[:, 1].mean()
                    shap = shap_explain(
                        model, query, references[reference], seed=seed, max_evals=27
                    )
                    for perturbation in range(2):
                        tensor[architecture, perturbation, retrain, period, 0, reference] = (
                            deletion[perturbation]
                        )
                        tensor[architecture, perturbation, retrain, period, 1, reference] = shap[
                            "attributions"
                        ][perturbation]
    factors = ["architecture", "input", "retraining", "synthetic_time", "method", "reference"]
    return {
        "factor_names": factors,
        "factor_levels": {
            "architecture": ["logistic", "random_forest"],
            "input": ["original", "constrained_perturbation"],
            "retraining": ["resampled_training_0", "resampled_training_1"],
            "synthetic_time": ["base_cohort", "shifted_cohort"],
            "method": ["marginal_replacement", "shap_permutation"],
            "reference": ["background_0", "background_1"],
        },
        "values": tensor.tolist(),
        "per_feature": {
            name: crossed_decomposition(tensor[..., j], factors)
            for j, name in enumerate(query.columns)
        },
        "seed": seed,
        "scope": "Uniform empirical complete crossed design, 64 cells per feature; no causal random-effects interpretation or population decomposition interval.",
        "limitations": [
            "Time cohort changes both covariates and synthetic conditional mechanism by design",
            "Each retrain/time cell uses a separately generated training sample, shared across architectures",
            "Crossed coordinates allow a finite decomposition but do not identify natural population mechanisms",
        ],
    }
