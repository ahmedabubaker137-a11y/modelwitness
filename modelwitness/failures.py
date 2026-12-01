"""Evidence-based failure probes for frozen predictors and held-out observations."""

import numpy as np
import pandas as pd

from .analytics import (
    _binary,
    _frame,
    _probabilities,
    discover_failures,
    drift_report,
    fairness_report,
)


def failure_audit(
    predict_proba,
    X,
    y=None,
    groups=None,
    reference=None,
    verification=None,
    seed=42,
    repeats=99,
    reference_labels=None,
    comparison_predictors=(),
    alpha=0.05,
    min_group_size=20,
    max_features=30,
):
    """Probe marginal dependencies, errors and finite-comparison disagreements.

    Marginal donor replacement is a model sensitivity probe, not a causal effect.
    With an independent fixed development reference and untouched iid evaluation
    cases, percentile paired case bootstrap intervals are approximate sampling
    intervals. If reference is absent, outputs explicitly remain descriptive.
    A loss increase cannot by itself establish a shortcut or spurious relationship.
    """
    frame = _frame(X)
    if not isinstance(repeats, int) or repeats < 19 or not 0 < alpha < 1 or max_features < 1:
        raise ValueError("Invalid repeats, alpha, or feature limit")
    pool = _frame(reference) if reference is not None else frame
    if set(pool) != set(frame):
        raise ValueError("Reference schema differs")
    p = _probabilities(predict_proba, frame)
    predictions = [p, *[_probabilities(model, frame) for model in comparison_predictors]]
    drift = drift_report(pool, frame, alpha=alpha, seed=seed) if reference is not None else None
    findings = discover_failures(np.column_stack(predictions), verification, drift)
    if reference is not None:
        numeric = [
            col
            for col in frame
            if pd.api.types.is_numeric_dtype(frame[col])
            and pd.api.types.is_numeric_dtype(pool[col])
        ]
        if numeric:
            center = pool[numeric].median()
            scale = pool[numeric].quantile(0.75) - pool[numeric].quantile(0.25)
            scale = scale.where(scale > 0, 1.0)
            ref_scores = ((pool[numeric] - center) / scale).abs().max(axis=1).dropna()
            current_scores = ((frame[numeric] - center) / scale).abs().max(axis=1)
            if len(ref_scores):
                threshold = float(ref_scores.quantile(0.99))
                indices = np.flatnonzero(current_scores.to_numpy() > threshold)
                if len(indices):
                    findings.append(
                        {
                            "kind": "reference_range_outlier_probe",
                            "severity": "review",
                            "rows": indices.tolist(),
                            "evidence": {
                                "score": "Maximum absolute reference-IQR standardized feature deviation",
                                "reference_99th_percentile": threshold,
                                "current_scores": current_scores.iloc[indices].tolist(),
                                "features": list(map(str, numeric)),
                                "scope": "Exploratory reference-relative outliers; not a calibrated OOD test",
                            },
                            "remediation": "Inspect input validity and feature combinations; obtain representative labeled cases before extending verification scope.",
                        }
                    )
    truth = None if y is None else _binary(y, "y")
    if truth is not None and len(truth) != len(frame):
        raise ValueError("Labels differ from evaluated row count")
    if reference_labels is not None:
        reference_labels = _binary(reference_labels, "reference_labels")
        if len(reference_labels) != len(pool) or reference is None:
            raise ValueError("Reference labels need a matching independent reference")
    group_report = None
    if groups is not None:
        if truth is None:
            raise ValueError("Subgroup error analysis requires labels")
        group_report = fairness_report(
            truth, p >= 0.5, groups, alpha=alpha, min_group_size=min_group_size
        )
        eligible = [g for g in group_report["groups"] if not g["small_sample"]]
        if len(eligible) >= 2:
            best = min(eligible, key=lambda g: g["error_rate"]["value"])
            for group in eligible:
                if group["error_rate"]["interval"][0] > best["error_rate"]["interval"][1]:
                    findings.append(
                        {
                            "kind": "subgroup_error_disparity",
                            "severity": "high",
                            "evidence": {"group": group, "comparison_group": best},
                            "remediation": "Inspect held-out errors and sample representation before changing decision policy.",
                        }
                    )
    rng = np.random.default_rng(seed)
    probes = []
    columns = list(frame)[:max_features]
    # One independent donor row per held-out case, fixed before feature probes.
    donors = pool.iloc[rng.integers(0, len(pool), len(frame))].reset_index(drop=True)
    for col in columns:
        altered = frame.copy().reset_index(drop=True)
        altered[col] = donors[col]
        q = _probabilities(predict_proba, altered)
        difference = np.abs(q - p) if truth is None else (q - truth) ** 2 - (p - truth) ** 2
        estimates = np.array(
            [rng.choice(difference, len(difference), replace=True).mean() for _ in range(repeats)]
        )
        local_alpha = alpha / max(len(columns), 1)
        interval = np.quantile(estimates, [local_alpha / 2, 1 - local_alpha / 2]).tolist()
        effect_range = (0.0, 1.0) if truth is None else (-1.0, 1.0)
        radius = (effect_range[1] - effect_range[0]) * np.sqrt(
            np.log(2 * len(columns) / alpha) / (2 * len(frame))
        )
        concentration = [
            max(effect_range[0], float(difference.mean() - radius)),
            min(effect_range[1], float(difference.mean() + radius)),
        ]
        probe = {
            "feature": str(col),
            "n": len(frame),
            "mean_effect": float(difference.mean()),
            "effect": "absolute_probability_change" if truth is None else "brier_loss_increase",
            "paired_bootstrap_interval": interval,
            "simultaneous_hoeffding_interval": concentration if reference is not None else None,
            "hoeffding_scope": "Finite-sample simultaneous mean-effect bounds only for untouched iid evaluation cases, a frozen predictor and an independent fixed donor pool. Supplying a reference is not proof of independence.",
            "repeats": repeats,
            "interval_scope": "Approximate Bonferroni percentile case bootstrap conditional on a fixed independent donor pool"
            if reference is not None
            else "Descriptive resampling only; donor pool reuses evaluation data",
            "decision_change_rate": float(np.mean((p >= 0.5) != (q >= 0.5))),
        }
        probes.append(probe)
        if difference.mean() > 0.05:
            findings.append(
                {
                    "kind": "feature_dependency_probe",
                    "severity": "review",
                    "affected_features": [str(col)],
                    "evidence": probe,
                    "remediation": "Assess whether this model dependency is justified. Marginal replacement may be off-manifold; this is not proof of shortcut learning.",
                }
            )
        if (
            truth is not None
            and reference_labels is not None
            and pd.api.types.is_numeric_dtype(frame[col])
            and pd.api.types.is_numeric_dtype(pool[col])
        ):

            def association(values, labels):
                a = values.to_numpy(float)
                keep = np.isfinite(a)
                return (
                    float(np.corrcoef(a[keep], labels[keep])[0, 1])
                    if keep.sum() > 3 and np.std(a[keep]) > 0 and np.std(labels[keep]) > 0
                    else None
                )

            left, right = association(pool[col], reference_labels), association(frame[col], truth)
            if (
                left is not None
                and right is not None
                and left * right < 0
                and abs(left - right) > 0.5
            ):
                findings.append(
                    {
                        "kind": "association_reversal_probe",
                        "severity": "review",
                        "affected_features": [str(col)],
                        "evidence": {
                            "reference_label_correlation": left,
                            "evaluation_label_correlation": right,
                            "reference_n": len(pool),
                            "evaluation_n": len(frame),
                            "scope": "Exploratory correlation reversal; unadjusted descriptive screen",
                        },
                        "remediation": "Investigate population composition, leakage and possible spurious associations using a new labeled validation sample. This screen does not establish causality.",
                    }
                )
    return {
        "findings": findings,
        "feature_probes": probes,
        "fairness": group_report,
        "drift": drift,
        "n": len(frame),
        "seed": seed,
        "alpha": alpha,
        "reference_independent_declared": reference is not None,
        "limitations": [
            "Predictor and feature-screen policy must be frozen before evaluation",
            "No causality, automatic spurious-feature identification, or universal failure detection",
            "Bootstrap intervals are approximate and simultaneous interpretation needs enough repeats; exploratory association screens are descriptive",
            "At most the first configured feature limit is probed",
        ],
    }
