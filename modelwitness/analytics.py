"""Auditing diagnostics. All results describe models and observed samples, not causes."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, wasserstein_distance

from .stats import binomial_bounds, holm_adjust


def _binary(values, name):
    a = np.asarray(values)
    if a.ndim != 1 or not len(a) or not np.isin(a, [0, 1]).all():
        raise ValueError(f"{name} must be a nonempty binary vector")
    return a.astype(int)


def fairness_report(y_true, y_pred, groups, coverage=None, alpha=0.05, min_group_size=20):
    """Observed group disparities with simultaneous Bonferroni exact rate intervals.

    Rows must be independent for interval interpretation. Groups may be tuples to
    represent intersections; small groups remain visible but are flagged.
    """
    y, pred = _binary(y_true, "y_true"), _binary(y_pred, "y_pred")
    g = list(groups)
    if len(y) != len(pred) or len(g) != len(y) or not 0 < alpha < 1:
        raise ValueError("Incompatible groups or alpha")
    cov = None if coverage is None else _binary(coverage, "coverage")
    if cov is not None and len(cov) != len(y):
        raise ValueError("Coverage length differs")
    keys = list(dict.fromkeys(g))
    if any(pd.isna(k) if not isinstance(k, tuple) else any(pd.isna(v) for v in k) for k in keys):
        raise ValueError("Group labels cannot be missing")
    group_reports = []
    adjusted_alpha = alpha / (len(keys) * (5 if cov is not None else 4))
    for key in keys:
        mask = np.array([v == key for v in g])
        yt, yp = y[mask], pred[mask]

        def rate(success, n):
            return {
                "value": float(success / n) if n else None,
                "successes": int(success),
                "n": int(n),
                "interval": list(binomial_bounds(int(success), int(n), adjusted_alpha)),
            }

        row = {
            "group": str(key),
            "n": int(mask.sum()),
            "small_sample": bool(mask.sum() < min_group_size),
            "selection_rate": rate(yp.sum(), len(yp)),
            "true_positive_rate": rate(yp[yt == 1].sum(), (yt == 1).sum()),
            "false_positive_rate": rate(yp[yt == 0].sum(), (yt == 0).sum()),
            "error_rate": rate((yp != yt).sum(), len(yt)),
        }
        if cov is not None:
            row["verification_coverage"] = rate(cov[mask].sum(), int(mask.sum()))
        group_reports.append(row)

    def disparity(metric):
        rates = [r[metric] for r in group_reports]
        if any(r["value"] is None for r in rates) or len(rates) < 2:
            return {
                "difference": None,
                "interval": [0.0, 1.0],
                "reason": "Undefined group denominator or fewer than two groups",
            }
        values = [r["value"] for r in rates]
        lower = max(
            0.0, max(r["interval"][0] for r in rates) - min(r["interval"][1] for r in rates)
        )
        upper = min(
            1.0, max(r["interval"][1] for r in rates) - min(r["interval"][0] for r in rates)
        )
        return {"difference": max(values) - min(values), "interval": [lower, upper]}

    selection = [r["selection_rate"]["value"] for r in group_reports]
    tpr, fpr = disparity("true_positive_rate"), disparity("false_positive_rate")
    equalized = (
        None
        if tpr["difference"] is None or fpr["difference"] is None
        else max(tpr["difference"], fpr["difference"])
    )
    return {
        "groups": group_reports,
        "demographic_parity": disparity("selection_rate"),
        "equal_opportunity": tpr,
        "false_positive_disparity": fpr,
        "equalized_odds_difference": equalized,
        "disparate_impact": min(selection) / max(selection) if max(selection) else None,
        "confidence_level": 1 - alpha,
        "interval_scope": "Simultaneous exact binomial rate intervals; independent rows required",
        "limitations": "Observed disparities do not establish ethical fairness or legal compliance; protected groups must be specified by the auditor.",
    }


def _frame(values):
    frame = pd.DataFrame(values).copy()
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Need nonempty data with unique columns")
    for col in frame.select_dtypes(include=np.number):
        if np.isinf(frame[col].to_numpy(dtype=float)).any():
            raise ValueError("Infinite values are not supported")
    return frame


def correlation_shift_test(reference, current, permutations=199, seed=42, max_features=30):
    """Permutation test of squared correlation-matrix change on complete cases.

    Labels are exchangeable under equality of the joint distributions. The test
    detects some dependence changes, not every possible multivariate shift.
    A common positive pooled scale prevents overflow and is invariant to label
    permutations; correlations are invariant to positive feature scaling.
    """
    a, b = _frame(reference), _frame(current)
    if set(a) != set(b) or not isinstance(permutations, (int, np.integer)) or permutations < 19:
        raise ValueError("Need matching schemas and >=19 permutations")
    cols = [
        c for c in a if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])
    ][:max_features]
    x, z = a[cols].dropna().to_numpy(float), b[cols].dropna().to_numpy(float)
    result = {
        "features": list(map(str, cols)),
        "reference_complete_cases": len(x),
        "current_complete_cases": len(z),
        "permutations": permutations,
        "method": "Permutation squared Frobenius correlation difference (upper triangle)",
        "scope": "Complete-case joint numeric distribution; at most first30 numeric features; independent exchangeable rows required",
    }
    if len(cols) < 2 or min(len(x), len(z)) < 4:
        return {**result, "statistic": None, "pvalue": 1.0, "insufficient_data": True}
    # Independent uniform subsampling limits CPU; selection is unrelated to values.
    rng = np.random.default_rng(seed)
    x = x[rng.choice(len(x), min(len(x), 1000), replace=False)]
    z = z[rng.choice(len(z), min(len(z), 1000), replace=False)]
    scale = np.maximum(np.max(np.abs(x), axis=0), np.max(np.abs(z), axis=0))
    scale[scale == 0] = 1.0
    x, z = x / scale, z / scale
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Correlation inputs could not be standardized finitely")
    indices = np.triu_indices(len(cols), k=1)

    def correlation(values):
        centered = values - values.mean(axis=0)
        norm = np.sqrt((centered**2).sum(axis=0))
        normalized = np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)
        return normalized.T @ normalized

    def statistic(left, right):
        result = float(np.sum((correlation(left)[indices] - correlation(right)[indices]) ** 2))
        if not np.isfinite(result):
            raise ValueError("Correlation statistic is nonfinite")
        return result

    observed = statistic(x, z)
    pooled = np.concatenate([x, z])
    exceed = 0
    for _ in range(permutations):
        perm = rng.permutation(len(pooled))
        exceed += statistic(pooled[perm[: len(x)]], pooled[perm[len(x) :]]) >= observed - 1e-12
    return {
        **result,
        "statistic": observed,
        "pvalue": (exceed + 1) / (permutations + 1),
        "sampled_reference_n": len(x),
        "sampled_current_n": len(z),
        "seed": seed,
    }


def drift_report(reference, current, alpha=0.05, bins=10, joint_permutations=199, seed=42):
    """Two-sample marginal tests with Holm correction including missingness tests.

    Numeric histograms use fixed reference quantiles plus infinite outer bins.
    Categorical tests share the union support; unseen categories are retained.
    """
    a, b = _frame(reference), _frame(current)
    if set(a.columns) != set(b.columns) or not 0 < alpha < 1 or bins < 2:
        raise ValueError("Schema mismatch or invalid settings")
    records, pvalues = [], []
    for col in a.columns:
        left, right = a[col], b[col]
        missing_table = np.array(
            [[left.isna().sum(), left.notna().sum()], [right.isna().sum(), right.notna().sum()]]
        )
        miss_p = (
            float(chi2_contingency(missing_table, correction=False).pvalue)
            if np.all(missing_table.sum(axis=0) > 0)
            else 1.0
        )
        row = {
            "feature": str(col),
            "reference_missing": float(left.isna().mean()),
            "current_missing": float(right.isna().mean()),
            "missing_pvalue": miss_p,
        }
        numeric = pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right)
        if numeric:
            x, z = left.dropna().to_numpy(float), right.dropna().to_numpy(float)
            if not len(x) or not len(z):
                row.update({"kind": "numeric", "pvalue": 1.0, "insufficient_data": True})
            else:
                edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
                if len(edges) == 1:
                    epsilon = max(abs(float(edges[0])), 1.0) * 1e-8
                    edges = np.array([-np.inf, edges[0] - epsilon, edges[0] + epsilon, np.inf])
                else:
                    edges = np.r_[-np.inf, edges[1:-1], np.inf]
                p, q = (
                    np.histogram(x, edges)[0].astype(float),
                    np.histogram(z, edges)[0].astype(float),
                )
                p, q = (p + 0.5) / (p.sum() + 0.5 * len(p)), (q + 0.5) / (q.sum() + 0.5 * len(q))
                ks = ks_2samp(x, z)
                row.update(
                    {
                        "kind": "numeric",
                        "pvalue": float(ks.pvalue),
                        "ks": float(ks.statistic),
                        "wasserstein": float(wasserstein_distance(x, z)),
                        "psi": float(np.sum((q - p) * np.log(q / p))),
                        "jensen_shannon_divergence": float(jensenshannon(p, q, base=2) ** 2),
                    }
                )
        else:
            # Tagged strings distinguish missingness from literal category text.
            x, z = (
                left.map(lambda v: ("missing", "") if pd.isna(v) else (type(v).__name__, str(v))),
                right.map(lambda v: ("missing", "") if pd.isna(v) else (type(v).__name__, str(v))),
            )
            support = list(dict.fromkeys(list(x) + list(z)))
            counts = np.array(
                [
                    [sum(v == k for v in x) for k in support],
                    [sum(v == k for v in z) for k in support],
                ]
            )
            pvalue = (
                float(chi2_contingency(counts, correction=False).pvalue)
                if len(support) > 1
                else 1.0
            )
            p, q = (
                (counts[0] + 0.5) / (len(x) + 0.5 * len(support)),
                (counts[1] + 0.5) / (len(z) + 0.5 * len(support)),
            )
            row.update(
                {
                    "kind": "categorical",
                    "pvalue": pvalue,
                    "unseen_categories": [k[1] for k in support if k not in set(x)],
                    "sparse_cells": bool((counts < 5).any()),
                    "jensen_shannon_divergence": float(jensenshannon(p, q, base=2) ** 2),
                }
            )
        records.append(row)
        pvalues.extend([row["pvalue"], miss_p])
    joint = correlation_shift_test(a, b, joint_permutations, seed)
    adjusted = holm_adjust([*pvalues, joint["pvalue"]])
    joint["adjusted_pvalue"] = float(adjusted[-1])
    joint["shifted"] = bool(adjusted[-1] <= alpha)
    for i, row in enumerate(records):
        row.update(
            {
                "adjusted_pvalue": float(adjusted[2 * i]),
                "missing_adjusted_pvalue": float(adjusted[2 * i + 1]),
                "shifted": bool(min(adjusted[2 * i : 2 * i + 2]) <= alpha),
            }
        )
    return {
        "shifted": any(r["shifted"] for r in records) or joint["shifted"],
        "features": records,
        "joint_correlation": joint,
        "alpha": alpha,
        "correction": "Holm over marginal, missingness and joint correlation tests",
        "limitations": "Independent observations required; sparse categorical chi-square tests are approximate. Marginal shift is not concept drift. This batch test does not certify an individual input as in distribution.",
    }


def _probabilities(predictor, frame):
    p = np.asarray(predictor(frame), float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Predictor must return finite binary probabilities in [0,1]")
    if p.ndim == 2 and p.shape[1] == 2:
        if not np.allclose(p.sum(axis=1), 1.0, rtol=1e-6, atol=1e-8):
            raise ValueError("Binary probability rows must sum to one")
        p = p[:, 1]
    if p.shape != (len(frame),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Predictor must return binary probabilities")
    return p


def counterfactual_search(
    predict_proba: Callable,
    x,
    donors,
    immutable=(),
    bounds=None,
    categorical=None,
    dependency_validator=None,
    comparison_predictors=(),
    desired_class=None,
    max_results=3,
    actions=None,
    integer_features=(),
    min_diversity=0.0,
    interpolation_steps=1,
    max_candidates=5000,
    seed=42,
):
    """Search observed donors projected onto immutable values; no causal claim.

    Candidates satisfying all validators are ranked by scaled L1 plus categorical
    mismatch distance. Optimality is only within the finite feasible donor pool.
    """
    original, pool = _frame(x), _frame(donors)
    if (
        len(original) != 1
        or set(original.columns) != set(pool.columns)
        or not 1 <= max_results <= 100
        or min_diversity < 0
        or not isinstance(interpolation_steps, int)
        or interpolation_steps < 1
        or not isinstance(max_candidates, int)
        or max_candidates < 1
    ):
        raise ValueError("Need one input row and matching donor schema")
    pool = pool[original.columns]
    immutable = list(immutable)
    if not set(immutable).issubset(pool.columns):
        raise ValueError("Unknown immutable feature")
    if original.isna().any().any() or pool.isna().any().any():
        raise ValueError("Counterfactual search requires complete candidate data")
    if not set(integer_features).issubset(pool.columns) or not set(actions or {}).issubset(
        pool.columns
    ):
        raise ValueError("Unknown action/integer feature")
    numeric = set(pool.select_dtypes(include=np.number)) - set(categorical or {})
    if not set(integer_features).issubset(numeric):
        raise ValueError("Integer constraints require numerical features")
    if any(v not in {"increase", "decrease", "any"} for v in (actions or {}).values()):
        raise ValueError("Unknown action direction")
    if any(col not in numeric for col, v in (actions or {}).items() if v != "any"):
        raise ValueError("Directional actions require numerical features")
    if len(pool) * interpolation_steps > max_candidates:
        pool = pool.sample(n=max(1, max_candidates // interpolation_steps), random_state=seed)
    candidates = pool.copy()
    augmented = []
    for weight in np.linspace(1 / interpolation_steps, 1, interpolation_steps):
        proposal = pool.copy()
        for col in numeric - set(immutable):
            proposal[col] = original.iloc[0][col] + weight * (pool[col] - original.iloc[0][col])
            if col in integer_features:
                proposal[col] = np.rint(proposal[col])
        augmented.append(proposal)
    candidates = pd.concat(augmented, ignore_index=True)
    for col in immutable:
        candidates[col] = original.iloc[0][col]
    keep = np.ones(len(candidates), bool)
    for col, direction in (actions or {}).items():
        if direction == "increase":
            keep &= (candidates[col] >= original.iloc[0][col]).to_numpy()
        elif direction == "decrease":
            keep &= (candidates[col] <= original.iloc[0][col]).to_numpy()
    for col, (lo, hi) in (bounds or {}).items():
        if col not in pool or not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Invalid bound")
        keep &= candidates[col].between(lo, hi).to_numpy()
    for col, allowed in (categorical or {}).items():
        if col not in pool:
            raise ValueError("Unknown categorical feature")
        keep &= candidates[col].isin(allowed).to_numpy()
    if dependency_validator:
        keep &= np.array([bool(dependency_validator(row)) for _, row in candidates.iterrows()])
    candidates = candidates.loc[keep].drop_duplicates()
    initial = int(_probabilities(predict_proba, original)[0] >= 0.5)
    desired = 1 - initial if desired_class is None else desired_class
    if desired not in (0, 1):
        raise ValueError("desired_class must be binary")
    if candidates.empty:
        return {
            "candidates": [],
            "reason": "No feasible donors",
            "scope": "Finite donor search; no causal guarantee",
        }
    probs = _probabilities(predict_proba, candidates)
    success = (probs >= 0.5) == desired
    comparison = [_probabilities(p, candidates) for p in comparison_predictors]
    for p in comparison:
        success &= (p >= 0.5) == desired
    coordinate_columns = []
    for col in candidates:
        if pd.api.types.is_numeric_dtype(pool[col]) and col not in (categorical or {}):
            scale = float(pool[col].quantile(0.75) - pool[col].quantile(0.25))
            scale = scale if scale > 0 else max(float(pool[col].max() - pool[col].min()), 1.0)
            coordinate_columns.append(
                (candidates[col].to_numpy(float) - float(original.iloc[0][col])) / scale
            )
        else:
            # Category coordinates are compared by mismatch below, not ordinal codes.
            coordinate_columns.append((candidates[col] != original.iloc[0][col]).to_numpy().astype(float))
    coordinates = np.column_stack(coordinate_columns)
    distances = np.abs(coordinates).sum(axis=1)
    valid = np.flatnonzero(success)
    selected: list[int] = []
    ordered = valid[np.argsort(distances[valid], kind="stable")]

    def separation(i, j):
        total = 0.0
        for axis, col in enumerate(candidates):
            total += (
                abs(coordinates[i, axis] - coordinates[j, axis])
                if col in numeric
                else float(candidates.iloc[i][col] != candidates.iloc[j][col])
            )
        return total

    for candidate in ordered:
        if all(separation(candidate, prior) >= min_diversity for prior in selected):
            selected.append(int(candidate))
        if len(selected) == max_results:
            break
    results = [
        {
            "features": candidates.iloc[i].to_dict(),
            "probability": float(probs[i]),
            "distance": float(distances[i]),
            "comparison_models": len(comparison),
        }
        for i in selected
    ]
    return {
        "original_class": initial,
        "desired_class": int(desired),
        "candidates": results,
        "feasible_candidates": len(candidates),
        "min_diversity": min_diversity,
        "interpolation_steps": interpolation_steps,
        "scope": "Finite donor/interpolation search with greedy distance-separated selection; no continuous global optimality. Model changes are not causal or guaranteed real-world outcomes.",
    }


def stress_scenarios(
    X, severity=0.1, seed=42, immutable=(), bounds=None, categorical=None, dependencies=None, actions=None
):
    """Deliberately extreme diagnostics, not a realistic perturbation distribution."""
    frame = _frame(X)
    if not 0 < severity <= 1:
        raise ValueError("severity must be in (0,1]")
    if not set(immutable).issubset(frame):
        raise ValueError("Unknown immutable feature")
    from .constraints import validate_dependencies

    def feasible(row):
        return (
            all(
                pd.notna(row[col]) and lo <= row[col] <= hi
                for col, (lo, hi) in (bounds or {}).items()
            )
            and all(row[col] in values for col, values in (categorical or {}).items())
            and validate_dependencies(row, dependencies)
        )

    if not all(feasible(row) for _, row in frame.iterrows()):
        raise ValueError("Original stress rows violate supplied constraints")
    rng = np.random.default_rng(seed)
    noise, missing, shift, corruption = (frame.copy() for _ in range(4))
    for col in frame.select_dtypes(include=np.number):
        if col in immutable:
            continue
        scale = float(frame[col].std(ddof=0)) or 1.0
        noise[col] = frame[col] + rng.normal(0, severity * scale, len(frame))
        shift[col] = frame[col] + 3 * severity * scale
        changed = rng.choice(len(frame), size=max(1, int(severity * len(frame))), replace=False)
        corruption.loc[corruption.index[changed], col] = (
            frame[col].iloc[rng.permutation(changed)].to_numpy()
        )
    missing_mask = rng.random(frame.shape) < severity
    for col in immutable:
        missing_mask[:, frame.columns.get_loc(col)] = False
    missing = missing.mask(missing_mask)
    scenarios = {
        "numerical_noise": noise,
        "missing_features": missing,
        "population_shift": shift,
        "broken_correlations": corruption,
    }
    for scenario in scenarios.values():
        for col, (lo, hi) in (bounds or {}).items():
            if col not in frame or not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Invalid stress bounds")
            scenario[col] = scenario[col].clip(lo, hi)
        from .constraints import feasibility_validator
        valid = np.array([feasible(row) and (not actions or feasibility_validator(frame.iloc[[i]], actions=actions)(row))
                          for i, (_, row) in enumerate(scenario.iterrows())])
        scenario.loc[~valid] = frame.loc[~valid]
        scenario.attrs.update(
            {
                "scope": "Deliberate stress; explicit constraints enforced; no realism guarantee",
                "rejected_fraction": float((~valid).mean()),
                "severity": severity,
            }
        )
    return scenarios


def discover_failures(probabilities, verification=None, drift=None):
    p = np.asarray(probabilities, float)
    if p.ndim == 1:
        p = p[:, None]
    if p.ndim != 2 or not p.size or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Need sample-by-model probability matrix")
    findings = []
    uncertain = np.flatnonzero(np.abs(p.mean(axis=1) - 0.5) < 0.1)
    conflicting = np.flatnonzero(((p >= 0.5).any(axis=1)) & ((p < 0.5).any(axis=1)))
    for name, indices in [
        ("uncertain_predictions", uncertain),
        ("model_decision_conflict", conflicting),
    ]:
        if len(indices):
            findings.append(
                {
                    "kind": name,
                    "severity": "review",
                    "rows": indices.tolist(),
                    "evidence": {"count": len(indices), "total": len(p)},
                    "remediation": "Inspect these decisions and compare held-out subgroup error rates.",
                }
            )
    if verification and verification.get("status") not in (
        "verified",
        "Verified under specified conditions",
        "verified_under_specified_conditions",
    ):
        findings.append(
            {
                "kind": "verification_abstention",
                "severity": "review",
                "evidence": verification,
                "remediation": "Inspect failed feature gates and gather independent evidence before verification.",
            }
        )
    if drift and drift.get("shifted"):
        findings.append(
            {
                "kind": "distribution_shift",
                "severity": "high",
                "evidence": drift,
                "remediation": "Reassess calibration and acquire labels from the changed population.",
            }
        )
    return findings
