"""Exact finite-sample bounds and empirical crossed-factor decomposition."""

from itertools import combinations

import numpy as np
from scipy.stats import beta


def _counts(successes: int, n: int, alpha: float) -> None:
    if not isinstance(n, (int, np.integer)) or not isinstance(successes, (int, np.integer)):
        raise TypeError("Counts must be integers")
    if n < 0 or not 0 <= successes <= n or not 0 < alpha < 1:
        raise ValueError("Require 0 <= successes <= n and 0 < alpha < 1")


def binomial_bounds(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Clopper-Pearson interval, including the uninformative n=0 case."""
    _counts(successes, n, alpha)
    lo = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, n-successes+1))
    hi = 1.0 if successes == n else float(beta.ppf(1-alpha/2, successes+1, n-successes))
    return lo, hi


def lower_bound(successes: int, n: int, alpha: float = 0.05) -> float:
    _counts(successes, n, alpha)
    return 0.0 if successes == 0 else float(beta.ppf(alpha, successes, n-successes+1))


def upper_bound(successes: int, n: int, alpha: float = 0.05) -> float:
    _counts(successes, n, alpha)
    return 1.0 if successes == n else float(beta.ppf(1-alpha, successes+1, n-successes))


def holm_adjust(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected a finite vector of p-values in [0,1]")
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def crossed_decomposition(values, factor_names: list[str]) -> dict:
    """Functional ANOVA over a complete balanced Cartesian grid.

    Every axis is a factor; run separately for each feature. The uniform empirical
    product measure is explicit. This is NOT a random-effects or causal estimator.
    Missing cells, repeated factor names and nonfinite data are rejected.
    """
    y = np.asarray(values, dtype=float)
    if (any(not isinstance(name, str) or not name or ':' in name for name in factor_names)
            or y.ndim != len(factor_names) or len(set(factor_names)) != y.ndim
            or y.ndim < 1 or y.ndim > 8 or any(n < 2 for n in y.shape)
            or not np.isfinite(y).all()):
        raise ValueError("Need 1..8 unique factors with >=2 levels and a finite full grid")
    components: dict[tuple[int, ...], np.ndarray] = {(): np.full((1,) * y.ndim, y.mean())}
    variances = {}
    for size in range(1, y.ndim + 1):
        for subset in combinations(range(y.ndim), size):
            complement = tuple(i for i in range(y.ndim) if i not in subset)
            effect = y.mean(axis=complement, keepdims=True) if complement else y.copy()
            for smaller, component in components.items():
                if set(smaller) < set(subset):
                    effect = effect - component
            components[subset] = effect
            variances[":".join(factor_names[i] for i in subset)] = float(np.mean(effect**2))
    total = float(np.var(y))
    return {"mean": float(y.mean()), "total_variance": total,
            "components": variances,
            "fractions": {k: v / total if total > 0 else 0.0 for k, v in variances.items()},
            "reconstruction_error": float(np.max(np.abs(y - sum(components.values())))),
            "scope": "Uniform empirical full-factorial grid; interactions retained; no population CI"}


def cluster_bootstrap_mean(values, *, confidence_level=0.95, repeats=1000, seed=0) -> dict:
    """Bootstrap independent clusters along axis 0, never individual nested rows."""
    a = np.asarray(values, float)
    if a.ndim < 1 or len(a) < 2 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("Need at least two finite independent clusters")
    if not 0 < confidence_level < 1 or repeats < 100:
        raise ValueError("Invalid bootstrap settings")
    means = a.reshape(len(a), -1).mean(axis=1)
    rng = np.random.default_rng(seed)
    samples = np.array([rng.choice(means, len(means), replace=True).mean() for _ in range(repeats)])
    tail = (1-confidence_level)/2
    return {"mean": float(means.mean()), "interval": np.quantile(samples, [tail, 1-tail]).tolist(),
            "clusters": len(a), "method": "percentile cluster bootstrap; asymptotic approximation"}


def calibrate_abstention(scores, failures, thresholds, *, risk=0.1, alpha=0.05) -> dict:
    """Simultaneous selective error bounds for a predeclared finite threshold grid.

    Scores and binary failure labels must come from untouched iid calibration cases
    and a frozen scoring/failure procedure. Correlated feature rows are not cases.
    """
    scores, failures = np.asarray(scores, float), np.asarray(failures)
    grid = np.asarray(thresholds, float)
    if (scores.ndim != 1 or failures.shape != scores.shape or grid.ndim != 1
            or len(grid) == 0 or not np.isfinite(scores).all() or not np.isfinite(grid).all()
            or not np.isin(failures, [0, 1]).all() or not 0 < risk < 1 or not 0 < alpha < 1):
        raise ValueError("Invalid calibration inputs")
    rows = []
    for threshold in np.unique(grid):
        selected = scores >= threshold
        n, errors = int(selected.sum()), int(failures[selected].sum())
        bound = upper_bound(errors, n, alpha / len(np.unique(grid)))
        rows.append({"threshold": float(threshold), "n": n, "failures": errors,
                     "risk_upper": bound, "accepted": bool(n > 0 and bound <= risk)})
    accepted = [row for row in rows if row["accepted"]]
    chosen = max(accepted, key=lambda r: r["n"]) if accepted else None
    return {"threshold": chosen["threshold"] if chosen else None, "grid": rows,
            "risk_target": risk, "confidence_level": 1-alpha,
            "scope": "Selective probability of the specified observed failure event; iid fixed-policy cases required"}
