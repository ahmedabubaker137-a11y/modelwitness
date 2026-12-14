"""Explicit mixed-feature constraints for local proposals and recourse searches."""

import operator

import numpy as np
import pandas as pd


def validate_dependencies(row, dependencies=None):
    """Evaluate a callable or conjunction of {left, op, right|value} rules.

    `right` names another feature, while `value` is a literal. Rules express
    feasibility assertions supplied by a domain owner, not learned causal facts.
    """
    if dependencies is None:
        return True
    if callable(dependencies):
        return bool(dependencies(row))
    operations = {
        "<=": operator.le,
        ">=": operator.ge,
        "<": operator.lt,
        ">": operator.gt,
        "==": operator.eq,
        "!=": operator.ne,
    }
    for rule in dependencies:
        if rule.get("op") not in operations or rule.get("left") not in row:
            raise ValueError("Invalid dependency rule")
        if ("right" in rule) == ("value" in rule):
            raise ValueError("A rule needs exactly one right feature or literal value")
        right = row[rule["right"]] if "right" in rule else rule["value"]
        if not operations[rule["op"]](row[rule["left"]], right):
            return False
    return True


def feasibility_validator(original, *, bounds=None, categorical=None, dependencies=None, actions=None):
    """Bind row-relative action constraints to one actual query, without padding."""
    frame = pd.DataFrame(original)
    if len(frame) != 1:
        raise ValueError('Feasibility validation requires one original row')
    base = frame.iloc[0]
    if not (set(bounds or {}) | set(categorical or {}) | set(actions or {})).issubset(frame):
        raise ValueError('Unknown constrained feature')
    if any(direction not in {'increase', 'decrease', 'any'} for direction in (actions or {}).values()):
        raise ValueError('Invalid action direction')
    def valid(row):
        if not validate_dependencies(row, dependencies):
            return False
        if any(pd.isna(row[name]) or not low <= row[name] <= high for name, (low, high) in (bounds or {}).items()):
            return False
        if any(row[name] not in values for name, values in (categorical or {}).items()):
            return False
        for name, direction in (actions or {}).items():
            if direction != 'any' and (pd.isna(row[name]) or pd.isna(base[name])):
                return False
            if direction == 'increase' and row[name] < base[name]:
                return False
            if direction == 'decrease' and row[name] > base[name]:
                return False
        return True
    return valid


def constrained_perturbations(
    x,
    donors,
    n=16,
    severity=0.04,
    immutable=(),
    bounds=None,
    categorical=None,
    dependencies=None,
    seed=42,
    integer_features=(),
    actions=None,
    max_attempts=20,
):
    """Sample donor-interpolated feasible local inputs using bounded rejection.

    Numeric coordinates share a donor and interpolation weight to retain some
    observed dependence. No general manifold or causal guarantee is implied.
    If rules reject proposals, fewer than n rows may be returned; never pad them
    with duplicated inputs and call them independent evidence.
    """
    original, pool = pd.DataFrame(x).copy(), pd.DataFrame(donors).copy()
    if len(original) != 1 or pool.empty or set(original) != set(pool):
        raise ValueError("One input and nonempty matching donors are required")
    if not isinstance(n, (int, np.integer)) or n < 1 or not 0 <= severity <= 1 or max_attempts < 1:
        raise ValueError("Invalid proposal count, severity or attempt limit")
    pool = pool[original.columns]
    known = set(pool)
    if not set(immutable).issubset(known) or not set(integer_features).issubset(known):
        raise ValueError("Unknown immutable/integer feature")
    categorical, bounds, actions = categorical or {}, bounds or {}, actions or {}
    if not (set(categorical) | set(bounds) | set(actions)).issubset(known):
        raise ValueError("Unknown constrained feature")
    numeric = set(pool.select_dtypes(include=np.number)) - set(categorical)
    for col in numeric:
        if (
            np.isinf(pool[col].to_numpy(float)).any()
            or np.isinf(original[col].to_numpy(float)).any()
        ):
            raise ValueError("Infinite inputs are unsupported")
    for col, (lo, hi) in bounds.items():
        if col not in numeric or not np.isfinite([lo, hi]).all() or lo > hi:
            raise ValueError("Bounds require finite ordered numeric limits")
    if any(direction not in {"increase", "decrease", "any"} for direction in actions.values()):
        raise ValueError("Action must be increase, decrease, or any")
    if any(col not in numeric for col in actions if actions[col] != "any"):
        raise ValueError("Directional actions require numerical features")
    rng, accepted = np.random.default_rng(seed), []
    base = original.iloc[0].astype(object)
    for _ in range(max_attempts * n):
        donor, row = pool.iloc[rng.integers(len(pool))], base.copy()
        weight = rng.uniform(0, severity)
        for col in pool:
            if col in immutable:
                continue
            if col in numeric and pd.notna(base[col]) and pd.notna(donor[col]):
                value = (1 - weight) * base[col] + weight * donor[col]
                if col in bounds:
                    value = np.clip(value, *bounds[col])
                if col in integer_features:
                    value = np.rint(value)
                row[col] = value
            elif rng.random() < severity:
                row[col] = donor[col]
        feasible = True
        for col, allowed in categorical.items():
            feasible &= row[col] in allowed
        for col, (lo, hi) in bounds.items():
            feasible &= pd.notna(row[col]) and lo <= row[col] <= hi
        for col, direction in actions.items():
            if direction == "increase":
                feasible &= pd.notna(row[col]) and row[col] >= base[col]
            elif direction == "decrease":
                feasible &= pd.notna(row[col]) and row[col] <= base[col]
        if feasible and validate_dependencies(row, dependencies):
            accepted.append(row.to_dict())
            if len(accepted) == n:
                break
    result = pd.DataFrame(accepted, columns=original.columns)
    result.attrs["proposal_scope"] = (
        "Constrained donor interpolation; realism depends on supplied rules"
    )
    result.attrs["accepted"] = len(result)
    result.attrs["requested"] = n
    return result
