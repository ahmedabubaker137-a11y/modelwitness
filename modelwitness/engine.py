"""Explanation Reliability Engine (ERE), independent of training and web layers."""

from dataclasses import asdict, dataclass
from typing import TypedDict

import numpy as np
from scipy.stats import rankdata

from .stats import lower_bound


class FeatureEvidence(TypedDict):
    feature: str
    attribution: float
    direction: int
    model_support: float
    model_successes: int
    model_lower_bound: float | None
    perturbation_support: float
    perturbation_lower_bound: float | None
    deletion_effect: float
    fidelity_pass: bool
    temporal_support: float | None
    status: str
    reasons: list[str]


@dataclass(frozen=True)
class EREConfig:
    confidence_level: float = 0.95
    reliability_threshold: float = 0.8
    top_k: int = 3
    min_models: int = 3
    robustness_threshold: float = 0.8
    fidelity_threshold: float = 0.01
    temporal_threshold: float = 0.8

    def __post_init__(self):
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
               for v in (self.top_k, self.min_models)):
            raise TypeError("top_k and min_models must be integers")
        for value in (self.confidence_level, self.reliability_threshold,
                      self.robustness_threshold, self.temporal_threshold):
            if not 0 < value < 1:
                raise ValueError("Confidence and support thresholds must be in (0,1)")
        if (self.top_k < 1 or self.min_models < 1 or self.fidelity_threshold < 0
                or not np.isfinite(self.fidelity_threshold)):
            raise ValueError("Invalid feature count, model count, or fidelity threshold")


def support_events(attributions: np.ndarray, deployed: np.ndarray, k: int) -> np.ndarray:
    """Top-k magnitude AND matching nonzero direction. Ties use column order."""
    a = np.asarray(attributions, float)
    base = np.asarray(deployed, float)
    if a.ndim != 2 or base.shape != (a.shape[1],) or not np.isfinite(a).all() or not np.isfinite(base).all():
        raise ValueError("Expected finite [draw,feature] attributions and a deployed vector")
    if k < 1:
        raise ValueError("top_k must be positive")
    top = np.zeros(a.shape, dtype=bool)
    indices = np.argsort(-np.abs(a), axis=1, kind="stable")[:, :k]
    np.put_along_axis(top, indices, True, axis=1)
    return top & (np.sign(a) == np.sign(base)) & (base != 0) & (a != 0)


class ExplanationReliabilityEngine:
    def __init__(self, config: EREConfig | None = None):
        self.config = config or EREConfig()

    def verify(self, attributions, deployed_attribution, names, *, decisions=None,
               perturbations=None, fidelity=None, shifted=False, temporal_attributions=None,
               inference="empirical", sampling_contract=None) -> dict:
        """Audit compatible probability-scale explanations for one fixed input.

        `decisions` is the eligibility AND deployed-decision-agreement mask. For iid
        inference it must be determined by the frozen contract per independent draw.
        `fidelity` is a separately evaluated signed feature-deletion effect; direction
        alignment is tested here. Perturbations are deployed-model explanations.
        """
        c = self.config
        a, base = np.asarray(attributions, float), np.asarray(deployed_attribution, float)
        events = support_events(a, base, c.top_k)
        d = len(base)
        if d == 0 or len(names) != d or len(set(names)) != d:
            raise ValueError("Feature names must be unique and match nonempty attributions")
        if inference not in {"empirical", "iid"}:
            raise ValueError("inference must be empirical or iid")
        if inference == "iid" and (not isinstance(sampling_contract, dict) or not all(
            sampling_contract.get(key) for key in ["independent_draws", "frozen_eligibility", "description"]
        )):
            raise ValueError("iid inference requires an explicit independent, frozen sampling contract")
        mask = np.ones(len(a), dtype=bool) if decisions is None else np.asarray(decisions)
        if mask.dtype != bool or mask.shape != (len(a),):
            raise ValueError("decisions must be a Boolean eligibility/agreement vector")
        n = int(mask.sum())
        successes = events[mask].sum(axis=0)
        rates = successes / n if n else np.zeros(d)
        # Two families of d one-sided lower bounds share a single error budget.
        alpha = (1-c.confidence_level) / (2*d)
        model_lcb: list[float | None] = [lower_bound(int(s), n, alpha) for s in successes] if inference == "iid" else [None]*d
        perturb_rate = np.zeros(d)
        perturb_lcb: list[float | None] = [None]*d
        perturb_n = 0
        if perturbations is not None:
            pe = support_events(perturbations, base, c.top_k)
            perturb_n = len(pe)
            if perturb_n:
                perturb_rate = pe.mean(axis=0)
                # Contract must also cover iid perturbations when using formal bounds.
                if inference == "iid" and sampling_contract.get("independent_perturbations"):
                    perturb_lcb = [lower_bound(int(s), perturb_n, alpha) for s in pe.sum(axis=0)]
        effects = np.zeros(d) if fidelity is None else np.asarray(fidelity, float)
        if effects.shape != (d,) or not np.isfinite(effects).all():
            raise ValueError("fidelity must contain finite per-feature signed deletion effects")
        fidelity_ok = (effects * base > 0) & (np.abs(effects) >= c.fidelity_threshold)
        temporal = None
        if temporal_attributions is not None:
            te = support_events(temporal_attributions, base, c.top_k)
            if len(te) == 0:
                raise ValueError("Temporal evidence cannot be empty")
            temporal = te.mean(axis=0)
        deployed_top = set(np.argsort(-np.abs(base), kind="stable")[:c.top_k].tolist())
        features: list[FeatureEvidence] = []
        for j, name in enumerate(names):
            reasons = []
            if j not in deployed_top or base[j] == 0:
                reasons.append("not a nonzero deployed top-k reason")
            if n < c.min_models:
                reasons.append("too few eligible decision-agreeing models")
            if shifted:
                reasons.append("distribution shift invalidates reference scope")
            if fidelity is None or not fidelity_ok[j]:
                reasons.append("signed deletion fidelity requirement failed or unavailable")
            if perturb_n == 0:
                reasons.append("perturbation evidence unavailable")
            if temporal is not None and temporal[j] < c.temporal_threshold:
                reasons.append("temporal support below threshold")
            if inference == "iid":
                model_lower, perturb_lower = model_lcb[j], perturb_lcb[j]
                if model_lower is None or model_lower < c.reliability_threshold:
                    reasons.append("simultaneous model-support lower bound below threshold")
                if perturb_lower is None or perturb_lower < c.robustness_threshold:
                    reasons.append("simultaneous perturbation lower bound below threshold or unavailable")
            else:
                if rates[j] < c.reliability_threshold:
                    reasons.append("empirical model support below threshold")
                if perturb_rate[j] < c.robustness_threshold:
                    reasons.append("empirical perturbation support below threshold")
            passed = not reasons
            status = ("verified_under_specified_conditions" if inference == "iid" else "empirically_supported") if passed else "unverified"
            features.append({"feature": str(name), "attribution": float(base[j]),
                "direction": int(np.sign(base[j])), "model_support": float(rates[j]),
                "model_successes": int(successes[j]), "model_lower_bound": model_lcb[j],
                "perturbation_support": float(perturb_rate[j]), "perturbation_lower_bound": perturb_lcb[j],
                "deletion_effect": float(effects[j]), "fidelity_pass": bool(fidelity_ok[j]),
                "temporal_support": float(temporal[j]) if temporal is not None else None,
                "status": status, "reasons": reasons})
        passing = [f for f in features if f["status"] != "unverified"]
        verified = [f["feature"] for f in passing if inference == "iid"]
        correlations = []
        for row in a[mask]:
            x, y = rankdata(abs(row)), rankdata(abs(base))
            correlations.append(float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else 0.0)
        summary_score = 100 * float(np.mean([
            min(f["model_support"], f["perturbation_support"], float(f["fidelity_pass"]))
            for j, f in enumerate(features) if j in deployed_top]))
        if shifted:
            summary_score = 0.0
        complete = len(verified) == len([j for j in deployed_top if base[j] != 0]) and bool(verified)
        status = "insufficient_evidence" if n < c.min_models else (
            "human_review_required" if shifted else (
            "verified_under_specified_conditions" if complete else "partially_verified" if verified else "empirical_evidence_only" if passing else "uncertain"))
        return {"algorithm": "ERE-0.1", "status": status, "inference": inference,
            "eligible_agreeing_models": n, "models_total": len(a), "perturbation_draws": perturb_n,
            "features": features, "verified_reasons": verified,
            "empirically_supported_reasons": [f["feature"] for f in passing] if inference == "empirical" else [],
            "unverified_reasons": [f["feature"] for f in features if f["status"] == "unverified"],
            "summary_score": summary_score, "score_is_probability": False,
            "rank_correlation": float(np.mean(correlations)) if correlations else None,
            "direction_agreement": np.mean(np.sign(a[mask]) == np.sign(base), axis=0).tolist() if n else None,
            "shifted": bool(shifted), "temporal_evidence_available": temporal is not None,
            "human_review_recommended": not bool(verified), "config": asdict(c),
            "sampling_contract": sampling_contract,
            "assumptions": ["Compatible feature definitions, probability scale and reference distribution",
                "iid mode: independent proposal draws and frozen per-draw eligibility conditional on fixed data",
                "iid perturbations from declared fixed constrained distribution for perturbation bounds",
                "Familywise bounds apply to one input; repeated adaptive queries need a new error budget"],
            "limitations": ["No guarantee over the full theoretical Rashomon set",
                "Deletion sensitivity is an operational fidelity diagnostic, not causal truth",
                "No temporal generalization guarantee; unobserved drift may remain",
                "Empirical fixed collections do not support iid model confidence intervals"]}
