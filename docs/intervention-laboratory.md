# Paired intervention laboratory

```python
from modelwitness import InterventionPlan, ModelAuditor

auditor = ModelAuditor(model_families=["logistic", "extra_trees"]).fit(X, y)
result = auditor.intervention_test(plan=InterventionPlan(
    kinds=("input", "retraining", "hyperparameters", "reference", "method", "temporal"),
    repeats=2, max_cases=8, verification_cases=4, seed=714,
))
```

Variants use identical declared evaluation rows. Refits use only original training
rows; calibration and deployment/eligibility selection use the original calibration
and validation partitions. Audit-policy/final-test rows never enter fitting or
selection. The original auditor is unchanged. Training indices and evaluation/
reference fingerprints make that separation inspectable.

Retraining uses within-class bootstraps and declared seeds. Hyperparameter tests
change a bounded fitted-family parameter. Reference tests resample original training
rows excluding the independent fidelity reference. Native SHAP/LIME tests retain
method-specific units. Temporal tests fit ordered original training prefixes and
evaluate the current auditor with historical-attribution gates. These are chronological
only when source order is chronological; upload order is not invented time evidence.

Immutable features, numerical bounds, categorical domains, action directions and
dependencies govern requested robustness/method perturbations. No feasible paired
input within the proposal budget yields an explicit failure, never duplicate padding.
Internal SHAP reference masking retains its documented off-manifold limitation;
attribution masking is distinct from an actionable input change.

Results contain before/after prediction metrics when labels exist, confidence,
importance, scoped coverage, signed top-k retention, rank stability and attribution
changes. Verification can use a smaller explicitly reported subset. These empirical
diagnostics provide no iid certificate over a fixed model collection, causal
correctness or future-time guarantee.

```sh
modelwitness stress --families logistic,extra_trees --interventions input,retraining,hyperparameters,reference,method,temporal --intervention-repeats 2 --intervention-cases 8 --output interventions.json
```

The Stress Tests dashboard exposes the same plan and per-variant results. Authenticated
`/api/audits` requests use `operation: "stress"`, `stress_interventions`,
`intervention_repeats` and `intervention_cases`. `cohort_audit_cases` controls the
separate report/fairness audit budget. Method tests require the `explain` extra.
All jobs retain queue, deadline and memory limits.

`modelwitness.cache.prediction_cache` supplies a bounded context for repeated queries
on frozen models. Keys include exact input/schema and model identity, outputs are
copied, and entries disappear on exit. Do not mutate pipelines inside the context;
calibration invalidates entries. Cache hits are optimizations, not independent
observations. The completion study records workload-specific speed and memory.
