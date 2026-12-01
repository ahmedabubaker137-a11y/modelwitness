# SDK and extension guide

`ModelAuditor.fit(X, y)` accepts a pandas DataFrame and binary labels. It owns its
preprocessing and data splits. `explain` and `verify` take raw-column rows with the
same schema. `compare_models` reports validation selection; `evaluate` uses the
reserved final test data. `X_test_` exposes that holdout for demonstrations, not
for iterative model tuning.

Public acquisition also works from an installed wheel, independent of repository
benchmark scripts:

```python
from modelwitness.datahub import load_public_dataset
X, y, provenance = load_public_dataset("german_credit", cache_dir="data/public")
```

Only the fixed German/Adult/credit-default/Wisconsin identifiers are accepted.
The first three use pinned reviewed UCI archive and normalized CSV digests; a
changed parser/source fails explicitly rather than silently refreshing its trust
record. Wisconsin uses scikit-learn's bundled source without network access.
`download=False` requires an existing downloaded archive/cache for the other
sources. Cached legacy archive acquisition time is unknown unless recorded
separately; cache preparation time is not fabricated as original acquisition.

ERE can be used without training any model. Supply a matrix with one compatible
feature attribution vector per comparison draw, a deployed vector, unique raw
feature names, a Boolean eligibility/decision mask, and perturbation explanations.
Feature-deletion effects must be measured against the deployed model on the same
prediction scale. A negative deletion effect supports a negative attribution.

```python
import numpy as np
from modelwitness import EREConfig, ExplanationReliabilityEngine

engine = ExplanationReliabilityEngine(EREConfig(top_k=1))
draws = np.tile([0.4, -0.1], (300, 1))
result = engine.verify(draws, [0.4, -0.1], ["income", "debt"],
    perturbations=draws, fidelity=[0.3, -0.08])
assert result["verified_reasons"] == []  # Fixed collection: empirical only.
```

The low-level formal `inference="iid"` additionally requires a sampling_contract dictionary with
`independent_draws`, `frozen_eligibility`, `independent_perturbations`, and a
`description`. These are assertions by the caller, not properties the software
can establish. Repeating the same fitted model does not create independent draws.
A predetermined per-draw rejection rule is permitted conditional on fixed data;
choosing the best sampled score after seeing the collection is a different design.
Independent proposal draws can legitimately return identical deterministic models
under a discrete generator; copying one observed model is not that experiment.

## Independent model-generation workflow

```python
from modelwitness.sampling import ModelProposal

query = auditor.X_test_.head(1)
sampler = auditor.independent_sampler(ModelProposal(
    families=("logistic",),
    hyperparameter_choices=(("logistic", "C", (0.1, 1.0, 10.0)),), seed=917))
assessment = sampler.verify_until(query, stages=(30, 100),
    perturbation_draws=128)
```

The pilot cutoff and query are frozen before proposals. Model records include
family, parameters, training seed, validation score, and rejection reasons.
Proposal-budget exhaustion produces empirical evidence. Completed fixed-size
samples support the stated conditional generator estimand. Stagewise alpha
spending protects stopping within the declared finite stage grid for this one
input. Repeating whole experiments adaptively requires another error budget.

## Independent case-level risk policy

The default SDK first reserves an unstratified audit-policy holdout, then separates
training, validation, sigmoid probability calibration, and final testing. These
five sets have distinct purposes. Do not inspect policy cases to tune models,
challenge rules, score definitions, or the threshold grid.

```python
policy = auditor.calibrate_policy(risk=0.1, alpha=0.05)
decision = policy.verify(auditor.X_test_.head(1))
print(policy.calibration_["threshold"], decision["accepted"])
```

The default event is an offered reason failing a third-reference signed deletion
or fresh randomized perturbation challenge. This is an observable operational
event, not a causal explanation label. A null threshold is an intentional
abstention. The policy holdout is consumed once; model/reference changes require
fresh calibration. A custom Boolean failure function needs an explicit description.

`stats.crossed_decomposition` takes a complete balanced tensor and an axis-name
list. Each axis can represent model architecture, retraining seed, input,
historical snapshot, attribution method or reference distribution. At least two
levels are required per axis. Analyze one feature at a time. All interactions are
retained, up to eight factors. Irregular missing-cell data require another design.

`longitudinal.collect_crossed_experiment` actually fits the six-factor grid with
paired architecture training interventions, explicit temporal windows, compatible
method units, and reference levels. It repeats complete designs and attaches
approximate repeat-block bootstrap uncertainty. `retrain_snapshots` and
`verify_temporal` operate on named caller-defined chronological training windows;
they never infer chronology from shuffled rows. See `benchmarks/advanced_validation.py`.

`stats.calibrate_abstention` takes one frozen score and one observed binary failure
label per independent case, plus a predeclared finite threshold grid. Do not feed
feature rows from the same person as independent cases. The resulting bound
concerns that operational failure event, not unknown explanation truth.

To extend the system, add a model factory or an attribution adapter to the SDK,
test raw-feature grouping and held-out behavior, and document compatibility.
Group explanations can be computed by calling `explain` on declared subgroups,
while fairness diagnostics can receive per-case coverage. Keep the feature and
reference contract identical when comparing groups. Monitoring and constrained
counterfactual/stress interfaces are described in [monitoring.md](monitoring.md).

## Reviewed numeric ONNX exchange

```python
from modelwitness.model_io import export_onnx, load_onnx

# This auditor was fitted locally on numerical raw columns.
artifact = export_onnx(auditor, "work/reviewed-model.onnx")
predictor = load_onnx(artifact["path"],
    trusted_sha256=artifact["sha256"], backend="reference")
probabilities = predictor.predict_proba(auditor.X_test_.head(3))
```

For an artifact from another operator, obtain the expected SHA-256 through a
reviewed channel. Computing a hash from an arbitrary upload establishes integrity
against that same upload, not trust. Loading enforces a 16 MiB cap, graph/operator
allowlists, bounded graph structure, exact raw-feature metadata, binary probability
outputs, and no external tensor data/custom functions/control flow. ONNX parsing
uses native libraries and is not an operating-system sandbox; isolate third-party
execution appropriately. Arbitrary pickle/joblib imports remain unsupported.

The exporter preserves sigmoid probability calibration for supported numerical
scikit-learn pipelines. Categorical interchange and arbitrary model converter
coverage are not implied. The recorded Windows environment could not load the
native ONNX Runtime DLL. Actual official ONNX ReferenceEvaluator execution passed
held-out logistic/forest/extra-tree round trips, with maximum probability errors
below 2.1e-7; see `benchmarks/model_io_results.json`. This evaluator is slower than
native inference. Float32 conversion can change decisions very near the threshold.

## Mixed tabular attribution and Integrated Gradients

`tabular_methods.shap_mixed_explain` masks each raw column as a group and transports
categorical values through a reversible internal encoding. The predictor receives
raw values; integer transport codes do not become ordinal measurements. Hold raw
group definitions, background, class, and probability scale fixed when comparing
models. `lime_mixed_explain` returns categorical current-value-match coefficients
and standardized continuous slopes; these mixed native coefficients are deliberately
not ERE-compatible probability contributions. Numeric inputs must be complete.

```python
from modelwitness.tabular_methods import mlp_integrated_gradients

# Fit auditor with model_families=["mlp"] on numeric raw columns first.
explanation = mlp_integrated_gradients(auditor, auditor.X_test_.head(1),
    model="mlp", steps=256)
print(explanation["completeness_residual"])
```

The adapter differentiates the fitted numerical preprocessing, MLP and sigmoid
probability calibrator analytically. Its predicted values must match deployed
probabilities, and numerical trapezoidal integration reports completeness residuals.
The generic `integrated_gradients` accepts a caller's probability-and-gradient
provider; supplying an incorrect gradient invalidates its explanation. Straight
baseline-to-input paths can leave the data manifold. Categorical gradients and
arbitrary neural-network export are not implied. The established method is
attributed to [Sundararajan, Taly and Yan](https://arxiv.org/abs/1703.01365).

Remote HTTPS inference has a separate network contract; current implementation
and test status is recorded in
[REQUIREMENTS.md](../REQUIREMENTS.md). Installing a library alone does not make an
unimplemented adapter available.
