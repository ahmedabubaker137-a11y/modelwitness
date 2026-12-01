# Understanding and extending ModelWitness

This guide describes the implemented prototype, including what its evidence does
and does not support. Read `ALGORITHM.md` for the formal contract and
`technical-review.md` for references. A technical interview should demonstrate
independent understanding, including the ability to identify weaknesses in this
implementation. Running a tool does not establish authorship of its algorithms.

## A worked explanation audit

Suppose the deployed probability of class 1 is 0.72. Replacing income with a
reference value changes that probability to 0.52; replacing debt changes it to
0.78. The signed replacement effects are +0.20 and -0.06. Income supports class
1 relative to that replacement; debt opposes class 1. These effects are on a
probability scale and need not sum to 0.72 or to a baseline-adjusted prediction.

Among five eligible decision-agreeing comparison models, suppose income is a
top-two reason with positive sign in four. Its empirical support is 4/5 = 0.8.
That is an exact summary of those five models, not an 80% confidence statement
about every possible trained model. If the five were chosen adaptively or share
an unspecified training-selection process, a binomial confidence interval would
not repair the sampling problem.

For a separate experiment with ten genuinely independent accepted draws and ten
successes, a one-sided 95% Clopper-Pearson lower bound solves
`L^10 = 0.05`. Hence `L = 0.05^(1/10) = 0.741134...`. Even perfect observed
agreement does not certify support of 0.8. Without multiplicity adjustment, at
least 14/14 successes are needed for this particular bound to exceed 0.8.
ERE divides its error budget across both model and perturbation feature families,
so its simultaneous lower bounds are smaller. This is deliberate uncertainty,
not a numerical defect.

## A worked interaction decomposition

Consider an attribution observed over two models and two reference distributions:

| | Reference A | Reference B |
|---|---:|---:|
| Model A | 0 | 2 |
| Model B | 2 | 0 |

The overall mean is 1. Both model means and both reference means are 1, so both
main effects are zero. The interaction component is `[[-1, 1], [1, -1]]`.
Its mean square is 1, which equals the total variance. An additive-only analysis
would miss all the instability. `crossed_decomposition` retains this interaction
and reconstructs every original grid cell.

This decomposition is exact for a uniform empirical product measure over the
observed complete grid. It does not assume that naturally occurring model and
reference distributions are independent. Instead, the investigator must actually
construct all grid combinations. An impossible, dependent, or incomplete design
requires a different analysis; the function rejects incomplete/nonfinite grids.

## Architecture and evidence flow

```mermaid
flowchart LR
    D[Tabular data] --> S[Five disjoint splits]
    S --> M[Fit and compare models]
    M --> A[Compatible raw-feature attributions]
    A --> E[ERE feature gates]
    P[Constrained perturbations] --> E
    F[Separate deletion effects] --> E
    T[Optional temporal evidence] --> E
    R[Shift diagnostics] --> E
    E --> O[Evidence or abstention]
    O --> J[SDK / CLI / reports / dashboard]
```

The library and numerical core work without FastAPI or the dashboard. The SDK
currently defaults to an empirical collection. Formal iid inference is available through the independently sampled proposal
workflow and the lower-level engine contract. A dictionary asserting independence
is not proof that independence holds; the sampler records its actual proposals,
rejections, training seeds, fixed eligibility rule, and query scope.

## Applying the independent workflows

```python
from modelwitness.sampling import ModelProposal

# Freeze the pilot, thresholds, reference rows, and this query before sampling.
query = auditor.X_test_.head(1)
proposal = ModelProposal(families=("logistic",),
    hyperparameter_choices=(("logistic", "C", (0.1, 1.0, 10.0)),), seed=817)
sampler = auditor.independent_sampler(proposal)
conditional = sampler.verify_until(query, stages=(30, 100),
    perturbation_draws=128)
print(conditional["verified_reasons"], conditional["sequential_design"])

# Separate unused case-level calibration; no threshold is also a valid result.
policy = auditor.calibrate_policy(risk=0.1, alpha=0.05)
print(policy.calibration_["threshold"])
print(policy.verify(query)["accepted"])
```

The sampler's law is conditional on fixed training/validation/probability-
calibration data and a frozen pilot cutoff. Its result concerns that proposal
distribution, not every good model. The staged rule preallocates alpha across the
finite stage grid; starting a new search after inspecting failure needs a new
error budget. A returned risk policy controls its declared observable challenge
event under unchanged iid deployment cases, not intrinsic explanation truth.

`collect_crossed_experiment` measures all six sources with actual model retraining
and retains every interaction. Its approximate uncertainty resamples complete
randomized repeats, not nested feature rows. Synthetic window labels must remain
labeled as synthetic; shuffled convenience records do not create historical data.

## Questions and answers

### 1. What problem does this project solve?

It measures whether a proposed feature explanation persists across selected
comparison models, constrained nearby inputs, and optional historical evidence,
while checking a deployed-model deletion diagnostic. It can withhold verification
when the observed evidence or assumptions are inadequate.

### 2. Why is an attribution plot insufficient?

A plot displays a method's output for a specified model and reference choice.
It usually does not quantify how that output changes across retraining,
near-optimal models, or shifts. A visually clear explanation can be unstable.

### 3. What is ERE's contribution?

ERE implements a transparent conjunction of feature-level support, direction,
robustness, fidelity, temporal, and shift gates, with separate empirical and iid
evidence modes. Its statistical ingredients are established methods. The project
does not claim to have invented Clopper-Pearson bounds, functional ANOVA, or
risk-controlled selection, nor to have proved a new universal guarantee.

### 4. What is a theoretical Rashomon set?

For a specified loss, hypothesis class, distribution, and tolerance, it is the
set of models whose risk is within that tolerance of the best achievable risk.
In this prototype the relevant set is an empirical collection selected by
validation performance, which is narrower and subject to sampling error.

### 5. Can the sampled models represent every good model?

No. Search choices determine which architectures and hyperparameters are seen.
An absent architecture can contain a near-optimal model with a conflicting
explanation. Report the proposal/search procedure and sensitivity to tolerance.

### 6. Why can accurate models disagree about reasons?

Correlated features can provide interchangeable predictive information. Finite
data, regularization, optimization, and architecture choices favor different
representations. Accuracy agreement constrains predictions, not attribution
identifiability or causal interpretation.

### 7. What is the feature-support estimand?

For a fixed input and deployed attribution direction, it is the probability that
a feature is among the top-k absolute attributions and has the same nonzero sign,
conditional on the declared model eligibility and decision agreement. Empirical
mode replaces that probability with a finite collection proportion.

### 8. Why condition on decision agreement?

Reasons for opposing decisions answer different questions. ERE's mask combines
near-optimal eligibility and deployed-decision agreement. Always also inspect how
many models were excluded: perfect conditional explanation agreement can coexist
with widespread prediction disagreement.

### 9. What makes iid mode defensible?

Model proposals must be independent draws from a fixed procedure, with a frozen
per-draw acceptance rule, conditional on fixed data and the deployed explanation.
Perturbation bounds require their own independent draws from a fixed declared
distribution. Shared data do not automatically invalidate conditional independence
of independent training randomizations, but adaptive ensemble selection can.

### 10. Why is the default ensemble empirical?

The SDK intentionally compares a small heterogeneous set of trained families.
That useful engineering collection is not automatically iid from a defined model
distribution. It reports empirical support and leaves formal model bounds absent.

### 11. Does independence across random seeds guarantee everything?

No. It may justify a conditional training-randomness estimand if the proposal and
acceptance mechanism are fixed. It does not include uncertainty in the training
dataset, all future populations, or models outside that generator.

### 12. What does a 95% confidence bound mean?

Under the stated repeated-sampling design, the procedure covers the true parameter
at least 95% of the time. It is not a posterior probability that this particular
fixed parameter lies in the observed interval.

### 13. How does Clopper-Pearson work?

It inverts binomial tail tests. A one-sided lower bound for s successes in n
trials is the alpha quantile of Beta(s, n-s+1), with lower bound zero for s=0.
The two-sided interval uses alpha/2 in each tail and handles boundary counts.

### 14. Why use an exact interval instead of a Wald interval?

The normal Wald interval can badly undercover near probabilities zero or one,
especially with few trials. Exact binomial intervals are conservative under the
binomial model and naturally handle all-success and zero-success outcomes.

### 15. Why correct across features?

Selecting the best-looking reason after inspecting many features creates multiple
opportunities for a false claim. ERE uses an error allocation of
`(1-confidence_level)/(2*d)` for each one-sided model or perturbation bound.
The union bound does not require different features to be independent.

### 16. Does this correction cover every dashboard query?

No. Its stated family is the feature claims for one fixed input. Repeated adaptive
queries, changing thresholds after inspection, and ongoing monitoring need their
own error budgets or methods designed for sequential use.

### 17. Why not pool perturbations and models as independent trials?

Several perturbations of one model share that model. Counting every nested
model-input pair as an independent model draw overstates the sample size. ERE
keeps model support and deployed-model perturbation evidence in separate gates.

### 18. When is a cluster bootstrap appropriate?

When clusters are independently sampled and within-cluster dependence is allowed.
The provided helper resamples cluster means along axis zero. It uses a percentile
bootstrap and is an asymptotic approximation; a small cluster count weakens it.

### 19. What does top-k mean when magnitudes tie?

The implementation sorts by descending absolute attribution with a stable sort,
so original feature order breaks ties. This makes results reproducible but means
feature ordering matters at exact ties; sensitivity to k and ties should be shown.

### 20. Why require a nonzero attribution direction?

Zero has no directional support for the decision. Treating two zero attributions
as agreement would reward an explanation that says nothing. Both deployed and
comparison attributions must be nonzero for the support event.

### 21. Is rank correlation the verification criterion?

No. Average rank correlation summarizes similarity in absolute attribution
rankings. A high global correlation can hide one important feature's direction
reversal. Verification uses explicit feature gates rather than this summary alone.

### 22. What does the SDK's local attribution measure?

It measures a raw feature's marginal reference-replacement effect on probability
of class 1. Raw categorical features are replaced together, preserving their
meaning despite one-hot preprocessing. The method is not labeled SHAP or LIME.

### 23. Do these effects add to the prediction?

Generally no. Each feature is replaced independently in the original input, and
interactions can be counted in several effects. Additive efficiency is a property
of certain attribution constructions, not of arbitrary deletion measurements.

### 24. Why must explanations share a scale?

An attribution in log-odds is not directly interchangeable with a probability
effect. Different category groupings, background distributions, or output classes
also change interpretation. Adapters must explicitly align these definitions.

### 25. What is the fidelity check?

ERE checks that a separately supplied signed deletion effect aligns with the
deployed attribution and exceeds an absolute magnitude threshold. This is an
operational sensitivity diagnostic, not proof of explanation correctness.

### 26. Can fidelity be circular?

Yes, if the explanation and validation use the identical replacement calculation
and reference observations. The SDK separates reference subsets for the checks,
but both still use related deletion semantics. Stronger validation could use
independent intervention designs or justified conditional replacements.

### 27. What makes perturbations realistic?

Their distribution must respect valid ranges, category domains, immutable
features, and domain dependencies. Donor-based interpolation is a practical local
proposal, not an automatic guarantee of realism. A domain validator can reject
invalid combinations; severe stress tests are explicitly separate diagnostics.

### 28. What does perturbation robustness claim?

It measures how often the original feature remains a top-k reason with matching
direction under the specified perturbation process. It says nothing about every
point in a geometric ball unless a separate worst-case argument is established.

### 29. What happens when no eligible models remain?

Support rates have no evidentiary denominator, and the minimum-model gate fails.
ERE returns insufficient evidence and unverified reasons. Adding irrelevant models
or replacing missing bounds with optimistic values would be incorrect.

### 30. What is the reliability score?

It is a dashboard summary: for each deployed top-k feature, take the minimum of
empirical model support, perturbation support, and the binary fidelity pass;
average and multiply by 100. Shift forces zero. It is explicitly not a calibrated
probability, and it does not replace the full decision rule or temporal gate.

### 31. Why use conjunctions instead of a weighted verification average?

A weighted average can let perfect agreement compensate for failed fidelity.
The gate design preserves each requirement. The score remains descriptive while
the feature status records specific failures a reviewer can inspect.

### 32. What does temporal stability mean here?

Named caller-defined historical windows can be retrained with retrain_snapshots;
verify_temporal compares their deployed models on the same current query/reference.
When historical attribution rows are supplied, ERE measures their support events
against the present deployed attribution. It can fail a temporal support threshold.
It does not infer future temporal generalization from a few historical snapshots.

### 33. How should retraining and time be separated?

Collect multiple retraining seeds at multiple times under a controlled design.
Otherwise a change between two snapshots could arise from either cause. The
crossed decomposition can analyze factors and interactions only when the full
balanced design is actually observed.

### 34. Why keep decomposition interactions?

The effect of a reference distribution may depend on the model or explanation
method. The worked 2-by-2 example has zero main effects and all interaction.
Attributing its variance to independent additive sources would be misleading.

### 35. Does functional ANOVA prove source causality?

No. It partitions variation under an explicitly chosen empirical product measure.
Its orthogonality comes from that complete-grid measure. Causal attribution or
population variance components require additional designs and assumptions.

### 36. What is risk-controlled abstention?

The calibration helper and integrated AuditRiskPolicy bound a defined binary failure rate among cases
whose frozen score exceeds a candidate threshold. It uses exact one-sided upper
binomial bounds with correction across a predeclared finite threshold grid, then
selects an accepted threshold with greatest calibration coverage.

### 37. What counts as a calibration failure?

The investigator must define an observable binary event before calibration. It
might be a prediction error or a known-reference explanation failure in a
controlled experiment. Real tabular datasets usually lack ground-truth causal
explanations, so agreement cannot silently substitute for causal truth.

### 38. Why separate probability calibration from abstention calibration?

Probability calibration adjusts a predictor's probabilities against class labels.
Selective-risk calibration bounds a policy's specified failures among accepted
cases. They use different estimands and must not reuse data adaptively without
accounting for the resulting dependence and policy selection.

The SDK uses one split for sigmoid probability calibration and a separate,
unstratified audit_policy holdout for AuditRiskPolicy. Its default failure event
is a disjoint-reference signed-deletion or fresh donor-perturbation challenge
failure for an offered reason. This is observable operational risk, not causal
explanation correctness. Calibration consumes the holdout once and can abstain
when no threshold has a sufficiently small upper risk bound.

### 39. How does the SDK prevent common leakage?

It first reserves an unstratified audit-policy holdout, then makes disjoint
stratified training, validation, probability-calibration, and final-test splits.
Default proportions are approximately 40/20/15/10/15 percent for training,
validation, probability calibration, audit policy, and final testing. Imputation
and encoding are fitted inside training pipelines. Model
selection uses validation rather than final test performance. The final test must
also remain untouched during the developer's own iterative tuning.

### 40. Why use several model families?

Different inductive biases expose explanation dependence on architecture. The
default CPU collection includes linear, forest, extra-tree, histogram-boosting,
and SVM models. Optional families depend on installed packages; their presence
does not establish representativeness of the full model space.

### 41. Which metrics describe predictive performance?

Accuracy, AUROC, precision, recall, F1, Brier score, and log loss answer different
questions. Brier score and log loss assess probability forecasts. Near-optimal
selection is tied to a specified validation metric, so report that choice and
tolerance rather than treating all metric rankings as interchangeable.

### 42. What does a significant KS result establish?

Under independent two-sample observations, it provides evidence against equal
univariate distributions. It does not identify the cause, establish multivariate
equality when nonsignificant, or establish concept drift in P(Y given X).

### 43. How do PSI, Jensen-Shannon, and Wasserstein differ?

PSI compares smoothed histogram proportions and depends strongly on binning.
Jensen-Shannon divergence compares normalized discrete distributions and is
bounded when base-two logs are used. Wasserstein distance measures transport
distance in the numeric feature's units. Only the accompanying tests supply the
reported p-values; descriptive thresholds are not universal significance levels.

### 44. Why adjust drift p-values?

Testing many feature and missingness distributions creates false-alert
opportunities. The implementation uses Holm adjustment over both test families.
MonitoringHistory additionally spends alpha/[t(t+1)] across a fixed testing
stream. This union-bound construction needs valid per-window p-values; approximate
sparse categorical tests prevent a universal exact stream guarantee. Reference
rows must remain independent of every current sample, even when current windows
overlap one another.

### 45. How are unseen categorical values handled?

The diagnostic uses the union of reference and current categorical supports,
including explicitly tagged missingness, so unseen categories are retained.
Chi-square inference is approximate and sparse cells are flagged; exact or
permutation alternatives would be preferable for small sparse tables.

### 46. What invalidates verification after a shift?

The declared reference/model-generation and calibration scope may no longer
describe current cases. The shift flag blocks verification conservatively. A
negative marginal drift test is not proof that all assumptions remain valid;
joint or conditional changes can be missed.

### 47. How are fairness disparities defined?

Demographic parity is the maximum group selection rate minus the minimum.
Equal opportunity uses true-positive rates; equalized odds takes the larger of
true-positive and false-positive disparities. Disparate impact is the minimum
selection rate divided by the maximum, undefined when all are zero.

### 48. What uncertainty accompanies fairness metrics?

The implementation reports exact group rate intervals with a simultaneous
Bonferroni allocation and conservative bounds for rate differences. Groups with
small samples are flagged; zero positive/negative denominators yield undefined
conditional rates. These metrics do not establish legal or ethical fairness.

### 49. Are counterfactuals causal advice?

No. The search projects observed donors onto specified immutable values, filters
bounds, categories, and optional dependency constraints, then checks predictions.
A model flipping its label after an input edit does not show that a person could
make that change or achieve the corresponding real-world outcome.

### 50. What optimality does counterfactual search provide?

It ranks successful feasible donors by scaled numeric L1 plus categorical
mismatch distance. It can find the nearest within that finite pool; it cannot
claim a global optimum over all possible inputs. Returned distinct donors provide
limited diversity, not a formal diversity optimization objective.

### 51. How is cross-model counterfactual robustness checked?

Every supplied comparison predictor must produce the desired binary class for a
candidate. This is robustness to that finite comparison collection only. Changing
the collection, decision thresholds, or future training data can remove it.

### 52. What makes a failure finding substantive?

It names observed rows and evidence, such as conflicting model decisions,
probabilities near one-half, a failed verification status, or measured shift.
Such findings prioritize investigation. They do not prove shortcut learning or
spurious causality merely because a heuristic indicator fires.

### 53. How should benchmark comparisons be interpreted?

Compare methods on the same inputs, deployed predictors, scales, and reference
protocol. Report computation, agreement, robustness, coverage, and known-reference
errors separately. If a baseline is absent or ERE does not outperform it, say so;
an extra abstention gate often reduces coverage rather than improving accuracy.

### 54. What can synthetic experiments establish?

Known generators let us test binomial coverage, contradictory attribution events,
shift detection, and controlled failure labels against known quantities. Results
validate those scenarios, not all real explanations. Real datasets exercise the
pipeline but generally cannot measure causal explanation correctness directly.

### 55. What are the main engineering risks and extension points?

The core risks are misdeclared independence, incompatible explanations,
off-manifold replacements, insufficient sample sizes, and adaptive reuse of data.
The project now implements conditional model-generation sampling, independent
audit-policy calibration, joint correlation-shift tests, and complete crossed
retraining studies. Useful further work includes validated conditional attribution
providers, stronger independently measured failure events, and larger repeated
experiments. Each extension needs targeted tests and an updated
statistical contract, not just another dashboard control.

## Independent exercises

1. **Agreement metric.** Implement the support event from scratch for three
   attribution vectors. Include a zero effect, a sign reversal, and a magnitude
   tie. Compare against `support_events` and explain stable tie breaking.
2. **Confidence interval.** Compute the ten-success one-sided lower bound by
   hand. Then compute the simultaneous bound for five features using ERE's
   two-family allocation. Explain why it is smaller and what population it covers.
3. **Empirical Rashomon collection.** Given validation accuracies
   `[0.82, 0.84, 0.83, 0.78]` and tolerance 0.02, select the eligible models.
   State the inequality explicitly and discuss floating-point boundaries. Change
   the tolerance and compare explanation support without looking at test labels.
4. **Threshold change.** Set the reliability threshold to 0.9. Identify which
   empirical rates and lower bounds now fail. Explain why changing it after
   observing outcomes is different from predeclaring an operating point.
5. **Perturbation test.** Make income mutable and age immutable. Draw donor-based
   numerical perturbations, enforce valid ranges, add a domain dependency rule,
   and show that every accepted input obeys it. Contrast with deliberate noise.
6. **Benchmark interpretation.** Run the benchmark command. Locate the raw output,
   seed, dataset source, environment, and denominators behind each percentage.
   Explain which metrics have genuine reference truth and which are descriptive.
7. **Assumption violation.** Duplicate each of ten model explanations 100 times.
   Explain why empirical support is unchanged but a naive binomial lower bound
   falsely tightens. Propose a correctly defined independent cluster analysis.
8. **Decomposition.** Reproduce the worked interaction table using
   `crossed_decomposition`. Modify one cell and manually recompute the main and
   interaction effects. Verify that components reconstruct all cells.
9. **Calibration.** Define a synthetic binary failure event, freeze a score and
   threshold grid on development data, then use fresh iid calibration cases with
   `calibrate_abstention`. Evaluate the selected policy on another untouched set.
10. **Improve a component.** Add an optional categorical permutation drift test
    for sparse tables. Predeclare its resampling design, seed it, test a null and
    known shift, and preserve Holm correction across all reported hypotheses.
11. **Explain fidelity limits.** Construct correlated duplicate features. Show how
    marginal replacement leaves the data manifold and compare with a justified
    conditional replacement procedure. Do not call either measurement causal.
12. **Security review.** Trace a dataset from upload to training and report output.
    Check size limits, accepted formats, schema validation, authentication, HTML
    escaping, and the absence of untrusted pickle deserialization. Record remaining
    controls needed before exposing the service to other users.

## Reading the code productively

Start with `engine.py` and its tests, then `stats.py`, then the SDK preprocessing
and data splits. Read analytics and report modules after understanding the core
estimands. Check `PROJECT_STATUS.md` and actual experiment outputs before asserting
that a planned feature, benchmark, deployment, or quality check is complete.
