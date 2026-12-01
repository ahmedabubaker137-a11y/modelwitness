# Explanation Reliability Engine (ERE 0.1)

ERE audits a feature-support event for one frozen input. It separates empirical evidence, conditional statistical inference, and operational fidelity. It is independent of the dashboard. Established binomial bounds, familywise correction, bootstrap resampling, and functional ANOVA are used with their existing meanings; no new general statistical theorem or priority claim is asserted.

## Objects and estimands

Fix an input x, deployed binary classifier f*, positive-class probability scale, feature names and grouping, reference distribution B, attribution provider A, and k. Let a*=A(f*,x;B). Ties in absolute attribution are resolved by feature-column order. The deployed candidate reasons are its nonzero top-k entries. Direction is the sign relative to the positive-class probability, not necessarily the predicted class.

For model draw M, define eligibility E(M) using a frozen quality rule and agreement with f*(x). For feature j define

```text
Z_j(M) = 1{j is in top-k |A(M,x;B)|,
           sign A_j(M,x;B) = sign a*_j, and both are nonzero}.
p_j(x) = P[Z_j(M)=1 | E(M)=1, fixed data and protocol].
```

The model-generation law Q must describe architecture probabilities, hyperparameter sampling, training randomness, fixed data, and stopping rule. An iid claim requires independent proposal draws from Q and frozen per-draw rejection criteria. Conditional on a fixed accepted sample size, accepted draws then target Q conditioned on E. Ranking candidates against their own observed best score is an adaptive eligibility rule; the ordinary SDK therefore reports empirical rates, not iid confidence bounds. A string describing a sampling contract records a user's assertion; software cannot prove that their experiment followed it.

For perturbation U from a fixed constrained law K_x, define an analogous deployed-model support event and probability r_j(x). Constraints must encode immutable fields, bounds, categorical validity, and dependencies. These bounds concern K_x only. An arbitrary Gaussian neighborhood is not automatically realistic.

## Three distinct scopes

1. **Fixed empirical collection:** the mean support across selected eligible models describes exactly that collection. It receives no model-sampling confidence interval and cannot receive formal feature verification.
2. **Independent-draw inference:** a declared frozen iid experiment supports inference for p_j under its model-generation law, conditional on fixed training/validation data and fixed deployed explanation. It does not integrate over data uncertainty.
3. **Complete theoretical Rashomon set:** ERE supplies no exhaustive enumeration, optimization certificate, uniform-over-model guarantee, or posterior mass calculation for this set.

Repeated attributions from one model are not new model draws. Correlated seeds, shared adaptive optimization, and repeated rows cannot be counted as independent Bernoulli observations. A common fixed training dataset does not alone prohibit conditional independence of independently generated algorithms; the conditional claim must be kept distinct from unconditional data-generating uncertainty.

## Exact bounds and simultaneous inference

Let s successes be observed among n independent eligible draws. The one-sided Clopper-Pearson lower bound at error probability eta is

```text
L(s,n;eta) = 0                                  if s=0
             BetaQuantile(eta; s, n-s+1)        otherwise.
```

The one-sided upper bound is 1 if s=n and otherwise `BetaQuantile(1-eta; s+1,n-s)`. With n=0 these bounds are [0,1]. Two-sided intervals split their error budget equally between tails.

For d declared features, ERE allocates eta=alpha/(2d) to each model-support lower bound and each perturbation-support lower bound. Each valid bound fails with probability at most eta; the union bound therefore limits any lower-bound failure across the two families to alpha. Independence between features or between the two families is unnecessary for this step. Independence within each set of Bernoulli trials remains essential. Only one-sided lower coverage is claimed; a displayed [L,1] is not a two-sided alpha-level interval.

This protects choosing displayed reasons from these d features for one fixed input and frozen deployed explanation. It does not protect arbitrary reuse over many inputs, optional stopping, changing k, tuning thresholds on the evidence, or adaptively choosing among protocols. Those uses require a prespecified larger family or a sequentially valid method.

For all successes, L(n,n;eta)=eta^(1/n). With d=10, alpha=.05, eta=.0025, even 20/20 successes yields only about .741. At least 27 successes with no failures are needed for L>=.8. This is why a small model zoo should frequently abstain rather than claim certification.

## Fidelity and verification rule

For each feature, obtain a separately evaluated signed deletion effect

```text
delta_j = f*(x) - f*(x with feature j replaced under the declared deletion rule).
```

The fidelity gate requires `delta_j*a*_j>0` and `abs(delta_j)>=fidelity_threshold`. Probability-scale effects are comparable only under compatible feature and reference semantics. This is a local sensitivity criterion, not a causal estimand, explanation completeness test, or proof that all interactions have been represented. Reusing an attribution's exact deletion calculation makes this a consistency check rather than independent fidelity validation.

A feature is verified under specified conditions only if it is a nonzero deployed top-k reason; enough eligible models are present; its simultaneous model lower bound meets the reliability threshold; its simultaneous perturbation lower bound meets the robustness threshold; its fidelity gate passes; and no declared shift invalidates scope. Iid perturbations must also be explicitly declared. Missing evidence causes abstention. If temporal snapshots are supplied, their empirical support must meet a configured threshold; absence is disclosed and does not imply temporal stability.

In empirical mode the same diagnostic gates use observed proportions and can produce `empirically_supported` reasons. `verified_reasons` remains empty. A heuristic score averages the minimum of empirical model support, perturbation support, and the binary fidelity result among deployed top-k reasons, on a 0–100 scale; a declared shift sets it to zero. This score is not a calibrated probability and does not override formal gates.

## Independent selective-risk calibration

Freeze a scoring function S, binary failure event F, and finite threshold grid T without using calibration cases. On untouched iid cases (S_i,F_i), for each t select cases S_i>=t and count n_t accepted cases and e_t failures. Use a one-sided CP upper bound U_t with error alpha/|T|. Only choose thresholds with n_t>0 and U_t<=target risk; among these, maximize observed accepted count.

For each fixed threshold, conditional on n_t, accepted failures are binomial with parameter R(t)=P(F=1|S>=t), when cases are iid from a fixed policy and distribution. Simultaneous bounds allow data-dependent selection within the fixed grid. Thus with probability at least 1-alpha over calibration, a returned threshold has R(t)<=target. If none qualifies, return no threshold. Zero accepted cases provide no risk assurance. This is a guarantee about the specified observable failure, not intrinsic explanation truth. Repeated feature rows from the same patient/customer/input are not independent cases. Distribution shift, adaptive loss definitions, and tuning on calibration invalidate the stated procedure.

## Instability decomposition with interactions

Collect a complete balanced tensor Y indexed by model architecture, perturbation, retraining replicate, time window, explanation method, and reference distribution, as available. Run decomposition separately per feature. All cells must use compatible attribution units. Distinguish architecture from retraining by a crossed experimental design; if certain architectures exist only in certain time windows, these effects are confounded and the implementation cannot separate them.

For factor subset S, define components recursively under the uniform empirical product measure:

```text
g_empty = mean(Y)
g_S = mean(Y over axes outside S) - sum(g_T for proper subsets T of S).
V_S = mean(g_S^2), S nonempty.
```

The complete finite product grid makes different components orthogonal, yielding `Var(Y)=sum(V_S)` and exact reconstruction up to floating-point error. Interactions are retained, including model-by-reference and perturbation-by-method terms. This identity describes a controlled uniform grid; it does not assume natural factors are independent. For dependent real-world factor sampling, these fractions do not describe that joint population. Missing cells and fewer than two levels are rejected instead of silently estimating unidentifiable effects.

No population uncertainty is attached to this deterministic decomposition. Independent repeated experimental blocks can be summarized with the supplied cluster bootstrap, resampling entire blocks along axis 0; percentile intervals are approximate, not finite-sample guarantees. They do not turn an incomplete design into an identifiable one. Attributions that share a model or input should remain in the same resampling unit when that is their dependence cluster.

## Shift and temporal scope

Reference/current marginal comparisons can use KS p-values with Holm correction and descriptive PSI, Jensen-Shannon, and Wasserstein effects. Corrected significance is evidence of a discrepancy under the test's assumptions. No rejection is not evidence that calibration remains valid; marginal tests may miss changed dependence. Individual OOD flags are heuristic gates. A declared shift invalidates verification, while unobserved shift remains a limitation. Feature shift without labels cannot establish changed P(Y|X), and retrospective temporal agreement cannot guarantee future stability.

## Validation requirements and limits

Test exact boundary cases, numerical agreement with an independent binomial oracle, worst-case or enumerated coverage, simultaneous correction, invalid input rejection, drift abstention, missing evidence, direction flips, and decomposition reconstruction/interactions. Statistical experiments must preserve sampling units and distinguish synthetic known support probabilities from real-data explanation truth. Benchmarks should report coverage and failures together, runtime, seeds, split membership, and environment metadata.

ERE does not guarantee a model is correct, fair, safe, causal, legally compliant, or appropriate for regulated deployment. It cannot identify omitted mechanisms or give evidence about models absent from its generation law. Its current contribution is an explicit, inspectable verification protocol with conservative abstention under stated conditions.

For the literature and implementation references informing these decisions, see [the technical review](docs/technical-review.md).

## Decision pseudocode and resource cost

```text
freeze deployed model, x, class, features, reference, k, thresholds and error budget
obtain deployed attributions a* and eligible decision-agreeing comparison draws
for each declared feature j:
    count nonzero matching-direction top-k events among eligible models
    count matching-direction top-k events among deployed-model perturbations
    if an independent-draw contract holds:
        compute each one-sided lower bound using alpha/(2*d)
    otherwise:
        retain empirical proportions and mark formal bounds unavailable
    check deployed top-k membership, sample count, signed deletion fidelity,
          perturbation evidence, optional observed temporal support, and shift scope
    verify only if independent bounds and every required gate pass
    otherwise report empirical support or unmet conditions and abstain
return evidence, denominators, assumptions, limitations and review recommendation
```

Let m be comparison rows, b perturbation rows, and d features. The numerical
engine's stable top-k sorts and rank summaries take approximately
`O((m+b)*d*log(d))` time and `O((m+b)*d)` attribution/event storage. Per-feature
beta quantiles add d numerical bound evaluations per family. These counts exclude
fitting and prediction, which usually dominate total SDK latency.

With r background rows, the SDK's marginal replacement constructs d*r replacement
prediction rows per query/model. One-input verification therefore evaluates roughly
`O((m+b+1)*d*r)` model-input rows, plus eligibility/prediction calls. Each prediction's
cost depends on architecture; a forest and a logistic model do not share a fixed
cost constant. Replacement rows are batched per query/model, with up to
`O(r*d^2)` temporary raw feature cells, in addition to attribution matrices, model
objects and training data. Numeric/categorical dataframe storage and native model
allocations make these cell counts different from a byte-level RSS bound.

For F crossed factors with levels l_1,…,l_F, collecting the full grid needs
`prod(l_i)` attribution cells per feature per repeat. All interactions number
`2^F-1`; the current recursive finite-grid decomposition intentionally caps F at8.
Its repeated subset subtraction can require up to order `3^F` broadcast operations,
in addition to grid aggregation. This is appropriate for small controlled designs,
not a scalable high-dimensional variance-component solver. Bootstrap computation
scales with the declared independent cluster count and resample budget. Model
proposal rejection cost scales with attempted, not only accepted, draws and is
bounded by the proposal budget. Measured small-grid latency/memory is recorded in
`benchmarks/scaling_results.json`; no extrapolated scalability guarantee is claimed.

## Implemented independent model sampler

`IndependentModelSampler` makes the conditional model-generation experiment concrete. Fit a pilot auditor, freeze its deployed model, comparison-derived validation cutoff, references, feature semantics, and configuration, then declare a `ModelProposal`. Each proposal independently draws a family uniformly from the declared tuple, one value from each applicable finite hyperparameter distribution, and a training seed. Training and probability calibration use the fixed pilot data. Rejection depends on the frozen validation-accuracy cutoff and, when requested, agreement with one fixed query's deployed decision. Attempted and rejected proposals remain in the sample metadata.

Request a fixed accepted sample size and a bounded proposal budget. If the budget expires before the requested sample is complete, the engine reports empirical evidence and no formal certificate. Conditional on the frozen pilot/data/protocol, completed accepted draws target the declared proposal distribution conditional on the rejection rule. Repeated draws of an identical deterministic fitted model are possible under a discrete proposal law and are not automatically an error: iid sampling can produce duplicates. Reusing correlated models without independently generating those draws is different.

The sampler checks experiment identity, query identity for decision-conditioned draws, issued sample identity, and unchanged verification configuration. A sample can issue one formal assessment. These guards reduce accidental adaptive reuse; they do not prove that callers have not mutated every internal Python object or obtained evidence through another session. Random-number-generator seeds support reproducibility, not a cryptographic proof of independence.

`verify_until` accepts a finite, strictly increasing stage grid. For L predeclared stages it spends alpha/L per stage; the engine then divides that stage budget across its 2d feature bounds. Union bounds across stages allow stopping at the first stage with a verified reason. This is a finite-stage procedure for one fixed query, not an anytime-valid confidence sequence or permission to repeat the entire routine until success. Each stage uses fresh perturbation draws. Rejected/exhausted attempts and the achieved sample sizes are recorded.

## Integrated case-level abstention policy

The current SDK reserves five disjoint subsets: training, validation, probability calibration, final testing, and an unstratified audit-policy holdout. With the default 10% policy fraction, their approximate proportions are 40%, 20%, 15%, 15%, and 10%, respectively. Integer rounding changes exact sizes. The policy holdout is reserved before the other, stratified splits. It must not be used to tune models, explainers, thresholds, or challenge definitions.

`AuditRiskPolicy.fit` applies the already frozen auditor to these untouched cases. Its default binary challenge event is: at least one offered empirical reason fails either signed deletion against a third, unused training reference or an independently randomized donor-perturbation challenge. The score is the fixed descriptive summary divided by 100 when reasons are offered, and -1 when none are offered. A predeclared threshold grid is calibrated with the finite-grid selective-risk procedure above. A custom failure rule is supported only with an explicit description and one Boolean output per case.

This policy controls the specified future challenge-failure probability among accepted cases under the iid, fixed-policy assumptions. It does not transform empirical reasons into population-model certificates or establish causal correctness. Prediction misclassification can be defined as a different custom failure event, but the resulting risk would then concern classification errors rather than explanation truth. Consuming the holdout once prevents silent repeated fitting after inspecting failures. A signature detects common changes in configuration, references, deployment, and training predictions; it is a mutation diagnostic, not a proof of immutable model state. Shift explicitly forces policy abstention.

## Executed crossed-source and public-data experiments

`collect_crossed_experiment` measures architecture, input, retraining, caller-defined temporal training windows, explanation method, and reference across a full Cartesian design. Architecture comparisons share bootstrap interventions and seeds within a retraining level. It repeats the full experiment with fresh randomized inputs and retraining draws, retains all interactions, and uses approximate bootstrap intervals for repeat-mean component sizes. Three repeats demonstrate the mechanism but give weak uncertainty estimates. The temporal windows are supplied explicitly; arbitrary shuffled records are never relabeled as historical observations.

The separate controlled experiment in `experiments.crossed_retraining_experiment` uses deliberately generated time cohorts, paired architecture training data, two reference sets, two probability-scale explanation methods, and two query variants. Its 64 cells per feature have an exact finite-grid decomposition. Its time axis deliberately changes both covariates and a synthetic conditional mechanism, so that factor is a combined designed intervention rather than an estimate of a particular natural drift cause.

The public-data runner predeclares three seeds, a stratified 1,200-row cap, three model families, and four final-test query positions per repeat. Raw split membership is saved so holdout separation can be audited. Resampling whole split-repeat blocks estimates variability conditional on the finite source data; it is not an unconditional population confidence guarantee. Comparison selectors and native SHAP/LIME diagnostics retain their own units and claim scopes. Exact support-selection enumeration knows Bernoulli support probabilities; real-data explanation truth remains unavailable. See [BENCHMARKS.md](BENCHMARKS.md) for recorded outcomes and acquisition attribution.

The separate heterogeneous-generator experiment in
`benchmarks/independent_population.py` freezes three final-test positions before
sampling logistic/forest/extra-tree proposals with independent hyperparameter and
training-seed draws. It allocates alpha globally across all three inputs, all three
declared sample-size stages, and both feature-bound families. Its observed 3/3
fixed-case verification fraction is descriptive; its simultaneous model-support
claim is conditional on this generator and fixed data. This is stronger execution
evidence than asserting independence for a hand-selected model list, but it still
provides no complete-Rashomon-set or fresh-population coverage guarantee.
