# Technical review

Initial review November 24, 2026; public-data and adapter review expanded November 25–26, 2026. This review motivates the implemented statistical contract; it does not establish priority or academic novelty for ERE.

## Existing approaches and the gap addressed here

| Approach | What it establishes | Limitation relevant to ModelWitness |
| --- | --- | --- |
| SHAP | Additive feature attributions under a specified explanation game | Attribution axioms do not certify agreement across alternative models or stability under a new background distribution. |
| LIME | A local surrogate fitted around a prediction | Its local approximation depends on sampling, distance, representation, and regularization choices. |
| Explanation robustness analysis | Quantifies changes in explanations near an input | Stability alone does not establish fidelity, nor does it identify the correct sampling unit for statistical inference. |
| Model class reliance / Rashomon analysis | Studies variation in feature reliance among sufficiently good models | A small sampled collection does not characterize every member of the theoretical class. |
| Exact binomial inference | Finite-sample coverage for a specified Bernoulli success probability under independent trials | Models selected adaptively from a common search are not automatically independent trials. |
| Risk-controlling prediction | Uses independent calibration to control a defined future loss | A reliability score is not itself a calibrated loss or truth label. |
| Distribution two-sample tests | Detect discrepancies between observed distributions | Failure to reject is not proof of equal distributions; unlabeled shift does not establish concept drift. |

SHAP and LIME are explanation providers. ERE instead evaluates a declared feature-support event, combines conservative statistical evidence with fidelity and robustness gates, and explicitly abstains when its evidence contract cannot support verification. This integration is a project-specific engineering contribution built from established statistical ideas, not a claim that those ideas are new.

## Primary literature

1. Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874). Provides the SHAP framework and motivates compatible additive attribution semantics. ERE does not rename SHAP as its own algorithm.
2. Ribeiro, Singh, and Guestrin (2016), [Why Should I Trust You? Explaining the Predictions of Any Classifier](https://arxiv.org/abs/1602.04938). Introduces LIME and local surrogate explanations. A surrogate's fidelity remains local to its chosen neighborhood.
3. Alvarez-Melis and Jaakkola (2018), [On the Robustness of Interpretability Methods](https://arxiv.org/abs/1806.08049). Motivates checking whether nearby inputs produce comparable explanations. ModelWitness uses constrained perturbation support rather than claiming to reproduce that paper's method.
4. Fisher, Rudin, and Dominici (2019), [All Models are Wrong, but Many are Useful](https://www.jmlr.org/papers/v20/18-760.html). Defines model class reliance across well-performing models. It motivates examining model multiplicity, but ModelWitness's finite candidate collection is an empirical subset, not a complete Rashomon-set characterization.
5. Bates, Angelopoulos, Lei, Malik, and Jordan (2021), [Distribution-Free, Risk-Controlling Prediction Sets](https://arxiv.org/abs/2101.02703). Establishes holdout-based risk control. ModelWitness uses a simpler finite-grid simultaneous binomial procedure for binary, explicitly defined failure events; it does not claim equivalence to every RCPS construction.
6. Gretton, Borgwardt, Rasch, SchÃ¶lkopf, and Smola (2012), [A Kernel Two-Sample Test](https://jmlr.org/papers/v13/gretton12a.html). Provides a broader two-sample testing framework and motivates the distinction between marginal and joint shift. Current marginal diagnostics can miss correlation changes.
7. Rudin (2019), [Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead](https://arxiv.org/abs/1811.10154). Supports treating interpretability as a model-design decision; post-hoc auditing does not establish suitability for consequential deployment.
8. Sundararajan, Taly, and Yan (2017), [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365). Introduces Integrated Gradients and its sensitivity/implementation-invariance motivation. ModelWitness implements numerical path integration and an analytic sklearn MLP gradient adapter; it does not claim to have invented this attribution method. Its baseline, path, raw numeric features, output class and probability scale are part of the interpretation. A small completeness residual checks quadrature, not causal truth or cross-model reliability.

## Implementations and numerical references

- [SHAP TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html): feature dependence, background data, and output scales are explicit API choices. Raw tree outputs need not be probabilities, so ERE requires adapters to declare consistent units.
- [LIME reference implementation](https://github.com/marcotcr/lime): a practical local-surrogate implementation with a BSD-2-Clause license. Its availability does not mean the current SDK implements every LIME adapter.
- [SciPy exact binomial interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html): an independent numerical oracle for exact intervals. ERE evaluates beta quantiles directly and tests its formulas rather than delegating its decision rule to an explanation library.

## Design decisions inferred from the review

Freeze the deployed model, reference data, feature grouping, output scale, and top-k tie policy before inference. Use finite-family correction even if only the most attractive observed features will be displayed. Preserve a separate empirical mode for selected collections. Require independent calibration cases for selective-risk control, and define failure before examining calibration labels. Retain crossed-factor interactions rather than treating all instability sources as additive random noise.

Operational fidelity uses signed feature deletion. This is deliberately limited: deletion can be off-manifold, interactions can defeat single-feature checks, and agreement with deletion is not a proof of causal correctness. A genuinely independent evaluation should use separately chosen deletion references or another fidelity functional; if the attribution provider itself is deletion-based, the resulting gate is mechanically related and must be disclosed.

## Achievable improvements and open work

The implemented improvement is transparent evidence accounting and conservative abstention across multiple diagnostics. It does not identify a unique true explanation. Stronger future work includes larger preregistered independent model-generation studies, conditional perturbation generators validated against domain constraints, more independent repeats of balanced multi-factor experiments, multivariate drift studies, and challenges validated against independently measured failures. Empirical benchmark evidence should be read alongside these limitations, not as proof of superiority over the cited methods.

## Public-data evaluation scope

The expanded benchmark uses four attributed public sources whose current UCI pages specify CC BY 4.0: [German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), [Adult](https://archive.ics.uci.edu/dataset/2/adult), [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), and [Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Archive and normalized-file hashes, source citations, target encodings, and transformations are preserved in `benchmarks/data_manifest.json`. Raw records are kept outside version control.

These sources address different historical sampling frames. They do not provide correct local explanation labels. Predictive labels therefore evaluate prediction performance; explanation support and deletion diagnostics have separate meanings. In particular, the German source's asymmetric credit-error costs are documented but the benchmark's accuracy-based eligibility does not optimize that cost matrix. Adult's published development file is used with explicit new internal splits; the published test file remains unused. Survey weights are retained as an input rather than used as sampling weights. Credit-default integer-coded demographic and repayment fields remain numeric in this profile; unconstrained interpolation on those codes is an operational stress experiment, not a feasible personal intervention.

The repeated-seed profile fixes sample caps, seed list, model families, query positions, tolerance grid, and explainer budgets before observing results. Each repeat has an untouched final split. Different repeats condition on the same finite dataset, so their resampled uncertainty is conditional split/retraining variability, not an interval for a new population. Whole repeated-fit blocks, rather than individual feature rows or attributions, are resampled. Three blocks remain a weak uncertainty estimate.

Native SHAP values and marginal deletion effects are not silently combined into a shared attribution estimand. Native LIME coefficients remain standardized surrogate slopes or categorical current-value-match coefficients. Their own perturbation/ranking/fidelity diagnostics are reported separately, including actual mixed-schema runs with raw-column masking and reversible categorical transport. Baseline reason selectors do not make statistical verification claims, so an ERE verification probability is not presented as the accuracy of those other methods. Exact support experiments also compare percentile-bootstrap uncertainty under known Bernoulli laws; this approximate baseline has boundary limitations rather than an invented exact guarantee. Synthetic six-factor experiments use a complete controlled grid. Neither reference construction supplies causal explanation truth for real datasets.
