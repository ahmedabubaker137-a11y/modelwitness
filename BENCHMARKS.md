# Recorded experiments


## Completion study 0.3.0

`benchmarks/completion_study.py` records raw results in `completion_results.json`.
Seed 30571 supplies 1,000 synthetic training cases and 400 independent evaluation
cases from a known logistic law, with 100 subgroup audits (intersection counts
25/30/25/20). All six intervention kinds use the same selected evaluation cohort.
The separate 12-case report audits six cases and is a report-rendering demonstration.
`completion-audit.json`, HTML and the visually reviewed 32-page PDF retain that scope.

The finite consensus reference implementation follows the unanimity/partial-order
idea of Laberge et al., [JMLR 24(364), 2023](https://www.jmlr.org/papers/v24/23-0149.html).
It is not their full optimization method or a full Rashomon-set reconstruction.
All 160 recorded public attribution matrices are analyzed; only 57 have exactly
matching ERE model masks and qualify for the flagged direct comparison. Reference
identifiers fingerprint actual reference selections. No superiority claim is made.

Three counterbalanced paired cache measurements repeat five identical attribution
queries on 12 rows, check exact output hashes and record time/memory. The observed
cached times were about 0.256–0.267 seconds versus 0.406–0.413 uncached. This measures
reuse within a bounded frozen-model context, not independent statistical samples
or a service latency guarantee. Native process memory peaks are cumulative; Python
allocation peaks are measured per cell. Hardware, versions and assumptions are saved.

A separate seed 46773 introduces a 95%-correlated label proxy and reverses it on
independent evaluation data. Both fitted models score 0.925 on the original holdout
and 0.04 after reversal; the association-reversal probe flags the proxy. This is an
executed controlled shortcut diagnostic, not universal causal discovery.

`plot_completion.py` derives PNG/SVG plots and input hashes from these raw records.
Earlier experiments below remain genuine historical runs; they were not relabeled
as 0.3 reruns. Reproduce with `python benchmarks/completion_study.py` followed by
`python benchmarks/plot_completion.py` after installing benchmark/explain/report extras.

![Recorded completion evidence](benchmarks/completion-results.png)

The expanded CPU profile executed on November 26, 2026 (Asia/Karachi), using Python
3.12.14, scikit-learn 1.9.1,
NumPy 2.5.5, SciPy 1.18.1,
pandas 3.1.1, SHAP 0.54.1,
and LIME 0.2.0.1. The exact UTC timestamp,
platform, parameters, per-case evidence, source sample indices, and disjoint split
indices are saved in `benchmarks/extended_results.json`.

## Public-data study

The recorded profile uses seeds 11, 29, 47, 71, 101,
a stratified cap of 3,000 source rows, and the first
8 final-test positions per repeat: **160 held-out
query audits** in total. Sample selection, seeds, families, query positions,
tolerance grid, and explainer budgets were fixed before inspecting outcomes.
The model families are logistic regression, random forest, and extra trees.
Preprocessing and training use separate subsets from validation, probability
calibration, audit-policy calibration, and final testing. Pilot eligibility uses
validation accuracy within .02 of the observed best; it is an empirical collection.
Each local audit uses four reference rows and eight constrained donor draws.

| Source | Rows / raw features used | Deployed final accuracy | Majority reason coverage | ERE empirical reason coverage | Formal verification coverage |
| --- | --- | --- | --- | --- | --- |
| german_credit | 1,000 / 20 | 73.1% [72.0%, 74.1%] | 100.0% [100.0%, 100.0%] | 25.0% [0.0%, 50.0%] | 0% |
| adult | 3,000 / 14 | 84.4% [83.6%, 85.2%] | 100.0% [100.0%, 100.0%] | 20.0% [0.0%, 52.5%] | 0% |
| credit_default | 3,000 / 23 | 81.3% [79.8%, 82.7%] | 92.5% [77.5%, 100.0%] | 2.5% [0.0%, 7.5%] | 0% |
| breast_cancer | 569 / 30 | 97.4% [95.8%, 99.1%] | 70.0% [45.0%, 95.0%] | 0.0% [0.0%, 0.0%] | 0% |

Brackets are approximate 95% percentile bootstrap intervals obtained by resampling
whole split-repeat blocks, not individual feature rows. These repeats condition
on the same finite public dataset and overlap in source cases. They describe
conditional split/retraining variability, not fresh-population coverage. Five
blocks remain few; degenerate intervals such as [100%,100%] are not certainty
about a population. Predictive results are not tuned against final labels.

Coverage means at least one reason is selected for an input. It is not explanation
correctness. Real-data causal explanation labels are unavailable. ERE's stronger
evidence gates and minimum-model requirement lower its coverage; this is not a
demonstration that it finds truer reasons than majority voting. Formal coverage is
zero because this selected finite collection is explicitly empirical. A separate
independently generated model experiment is recorded in `advanced_results.json`.

Raw results additionally contain single-model top-k, multi-model averaging,
simple perturbation-stability selectors, deletion-fidelity diagnostics, the
validation tolerance grid [0,.02,.05,.1,.2], full final-test metrics, and group-rate
fairness evidence when a published group column is available. Fairness uncertainty
and small-group limits remain attached to those outputs; no ethical or legal
conclusion follows from these metrics. Explanation-coverage disparities are not
estimated from only eight queries in a repeat.

## Native attribution diagnostics

SHAP probability contributions and LIME standardized surrogate slopes retain
their native semantics. They are not substituted into a common contribution
estimand. The measured quantity below is each method's own top-1 retention under
the declared perturbation, on two final queries per seed. SHAP uses one forward/
reverse permutation pair per query (2d+1 masker evaluations) and four reference
rows; LIME uses 500 neighborhood samples and at most the first 256 training rows
as its background. This small SHAP budget includes substantial method variability.

| Dataset | Method | Top-1 retention, approximate split-block interval |
| --- | --- | --- |
| german_credit | shap_raw_grouped | 100.0% [100.0%, 100.0%] |
| german_credit | lime_raw_grouped | 100.0% [100.0%, 100.0%] |
| adult | shap_raw_grouped | 80.0% [40.0%, 100.0%] |
| adult | lime_raw_grouped | 90.0% [70.0%, 100.0%] |
| credit_default | shap_permutation | 50.0% [20.0%, 80.0%] |
| credit_default | lime_continuous | 100.0% [100.0%, 100.0%] |
| breast_cancer | shap_permutation | 90.0% [70.0%, 100.0%] |
| breast_cancer | lime_continuous | 90.0% [70.0%, 100.0%] |

Per-case rank and direction retention, SHAP additivity residual, LIME surrogate
R²/local prediction error, method runtimes, and original/perturbed values are
preserved. Mixed raw schemas use reversible categorical transport and mask raw
columns as groups; LIME retains categorical-match coefficients and continuous
slopes. Transport probabilities are checked against the deployed predictor.
Native local explanations make no cross-model statistical verification
claim, so these diagnostics do not establish ERE superiority. Marginal masking
and Gaussian LIME neighborhoods can be off-manifold.

## Known-reference statistical experiments

- Exact enumeration covers 72 combinations of
  sample size and known model/perturbation Bernoulli support. The largest ERE
  verification probability under a known support-threshold violation is
  0.007618, below the .05 familywise
  budget. This is operational support truth, not causal explanation truth.
- The same exact count experiment includes a percentile-bootstrap support-bound
  selector at the same feature-family error allocation. Its largest selection
  probability under a known support violation is
  0.094683. This
  illustrates its all-success boundary problem; the percentile bootstrap is an
  approximate uncertainty baseline and does not assert finite-sample CP coverage.
- The original exact CP coverage enumeration, dependent duplicated-draw
  counterexample, and small-sample experiments remain in the raw results. The
  dependent counterexample illustrates why nested/correlated rows cannot be
  treated as new model draws.
- Six evidence-gate ablations (cross-model consistency, perturbation robustness,
  uncertainty, fidelity, temporal support, and shift) are recorded across eight
  controlled scenarios. Reversed direction is explicitly challenged. This
  checks behavior against known operational violations, not real explanation truth.
- 100 independent synthetic calibration/final-evaluation repetitions
  produced 0 policies whose
  analytic selective risk exceeded .1. The two-sided binomial interval for this
  procedure-level violation fraction is
  [0.0%, 3.6%].
  Independent final evaluation uses 5,000 fresh synthetic cases per repetition.
  The finite experiment supports debugging; the guarantee still requires the
  CP/union-bound argument and stated assumptions.

| Gaussian mean shift, standard deviations | Alerts / 100 trials | Exact binomial alert-rate interval |
| --- | --- | --- |
| 0.0 | 3 / 100 | [0.6%, 8.5%] |
| 0.25 | 21 / 100 | [13.5%, 30.3%] |
| 0.5 | 95 / 100 | [88.7%, 98.4%] |
| 1.0 | 100 / 100 | [96.4%, 100.0%] |

Drift trials concern covariates and do not establish concept drift. Joint changes
preserving marginals can evade marginal tests.

## Crossed sources and model factories

The actual controlled retraining experiment measures two architectures, two input
variants, two resampled retraining levels, two deliberately generated time cohorts,
two explanation methods, and two reference sets: 64 cells per feature. All 63
nonempty factor interactions are retained. Architecture comparisons share the
same training sample within each retrain/time level. Maximum reconstruction error
was 2.22e-16. Time cohorts are synthetic interventions, not historical development
records. Their factor deliberately combines changed covariates and conditional
mechanism. It does not identify a natural causal source of variance.

`benchmarks/advanced_results.json` independently records the SDK's complete
six-factor experiment with randomized repeats and approximate component intervals,
plus real conditional model-generation sampling, staged alpha spending, temporal
model comparisons, and independent case-level audit-risk calibration. The finite
product decomposition has an exact empirical identity; repeated-block uncertainty
is approximate and few repeats yield weak intervals.

| Model factory | CPU compatibility smoke |
| --- | --- |
| logistic | passed (0.16 s) |
| random_forest | passed (0.18 s) |
| extra_trees | passed (0.17 s) |
| hist_gradient | passed (0.12 s) |
| svm | passed (0.08 s) |
| mlp | passed (0.18 s) |
| xgboost | passed (0.71 s) |
| lightgbm | passed (0.14 s) |
| catboost | passed (0.80 s) |
| ebm | passed (17.22 s) |

All factories use the same fixed 240-row synthetic source and separate SDK splits.
This is one compatibility smoke per family, not comparative performance evidence.
Actual metrics, probabilities, dependency versions, timestamps, and failures are
saved in `benchmarks/model_family_results.json`. The expanded public study took
91.70 seconds in the recorded environment. It is not a latency
SLA or a peak-memory measurement.

## Measured small-grid resource scaling

`benchmarks/scaling_results.json` records eight prespecified one-factor-at-a-time
and combined cells, each with three seeded repeats after a warm-up. Times below
include tracemalloc instrumentation. Peak values cover Python-traced allocations,
not total process RSS, some native model/BLAS allocations, or a hard memory quota.

| Rows | Features | Model families | Perturbations | Mean fit seconds | Mean one-input verify seconds | Maximum Python-traced peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 6 | 3 | 8 | 0.840 | 0.344 | 0.62 |
| 300 | 6 | 3 | 8 | 0.845 | 0.315 | 0.89 |
| 1000 | 6 | 3 | 8 | 0.903 | 0.353 | 1.84 |
| 300 | 3 | 3 | 8 | 0.865 | 0.302 | 0.69 |
| 300 | 12 | 3 | 8 | 0.894 | 0.429 | 1.21 |
| 300 | 6 | 1 | 8 | 0.109 | 0.129 | 0.65 |
| 300 | 6 | 3 | 16 | 0.837 | 0.428 | 0.89 |
| 1000 | 12 | 3 | 16 | 1.028 | 0.609 | 3.05 |

Model count changes family composition as well as count. These measurements do
not establish asymptotic scaling, concurrent throughput, service latency, or
memory behavior on large real categorical datasets. Reproduce with
`python benchmarks/profile_scaling.py`; the ordinary configuration uses one CPU
worker and bounded reference/perturbation budgets.

## Heterogeneous independent model-generation study

`benchmarks/independent_population_results.json` records a separate actual
22.25-second experiment, using 600 synthetic rows,
four raw features and a frozen pilot cutoff within .03 of best validation accuracy.
The proposal draws logistic, random-forest and extra-tree families uniformly,
with independent training seeds and independent declared hyperparameter choices.
The three query positions (0,1,2) were frozen in the untouched final split before
any model proposals. No successful query was selected retrospectively.

The global alpha=.05 is split across three queries, stages (30,60,120), and both
four-feature evidence families. Thus each one-sided feature bound at a stage uses
alpha=.05/(3×3×2×4). Each stage draws 128 fresh independent constrained perturbations.
The finite union-bound scope covers all these predeclared opportunities; it does
not permit restarting the study until success. Stages reuse accepted models only
within the predeclared finite-stage procedure.

| Final-test position | Accepted logistic / RF / ExtraTrees | Distinct family/hyperparameter configurations | Verified reasons | Model / perturbation lower bound |
| --- | --- | --- | --- | --- |
| 0 | 18 / 25 / 17 | 13 | signal | 0.885851 / 0.944768 |
| 1 | 23 / 20 / 17 | 12 | signal | 0.885851 / 0.944768 |
| 2 | 26 / 17 / 17 | 11 | signal | 0.885851 / 0.944768 |

All three cases reached the first possible successful stage at 60 accepted draws;
the 30-draw stage's simultaneous lower bounds were insufficient. Here all proposed
draws met the frozen rule, so attempted and accepted counts coincide. The raw
record retains every proposal, validation score, training seed, query hash, rule,
feature bound and stage history. Configuration diversity excludes training seeds
from the hyperparameter count.

The 3/3 result describes only these fixed cases. It is not a population coverage
estimate, a causal explanation accuracy measurement, or evidence of superiority.
Inference targets this specified finite family/hyperparameter generator conditional
on fixed data, pilot, references and queries. It does not certify the full
theoretical Rashomon set. Reproduce with
`python benchmarks/independent_population.py`.

## Reproduce

```sh
python -m pip install -e '.[explain,advanced]' xlrd matplotlib
python benchmarks/public_datasets.py
python benchmarks/run_extended.py --seeds 11 29 47 71 101 --max-rows 3000 --queries 8
python benchmarks/model_family_smoke.py
python benchmarks/plot_extended.py
python benchmarks/execute_notebooks.py notebooks/03_public_benchmark_evidence.ipynb
python benchmarks/summarize_extended.py
```

`modelwitness benchmark` remains the smaller smoke profile; its original real and
synthetic results are in `benchmarks/results.json`. The three-input attribution
demonstration remains in `benchmarks/attribution_results.json`; it is superseded in
sample breadth by this expanded profile. Notebook 03 recomputes exact mathematical
checks and inspects recorded public-data results. The notebook runner executes
trusted authored Python sequentially with captured output; it does not claim a
Jupyter kernel session. Reproduction downloads public source data and may require
network access. Increase sample size, seeds, native explainer budgets, and query
count for a substantive comparative study; the script exposes those CPU limits.

## Data attribution, checksums, and limitations

The following UCI source pages identify CC BY 4.0 licenses; their attribution is
separate from the package's MIT license:

- Hofmann (1994), [Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), DOI 10.24432/C5NC77.
- Becker and Kohavi (1996), [Adult](https://archive.ics.uci.edu/dataset/2/adult), DOI 10.24432/C5XW20.
- Yeh (2009), [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), DOI 10.24432/C55S3H.
- Wolberg et al. (1993), [Wisconsin Diagnostic Breast Cancer](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), DOI 10.24432/C5DW2B; loaded through scikit-learn.

`benchmarks/data_manifest.json` records source URLs, citations, archive and
normalized-file SHA-256 digests, timestamps, target semantics, and transformations
for the three downloaded sources. The original reviewed HTTPS acquisitions supplied
the recorded digests; the installed `modelwitness.datahub` registry now pins both
archive and normalized-file hashes and rejects changes. Raw records stay in ignored `data/public` and
are not committed. Credit-default ID is removed. German's asymmetric cost matrix
is not optimized by accuracy-based selection. Adult uses only adult.data, not its
published test file; fnlwgt is an input rather than survey weighting. Credit-default
published integer categorical codes are treated numerically; interpolation is a
representation-dependent diagnostic, not an actionable personal change. Class 1
is bad credit for German, high income for Adult, default for credit-default, and
benign for scikit-learn breast cancer. These historical convenience samples are
not current population, clinical, financial, or regulated-use validation.

`benchmarks/experiment_corrections.json` preserves genuine encountered failures:
missing xlrd, a pandas categorical replacement error, and an oversized native
LIME reference. Those issues were corrected before the full profile was rerun.
The final expanded result records 0 failed datasets. No failed
case was silently replaced with a favorable example, and no real-data causal
correctness or comparative superiority claim is made.

![Recorded benchmark evidence](benchmarks/extended-results.png)
