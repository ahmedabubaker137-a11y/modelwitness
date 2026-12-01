"""Regenerate the benchmark narrative from recorded numerical evidence."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "benchmarks/extended_results.json").read_text())
families = json.loads((ROOT / "benchmarks/model_family_results.json").read_text())


def percent(value):
    return f"{100 * value:.1f}%"


def summary(value):
    return f"{percent(value['mean'])} [{percent(value['interval'][0])}, {percent(value['interval'][1])}]"


date = (
    datetime.fromisoformat(data["timestamp_utc"])
    .astimezone(ZoneInfo("Asia/Karachi"))
    .strftime("%B %d, %Y")
)
queries = sum(
    len(run["audits"]) for dataset in data["datasets"].values() for run in dataset["runs"]
)
text = f"""# Recorded experiments

The expanded CPU profile executed on {date} (Asia/Karachi), using Python
{data["environment"]["python"].split()[0]}, scikit-learn {data["environment"]["packages"]["scikit-learn"]},
NumPy {data["environment"]["packages"]["numpy"]}, SciPy {data["environment"]["packages"]["scipy"]},
pandas {data["environment"]["packages"]["pandas"]}, SHAP {data["environment"]["packages"]["shap"]},
and LIME {data["environment"]["packages"]["lime"]}. The exact UTC timestamp,
platform, parameters, per-case evidence, source sample indices, and disjoint split
indices are saved in `benchmarks/extended_results.json`.

## Public-data study

The recorded profile uses seeds {", ".join(map(str, data["profile"]["seeds"]))},
a stratified cap of {data["profile"]["max_rows"]:,} source rows, and the first
{data["profile"]["queries"]} final-test positions per repeat: **{queries} held-out
query audits** in total. Sample selection, seeds, families, query positions,
tolerance grid, and explainer budgets were fixed before inspecting outcomes.
The model families are logistic regression, random forest, and extra trees.
Preprocessing and training use separate subsets from validation, probability
calibration, audit-policy calibration, and final testing. Pilot eligibility uses
validation accuracy within .02 of the observed best; it is an empirical collection.
Each local audit uses four reference rows and eight constrained donor draws.

| Source | Rows / raw features used | Deployed final accuracy | Majority reason coverage | ERE empirical reason coverage | Formal verification coverage |
| --- | --- | --- | --- | --- | --- |
"""
for name, item in data["datasets"].items():
    text += f"| {name} | {item['rows_used']:,} / {item['features']} | {summary(item['predictive_summary']['accuracy'])} | {summary(item['coverage_summary']['majority_signed_topk'])} | {summary(item['coverage_summary']['ere_empirical'])} | 0% |\n"
text += """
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
"""
for name, item in data["datasets"].items():
    methods = item["native_method_summary"]
    if not methods:
        text += f"| {name} | SHAP / LIME | Current numeric adapters do not support this mixed raw schema; explicitly recorded skip |\n"
    for method, measurements in methods.items():
        label = next(
            run["native_methods"][method]["original"]["method"]
            for run in item["runs"]
            if run["native_methods"].get(method, {}).get("status") == "completed"
        )
        text += f"| {name} | {label} | {summary(measurements['top_1_retention'])} |\n"
text += """
Per-case rank and direction retention, SHAP additivity residual, LIME surrogate
R²/local prediction error, method runtimes, and original/perturbed values are
preserved. Mixed raw schemas use reversible categorical transport and mask raw
columns as groups; LIME retains categorical-match coefficients and continuous
slopes. Transport probabilities are checked against the deployed predictor.
Native local explanations make no cross-model statistical verification
claim, so these diagnostics do not establish ERE superiority. Marginal masking
and Gaussian LIME neighborhoods can be off-manifold.

## Known-reference statistical experiments

"""
violations = [r for r in data["exact_support_selection"]["rows"] if r["operational_violation"]]
risk = data["risk_coverage"]
text += f"""- Exact enumeration covers {len(data["exact_support_selection"]["rows"])} combinations of
  sample size and known model/perturbation Bernoulli support. The largest ERE
  verification probability under a known support-threshold violation is
  {max(r["ere_verification_rate"] for r in violations):.6f}, below the .05 familywise
  budget. This is operational support truth, not causal explanation truth.
- The same exact count experiment includes a percentile-bootstrap support-bound
  selector at the same feature-family error allocation. Its largest selection
  probability under a known support violation is
  {max(r["percentile_bootstrap_selection_rate"] for r in violations):.6f}. This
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
- {len(risk["runs"])} independent synthetic calibration/final-evaluation repetitions
  produced {sum(r["true_risk_exceeds_target"] for r in risk["runs"])} policies whose
  analytic selective risk exceeded .1. The two-sided binomial interval for this
  procedure-level violation fraction is
  [{percent(risk["policy_violation_interval"][0])}, {percent(risk["policy_violation_interval"][1])}].
  Independent final evaluation uses 5,000 fresh synthetic cases per repetition.
  The finite experiment supports debugging; the guarantee still requires the
  CP/union-bound argument and stated assumptions.

| Gaussian mean shift, standard deviations | Alerts / 100 trials | Exact binomial alert-rate interval |
| --- | --- | --- |
"""
for row in data["shift_detection"]["rows"]:
    text += f"| {row['mean_shift']} | {row['alert_rate'] * row['trials']:.0f} / {row['trials']} | [{percent(row['alert_rate_interval'][0])}, {percent(row['alert_rate_interval'][1])}] |\n"
error = max(v["reconstruction_error"] for v in data["crossed_retraining"]["per_feature"].values())
text += f"""
Drift trials concern covariates and do not establish concept drift. Joint changes
preserving marginals can evade marginal tests.

## Crossed sources and model factories

The actual controlled retraining experiment measures two architectures, two input
variants, two resampled retraining levels, two deliberately generated time cohorts,
two explanation methods, and two reference sets: 64 cells per feature. All 63
nonempty factor interactions are retained. Architecture comparisons share the
same training sample within each retrain/time level. Maximum reconstruction error
was {error:.3g}. Time cohorts are synthetic interventions, not historical development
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
"""
for row in families["runs"]:
    text += f"| {row['family']} | {row['status']} ({row['wall_seconds']:.2f} s) |\n"
text += f"""
All factories use the same fixed 240-row synthetic source and separate SDK splits.
This is one compatibility smoke per family, not comparative performance evidence.
Actual metrics, probabilities, dependency versions, timestamps, and failures are
saved in `benchmarks/model_family_results.json`. The expanded public study took
{data["elapsed_seconds"]:.2f} seconds in the recorded environment. It is not a latency
SLA or a peak-memory measurement.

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
The final expanded result records {len(data["failures"])} failed datasets. No failed
case was silently replaced with a favorable example, and no real-data causal
correctness or comparative superiority claim is made.

![Recorded benchmark evidence](benchmarks/extended-results.png)
"""
scaling_path = ROOT / "benchmarks/scaling_results.json"
if scaling_path.exists():
    from statistics import mean

    scaling = json.loads(scaling_path.read_text())
    groups = {}
    for row in scaling["measurements"]:
        key = (row["rows"], row["features"], row["model_count"], row["perturbations"])
        groups.setdefault(key, []).append(row)
    section = """## Measured small-grid resource scaling

`benchmarks/scaling_results.json` records eight prespecified one-factor-at-a-time
and combined cells, each with three seeded repeats after a warm-up. Times below
include tracemalloc instrumentation. Peak values cover Python-traced allocations,
not total process RSS, some native model/BLAS allocations, or a hard memory quota.

| Rows | Features | Model families | Perturbations | Mean fit seconds | Mean one-input verify seconds | Maximum Python-traced peak MiB |
| --- | --- | --- | --- | --- | --- | --- |
"""
    for key, rows in groups.items():
        section += (
            "| "
            + " | ".join(map(str, key))
            + f" | {mean(r['fit_seconds'] for r in rows):.3f} | {mean(r['verify_seconds'] for r in rows):.3f} | {max(r['python_peak_traced_bytes'] for r in rows) / 2**20:.2f} |\n"
        )
    section += """
Model count changes family composition as well as count. These measurements do
not establish asymptotic scaling, concurrent throughput, service latency, or
memory behavior on large real categorical datasets. Reproduce with
`python benchmarks/profile_scaling.py`; the ordinary configuration uses one CPU
worker and bounded reference/perturbation budgets.

"""
    text = text.replace("## Reproduce\n", section + "## Reproduce\n")
population_path = ROOT / "benchmarks/independent_population_results.json"
if population_path.exists():
    population = json.loads(population_path.read_text())
    section = f"""## Heterogeneous independent model-generation study

`benchmarks/independent_population_results.json` records a separate actual
{population["elapsed_seconds"]:.2f}-second experiment, using 600 synthetic rows,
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
"""
    for query in population["queries"]:
        counts = query["accepted_family_counts"]
        assessment = query["assessment"]
        verified = assessment["verified_reasons"]
        feature = next((f for f in assessment["features"] if f["feature"] in verified), None)
        bounds = (
            f"{feature['model_lower_bound']:.6f} / {feature['perturbation_lower_bound']:.6f}"
            if feature
            else "No verified reason"
        )
        section += f"| {query['test_position']} | {counts.get('logistic', 0)} / {counts.get('random_forest', 0)} / {counts.get('extra_trees', 0)} | {query['accepted_hyperparameter_configurations']} | {', '.join(verified) or 'Abstained'} | {bounds} |\n"
    section += """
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

"""
    text = text.replace("## Reproduce\n", section + "## Reproduce\n")
(ROOT / "BENCHMARKS.md").write_text(text, encoding="utf-8")
print(ROOT / "BENCHMARKS.md")
