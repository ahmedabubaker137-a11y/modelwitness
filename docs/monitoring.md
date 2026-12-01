# Monitoring windows and constrained diagnostics

ModelWitness compares a fixed reference population with later windows and stores
aggregate evidence in SQLite. It can monitor feature distributions, missingness,
numeric correlation structure, prediction probabilities, feature explanations,
verification coverage, and classification error when labels are available.
Unlabeled distribution changes do not establish concept drift.

## SDK history

```python
from modelwitness.monitoring import MonitoringHistory

history = MonitoringHistory("work/monitoring.sqlite")
window = history.record(
    reference_features,
    current_features,
    reference_probabilities=reference_probabilities,
    current_probabilities=current_probabilities,
    reference_labels=reference_labels,
    current_labels=current_labels,
    window_id="2026-11-25-batch-1",
)
print(window["alert"], window["diagnostics"])
print(history.history(limit=20))
```

Optional arrays must be supplied for both windows. Probabilities are binary-class
probabilities in `[0,1]`; labels and coverage flags are binary. Explanations must
be finite `[cases, features]` arrays with compatible units, feature definitions,
and reference distributions. Coverage means the same frozen verification policy
in both windows. Comparing different policies confounds policy and population.

The reference evidence and stream alpha budget are fixed at the first recorded
window. Changing them requires a new history database. Retrying the same window
identifier with identical evidence returns its existing record. Reusing that
identifier with different evidence raises an error. Content fingerprints include
optional prediction, label, explanation, and coverage arrays; an unchanged input
batch with changed model outputs is not silently treated as identical evidence.
The store contains aggregate statistics and hashes, not the raw dataset.

`history.purge_dataset(dataset_id)` removes aggregate windows whose metadata
names that dataset as `reference_id` or `current_id`. A separate durable ledger
retains the next window index, original stream alpha, and reference fingerprint.
Purging even every visible window therefore does not recycle a previously spent
error budget or silently permit a new reference. The ledger stores no dataset
identifier or raw observations. Deletion is logical record removal, not a
cryptographic guarantee of erasure from filesystem snapshots or backups.

## Local scheduled worker

Create a JSON configuration beside the input paths:

```json
{
  "reference_csv": "reference.csv",
  "current_glob": "windows/window-*.csv",
  "store_path": "monitoring.sqlite",
  "feature_columns": ["income", "debt", "employment"],
  "probability_column": "predicted_probability",
  "coverage_column": "verified",
  "label_column": "target",
  "explanation_columns": ["income_effect", "debt_effect", "employment_effect"],
  "interval_seconds": 60,
  "alpha": 0.05,
  "joint_permutations": 999,
  "seed": 42
}
```

Probability, coverage, label, and explanation columns are optional. Remove an
option when the corresponding evidence is unavailable. Labels require prediction
probabilities to compute error rates. All input files must include the declared
columns, and paths resolve relative to the configuration file. Feature columns
are explicit so targets and diagnostic output columns are not accidentally
included as model inputs. Do not include the reference file in the current glob.

Run one scan for reproducible verification:

```console
python -m modelwitness.monitoring work/monitor.json --once
```

Run the local worker continuously:

```console
python -m modelwitness.monitoring work/monitor.json
```

The worker polls at the configured interval until stopped. A file content version
is recorded once; retries reuse its persisted result. Errors propagate rather
than recording a false success. Input files are limited to 20 MiB and 100,000
rows. This is a local scheduling process; keep it running through a service
manager if persistent unattended operation is needed. It does not create an
external calendar task, deploy a cloud scheduler, or guarantee process uptime.

## Tests and error control

The marginal numeric tests use two-sample Kolmogorov-Smirnov statistics.
Categorical tests use the union support, including unseen categories, with
approximate chi-square inference. Missingness has its own test. PSI, Wasserstein
distance, and Jensen-Shannon divergence are descriptive effect measures; they
are not p-values.

The joint diagnostic computes the sum of squared differences in upper-triangle
correlations. It permutes reference/current labels and uses the valid randomized
p-value `(exceedances+1)/(permutations+1)`. It requires exchangeable independent
rows under the null of equal joint distributions. It uses complete cases, at
most the first 30 numeric features in fixed column order, and at most 1,000
uniformly subsampled complete cases per window. A common positive scale computed
from pooled maximum absolute values prevents overflow for extreme finite inputs.
It is invariant to the reference/current label permutations, and correlation is
invariant to positive feature scaling. Constant-feature correlations are defined
as zero; nonfinite intermediate statistics are rejected.

The ordinary `drift_report` applies Holm adjustment jointly to marginal,
missingness, and correlation p-values. `MonitoringHistory` additionally includes
prediction and explanation KS tests and coverage/error Fisher exact tests in
that same window family. At sequential window `t`, it allocates
`alpha_t = alpha / (t*(t+1))`; the sum of these allocations is alpha.
The union bound does not require future windows to be mutually independent.
It does require valid per-window p-values, no overlap with fixed reference
observations, and a frozen testing policy. Sparse categorical approximations
therefore prevent an unconditional exact stream-level guarantee.

The reference/current testing scope is unconditional over iid or exchangeable
sampling of both samples. It is not a conditional level-alpha guarantee for
every arbitrary realized empirical reference dataset. Reusing a reference across
windows does not create an automatic overlap violation, but reference cases must
remain independent of the observations entering each later comparison. The
software cannot establish this provenance from feature values; it is a caller
contract that must be documented in the monitoring experiment.

A finite permutation count limits detection at very small alpha budgets. With
199 permutations the smallest raw p-value is 0.005, before Holm correction.
Late windows can need substantially more predeclared permutations. Nonsignificance
can reflect low power rather than absence of a change. Marginal and correlation
tests can miss other joint or conditional distribution changes.

Rate intervals are exact binomial intervals under independent cases and carry a
separate stated window error budget. Error-rate deterioration requires a
significant change plus a larger current error rate; coverage deterioration
requires a significant change plus a smaller current coverage rate. Changes in
unlabeled inputs alone are never reported as directly proven concept drift.

## Dashboard and API

Use **Datasets** to upload authorized reference/current data. In **Monitoring**,
refresh the registry, choose distinct reference/current identifiers, specify the
binary target, and record a window. The page displays measured marginal/joint
diagnostics and persisted window history. Prediction/explanation/coverage/error
charts appear only when their actual fields are returned by the server.

The service exposes `POST /api/monitoring` with `reference_id`, `current_id`,
`target`, optional `group_feature`, and `seed`; `GET /api/monitoring` reads
persisted history. The POST queues a worker job and returns its identifier;
poll `GET /api/audits/{id}` until completion, then read
`result.monitoring` for the persisted window evidence. Failed and cancelled jobs
do not imply a completed monitoring window. Session requests use an HttpOnly cookie and CSRF header;
personal API tokens are kept in page memory. Server roles determine access.

## Constraints, counterfactuals, and stress

`constrained_perturbations` supports immutable features, numeric bounds,
categorical domains, integer features, monotone action directions, and either
a domain-validation callable or structured dependency rules such as
`{"left":"debt", "op":"<=", "right":"income"}`. Bounded rejection can
return fewer proposals than requested. It does not pad the evidence with
duplicated accepted rows. Domain constraints do not by themselves establish a
causal model or guarantee that a proposed combination is realistic.

`counterfactual_search` can evaluate numeric donor interpolations, enforce
actionability and integer restrictions, require agreement from supplied comparison
models, and greedily retain candidates separated by a declared minimum distance.
Optimality applies only to the searched finite pool, not the continuous input
space. Stress scenarios vary numerical noise, missingness, location shifts, and
feature correlations with severity. Immutable features remain fixed; supplied
feasibility constraints are enforced, and rejected proposals are explicitly
reported in scenario metadata. Deliberately severe stress is not automatically
a realistic perturbation distribution.
