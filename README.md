# ModelWitness

**Measure the reliability of model explanations.**

[Source](https://github.com/ahmedabubaker137-a11y/modelwitness) ·
[Validation](https://github.com/ahmedabubaker137-a11y/modelwitness/actions/workflows/ci.yml) ·
[Releases](https://github.com/ahmedabubaker137-a11y/modelwitness/releases)

ModelWitness audits binary tabular classifiers with the Explanation Reliability
Engine (ERE). It combines signed top-k agreement, constrained perturbation support,
feature-deletion diagnostics, simultaneous statistical bounds, and abstention.
The algorithm runs independently of the dashboard.


Version 0.3 adds a paired [intervention laboratory](docs/intervention-laboratory.md)
for input, retraining, hyperparameter, reference, explanation-method and temporal
changes. The SDK, CLI and authenticated dashboard execute the same bounded jobs.
Reports include subgroup explanation coverage and uncertainty; the dashboard uses
Tailwind and accessible Recharts with exact-value tables. The registry uses
SQLAlchemy with SQLite, and workers enforce native Windows/Linux memory limits.

See [recorded completion experiments](BENCHMARKS.md#completion-study-030),
[the requirement crosswalk](REQUIREMENTS.md) and [current acceptance status](PROJECT_STATUS.md).
The full Python hosting configuration is prepared in [deployment](deployment/README.md);
creating a paid persistent service still requires a connected account and spending approval.

The default SDK trains a finite comparison collection. Its output is **empirical
support**, not a population certificate. Formal ERE bounds require a separately
declared independent model-generation design. The SDK includes an independent
proposal sampler, finite-stage error spending, and a separately calibrated
case-level abstention policy. No result certifies the complete
theoretical Rashomon set, causal explanations, model safety, or regulatory compliance.

## Install

Requires Python 3.11 or newer and an ordinary CPU.

```sh
python -m venv .venv
# Activate your environment, then:
python -m pip install -e ".[web,reports,parquet,dev]"
python -m pytest
```

For just the SDK, use `python -m pip install .`. Optional groups `advanced` and
`explain` install additional model and attribution libraries. Installing a library
does not imply every adapter is implemented; see PROJECT_STATUS.md.

## Python

```python
from sklearn.datasets import load_breast_cancer
from modelwitness import ModelAuditor

data = load_breast_cancer(as_frame=True)
auditor = ModelAuditor(random_state=42).fit(data.data, data.target)
result = auditor.verify(auditor.X_test_.iloc[[0]])
print(result["status"], result["empirically_supported_reasons"])
print(auditor.evaluate())
```

`fit` reserves separate training, validation, probability-calibration, audit-policy,
and final-test data. The audit-policy holdout is unstratified and untouched by
model selection. `auditor.calibrate_policy()` can calibrate a declared observable
challenge-failure rate; it abstains when evidence cannot support a risk threshold.
This does not establish causal explanation correctness.

For conditional model-generation inference, freeze a pilot and use
`auditor.independent_sampler(ModelProposal(...)).verify_until(...)`. The returned
record identifies the proposal law, rejected draws, sample sizes, stage budget,
and assumptions. See the [SDK guide](docs/extensions.md) before making a confidence
claim or reusing evidence across queries.

## Commands

```sh
modelwitness train --output models.json
modelwitness explain --row 2 --output explanation.json
modelwitness verify --row 2 --output verification.json
modelwitness audit --csv examples/demo.csv --target target --output audit.json
modelwitness benchmark --output benchmarks/results.json

modelwitness stress --interventions input,retraining,hyperparameters,reference,method,temporal --intervention-repeats 1 --intervention-cases 2 --output interventions.json
modelwitness report --input audit.json --output audit.html
modelwitness report --input audit.json --output audit.pdf
modelwitness serve
```

The first three commands use the bundled scikit-learn Breast Cancer Wisconsin
dataset when `--csv` is omitted. `examples/create_demo.py` creates demo.csv. CLI
commands retrain from data; they do not load executable model files.

## Dashboard and API

Set `MODELWITNESS_API_KEY` to a random value of at least 24 characters in your
environment. Start `modelwitness serve` and open `http://127.0.0.1:8000` after
building `frontend` with `pnpm install --frozen-lockfile` and `pnpm build`.
Enter the key in the dashboard; it stays in page memory. API documentation is at
`/docs`. Administrators can create users; browser sign-in uses hashed sessions,
role/owner checks and CSRF tokens. SDK clients can use scoped user API tokens.

Use **Load recorded demo** to inspect an actual synthetic audit without uploading
data. The wheel supplies the Python SDK/API; the repository's `frontend/out` supplies
the dashboard. The [private hosted viewer](https://modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site)
supports the recorded demo and imported JSON. Python training and storage remain
local. Six real browser integration scenarios passed; see PROJECT_STATUS.md for
the current test record, successful GitHub workflows and actual container verification.

Uploads accept CSV or Parquet, up to 8 MiB, 2,000 rows and 31 columns including
the binary target. One spawned audit job runs at a time, with a 120-second deadline.
SQLite records metadata and completed audits. Data stays in the local state folder.

```sh
docker compose up --build
```

Compose requires `MODELWITNESS_API_KEY`. Docker must be installed separately.
See PROJECT_STATUS.md for what was actually executed in the development environment.

## Read next

- [Algorithm and assumptions](ALGORITHM.md)
- [Technical investigation](docs/technical-review.md)
- [Recorded benchmark evidence](BENCHMARKS.md)
- [Architecture](ARCHITECTURE.md)
- [SDK and extension guide](docs/extensions.md)
- [Technical learning guide](docs/technical-guide.md)
- [Security](SECURITY.md)
- [Acceptance status and remaining work](PROJECT_STATUS.md)
- [Full specification crosswalk](REQUIREMENTS.md)

The implementation was created with AI assistance in Codex beginning on
November 24, 2026, with publication and acceptance work continuing through December 13. Its benchmarks
and tests are recorded as executed. The owner
should understand and independently review the implementation before representing
its design or using it for consequential decisions.
