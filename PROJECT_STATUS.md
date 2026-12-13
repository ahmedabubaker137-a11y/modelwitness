# Project status

Development snapshot **0.2.0**, acceptance record updated December 13, 2026.
The SDK, API, dashboard, public source and remote validation are verified below.
Versioned assets and release-run evidence are on the [0.2.0 release page](https://github.com/ahmedabubaker137-a11y/modelwitness/releases/tag/v0.2.0).
[REQUIREMENTS.md](REQUIREMENTS.md)
maps the full request to evidence, partial features and deliberate boundaries.
This is a development release, not a production-readiness claim.

## Implemented and exercised

- Independent ERE statistical core, simultaneous exact bounds, empirical collection
  mode, signed/rank/perturbation/fidelity gates, temporal evidence and shift abstention.
- Frozen independent model proposal sampling, validation rejection, predeclared
  stages and error spending; separately calibrated operational-risk abstention.
  Training, validation, probability calibration, audit policy and final test are disjoint.
- Configurable preprocessing and hyperparameters, train-only CV, ten CPU model
  families, raw mixed-column SHAP/LIME, numeric MLP Integrated Gradients,
  permutation importance, PDP/ICE and reviewed numeric ONNX exchange.
- Stress comparisons, simultaneous fairness intervals/intersections, marginal,
  missingness and joint-correlation drift, constrained diverse counterfactuals,
  failure probes, complete six-factor decomposition and longitudinal snapshots.
- Fixed-reference monitoring with persistent error spending/history; user-triggered
  monitoring jobs and documented local scheduling. No hosted alert transport is claimed.
- Authenticated FastAPI: Argon2id users, roles/ownership, hashed sessions/tokens,
  CSRF checks, rate limits, secure-cookie support, bounded uploads/Parquet expansion,
  persistent queue, progress/cancel/restart recovery, dataset/model lifecycle,
  reviewed ONNX inference, human review and JSON/HTML/PDF report routes.
- Nine-section dashboard with actual live training/results, authentication, model
  registry, review queue, benchmark import and recorded demo. Credentials remain
  in page memory. Public acquisition uses fixed HTTPS sources and recorded hashes.
- Four public datasets, 160 held-out audits, ten-family compatibility smoke,
  native SHAP/LIME runs, exact-support/risk/shift studies, 24 scaling measurements,
  a heterogeneous independent-population experiment and three executed notebooks.

## Current verification

| Check | Observed outcome |
| --- | --- |
| Complete Python suite | **150 passed**, final local rerun 78.93 seconds; background-thread exceptions treated as errors. Remote Python 3.11, 3.12 and 3.13 jobs also passed |
| Warnings | Starlette/httpx deprecation; SciPy KS exact calculation fell back to its asymptotic method in one controlled test |
| Ruff | All reported import-order issues fixed; final check clean |
| MyPy | Passed for the two configured statistical-core files; whole-package typing is not claimed |
| Browser integration | **6 passed**, 16.1 seconds on the final build: nine sections, hostile JSON, mobile/keyboard, extended benchmarks, real session/CSRF/token lifecycle and real upload/training/report export |
| Frontend | Next.js static production build and TypeScript check passed |
| Model factories | All ten documented families actually fitted/calibrated/evaluated; optional dependencies were not merely detected |
| ONNX | Reviewed logistic/RF/ExtraTrees round trips matched within 2e-5 using the official reference evaluator |
| Python dependencies | Final installed-environment pip-audit reported no known vulnerabilities; unpublished local package skipped |
| Package | 0.2.0 wheel/sdist built; separate environment installed wheel with web/report/Parquet/explain/interchange extras, executed SDK verification and returned API health 200 outside the checkout |
| Container runtime | GitHub Linux image build passed; real read-only container upload, spawned worker, model registration and JSON/HTML/PDF export passed with 2 GB / 2 CPU / 128 PID limits. All ten CPU model factories ran in the image |
| Frontend dependencies | Production dependency audit reported no known vulnerabilities |
| Report and screenshot | Full 22-page refreshed PDF rendered; every page visually inspected; genuine dashboard screenshot captured |

The browser suite used isolated headless installed Chrome with a temporary test
state and generated test credentials. It did not use personal browser cookies.
The latest Windows job-progress sharing violation was corrected with bounded
read retries; real restart recovery and sharing-regression tests passed.

## Hosting and publication

The **private audit viewer is deployed** at
[modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site](https://modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site).
Sites returned a successful updated deployment, `appgdep_6b1e8fe3c46c8191b6992291df3e203d`,
from source `63aae7835be9b3de9647ece6018e42b001cd4ddc`.
It hosts the recorded demo and JSON-import viewer. Python training, authenticated
inference and dataset storage run locally; a hosted Python backend is not claimed.
Access remains restricted to the owner.

The final viewer source reads the recorded demo timestamp rather than a hardcoded
date; its deployment result is recorded in benchmarks/acceptance_results.json.

Public source: [ahmedabubaker137-a11y/modelwitness](https://github.com/ahmedabubaker137-a11y/modelwitness).
The published code commit `bcd5069b2cdc629fc3f78750714d76b7f039f670` has the exact
same Git tree as the corresponding original local development commit. Genuine local
history is retained separately from the connector-created publication history.

Observed remote checks for that source:

- [Validation](https://github.com/ahmedabubaker137-a11y/modelwitness/actions/runs/46781975558):
  Python 3.11/3.12/3.13 tests, Ruff, configured MyPy, package builds and CLI; frontend
  production build and six real browser cases; Docker build, real API smoke and
  all ten CPU factories. Every job completed successfully.
- [Dependency audit](https://github.com/ahmedabubaker137-a11y/modelwitness/actions/runs/46781975531):
  installed Python extras and production frontend advisory scans passed.

The initial Python 3.11 run exposed a test double missing SSLContext properties;
the fixture was corrected and all versions passed. Production TLS verification was
unchanged. Structured job/step evidence is in benchmarks/remote_acceptance.json.
The release workflow requires successful validation and security runs for its exact
selected source before publishing a versioned development release.

## Scientific and deployment boundaries

Default model collections remain empirical. Formal inference is conditional on a
declared independent frozen proposal, eligible population, feature event and error
budget. The three-query independent study is not a complete Rashomon-set or
new-population guarantee. Operational challenge failure is not explanation truth.
Deletion/SHAP references and donor counterfactuals may be off-manifold; dependencies
need domain input. No causal, fairness, safety or regulatory certificate is provided.

CPU binary tabular data are the supported priority. Arbitrary uploaded executable
models, unrestricted categorical ONNX exchange, multiclass/regression contracts,
distributed workers, encryption-at-rest management and a production SLA are outside
this snapshot. Native ONNX Runtime could not load its Windows DLL here; the official
ONNX reference evaluator was genuinely tested as the documented fallback. Native
Windows jobs lack a hard process memory quota; the documented container limits were
used in the successful remote smoke run, not stress-tested as a denial-of-service guarantee.

Public benchmark scope is small, with capped rows and descriptive audited subsets.
Real explanation correctness is unknown. No superiority or exhaustive discovery
claim is made. Approximate bootstrap and sparse categorical tests retain their
stated assumptions and limitations.

## Resume and acceptance

Work in this directory, run `python -m pytest`, `ruff check .`, `python -m mypy`,
the frontend build/browser suite and `python -m build`. Use the exact current tree.
Publish only reviewed source/evidence, observe Python/frontend/security/container
workflows for the selected release source, and preserve the recorded limitations.
The requirement crosswalk remains authoritative for partial or excluded capabilities;
a successful development release does not turn those into production guarantees.
