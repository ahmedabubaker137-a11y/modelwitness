# Project status

Development snapshot **0.2.0**, December 1, 2026. The local SDK, API and dashboard
have substantially expanded and passed the checks below. Whole-project acceptance
is still open because GitHub publication, remote CI/release and container execution
have not been observed. [REQUIREMENTS.md](REQUIREMENTS.md) maps the full request to
evidence and boundaries; this is not a production-readiness claim.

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
| Complete Python suite | **148 passed**, 67.29 seconds on the final source; background-thread exceptions treated as errors |
| Warnings | Starlette/httpx deprecation; SciPy KS exact calculation fell back to its asymptotic method in one controlled test |
| Ruff | All reported import-order issues fixed; final check clean |
| MyPy | Passed for the two configured statistical-core files; whole-package typing is not claimed |
| Browser integration | **6 passed**, 16.1 seconds on the final build: nine sections, hostile JSON, mobile/keyboard, extended benchmarks, real session/CSRF/token lifecycle and real upload/training/report export |
| Frontend | Next.js static production build and TypeScript check passed |
| Model factories | All ten documented families actually fitted/calibrated/evaluated; optional dependencies were not merely detected |
| ONNX | Reviewed logistic/RF/ExtraTrees round trips matched within 2e-5 using the official reference evaluator |
| Python dependencies | Final installed-environment pip-audit reported no known vulnerabilities; unpublished local package skipped |
| Package | 0.2.0 wheel/sdist built; separate environment installed wheel with web/report/Parquet/explain/interchange extras, executed SDK verification and returned API health 200 outside the checkout |
| Container smoke script | Actual local upload, spawned worker, model registration and JSON/HTML/PDF export passed; this verifies the script/API flow, not Docker execution |
| Frontend dependencies | Production dependency audit reported no known vulnerabilities |
| Report and screenshot | Full 22-page refreshed PDF rendered; every page visually inspected; genuine dashboard screenshot captured |

The browser suite used isolated headless installed Chrome with a temporary test
state and generated test credentials. It did not use personal browser cookies.
The latest Windows job-progress sharing violation was corrected with bounded
read retries; real restart recovery and sharing-regression tests passed.

## Hosting and publication

The **private audit viewer is deployed** at
[modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site](https://modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site).
Sites returned a successful deployment, `appgdep_6b0dd86aa6b48191b3c2eaa456fd29ec`.
It hosts the recorded demo and JSON-import viewer. Python training, authenticated
inference and dataset storage run locally; a hosted Python backend is not claimed.
Access remains restricted to the owner.

A final source correction uses the recorded demo timestamp instead of a hardcoded
date. The existing deployed viewer remains available; synchronizing this last small
revision was blocked because the fresh Sites credential was already expired
relative to the execution clock. No clock or expiry bypass was used.

The connected GitHub account is `ahmedabubaker137-a11y`. A dedicated `modelwitness`
repository was still unavailable on the latest check. The connector cannot create
repositories, and CLI device authorization timed out despite user-reported approvals.
No usable CLI credential was saved. A request to create the dedicated public
repository initialized with a README is pending; unrelated repositories are untouched.
After it exists, source publication, actual Actions results, Docker execution and
a verified release remain required. Local commits and archives are not a remote release.

Docker/Compose configuration and CI jobs exist. No local Docker executable or
daemon is available, so actual container behavior must be verified on a Docker host.
No green remote workflow, release tag or public source URL is asserted.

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
Windows jobs lack a hard process memory quota; container limits remain unverified.

Public benchmark scope is small, with capped rows and descriptive audited subsets.
Real explanation correctness is unknown. No superiority or exhaustive discovery
claim is made. Approximate bootstrap and sparse categorical tests retain their
stated assumptions and limitations.

## Resume and acceptance

Work in this directory, run `python -m pytest`, `ruff check .`, `python -m mypy`,
the frontend build/browser suite and `python -m build`. Use the exact current tree.
Verify the dedicated GitHub destination, publish only reviewed source/evidence,
observe Python/frontend/security/container workflows, then create a release with
the recorded limitations. Do not mark whole-project acceptance complete before
these external outcomes exist.
