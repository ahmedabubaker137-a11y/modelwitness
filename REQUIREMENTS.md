# Specification and evidence crosswalk

This is a requirement-level audit of the supplied master command, not a declaration
that the whole specification is complete. Source/test references identify concrete
implementations; executing a focused unit test is not proof of deployment or browser
integration. Final environment-wide checks and publication outcomes belong in
[PROJECT_STATUS.md](PROJECT_STATUS.md). Public source and remote CI/Docker execution are verified; versioned assets and workflow evidence are linked there.

**Evidence states:** **V** = implemented with recorded execution/tests; **I** = source
implemented but final integration/verification remains; **P** = partial or deliberately
narrow; **B** = blocked/unverified external execution; **C** = conditional requirement
not adopted, with reason. No status is inferred solely from an installed dependency.

## Mission, scope, and algorithm (§§1–4)

| Requirement | State | Implementation/evidence and boundary |
| --- | --- | --- |
| ModelWitness identity, package/repository/CLI identifiers, ERE title and reliability tagline | V | pyproject.toml, README.md, engine.py, cli.py; repository publication separate below. |
| Actual autonomous engineering, executable files, CPU/tabular/binary priority; extensible independent SDK | V | Source, tests, installed package, CLI, public and synthetic experiments. No academic paper required or claimed. |
| Conflicting equally accurate model explanations; sensitivity, retraining, time, reference, method and shift | V | engine.py, sampling.py, longitudinal.py, experiments.py, monitoring.py; controlled complete designs and empirical public-data evidence. |
| Financial/clinical/insurance/fraud/governance applications | P | Demonstration scope only. No deployment suitability, causal truth, complete model-space, fairness, safety or regulatory-compliance claim. |
| Technical investigation of SHAP/LIME, robustness, multiplicity/Rashomon sets, certification/UQ/fidelity/risk/shift | V | docs/technical-review.md: primary papers, source implementations, limitations and achievable improvements. No priority/novelty invention. |
| Original project-specific ERE implementation independent of explanation providers/dashboard | V | engine.py/statistical primitives own support event, simultaneous decision rule, rejection and calibration contracts. Established CP/ANOVA/bootstrap results remain attributed. |
| Cross-model consistency, signed direction, top-k, ranking, perturbation robustness, feature-level decisions | V | engine.py; test_engine.py; exact support-selection study and real 160-query profile. |
| Temporal stability, retraining, method/reference sensitivity, interactions and uncertainty | V | longitudinal.py full six-factor designs, snapshots, all interactions; advanced_results.json and extended_results.json. Repeat-bootstrap uncertainty is approximate. |
| Exact intervals, binomial bounds, bootstrap, simultaneous inference, multiple testing, hypothesis testing | V | stats.py, analytics.py, monitoring.py; test_engine.py, test_advanced_analytics.py and exact coverage enumeration. Assumptions and small-sample limits explicit. |
| Independent calibration and risk-controlled abstention | V | policies.py plus stats.calibrate_abstention; separate unstratified audit-policy holdout and fresh final cases. Controlled event is observable challenge failure, not unknown explanation truth. |
| Formal estimands, proposal/selection distributions, thresholds, confidence, assumptions and invalidation | V | ALGORITHM.md, sampling.py metadata, policies.py, docs/monitoring.md. Conditional fixed-data inference distinguished from unconditional new-data uncertainty. |
| Fixed empirical collection vs iid generator inference vs complete theoretical Rashomon set | V | Three scopes explicitly separated. Default collection has no iid model CI or formal verified reasons. independent_population_results.json records a genuine three-family frozen-generator experiment on three predeclared queries with a shared .05 error budget. Complete-set guarantee is not claimed. |
| Dependence, repeated rows, adaptive selection, feature selection and repeated querying | V | Cluster-unit bootstrap, finite-feature correction, frozen pilot, issued-sample guard, staged alpha spending, separate policy holdout. No unrestricted adaptive reuse/anytime guarantee. |
| Workflow: prediction → eligibility → decision agreement → compatible explanations → consistency/direction/rank → constrained inputs → sensitivity/fidelity/UQ → time/shift → verification or abstention | V/P | SDK and ERE execute this flow. Temporal evidence and domain dependencies require caller inputs; absence is disclosed, not silently certified. |
| Outputs: prediction/probability, rankings, verified/unverified reasons, uncertainty, disagreement, robustness/fidelity, shift, justification, assumptions/limits, review recommendation | V | Engine/SDK result dictionaries and reports; empirical bounds are unavailable rather than invented. Statuses include verified/partial/uncertain/insufficient/review and empirical-only labels. |
| 0–100 transparent summary separate from statistical verification | V | Descriptive min-gate summary, explicitly not a calibrated probability or replacement for feature gates. |
| Installable library, SDK, CLI, notebooks, mathematical tests, validation/benchmark scripts | V | Package/build evidence, notebooks01–03 with executed outputs, tests and benchmarks scripts. Final 0.2.0 clean wheel installation and SDK/API execution passed outside the checkout. |
| Algorithm-first effort and no fabricated proofs/results/improvements/history | V/P | Core and recorded experiment depth take priority; actual effort percentages were not instrumented and are not asserted. No synthetic contributions, fake endorsements or hindsight dates. |

## Twelve system modules (§5)

| Module/capabilities | State | Evidence and remaining scope |
| --- | --- | --- |
| 1: CSV/Parquet upload; public acquisition; automatic schema; numeric/category identification | V | ingestion.py, API upload tests, public_datasets.py and data_manifest.json. CLI/SDK and API have separately documented limits. |
| 1: Missing values, outliers, imbalance, leakage warnings, quality report | V | dataset_quality: missing/unique counts, IQR outliers, duplicate/constant/identifier/target-copy warnings and target frequencies. Heuristics cannot establish absence of leakage. |
| 1: Configurable preprocessing, content versions, secure importing, external inference | V/P | sklearn train-only preprocessing and factories/config, SHA-256 data versions; reviewed numeric ONNX exchange tested. Arbitrary/categorical model exchange not covered. Remote HTTPS interface integration tracked below. |
| 1: Upload limits, schema validation, executable-model prohibition, resource controls | V/P | Streamed byte/shape/cardinality/expanded-Parquet limits; no pickle/joblib; bounded processes. Native Windows lacks a hard per-process memory quota. |
| 2: Logistic regression, RF, XGBoost, LightGBM, CatBoost, EBM, SVM, MLP | V | All required factories plus ExtraTrees/HistGradient passed genuine CPU fit/calibration/audit/evaluation smoke: model_family_results.json. Not exhaustive compatibility. |
| 2: Preprocessing, hyperparameter configuration/search, CV, seeded training/evaluation/calibration/comparison | V | auditor.py train-only pipelines, optional search, disjoint split tests, metrics and factory records. Advanced training settings are SDK-first. |
| 2: Near-optimal selection and decision agreement; leakage prevention | V | Frozen validation tolerance, explicit masks; training/validation/probability calibration/audit-policy/final-test separation. User iterative tuning can still leak. |
| 2: Multiclass/regression/GPU | C | Binary CPU priority retained. Extensions require new attribution, decision, uncertainty and calibration contracts; no unsupported capability claim. |
| 3: Configurable tolerance, architecture/model/hyperparameter diversity, decision constraints, diagnostics/sensitivity | V | Empirical collection plus ModelProposal laws, rejection records and five-tolerance benchmark grid. No exhaustive theoretical Rashomon set guarantee. |
| 4: Local/global, rankings, signed contributions, individual/group and cross-model comparisons | V | Raw-group replacement effects, explain on declared rows/subgroups, model attribution matrices. Same feature/reference/output contract required. |
| 4: SHAP and LIME | V | Numeric and mixed raw-group adapters, five method tests and actual native runs on all four public datasets. LIME slopes/category-match coefficients remain distinct from probability contributions; raw prediction transport is checked. |
| 4: Integrated Gradients | V | tabular_methods: generic probability-gradient path integration and analytic calibrated numeric sklearn MLP adapter; prediction/completeness tests and primary attribution reference. Not a categorical-gradient or arbitrary network guarantee. |
| 4: Permutation importance, PDP/ICE, constrained counterfactual explanations | V | explainers.py, analytics.py, optional adapter tests and counterfactual tests. Global sensitivity is not a local attribution. |
| 5: All ERE consistency/ranking/decomposition/UQ/CI/verification/fidelity/robustness/time/shift/risk/config requirements | V | Core, independent sampling/policy layers and math docs/tests above. Formal inference limited to declared sampling protocol. |
| 6: Noise, missingness, corruption, OOD, population/covariate/correlation shifts, severity | V | stress_scenarios and advanced analytics tests; extreme scenarios explicitly distinguished from plausible perturbations. |
| 6: Retraining, hyperparameter and reference interventions | V/P | Actual crossed retraining/method/reference designs, proposal hyperparameter diversity, tolerance study. Fully unified live stress-job orchestration of every intervention remains partial. |
| 6: Before/after prediction performance, confidence, consistency, importance, coverage and robustness | V/P | SDK diagnostics/report assembly and stress outputs. Fields appear only when actually measured; extensive resource-capped longitudinal comparisons remain limited. |
| 6: Numeric/category/immutable/dependency feasibility | V | constraints.py/analytics.py tests: bounds, integer fields, action directions, categorical domains and structured/callable dependencies; bounded rejection reports evidence loss. Domain validity is not automatic realism. |
| 7: Demographic parity, equal opportunity/equalized odds, disparate impact, group errors/performance | V | fairness_report, simultaneous group-rate uncertainty and conservative disparity bounds; advanced analytics tests. |
| 7: Intersectional groups, explanation reliability/disparity and group verification coverage | V/P | Caller-defined intersection labels and per-case coverage/explanation comparisons; small-group flags. Public study does not estimate coverage disparities from only 8 query cases per repeat. |
| 8: Data/prediction/importance/explanation/coverage/performance changes | V | MonitoringHistory optional arrays, KS/Fisher diagnostics, absolute explanation importance changes, labels for error deterioration. Same frozen models/policy/units required. |
| 8: PSI, KS, JS, Wasserstein; significance/correction, thresholds/severity | V | Descriptive effects and Holm-adjusted marginal/missingness/joint/prediction/explanation/rate tests; alerts are evidence, not universal severity calibration. |
| 8: Configurable windows, historical comparisons, alert/history, scheduling | V | SQLite aggregate history, immutable reference/alpha stream, content-idempotent local worker; docs/monitoring.md. Requires running local service manager for uptime, no cloud alert-transport guarantee. |
| 8: No concept-drift claim from unlabeled features | V | Output/docs explicit; row independence/reference provenance remain caller obligations. Sparse categorical inference is approximate. |
| 9: Immutable/bounds/category/dependency/actionability constraints, diversity, distance, cross-model robustness | V | Constrained finite donor/interpolation pool, desired-class checks, greedy distinctness and scaled distances. Nearest feasible candidate only within searched pool, no global/causal outcome guarantee. |
| 10: Uncertainty, disagreement, instability, influential features, OOD, subgroup failures, shortcut/spurious indicators, verification failure | V/P | discover_failures and advanced diagnostic probes identify observed evidence. Indicators prioritize investigation and cannot establish a hidden causal mechanism or enumerate all shortcuts. |
| 10: Prioritized severity, model/feature scope, evidence and remediation | V | Actual findings link rows/features/metrics and corrective actions; no generic successful outcome substituted for analysis. |
| 11: JSON/HTML/PDF export and real audit contents | V | reporting.py and genuine demo/benchmark reports; HTML escapes untrusted text, All 22 refreshed PDF pages rendered and visually reviewed; real API/browser/container exports passed. |
| 11: Data/model/config/algorithm/time/experiment provenance, findings/limits/review scope | V/P | Hashes, experiment identifiers, UTC records and config metadata. Owned dataset/model lifecycle and deletion/restart integration passed; operator backup retention remains external. |
| 12: Responsive accessible restrained Next/React/TypeScript dashboard, actual metrics only | V | Static build/typecheck and six genuine Playwright scenarios passed, including nine sections, mobile/keyboard, hostile JSON, benchmark import and real authenticated upload/training/export. |
| 12 Overview: score/performance/coverage/risks/drift/recent history | V/P | Evidence-backed page and history/alerts; no fabricated metric placeholders. Scope of calculated coverage must accompany denominator. |
| 12 Datasets: upload/preview/statistics/quality/missingness/version history | V | Live upload/preview, quality and missingness bars, content hashes and version history; real upload browser and ownership API tests passed. |
| 12 Models: training/hyperparameters/comparison/near-optimal visualization/evaluation | V | Bounded family/hyperparameter/preprocessing controls, validation model comparison and declared-tolerance visualization; actual live training browser test passed. |
| 12 Explanations: global/local/cross-model/disagreement heatmap/rank plots | V | Computed global-importance bars, signed attribution heatmap, local gates and cross-model/rank evidence; recorded/imported cases exercised in browser. |
| 12 Verification: prediction/reasons/CI/evidence/history/review queue | V | Actual feature gates, unavailable-bound disclosure, persistent review notes/status and audit history. Human review cannot alter statistical status. |
| 12 Stress: severity/scenario/before-after/robustness; Fairness group comparisons | V/P | Measured before/after confidence/performance/importance/support and fairness plots. Unified live orchestration of all retraining/time/method/reference interventions remains limited. |
| 12 Monitoring: history/change/drift timeline/alerts; Reports generation/download/history | V | Owned persistent window history, drift/alert evidence and report exports; real monitoring and report API tests plus browser report download passed. |

## SDK, stack, architecture, repository (§§6–8,15–16)

| Requirement | State | Evidence and design choice |
| --- | --- | --- |
| fit/explain/verify/stress_test/evaluate_fairness/detect_drift/compare_models/generate_report SDK | V | auditor.py, SDK/integration tests, worked examples. Additional sampler/policy/temporal/model-exchange interfaces remain independently usable. |
| train/explain/verify/audit/benchmark/report CLI; documented examples | V | Original and expanded diagnostic/sample/calibrate/decompose/monitor/user/dataset/model-exchange commands; two focused CLI tests and installed-wheel help passed. |
| Minimal CPU install, optional web/report/Parquet/explain/advanced/model-exchange libraries | V | Four base dependencies; separate-wheel installation with web/report/Parquet/explain/interchange extras ran SDK and API outside checkout. All advanced factories exercised in development; native ONNX Runtime Windows DLL limitation disclosed. |
| Next.js/React/TypeScript frontend; charting and restrained UI | V/P | Static export with CSS and native tables/bars. Tailwind/Shadcn/Recharts are not required runtime dependencies; simpler equivalent UI adopted. |
| FastAPI/Pydantic backend; database abstraction | V/P | Native SQLite parameterized access. SQLAlchemy was not needed for the initial bounded local registry; a shared SQL backend is an explicit extension. |
| sklearn, optional boosters/EBM/MLP and SHAP/LIME; NumPy/SciPy/pandas statistical primitives | V | Actual installed versions and model/adaptor executions recorded; central ERE remains custom. PyTorch not mandatory for CPU non-neural core. |
| PostgreSQL/Redis/Celery/MLflow/GPU where justified | C | Single-process supervisor and SQLite avoid unjustified distributed infrastructure. No scalability claim from omitting it. |
| Unit/integration/statistical/property/end-to-end checks; Ruff/MyPy/Playwright | V/P | 150 local Python tests, Ruff, two configured statistical-core MyPy files and six actual browser scenarios passed. Remote Python 3.11–3.13 and browser jobs also passed; whole-package typing is not claimed. |
| Separate frontend/API/auth/data/training/explanation/selection/verification/robustness/fairness/drift/CF/jobs/registry/storage/report/SDK/logging modules | V/P | Modular monolith source map in ARCHITECTURE. Auth/registry/logging integration and real browser session/upload/training/export scenarios passed. |
| Architecture/component/data-flow/deployment/algorithm diagrams | V | Maintainable Mermaid diagrams in ARCHITECTURE, ALGORITHM and technical-guide. |
| Professional tree/docs/license/CI/contribution/security/changelog/status/log/agents | V | Actual repository files. Flat focused Python modules replace empty speculative subpackages; raw datasets/build caches ignored. |
| Natural writing, maintainable naming, no unused boilerplate/fake activity, attribution/disclosure | V/P | Review, lint and contribution disclosure; final source, credential-pattern and artifact checks recorded in the delivery manifest. No quantified human-style/novelty claim. |

## Datasets, experiments, mathematics (§§9–11)

| Requirement | State | Evidence and scope |
| --- | --- | --- |
| German, default-credit, Adult, Wisconsin | V | Attributed UCI acquisition/cache and five-seed actual profile; four target semantics and preprocessing recorded. |
| Give Me Some Credit, subject to access/licensing | C | Official Kaggle data/rules pages could not be read by the research tool. Not acquired/redistributed without verified terms; no mirror bypass. This conditional dataset does not justify invented access or license claims. |
| Synthetic known relationships/instability/spurious proxies/controlled shift | V/P | Controlled support/interaction/shift/risk experiments and correlated classification; probe evidence is operational, not proof of all causal spurious relationships. |
| Source/license/characteristics/preprocessing/ethics/limits/checksums/no private redistribution | V | manifest, BENCHMARKS, technical review and ignored raw records. First HTTPS acquisition trust-on-first-use explicitly disclosed. |
| Single-model SHAP/LIME, averaging, majority, stability, bootstrap uncertainty, existing consensus baselines | V/P | Actual native numeric/mixed adapters on all four datasets; five reason selectors; exact percentile-bootstrap support baseline and repeat-block summaries. Dedicated external consensus-package reproduction remains limited to references, not a false superiority claim. |
| Accuracy/AUROC/precision/recall/F1/Brier/logloss, consistency/fidelity/ranks/direction/coverage/abstention/robustness | V | Per-model/per-feature/per-case raw results. Explanation correctness is unknown for real data. |
| Incorrect verification where reference valid, drift effectiveness, overhead/latency/memory | V | Exact72support settings, dependency counterexample,100 calibration/shift repetitions; scaling_results 24 measurements plus original traced-memory benchmark. Native RSS not measured in scaling profile. |
| Six component ablations, bad attribution, disagreement and severity changes | V | Eight safeguard scenarios; model/perturbation/fidelity/UQ/time/shift ablations. Controlled tests are not an independent causal-truth benchmark. |
| CI coverage, verification failure, dependence/n/tolerance/multiplicity/calibration/risk-coverage | V | Exact enumeration, finite-feature correction tests, known-support sampling grid, five-tolerance public study, independently evaluated synthetic policy. |
| Fair comparisons and untouched final data; disclose unfavorable/no-superiority findings | V | Prespecified seed/sample/query choices, split indices, native scale separation, explicit lower ERE empirical coverage and unavailable causal truth. |
| Seeds/configs/locks/raw results/scripts/environment/hardware/runtime/plots/tables | V/P | Saved profiles/versions/platform, locks and generated narrative/plots/notebooks. No dedicated hardware benchmark suite or cross-platform hash-locked Python wheels claimed. |
| Formal problem/notation/estimands/selection/metrics/UQ/bounds/rules/decomposition/fidelity/perturbation/abstention/assumptions/derivations/pseudocode/complexity/limits/examples | V | ALGORITHM.md decision pseudocode, prediction-row/engine/grid complexity and55-question guide cover contracts, derivations and limits. No fabricated theorem or paper. |

## Engineering, privacy, performance (§§12–14)

| Requirement | State | Evidence and remaining scope |
| --- | --- | --- |
| Modular code/types/standards/errors/config/seeds/input validation | V/P | Modular tested guards; Ruff clean and configured two-file statistical-core MyPy passed. Whole-package typing remains incomplete. Failures propagate or persist explicitly at job/experiment boundaries. |
| Data/model versions, experiment tracking, registry/migrations | V | Content hashes, experiment IDs, proposal metadata and SQLite migrations; real owner/model import/export/delete and restart tests passed. |
| Structured logging, redaction and monitoring | V | Redaction includes authorization credentials and query strings; supported CLI/container disables access logging. Monitoring persists aggregate history and budget ledgers. |
| Auth, authorization, password hashing, sessions, rate limiting | V | Argon2id, roles/owners, hashed expiring sessions/tokens, CSRF and rate limits passed API tests; real browser sign-in/token/revoke/logout passed. |
| Upload/data ownership/SQLi/XSS/CSRF/unsafe deserialization/SSRF | V | Byte/shape/cardinality/expanded-Parquet/string limits, bound SQL and escaped text; owner/session/CSRF/HTTPS guard tests passed. No blanket public-service safety claim. |
| Secrets, private-data handling, no unauthorized transfer | V | Environment/runtime credentials, ignored local data/state, no private dataset publication, recorded scans. Manual operator review remains necessary. |
| Dataset deletion/retention and protected access | V/P | Owned deletion and related job/model cleanup tested, including active-job conflict. Monitoring alpha ledger retained; operator backup retention and encryption management remain external. |
| Dependency vulnerability/secret scans and threat model | V/P | Final installed Python and production frontend advisory scans reported no known vulnerabilities; heuristic credential scan and SECURITY.md retained. A clean scan is not proof of absence. |
| Batched/vectorized computation, efficient structures | V | NumPy support matrices, batched replacement prediction, finite-factor decomposition and bounded graphs/tensors. No asymptotic speedup claim from these implementation choices. |
| Parallel model training, prediction/explanation caching where justified | C/P | Default n_jobs1 avoids CPU oversubscription; background process provides responsiveness. Comprehensive shared-model/prediction caches not implemented merely to satisfy a checkbox; measure before adding them. |
| Configurable ensemble/perturbation budgets, justified adaptive sampling | V | Families/config/proposal counts/reference/perturbation limits; predeclared finite-stage alpha spending, not unrestricted repeated testing. |
| Background jobs/progress/cancellation/resource bounds | V/P | Real progress/cancel/restart and bounded Windows file-sharing retries passed. Remote read-only Docker smoke passed with 2 GB / 2 CPU / 128 PID limits; native Windows hard RSS cap unavailable. |
| Scaling across rows/model count/features/verification settings; lightweight defaults | V | profile_scaling.py:8prespecifiedcells×3repeats,100/300/1000rows,3/6/12features,1/3families,8/16perturbations. Tracemalloc omits native allocations; no large-scale concurrency/SLA claim. |

## Deployment, continuity, education, final acceptance (§§17–27)

| Requirement | State | Evidence and final action |
| --- | --- | --- |
| Check authenticated modelwitness repository before create; avoid unrelated overwrite | V | Public ahmedabubaker137-a11y/modelwitness published through the authenticated connector; matching Git tree verified. Unrelated repositories untouched. |
| Git init/config/ignore/README/license/description/topics/branches/meaningful incremental commits/remotes/pushes | V | Genuine local milestone history, remotes and public main publication retained, with actual dates. Repository description and explainable-ai/machine-learning topics saved and verified. |
| Pre-push tests/diff/secrets/private-data/large-file/destination review | V | Full tests/Ruff, exact-tree diff review and Git-visible source credential/size checks recorded before final publication; ignored data/state/caches excluded. |
| GitHub Actions tests/build/frontend/Docker/dependency scan | V | Validation 46781975558 and dependency-audit 46781975531 succeeded for exact published code bcd5069; job/step evidence saved in benchmarks/remote_acceptance.json. |
| Release tag/v0.1.0/notes/install/limits/results/requirements/remaining work | V | Expanded package version is 0.2.0; original 0.1.0 remains a documented historical snapshot. Guarded development release requires successful CI/security for its exact source. Versioned assets and workflow evidence are linked in PROJECT_STATUS. |
| Docker/Compose and clean installation | V | Separate 0.2.0 wheel/extras SDK/API install passed outside checkout. Remote Linux Docker image built and real upload/spawned training/model registration/JSON/HTML/PDF smoke plus all ten CPU families passed with resource limits. Compose configuration shares the tested image/settings; Compose itself was not separately invoked. |
| Application hosting and URL | V/P | Owner-only Sites demo/import viewer successfully deployed at modelwitness-audit-viewer.ahmedabubaker137.chatgpt.site. Python backend remains local; no hosted training claim. |
| Autonomous phases/investigate→implement→test→debug→review→deploy within authorization | V/P | Actual work and recorded failures/corrections; paid/authentication/irreversible changes still require genuine intervention. No bypass of restrictions or repeated unnecessary phase permission. |
| Continuous QA: review sources/remove dead code/imports/deps/unfinished work; math/results/install/UI/API/container/CI/docs/commands/report verification | V/P | Full tests/lint/core typing/build, browser integration, clean install, report review and actual remote container/CI passed. Release has a separate guarded publication step; partial scientific/product scope remains explicitly listed. |
| Preserve work, commits/status/log/architecture/algorithm/benchmarks/agents; exact resume path | V | Maintained source/docs, genuine local history bundle, separate publication history, reproducible benchmarks and evidence-linked status. |
| Educational problem/design/statistics/decomposition/fidelity/abstention/shift/benchmarks/limits/tradeoffs/extensions | V | docs/technical-guide.md with 55 accurate questions, solved examples, Mermaid and 12 independent exercises. Updated sampler/policy/five-split explanations; genuine understanding and honest authorship emphasized. |
| Full source/core/installable package/SDK/CLI/API/dashboard/benchmarks/notebooks/math/tests/Docker/CI/architecture/security/README/demo/status/guide/extensions | V | Source and delivery artifacts backed by local, clean-install, browser and remote execution evidence; this crosswalk discloses narrowed capabilities. |
| Real dataset upload, trained models/selection/explanation/disagreement/UQ/verification/abstention/fidelity/robustness/fairness/drift/CF/findings/reports | V | Real browser upload/train/results/export and full API suite passed, with actual four-public-dataset SDK experiments and new monitoring/model/review routes. |
| Test results, installation commands, known limits/future work and honest final review | V/P | 150 local Python tests and six actual browser cases passed; statistical-core MyPy and frontend build passed. Remote Python 3.11–3.13, browser, Docker and security workflows succeeded. |
| All acceptance criteria including Docker, clean install, authorized GitHub, verified CI, UI/backend integration | V/P | Those essential execution gates are observed. Release publication is tracked in status. P/C rows remain disclosed scope boundaries; no universal scientific or production certification follows. |

## Review priorities

Preserve the passed statistical, API/auth/job/model/monitoring, mixed attribution,
wheel, browser, report and container checks. Re-run applicable checks for future
source changes and retain exact-source remote workflow evidence for each release.
The P/C rows above identify future work and explicit scope boundaries; no checklist
entry establishes causal truth, production safety, fairness or regulatory approval.
