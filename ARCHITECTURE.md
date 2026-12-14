# Architecture

ModelWitness is a CPU-oriented modular monolith. ERE takes arrays, not web or
model-framework objects. The training layer translates raw-column explanations
into that contract. There is no distributed service requirement.


The 0.3 intervention layer clones/refits variants using only original training
partitions, retains calibration/validation roles and pairs outcomes on an unchanged
evaluation cohort. Caller feasibility constraints reach verification and native
SHAP/LIME perturbations. Native method units are reported separately. SQLAlchemy
manages registry connection ownership with SQLite; authentication and monitoring
retain separate SQLite stores. One supervisor owns each state directory. A scoped
prediction cache is opt-in, bounded and cleared at context exit; it supplies no
additional statistical evidence. The frontend uses Tailwind and Recharts with
accessible table fallbacks. Native worker quotas fail explicitly when unenforceable.

```mermaid
flowchart LR
    CSV[CSV / Parquet] --> Validation[Schema and resource validation]
    Validation --> SDK[ModelAuditor]
    SDK --> Split[Train / validation / probability calibration / policy / test]
    Split --> Models[Preprocessed binary classifiers]
    Models --> Collection[Empirical near-optimal collection]
    Collection --> Attribution[Compatible probability-scale occlusion]
    Attribution --> ERE[ERE gates and uncertainty]
    Models --> Proposal[Frozen independent proposal sampler]
    Proposal --> ERE
    Split --> Policy[Independent case-level risk policy]
    ERE --> Policy
    Split --> Diagnostics[Fairness / drift / stress / counterfactuals]
    ERE --> Reports[JSON / HTML / PDF]
    Diagnostics --> Reports
```

```mermaid
flowchart TB
    Browser[Next.js static dashboard] -->|X-API-Key| API[FastAPI]
    API --> Files[Validated local data]
    API --> Registry[(SQLite registry)]
    API --> Supervisor[Bounded process supervisor]
    Supervisor --> Worker[Spawned audit worker]
    Worker --> SDK[Python SDK / ERE]
    Worker --> Result[JSON result]
    Result --> Registry
    API --> Downloads[Report response with temporary-file cleanup]
```

```mermaid
flowchart LR
    CPU[Local CPU or Docker container] --> Server[Uvicorn loopback / compose port]
    Server --> Frontend[Static dashboard assets]
    Server --> API[Authenticated API]
    API --> State[Mounted local state volume]
```

The API binds loopback by default through the CLI. Docker exposes a loopback host
port. An API key identifies one local operator; this is not a multi-tenant access
control system. The worker process enforces wall-clock cancellation. Input shape,
categorical cardinality and body-size caps limit work; Docker adds a memory cap.
Native Windows execution has no hard per-process memory quota.

The probability-calibration split fits sigmoid calibration. A separate unstratified
audit-policy holdout supplies untouched cases for `AuditRiskPolicy`; its operational
failure event and threshold grid are frozen before those cases are examined.
Default split proportions are approximately 40% training, 20% validation, 15%
probability calibration, 10% audit policy, and 15% final testing. Integer rounding
changes exact counts. A final holdout supplies reported performance. Empirical
model selection uses validation performance; it does not create independent draws.
The independent sampler freezes the pilot cutoff, draws declared model-family/
hyperparameter/training-seed proposals, and records per-draw rejection. Its
inference is conditional on fixed pilot/data and its own proposal distribution.
Finite-stage alpha spending supports bounded sequential sample sizes for one query.

Raw feature groups are retained through one-hot preprocessing, so comparisons refer
to the same raw features. Reference rows come from training data only.

Longitudinal utilities train caller-defined historical windows and compare them
using a common current reference. Complete six-factor designs retain interactions;
approximate component intervals resample whole randomized repeats. Monitoring
history stores aggregate window evidence and a sequential error budget in SQLite.
Its row-independence and reference-provenance assumptions remain caller obligations.

SQLite persistence uses parameterized statements. Versioned migration integration
and preservation checks are tracked in REQUIREMENTS.md. Reviewed ONNX artifacts
have a separate allowlisted numeric inference interface. The trust digest must come
from a reviewed channel; graph validation is not an OS sandbox. Pickle/joblib and
arbitrary executable model uploads remain excluded. Remote inference has a separate
network threat boundary; its current integration status is in REQUIREMENTS.md.

Extension interfaces and operational limitations are recorded in docs/extensions.md.
