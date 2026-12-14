# Security


Version 0.3 adds operator-reviewed endpoint aliases with explicit transfer consent
and credential-free browser schemas; see docs/remote-inference.md. Training workers
remove endpoint/API/admin credentials from their environment and enforce native
memory limits on Windows and Linux. The opt-in prediction cache lives only inside
its bounded context. Dataset deletion, backup responsibilities and retained
statistical ledgers are documented in docs/data-lifecycle.md. The prepared paid
hosting Blueprint has generated secret placeholders; committing it creates no service.

ModelWitness is a development audit tool. Shared deployment requires TLS, protected
storage, reviewed users and an organization-approved operating environment. Tested
controls below do not establish production security or consequential-use suitability.

- Bootstrap API keys come from the environment and are checked in constant time.
  User passwords use Argon2id; session and API token secrets are stored as hashes.
  Viewer, auditor and administrator roles combine with dataset/model/job ownership.
- Browser sessions use HttpOnly, SameSite=Strict cookies, secure cookies on HTTPS,
  expiry, synchronizer CSRF tokens and same-origin checks. Login and API routes have
  rate limits. Sign out/revoke tokens after shared-device use. Keys stay in page memory.
- No pickle, joblib or arbitrary executable models are accepted. Administrator-only
  numeric ONNX import requires a reviewed SHA-256, graph/operator/domain/size limits,
  no external data and isolated bounded inference. A checksum proves identity, not safety.
- CSV/Parquet bodies have byte, row, column, cardinality, expanded-memory and string
  limits, including dictionary-encoded long strings. Filenames never become paths.
  SQL uses bound parameters; React and HTML reports escape supplied text.
- A persistent bounded queue runs one spawned job at a time with wall-clock timeout,
  progress, cancellation and restart recovery. Native Windows does not impose a hard
  RSS quota. Docker resource/read-only/unprivileged settings require runtime verification.
- Explicit HTTPS remote inference requires an allowlisted public endpoint, disables
  redirects and rejects private/reserved addresses; credentials stay in runtime state.
  Proxies, DNS changes and organizational egress controls need operator review.
  The local API does not accept arbitrary outbound inference URLs.
- Redaction filters hide credentials and request query strings; access logging is
  disabled by the supported CLI/container startup. Avoid logging raw datasets in
  surrounding infrastructure. Reports may contain sensitive feature values.
- Owner-authorized dataset deletion removes related jobs/models/history. Monitoring
  budget ledgers survive purges to prevent statistical alpha reuse. State and backups
  need local access controls and an operator retention policy; encryption key management
  and a backup deletion service are not provided.
- Do not publish private datasets, credentials, local state or browser test traces.
  Public-data cache is ignored by Git. Treat formula-like CSV strings as untrusted
  data when opening exports in spreadsheet applications.

Compose declares an unprivileged process, no-new-privileges, dropped capabilities,
a read-only filesystem, writable data volume and bounded temporary memory. The
Linux image and real API upload/training/exports passed remotely with those limits;
see PROJECT_STATUS.md for exact verification. This smoke run is not a load-test SLA.
Dependency scans cover the scanned installed versions only. Keep dependencies and
the host patched, and rerun tests/scans when either changes.

Report vulnerabilities privately to the repository owner. Use GitHub private
vulnerability reporting if enabled after publication. Do not include datasets or
keys in public issues. No formal incident-response SLA has been established.
