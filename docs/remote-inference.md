# Fixed HTTPS inference endpoints


## Authenticated dashboard and API aliases

An operator can set `MODELWITNESS_ENDPOINTS` to a JSON object mapping an alias to
`url`, `allowed_hosts`, `features`, optional `timeout` and `headers_from_env`.
For example, `headers_from_env` can map `Authorization` to
`MODELWITNESS_ENDPOINT_AUTHORIZATION`; that environment variable holds the complete
header value. Configuration is capped at 16 aliases and 64 KiB. Never put actual
credentials in source, a Blueprint, browser fields or reports.

Auditor-role users can list alias names and feature schemas at `GET /api/endpoints`.
`POST /api/endpoints/{alias}/predict` accepts `rows` and requires
`consent_to_transfer: true`. The Models dashboard exposes the same contract with
an explicit consent checkbox. Users cannot submit URLs, allowlists or credentials.
Configuration and transport failures are sanitized. Audit workers discard endpoint
credentials before execution. Controlled transport tests verify this integration;
no successful request to an external operator service is claimed by the example.

## SDK adapter

`HTTPSPredictor` is an optional, dependency-free SDK adapter for a service already
authorized to receive the selected feature data. An operator configures one exact
HTTPS URL and an explicit hostname allowlist. The web API does not accept arbitrary
inference URLs. This is not a general-purpose URL fetcher.

```python
import os
from modelwitness.endpoints import HTTPSPredictor

predictor = HTTPSPredictor(
    os.environ["MODEL_INFERENCE_URL"],
    allowed_hosts={"models.example.com"},
    feature_names=["income", "debt", "employment"],
    headers={"Authorization": "Bearer " + os.environ["MODEL_INFERENCE_TOKEN"]},
    timeout=5,
)
probabilities = predictor.predict_proba([
    {"income": 48000, "debt": 12000, "employment": "permanent"}
])
```

The example requires an actual operator-configured service implementing the wire
contract; it does not imply that the example domain hosts a ModelWitness service.
The request body is `{"rows": [{"feature": value, ...}, ...]}`. The response body
must be `{"probabilities": [[P(class=0), P(class=1)], ...]}` with one pair per row.
`predict_proba` returns ordinary numeric pairs; `predict` returns binary class
indices. DataFrames are accepted through their record conversion interface.

All rows in a request must share a schema, and optional configured feature names
enforce it explicitly. Feature values may be finite JSON numbers, booleans,
bounded strings, or null; nested arrays/objects are rejected. The remote service
owns its preprocessing and probability semantics. Calibrated or faithful
explanations do not follow merely from calling a probability endpoint.

## Enforced security boundary

- URLs require HTTPS, port 443, an exact allowlisted DNS hostname, and no userinfo,
  query string, fragment, whitespace, or backslash. IP-literal URLs are refused.
  The prohibition on query strings also excludes otherwise harmless queries;
  credentials belong in runtime-only request headers.
- Every DNS answer must be a public unicast address. A mixed public/private answer
  is rejected rather than selecting its public member. Private, loopback,
  link-local, multicast, unspecified, reserved, shared-address, cloud metadata,
  and supported-known IPv6 transition destinations are refused. Azure's public
  platform virtual address is explicitly blocked as well.
- The connection uses a prevalidated numeric IP for TCP while retaining the
  original hostname for TLS SNI, certificate verification, and the HTTP Host
  field. No second hostname resolution occurs between validation and connection.
  TLS uses the system trust store, hostname checking, and a TLS 1.2 minimum.
  TLS session-key logging is disabled on this client's context.
- Redirects are never followed. The implementation does not use environment HTTP
  proxies. Callers cannot override Host, length, transfer, connection, encoding,
  or protocol-control headers.
- Each batch is limited to 1,000 rows and 200 features per row. Request and response
  bodies are each capped at 1 MiB; strings and custom headers have additional
  length limits. Responses must be uncompressed JSON. Nonfinite numbers,
  incompatible shapes, boolean probabilities, values outside `[0,1]`, and
  probability pairs not summing to one within the stated numerical tolerance
  are refused.
- A configured deadline is positive and at most ten seconds, including DNS,
  connection, TLS, request, response headers, and body. A watchdog shuts down the
  transport to interrupt a slow response. Individual socket timeouts also use
  the remaining deadline. Because portable `getaddrinfo` has no cancellation API,
  at most eight daemon DNS lookups may outlive timed-out calls; further lookups
  fail until capacity is released. They do not block interpreter shutdown.
- Header values stay in private instance state. Representations redact endpoint
  details and credentials; client serialization is refused. Exceptions do not
  include remote bodies, private request headers, or transport-error details.
  Credentials are not added to audit reports or model metadata.

## Threat model and limitations

These controls reduce SSRF, DNS-rebinding, redirect, response-size, slow-response,
request-smuggling, and accidental credential-disclosure risks for this SDK
adapter. An allowlist does not establish ownership or trustworthiness of a
hostname. The operator must verify the service, data-processing permission,
authentication scope, and expected feature/prediction contract before use.
An allowed service can observe the submitted data and credentials, return
misleading but syntactically valid probabilities, or become compromised.

The implementation does not validate a remote model's provenance, accuracy,
fairness, or calibration. It does not provide a network firewall or defend against
an attacker already executing trusted Python code in the host process. Such code
can inspect private fields or issue its own network requests. OS routing, DNS
infrastructure, trust-store administration, private-network egress policy, and
service authentication remain deployment responsibilities. No guarantee of
cryptographic or physical host isolation is implied.

The automated tests substitute DNS, connection, TLS-construction, and response
objects to verify address pinning, SNI selection, strict wire validation,
deadlines, and redaction without making external requests. They are security
regressions, not an external penetration test or a claim that every platform's
network behavior has been verified.

The implementation uses the standard-library contracts documented in
[http.client](https://docs.python.org/3/library/http.client.html),
[ssl](https://docs.python.org/3/library/ssl.html), and
[ipaddress](https://docs.python.org/3/library/ipaddress.html).
