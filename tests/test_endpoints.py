import io
import json
import pickle
import socket
import threading
import time

import pytest

from modelwitness import endpoints
from modelwitness.endpoints import EndpointError, HTTPSPredictor


class Response:
    def __init__(self, body=b'{"probabilities":[[0.2,0.8]]}', status=200, headers=None):
        self.status = status
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.body = io.BytesIO(body)

    def getheader(self, key, default=None):
        return self.headers.get(key, default)

    def read(self, n):
        return self.body.read(n)

    def close(self):
        self.body.close()


def wire(monkeypatch, response=None, addresses=("8.8.8.8",)):
    calls = []
    monkeypatch.setattr(
        endpoints.socket,
        "getaddrinfo",
        lambda *a, **k: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in addresses
        ],
    )

    class Connection:
        def __init__(self, host, address, deadline):
            calls.append({"host": host, "address": address, "deadline": deadline})

        def request(self, method, path, body, headers):
            calls[-1].update({"method": method, "path": path, "body": body, "headers": headers})

        def getresponse(self):
            return response or Response()

        def abort(self):
            calls[-1]["aborted"] = True

    monkeypatch.setattr(endpoints, "_PinnedHTTPSConnection", Connection)
    return calls


def client(**kwargs):
    return HTTPSPredictor(
        "https://models.example/predict", allowed_hosts={"models.example"}, **kwargs
    )


def test_successful_fixed_wire_contract_and_secret_redaction(monkeypatch):
    calls = wire(monkeypatch)
    predictor = client(
        feature_names=["income", "kind"], headers={"Authorization": "Bearer private-test-token"}
    )
    result = predictor.predict_proba([{"income": 3.0, "kind": "A"}])
    assert result == [[0.2, 0.8]]
    assert calls[0]["address"] == "8.8.8.8" and calls[0]["host"] == "models.example"
    assert json.loads(calls[0]["body"]) == {"rows": [{"income": 3.0, "kind": "A"}]}
    assert calls[0]["headers"]["Accept-Encoding"] == "identity"
    assert "private-test-token" not in repr(predictor) and "models.example" not in repr(predictor)
    with pytest.raises(TypeError):
        pickle.dumps(predictor)


def test_numeric_matrix_uses_explicit_feature_schema(monkeypatch):
    calls = wire(monkeypatch)
    assert client(feature_names=["x", "y"]).predict_proba([[1.0, 2.0]]) == [[0.2, 0.8]]
    assert json.loads(calls[0]["body"])["rows"] == [{"x": 1.0, "y": 2.0}]
    with pytest.raises(ValueError):
        client().predict_proba([[1.0, 2.0]])


@pytest.mark.parametrize(
    "url",
    [
        "http://models.example/predict",
        "https://models.example:444/predict",
        "https://user:secret@models.example/predict",
        "https://models.example/predict?token=secret",
        "https://models.example/#fragment",
        "https://127.0.0.1/predict",
        "https://other.example/predict",
        "https://models.example./predict",
        "https://models.example/\r\nInjected",
    ],
)
def test_unacceptable_urls_refused_before_network(url):
    with pytest.raises(ValueError):
        HTTPSPredictor(url, allowed_hosts={"models.example", "127.0.0.1"})


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "169.254.169.254",
        "168.63.129.16",
        "100.100.100.200",
        "224.0.0.1",
        "0.0.0.0",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
    ],
)
def test_nonpublic_metadata_and_transition_addresses_refused(monkeypatch, ip):
    calls = wire(monkeypatch, addresses=("8.8.8.8", ip))
    with pytest.raises(EndpointError):
        client().predict_proba([{"x": 1}])
    assert not calls


@pytest.mark.parametrize(
    "response",
    [
        Response(status=302, headers={"Location": "http://169.254.169.254"}),
        Response(status=401, body=b"private secret detail"),
        Response(headers={"Content-Encoding": "gzip"}),
        Response(headers={"Content-Length": "1048577"}),
        Response(headers={"Content-Length": "wrong"}),
        Response(headers={"Content-Type": "text/html"}),
        Response(body=b"x" * 1048577),
        Response(body=b'{"probabilities":[[NaN,0.8]]}'),
        Response(body=b'{"probabilities":[[0.8,0.8]]}'),
        Response(body=b'{"probabilities":[[true,0]]}'),
        Response(body=b'{"probabilities":[0.8]}'),
        Response(body=b'{"probabilities":[]}'),
    ],
)
def test_status_body_and_probability_validation(monkeypatch, response):
    calls = wire(monkeypatch, response)
    with pytest.raises(EndpointError) as raised:
        client(headers={"Authorization": "Bearer test-secret"}).predict_proba([{"x": 1}])
    assert "test-secret" not in str(raised.value) and "private secret" not in str(raised.value)
    assert calls[0]["aborted"]


def test_payload_schema_batch_body_and_headers_are_bounded(monkeypatch):
    calls = wire(monkeypatch)
    for rows in [
        [],
        [{}],
        [{"x": float("inf")}],
        [{"x": {}}],
        [{"x": 1}, {"y": 1}],
        [{"x": 1}] * 1001,
    ]:
        with pytest.raises(ValueError):
            client().predict_proba(rows)
    with pytest.raises(ValueError):
        client().predict_proba([{str(i): "x" * 10000 for i in range(200)}])
    for headers in [
        {"Host": "private"},
        {"Authorization": "secret\r\nInjected: yes"},
        {"Content-Length": "0"},
    ]:
        with pytest.raises(ValueError):
            client(headers=headers)
    for timeout in [0, 11, float("nan")]:
        with pytest.raises(ValueError):
            client(timeout=timeout)
    assert not calls


def test_oversized_repeated_payload_is_rejected_before_full_serialization(monkeypatch):
    calls = wire(monkeypatch)
    # This small shared Python structure would serialize to about2GB. The client
    # must stop its encoder at the1MiB boundary rather than allocate that body.
    row = {str(i): "x" * 10000 for i in range(200)}
    with pytest.raises(ValueError):
        client().predict_proba([row] * 1000)
    assert not calls


def test_transport_failure_suppresses_secret_exception_details(monkeypatch):
    wire(monkeypatch)

    def fail(*args, **kwargs):
        raise OSError("Authorization: private-test-credential")

    monkeypatch.setattr(endpoints._PinnedHTTPSConnection, "request", fail)
    with pytest.raises(EndpointError) as raised:
        client().predict_proba([{"x": 1}])
    assert "private-test-credential" not in str(raised.value)
    assert raised.value.__suppress_context__


def test_tcp_connect_pins_public_ip_but_tls_uses_original_hostname(monkeypatch):
    observed = {}

    class Transport:
        def settimeout(self, value):
            observed["timeout"] = value

        def close(self):
            pass

    transport = Transport()

    class Context:
        # Python 3.11's HTTPSConnection inspects these SSLContext attributes.
        verify_mode = endpoints.ssl.CERT_REQUIRED
        check_hostname = True

        def set_alpn_protocols(self, value):
            observed["alpn"] = value

        def wrap_socket(self, sock, server_hostname):
            observed["server_hostname"] = server_hostname
            return sock

    monkeypatch.setattr(endpoints.ssl, "create_default_context", Context)

    def create_connection(address, timeout):
        observed["address"] = address
        return transport

    monkeypatch.setattr(endpoints.socket, "create_connection", create_connection)
    connection = endpoints._PinnedHTTPSConnection("models.example", "8.8.8.8", time.monotonic() + 5)
    connection.connect()
    assert observed["address"] == ("8.8.8.8", 443)
    assert observed["server_hostname"] == "models.example"
    assert observed["alpn"] == ["http/1.1"]


def test_absolute_deadline_aborts_a_slow_response(monkeypatch):
    event = threading.Event()
    calls = wire(monkeypatch)

    class SlowResponse(Response):
        def read(self, n):
            event.wait(1)
            return b""

    monkeypatch.setattr(
        endpoints._PinnedHTTPSConnection, "getresponse", lambda self: SlowResponse()
    )

    def abort(self):
        event.set()

    monkeypatch.setattr(endpoints._PinnedHTTPSConnection, "abort", abort)
    before = time.monotonic()
    with pytest.raises(EndpointError):
        client(timeout=0.03).predict_proba([{"x": 1}])
    assert time.monotonic() - before < 0.5 and calls


def test_dns_deadline_does_not_wait_for_the_blocked_resolver(monkeypatch):
    event = threading.Event()

    def blocked(*args, **kwargs):
        event.wait(1)
        return []

    monkeypatch.setattr(endpoints.socket, "getaddrinfo", blocked)
    before = time.monotonic()
    try:
        with pytest.raises(EndpointError, match="timed out"):
            client(timeout=0.02).predict_proba([{"x": 1}])
        assert time.monotonic() - before < 0.5
    finally:
        event.set()
