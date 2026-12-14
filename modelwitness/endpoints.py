"""Fixed HTTPS binary-prediction adapters with pinned public-network connections.

Only trusted SDK configuration constructs these clients. No API accepts an
arbitrary inference URL. Headers are private and are excluded from representation,
serialization, error messages and audit metadata.
"""

import http.client
import ipaddress
import json
import math
import queue
import re
import socket
import ssl
import threading
import time
from collections.abc import Sequence
from urllib.parse import urlsplit


class EndpointError(RuntimeError):
    """Sanitized remote inference failure; contains no response body or credentials."""


_DNS_SLOTS = threading.BoundedSemaphore(8)
_MAX_BODY = 1024 * 1024
_FORBIDDEN_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "accept-encoding",
    "content-encoding",
    "content-type",
    "accept",
    "proxy-authorization",
    "proxy-connection",
    "expect",
    "upgrade",
    "trailer",
}


def _public_address(value):
    address = ipaddress.ip_address(value)
    if (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise EndpointError("Endpoint DNS must contain only public unicast addresses")
    if address == ipaddress.ip_address("168.63.129.16"):
        raise EndpointError("Cloud platform virtual service addresses are refused")
    # Reject transition mechanisms whose embedded routing can obscure the actual
    # destination, even if a platform classifies their outer prefix as global.
    if isinstance(address, ipaddress.IPv6Address) and (
        address.ipv4_mapped is not None
        or address.sixtofour is not None
        or address.teredo is not None
        or address in ipaddress.ip_network("64:ff9b::/96")
        or address in ipaddress.ip_network("64:ff9b:1::/48")
    ):
        raise EndpointError("IPv6 transition addresses are unsupported")
    return str(address)


def _remaining(deadline):
    value = deadline - time.monotonic()
    if value <= 0:
        raise EndpointError("Remote inference exceeded its deadline")
    return value


def _resolve(host, deadline):
    if not _DNS_SLOTS.acquire(blocking=False):
        raise EndpointError("DNS lookup capacity is exhausted")
    result: queue.Queue[tuple[bool, Sequence[tuple[int, int, int, str, tuple]] | None]] = queue.Queue(maxsize=1)

    def lookup():
        try:
            result.put((True, socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)))
        except (OSError, ValueError):
            result.put((False, None))
        finally:
            _DNS_SLOTS.release()

    # getaddrinfo has no portable timeout. A bounded number of daemon lookups can
    # outlive a timed-out call; they cannot block interpreter shutdown.
    threading.Thread(target=lookup, daemon=True, name="modelwitness-endpoint-dns").start()
    try:
        ok, records = result.get(timeout=_remaining(deadline))
    except queue.Empty:
        raise EndpointError("Endpoint DNS resolution timed out") from None
    if not ok or not records:
        raise EndpointError("Endpoint DNS resolution failed")
    addresses = []
    for family, kind, protocol, canonical, sockaddr in records:
        if family not in (socket.AF_INET, socket.AF_INET6) or kind != socket.SOCK_STREAM:
            raise EndpointError("Unsupported endpoint DNS address family")
        try:
            address = _public_address(sockaddr[0])
        except ValueError:
            raise EndpointError("Endpoint DNS returned an invalid address") from None
        if address not in addresses:
            addresses.append(address)
    return addresses[0]


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, address, deadline):
        context = ssl.create_default_context()
        # SSLContext accepts None here; some standard-library stubs only declare str.
        setattr(context, "keylog_filename", None)  # noqa: B010
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.set_alpn_protocols(["http/1.1"])
        super().__init__(host, 443, timeout=_remaining(deadline), context=context)
        self._tls_context = context
        self._address, self._deadline = address, deadline
        self._transport = None
        self.set_debuglevel(0)

    def connect(self):
        # Numeric IP only: there is no second hostname lookup after validation.
        transport = socket.create_connection(
            (self._address, 443), timeout=_remaining(self._deadline)
        )
        self._transport = transport
        try:
            transport.settimeout(_remaining(self._deadline))
            self.sock = self._tls_context.wrap_socket(transport, server_hostname=self.host)
            self._transport = self.sock
            self.sock.settimeout(_remaining(self._deadline))
        except Exception:
            transport.close()
            raise

    def abort(self):
        transport = self._transport
        if transport is not None:
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.close()


class HTTPSPredictor:
    """Predict via one allowlisted HTTPS URL using the fixed JSON wire contract.

    Request: {"rows": [{"feature": value, ...}, ...]}.
    Response: {"probabilities": [[P(class=0), P(class=1)], ...]}.
    The endpoint owner must implement that contract and authorize data transfer.
    `predict_proba` returns an ordinary numeric list of pairs; no ML dependency is
    required here. Trusted SDK callers may convert it to a NumPy array.
    """

    __slots__ = ("_feature_names", "_headers", "_host", "_path", "_timeout")

    def __init__(self, url, *, allowed_hosts, feature_names=None, headers=None, timeout=5.0):
        if not isinstance(url, str):
            raise TypeError("Endpoint URL must be a string")
        try:
            parsed = urlsplit(url)
            host = parsed.hostname or ""
            ascii_host = host.encode("idna").decode("ascii").lower()
            port = parsed.port
        except (ValueError, UnicodeError, TypeError):
            raise ValueError("Invalid endpoint URL") from None
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or port not in (None, 443)
            or parsed.query
            or parsed.fragment
            or not ascii_host
            or host.endswith(".")
            or any(c.isspace() for c in url)
            or "\\" in url
            or len(url) > 2048
        ):
            raise ValueError("Endpoint requires HTTPS port443, no userinfo/query/fragment")
        if isinstance(allowed_hosts, str):
            raise TypeError("allowed_hosts must be an explicit collection of exact hostnames")
        try:
            allowed = {value.encode("idna").decode("ascii").lower() for value in allowed_hosts}
        except (TypeError, AttributeError, UnicodeError):
            raise ValueError("Invalid endpoint host allowlist") from None
        if ascii_host not in allowed or "*" in ascii_host:
            raise ValueError("Endpoint hostname is not explicitly allowlisted")
        # DNS names are required. IP literals bypass organizational hostname
        # controls and are not accepted even when they happen to be public.
        try:
            ipaddress.ip_address(ascii_host)
        except ValueError:
            pass
        else:
            raise ValueError("Endpoint must use an allowlisted DNS hostname")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (float, int))
            or not math.isfinite(timeout)
            or not 0 < timeout <= 10
        ):
            raise ValueError("Endpoint timeout must be in (0,10] seconds")
        if isinstance(feature_names, str):
            raise TypeError("feature_names must be a collection, not a single string")
        names = None if feature_names is None else tuple(feature_names)
        if names is not None and (
            not names
            or len(names) > 200
            or len(set(names)) != len(names)
            or any(not isinstance(n, str) or not n or len(n) > 200 for n in names)
        ):
            raise ValueError("Feature names must be unique nonempty strings (maximum200)")
        private = {}
        for key, value in (headers or {}).items():
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", key)
                or key.lower() in _FORBIDDEN_HEADERS
                or not isinstance(value, str)
                or any(ord(c) < 32 or ord(c) > 126 for c in value)
                or len(value) > 8192
            ):
                raise ValueError("Invalid or reserved endpoint request header")
            private[key] = value
        if len(private) > 20:
            raise ValueError("At most20 custom request headers are supported")
        self._host, self._path = ascii_host, parsed.path or "/"
        self._headers, self._timeout, self._feature_names = private, float(timeout), names

    def __repr__(self):
        return "<HTTPSPredictor fixed HTTPS endpoint; credentials redacted>"

    def __getstate__(self):
        raise TypeError("Endpoint clients cannot be serialized; configure credentials at runtime")

    def predict_proba(self, rows):
        # DataFrame support is duck-typed; this module imports no pandas/NumPy.
        if hasattr(rows, "to_dict"):
            rows = rows.to_dict(orient="records")
        elif hasattr(rows, "tolist"):
            rows = rows.tolist()
        if isinstance(rows, list) and rows and isinstance(rows[0], (list, tuple)):
            if self._feature_names is None or any(
                not isinstance(row, (list, tuple)) or len(row) != len(self._feature_names)
                for row in rows
            ):
                raise ValueError("Numeric matrices require configured matching feature_names")
            rows = [dict(zip(self._feature_names, row, strict=True)) for row in rows]
        if not isinstance(rows, list) or not 1 <= len(rows) <= 1000:
            raise ValueError("Endpoint batch must contain1..1000 raw-feature dictionaries")
        expected = set(self._feature_names) if self._feature_names else None
        for row in rows:
            if not isinstance(row, dict) or not 1 <= len(row) <= 200:
                raise ValueError("Each endpoint row needs1..200 named raw features")
            if expected is None:
                expected = set(row)
            if set(row) != expected or any(
                not isinstance(key, str) or not key or len(key) > 200 for key in row
            ):
                raise ValueError("Endpoint rows must match the fixed feature schema")
            for value in row.values():
                if value is None or isinstance(value, bool):
                    continue
                if isinstance(value, str) and len(value) <= 10000:
                    continue
                if isinstance(value, (int, float)):
                    try:
                        if math.isfinite(value):
                            continue
                    except OverflowError:
                        pass
                raise ValueError("Feature values must be finite JSON scalars or null")
        try:
            encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=True, separators=(",", ":"))
            parts, total = [], 0
            for part in encoder.iterencode({"rows": rows}):
                encoded = part.encode("ascii")
                total += len(encoded)
                if total > _MAX_BODY:
                    raise ValueError("Endpoint request exceeds1MiB")
                parts.append(encoded)
            body = b"".join(parts)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("Endpoint feature payload is not bounded JSON") from None
        if len(body) > _MAX_BODY:
            raise ValueError("Endpoint request exceeds1MiB")
        deadline = time.monotonic() + self._timeout
        address = _resolve(self._host, deadline)
        connection = _PinnedHTTPSConnection(self._host, address, deadline)
        timer = threading.Timer(_remaining(deadline), connection.abort)
        timer.daemon = True
        timer.start()
        response = None
        try:
            request_headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Accept-Encoding": "identity",
                **self._headers,
            }
            connection.request("POST", self._path, body=body, headers=request_headers)
            response = connection.getresponse()
            if 300 <= response.status < 400:
                raise EndpointError("Endpoint redirects are refused")
            if response.status != 200:
                raise EndpointError("Endpoint did not return successful binary inference")
            content_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if (
                content_type != "application/json"
                or response.getheader("Content-Encoding", "identity").lower() != "identity"
            ):
                raise EndpointError("Endpoint response must be uncompressed application/json")
            length = response.getheader("Content-Length")
            if length is not None and (not length.isdecimal() or int(length) > _MAX_BODY):
                raise EndpointError("Endpoint response exceeds its bounded body policy")
            chunks, size = [], 0
            while True:
                _remaining(deadline)
                chunk = response.read(min(65536, _MAX_BODY - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > _MAX_BODY:
                    raise EndpointError("Endpoint response exceeds1MiB")
                chunks.append(chunk)
            _remaining(deadline)
            data = json.loads(
                b"".join(chunks).decode("utf-8"),
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
            )
            probabilities = data.get("probabilities") if isinstance(data, dict) else None
            if not isinstance(probabilities, list) or len(probabilities) != len(rows):
                raise EndpointError("Endpoint returned an incompatible prediction shape")
            for pair in probabilities:
                if (
                    not isinstance(pair, list)
                    or len(pair) != 2
                    or any(
                        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                        for v in pair
                    )
                    or not math.isclose(sum(pair), 1.0, rel_tol=1e-6, abs_tol=1e-8)
                ):
                    raise EndpointError("Endpoint returned invalid normalized binary probabilities")
            return [[float(v) for v in pair] for pair in probabilities]
        except EndpointError:
            raise
        except (
            OSError,
            http.client.HTTPException,
            UnicodeError,
            ValueError,
            TypeError,
            OverflowError,
            RecursionError,
        ):
            # Remote response contents, TLS details, URL paths and auth header
            # values must never enter caller-visible errors or logs.
            raise EndpointError(
                "Remote inference failed transport or response validation"
            ) from None
        finally:
            timer.cancel()
            if response is not None:
                response.close()
            connection.abort()

    def predict(self, rows):
        return [int(pair[1] >= 0.5) for pair in self.predict_proba(rows)]

    __call__ = predict_proba
