"""Operator-defined HTTPS aliases; browsers cannot submit URLs or credentials."""

import json
import os
import re
from dataclasses import dataclass, field

from .endpoints import HTTPSPredictor


@dataclass(frozen=True)
class ConfiguredEndpoint:
    alias: str
    features: tuple[str, ...]
    predictor: HTTPSPredictor = field(repr=False)


def configured_endpoints(raw: str | None = None) -> dict[str, ConfiguredEndpoint]:
    """Read reviewed operator configuration; private header values stay in memory.

    Headers reference only explicitly named MODELWITNESS_ENDPOINT_* environment
    variables. The configuration is not writable through the web API.
    """
    raw = os.getenv('MODELWITNESS_ENDPOINTS', '{}') if raw is None else raw
    if len(raw.encode()) > 64*1024:
        raise ValueError('Endpoint configuration exceeds 64 KiB')
    try:
        records = json.loads(raw)
        if not isinstance(records, dict) or len(records) > 16:
            raise ValueError
        output = {}
        for alias, record in records.items():
            if (not re.fullmatch(r'[a-z][a-z0-9_-]{0,39}', alias) or not isinstance(record, dict)
                    or set(record)-{'url', 'allowed_hosts', 'features', 'headers_from_env', 'timeout'}):
                raise ValueError
            features = tuple(record['features'])
            if not features or len(set(features)) != len(features):
                raise ValueError
            private = {}
            for header, variable in record.get('headers_from_env', {}).items():
                if not isinstance(variable, str) or not re.fullmatch(r'MODELWITNESS_ENDPOINT_[A-Z0-9_]+', variable):
                    raise ValueError
                private[header] = os.environ[variable]
            predictor = HTTPSPredictor(record['url'], allowed_hosts=record['allowed_hosts'],
                feature_names=features, headers=private, timeout=record.get('timeout', 5.))
            output[alias] = ConfiguredEndpoint(alias, features, predictor)
        return output
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError('Invalid reviewed endpoint configuration; check operator settings') from None
