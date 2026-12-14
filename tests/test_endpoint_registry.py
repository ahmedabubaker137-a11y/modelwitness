import json

import pytest
from fastapi.testclient import TestClient

from modelwitness.api import create_app
from modelwitness.endpoint_registry import configured_endpoints
from modelwitness.endpoints import EndpointError, HTTPSPredictor

KEY = 'test-only-endpoint-api-key-24-characters'


def config():
    return {'reviewed':{'url':'https://inference.example.test/predict',
        'allowed_hosts':['inference.example.test'], 'features':['x'],
        'headers_from_env':{'Authorization':'MODELWITNESS_ENDPOINT_TEST_TOKEN'}}}


def test_reviewed_configuration_keeps_secrets_and_urls_out_of_representation(monkeypatch):
    monkeypatch.setenv('MODELWITNESS_ENDPOINT_TEST_TOKEN', 'Bearer test-only-secret')
    entries = configured_endpoints(json.dumps(config()))
    representation = repr(entries)
    assert 'Bearer' not in representation and 'inference.example.test' not in representation
    bad = config()
    bad['reviewed']['headers_from_env']['Authorization'] = 'MODELWITNESS_API_KEY'
    with pytest.raises(ValueError, match='Invalid reviewed endpoint'):
        configured_endpoints(json.dumps(bad))
    bad['reviewed']['url'] = 'http://127.0.0.1/predict'
    with pytest.raises(ValueError):
        configured_endpoints(json.dumps(bad))


def test_authenticated_alias_route_requires_explicit_transfer_consent_and_redacts_transport(monkeypatch, tmp_path):
    monkeypatch.setenv('MODELWITNESS_ENDPOINTS', json.dumps(config()))
    monkeypatch.setenv('MODELWITNESS_ENDPOINT_TEST_TOKEN', 'Bearer test-only-secret')
    calls = []
    def controlled_transport(self, rows):
        calls.append(rows)
        return [[.25, .75] for row in rows]
    monkeypatch.setattr(HTTPSPredictor, 'predict_proba', controlled_transport)
    headers = {'x-api-key':KEY}
    with TestClient(create_app(tmp_path, KEY)) as client:
        assert client.get('/api/endpoints').status_code == 401
        listing = client.get('/api/endpoints', headers=headers)
        assert listing.status_code == 200 and listing.json()[0]['features'] == ['x']
        assert 'secret' not in listing.text and 'example.test' not in listing.text
        for payload in ({'rows':[{'x':1}]}, {'rows':[{'x':1}], 'consent_to_transfer':False},
                        {'rows':[{'x':1}], 'consent_to_transfer':True, 'url':'https://bad.test'}):
            assert client.post('/api/endpoints/reviewed/predict', headers=headers, json=payload).status_code == 422
        assert calls == []
        response = client.post('/api/endpoints/reviewed/predict', headers=headers,
            json={'rows':[{'x':1}], 'consent_to_transfer':True})
        assert response.status_code == 200 and response.json()['probabilities'] == [[.25,.75]]
        def failing_transport(self, rows):
            raise EndpointError('sanitized transport failure')
        monkeypatch.setattr(HTTPSPredictor, 'predict_proba', failing_transport)
        failure = client.post('/api/endpoints/reviewed/predict', headers=headers,
            json={'rows':[{'x':1}], 'consent_to_transfer':True})
        assert failure.status_code == 502 and 'example.test' not in failure.text
