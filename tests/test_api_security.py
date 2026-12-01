import logging
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.datasets import make_classification

from modelwitness import ModelAuditor
from modelwitness.api import create_app
from modelwitness.security import RedactFilter
from modelwitness.storage import Registry

KEY = 'test-api-key-with-at-least-24-chars'
ADMIN = {'x-api-key': KEY}
PASSWORD = 'test-only-password-123456'


def data(seed=42):
    X, y = make_classification(n_samples=100, n_features=4, random_state=seed)
    return pd.DataFrame(X, columns=list('abcd')).assign(target=y)


def token_for(client, username, role='auditor'):
    response = client.post('/api/users', headers=ADMIN,
        json={'username': username, 'password': PASSWORD, 'role': role})
    assert response.status_code == 201, response.text
    login = client.post('/api/auth/login', json={'username': username, 'password': PASSWORD})
    assert login.status_code == 200
    csrf = {'x-csrf-token': login.json()['csrf_token']}
    token = client.post('/api/auth/tokens', headers=csrf, json={'name': 'test runner'})
    assert token.status_code == 201, token.text
    return {'x-api-key': token.json()['token']}, csrf


def wait_job(client, identifier, headers=ADMIN, timeout=90):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        response = client.get(f'/api/audits/{identifier}', headers=headers)
        assert response.status_code == 200, response.text
        result = response.json()
        if result['status'] not in {'queued', 'running'}:
            return result
        time.sleep(.15)
    raise AssertionError('Real job did not finish within its test deadline')


def test_session_csrf_roles_owner_tokens_and_logout(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        assert client.post('/api/auth/login', content=b'X'*(256*1024+1)).status_code == 413
        alice, csrf = token_for(client, 'alice')
        assert client.post('/api/datasets', content=data().to_csv(index=False).encode()).status_code == 403
        dataset = client.post('/api/datasets', headers=csrf, content=data().to_csv(index=False).encode())
        assert dataset.status_code == 201, dataset.text
        identifier = dataset.json()['id']
        assert client.get(f'/api/datasets/{identifier}', headers=alice).json()['preview']
        bob, _ = token_for(client, 'bob')
        assert client.get(f'/api/datasets/{identifier}', headers=bob).status_code == 404
        assert client.get('/api/datasets', headers=bob).json() == []
        assert client.get('/api/users', headers=bob).status_code == 403
        viewer, viewer_csrf = token_for(client, 'viewer', role='viewer')
        assert client.post('/api/datasets', headers=viewer, content=b'bad').status_code == 403
        assert client.post('/api/auth/logout', headers=viewer_csrf).status_code == 204
        assert client.get('/api/auth/me').status_code == 401
        listed = client.get('/api/auth/tokens', headers=alice).json()
        assert len(listed) == 1 and 'token' not in listed[0]
        assert client.delete(f'/api/auth/tokens/{listed[0]["id"]}', headers=alice).status_code == 204
        assert client.get('/api/auth/me', headers=alice).status_code == 401
        assert client.post('/api/auth/login', headers={'origin': 'https://attacker.invalid'},
                           json={'username': 'bob', 'password': PASSWORD}).status_code == 403


def test_cancel_does_not_become_completed_and_dataset_purge(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        job = client.post('/api/audits', headers=ADMIN,
            json={'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic']}).json()['id']
        assert client.delete(f'/api/datasets/{identifier}', headers=ADMIN).status_code == 409
        assert client.delete(f'/api/audits/{job}', headers=ADMIN).status_code == 204
        assert wait_job(client, job)['status'] == 'cancelled'
        time.sleep(.3)
        assert client.get(f'/api/audits/{job}', headers=ADMIN).json()['status'] == 'cancelled'
        assert client.delete(f'/api/datasets/{identifier}', headers=ADMIN).status_code == 204
        assert not (tmp_path / f'{identifier}.csv').exists()
        assert client.get(f'/api/audits/{job}', headers=ADMIN).status_code == 404


def test_shutdown_recovery_runs_real_job_and_registers_models(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        job = client.post('/api/audits', headers=ADMIN,
            json={'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic'],
                  'n_reference': 2, 'n_perturbations': 2}).json()['id']
    with TestClient(create_app(tmp_path, KEY)) as client:
        result = wait_job(client, job)
        assert result['status'] == 'completed', result
        assert result['result']['cohort_verifications']
        assert result['result']['counterfactual']
        models = client.get('/api/models', headers=ADMIN).json()
        assert len(models) == 1 and models[0]['name'] == 'logistic'
        assert client.get(f'/api/models/{models[0]["id"]}/download', headers=ADMIN).status_code == 200


def test_reviewed_model_import_and_isolated_prediction(tmp_path):
    frame = data()
    auditor = ModelAuditor(model_families=['logistic']).fit(frame.drop(columns=['target']), frame.target)
    exported = auditor.save_model(tmp_path / 'reviewed.onnx')
    with TestClient(create_app(tmp_path / 'state', KEY)) as client:
        files = {'file': ('reviewed.onnx', (tmp_path / 'reviewed.onnx').read_bytes(), 'application/octet-stream')}
        assert client.post('/api/models', headers=ADMIN, files=files).status_code == 422
        assert client.post('/api/models', headers=ADMIN, files=files,
                           data={'trusted_sha256': '0'*64}).status_code == 422
        response = client.post('/api/models', headers=ADMIN, files=files,
                               data={'trusted_sha256': exported['sha256']})
        assert response.status_code == 201, response.text
        identifier = response.json()['id']
        prediction = client.post(f'/api/models/{identifier}/predict', headers=ADMIN,
            json={'rows': auditor.X_test_.head(2).to_dict(orient='records')})
        assert prediction.status_code == 200, prediction.text
        np.testing.assert_allclose(prediction.json()['probabilities'],
            auditor.deployed_model_.predict_proba(auditor.X_test_.head(2)), atol=2e-5)
        assert client.delete(f'/api/models/{identifier}', headers=ADMIN).status_code == 204
        assert client.get(f'/api/models/{identifier}', headers=ADMIN).status_code == 404


def test_real_monitoring_job_records_owned_history(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        reference = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        changed = data(seed=43)
        changed['a'] += 5
        current = client.post('/api/datasets', headers=ADMIN,
            content=changed.to_csv(index=False).encode()).json()['id']
        response = client.post('/api/monitoring', headers=ADMIN,
            json={'reference_id': reference, 'current_id': current, 'target': 'target', 'window_size': 10})
        assert response.status_code == 202, response.text
        result = wait_job(client, response.json()['id'])
        assert result['status'] == 'completed', result
        assert result['result']['monitoring']['diagnostics']
        history = client.get('/api/monitoring', headers=ADMIN).json()
        assert len(history) == 1 and history[0]['reference_id'] == reference
        assert client.delete(f'/api/datasets/{current}', headers=ADMIN).status_code == 204
        assert client.get('/api/monitoring', headers=ADMIN).json() == []
        assert client.delete(f'/api/datasets/{reference}', headers=ADMIN).status_code == 204


def test_bounded_queue_and_actual_worker_deadline(tmp_path):
    with TestClient(create_app(tmp_path / 'queue', KEY)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        jobs = []
        for _ in range(5):
            response = client.post('/api/audits', headers=ADMIN,
                json={'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic'],
                      'n_reference': 2, 'n_perturbations': 2})
            assert response.status_code == 202, response.text
            jobs.append(response.json()['id'])
        assert client.post('/api/audits', headers=ADMIN,
            json={'dataset_id': identifier, 'target': 'target'}).status_code == 429
        for identifier in jobs:
            assert client.delete(f'/api/audits/{identifier}', headers=ADMIN).status_code == 204
    with TestClient(create_app(tmp_path / 'deadline', KEY, worker_timeout=1)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        response = client.post('/api/audits', headers=ADMIN,
            json={'dataset_id': identifier, 'target': 'target', 'independent_draws': 200})
        result = wait_job(client, response.json()['id'], timeout=10)
        assert result['status'] == 'failed'
        assert result['result']['error'] == 'ExecutionDeadlineExceeded'


def test_state_directory_has_one_service_owner(tmp_path):
    registry = Registry(tmp_path)
    with registry.lease(), pytest.raises(RuntimeError, match='already belongs'), Registry(tmp_path).lease():
        raise AssertionError('Second service acquired the same state directory')
    with Registry(tmp_path).lease():
        pass


def test_jobs_and_trained_model_artifacts_keep_their_owner(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        owner, _ = token_for(client, 'owner')
        other, _ = token_for(client, 'other')
        identifier = client.post('/api/datasets', headers=owner,
            content=data().to_csv(index=False).encode()).json()['id']
        response = client.post('/api/audits', headers=owner,
            json={'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic'],
                  'n_reference': 2, 'n_perturbations': 2})
        job_id = response.json()['id']
        assert client.get(f'/api/audits/{job_id}', headers=other).status_code == 404
        assert client.delete(f'/api/audits/{job_id}', headers=other).status_code == 404
        assert wait_job(client, job_id, owner)['status'] == 'completed'
        before = client.get(f'/api/audits/{job_id}', headers=owner).json()['result']
        reviews = client.get('/api/reviews', headers=owner).json()
        assert len(reviews) == 1 and reviews[0]['status'] == 'pending'
        assert client.get('/api/reviews', headers=other).json() == []
        assert client.post(f'/api/reviews/{job_id}', headers=other,
                           json={'status': 'reviewed', 'note': 'unauthorized'}).status_code == 404
        viewer, _ = token_for(client, 'review-viewer', role='viewer')
        assert client.post(f'/api/reviews/{job_id}', headers=viewer,
                           json={'status': 'reviewed'}).status_code == 403
        review = client.post(f'/api/reviews/{job_id}', headers=owner,
                             json={'status': 'reviewed', 'note': 'Operational evidence inspected; statistics unchanged'})
        assert review.status_code == 200 and review.json()['status'] == 'reviewed'
        assert client.get(f'/api/audits/{job_id}', headers=owner).json()['result'] == before
        models = client.get('/api/models', headers=owner).json()
        assert len(models) == 1
        model_id = models[0]['id']
        assert client.get('/api/models', headers=other).json() == []
        assert client.get(f'/api/models/{model_id}', headers=other).status_code == 404
        assert client.get(f'/api/models/{model_id}/download', headers=other).status_code == 404
        assert client.post(f'/api/models/{model_id}/predict', headers=other,
                           json={'rows': [{'a': 0., 'b': 0., 'c': 0., 'd': 0.}]}).status_code == 404
        assert client.delete(f'/api/datasets/{identifier}', headers=owner).status_code == 204
        assert client.get('/api/models', headers=owner).json() == []


def test_configured_independent_sampling_job_keeps_evidence_and_abstains(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        response = client.post('/api/audits', headers=ADMIN,
            json={'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic'],
                  'operation': 'explain', 'confidence_level': .9, 'top_k': 1,
                  'hyperparameters': {'logistic': {'C': .5}}, 'group_features': ['a', 'b'],
                  'preprocessing': {'numeric_imputation': 'mean', 'scale_numeric': False},
                  'n_reference': 2, 'n_perturbations': 2, 'independent_draws': 2})
        result = wait_job(client, response.json()['id'])
        assert result['status'] == 'completed', result
        evidence = result['result']['verification']
        assert evidence['inference'] == 'iid'
        assert evidence['sampling_complete']
        assert evidence['sequential_design']['predeclared_stages'] == [2]
        assert evidence['config']['top_k'] == 1
        assert len(evidence['sampling']['records']) == 2
        assert evidence['verified_reasons'] == []
        assert evidence['status'] == 'insufficient_evidence'
        parameters = result['result']['provenance']['model_versions'][0]['parameters']
        import json
        assert json.loads(parameters)['model__C'] == .5
        assert evidence['sampling']['proposal']['base_hyperparameters']['logistic']['C'] == .5
        assert not result['result']['provenance']['preprocessing']['scale_numeric']
        assert not evidence['sampling']['proposal']['preprocessing']['scale_numeric']
        assert result['result']['fairness']['groups']


def test_api_hyperparameters_refuse_resource_overrides_and_out_of_range(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        identifier = client.post('/api/datasets', headers=ADMIN,
            content=data().to_csv(index=False).encode()).json()['id']
        base = {'dataset_id': identifier, 'target': 'target', 'model_families': ['logistic']}
        for parameters in [{'logistic': {'n_jobs': 100}}, {'logistic': {'C': 2000}},
                           {'random_forest': {'n_estimators': 1000000}}, {'logistic': {'C': True}}]:
            assert client.post('/api/audits', headers=ADMIN,
                json={**base, 'hyperparameters': parameters}).status_code == 422


def test_running_service_installs_redaction_filters_once(tmp_path, caplog):
    for _ in range(2):
        with TestClient(create_app(tmp_path, KEY)):
            for name in ('uvicorn.error', 'uvicorn.access', 'modelwitness'):
                assert sum(isinstance(item, RedactFilter) for item in logging.getLogger(name).filters) == 1
    with caplog.at_level(logging.INFO, logger='modelwitness'):
        logging.getLogger('modelwitness').info('password=testfixture alice@example.invalid')
    assert 'testfixture' not in caplog.text and 'alice@example.invalid' not in caplog.text
