import time

from fastapi.testclient import TestClient

from modelwitness.api import create_app

KEY = 'test-api-key-with-at-least-24-chars'


def test_auth_upload_validation_and_reports(tmp_path):
    with TestClient(create_app(tmp_path, KEY)) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/api/datasets').status_code == 401
        headers = {'x-api-key':KEY}
        assert client.post('/api/datasets?filename=payload.pkl',content=b'bad',headers=headers).status_code == 415
        assert client.post('/api/datasets',content=b'x,y\n1,0',headers=headers).status_code == 422
        assert client.post('/api/datasets',content=b'x,x\n1,0',headers=headers).status_code == 422
        assert client.get('/api/audits/not-found',headers=headers).status_code == 404
        csv = 'x,z,target\n' + '\n'.join(f'{i},{i%7},{i%2}' for i in range(80))
        response = client.post('/api/datasets?filename=../../demo.csv',content=csv.encode(),headers=headers)
        assert response.status_code == 201, response.text
        identifier = response.json()['id']
        assert (tmp_path / f'{identifier}.csv').exists()
        assert len(client.get('/api/datasets',headers=headers).json()) == 1
        assert client.post('/api/audits',json={'dataset_id':identifier,'target':'absent'},headers=headers).status_code == 422


def test_real_background_audit(tmp_path):
    import pandas as pd
    from sklearn.datasets import make_classification
    X,y = make_classification(n_samples=100,n_features=4,random_state=42)
    frame = pd.DataFrame(X,columns=list('abcd')).assign(target=y)
    headers = {'x-api-key':KEY}
    with TestClient(create_app(tmp_path, KEY, worker_timeout=90)) as client:
        identifier = client.post('/api/datasets',content=frame.to_csv(index=False).encode(),headers=headers).json()['id']
        response = client.post('/api/audits',json={'dataset_id':identifier,'target':'target'},headers=headers)
        assert response.status_code == 202, response.text
        job_id = response.json()['id']
        deadline = time.monotonic()+95
        while time.monotonic() < deadline:
            job = client.get('/api/audits/'+job_id,headers=headers).json()
            if job['status'] != 'running':
                break
            time.sleep(.2)
        assert job['status'] == 'completed', job
        assert 'verification' in job['result']
        assert 'stress_test' in job['result']
        assert 'monitoring' in job['result']
        report = client.get(f'/api/audits/{job_id}/report',headers=headers)
        assert report.status_code == 200
        assert report.json()['verification']['verified_reasons'] == []
