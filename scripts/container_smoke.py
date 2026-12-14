"""Exercise a running container's real upload, worker and report routes."""

import csv
import io
import json
import os
import random
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


def main():
    base = os.environ.get('MODELWITNESS_SMOKE_URL', 'http://127.0.0.1:8000')
    parsed = urlsplit(base)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or (
            parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in {'localhost','127.0.0.1'})):
        raise ValueError('Use the exact authorized HTTPS service, or a local loopback test URL')
    key = os.environ['MODELWITNESS_API_KEY']
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(NoRedirect)

    def request(path, body=None, method=None, content_type='application/json'):
        headers = {'x-api-key': key, 'content-type': content_type}
        req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
        with opener.open(req, timeout=15) as response:
            payload = response.read()
            return json.loads(payload) if response.headers.get_content_type() == 'application/json' else payload

    receipt_path = os.environ.get('MODELWITNESS_SMOKE_RECEIPT')
    if '--verify-persistence' in sys.argv:
        if not receipt_path:
            raise ValueError('Persistence verification requires the prior smoke receipt')
        receipt = json.loads(Path(receipt_path).read_text())
        dataset = request('/api/datasets/'+receipt['dataset_id'])
        job = request('/api/audits/'+receipt['job_id'])
        assert dataset['sha256'] == receipt['dataset_sha256']
        assert job['status'] == 'completed'
        assert request('/api/audits/'+receipt['job_id']+'/report?format=pdf').startswith(b'%PDF')
        print(json.dumps({'restart_persistence':'passed', 'dataset':'retained', 'completed_job':'retained'}))
        return
    generator = random.Random(42)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['signal', 'noise', 'target'])
    for _ in range(160):
        signal, noise = generator.gauss(0, 1), generator.gauss(0, 1)
        writer.writerow([signal, noise, int(signal + .2 * noise > 0)])
    dataset = request('/api/datasets', stream.getvalue().encode(), 'POST', 'text/csv')
    parameters = {
        'dataset_id': dataset['id'], 'target': 'target', 'model_families': ['logistic'],
        'n_reference': 2, 'n_perturbations': 2, 'cohort_audit_cases':2,
    }
    if os.environ.get('MODELWITNESS_SMOKE_INTERVENTIONS') == 'all':
        parameters.update(operation='stress', stress_interventions=['input','retraining','hyperparameters','reference','method','temporal'],
                          intervention_repeats=1, intervention_cases=2)
    job = request('/api/audits', json.dumps(parameters).encode(), 'POST')
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline:
        status = request('/api/audits/' + job['id'])
        if status['status'] not in {'queued', 'running'}:
            break
        time.sleep(.5)
    assert status['status'] == 'completed', status.get('error', status['status'])
    result = status['result']
    assert result['cohort_verifications'] and result['stress_test'] and result['counterfactual']
    for kind in ['json', 'html', 'pdf']:
        report = request('/api/audits/' + job['id'] + '/report?format=' + kind)
        assert report
    assert request('/api/models')
    if os.environ.get('MODELWITNESS_SMOKE_INTERVENTIONS') == 'all':
        assert {'retraining','hyperparameters','reference','method','temporal'} <= set(result['stress_test']['interventions'])
    if receipt_path:
        Path(receipt_path).write_text(json.dumps({'dataset_id':dataset['id'], 'dataset_sha256':dataset['sha256'], 'job_id':job['id']}))
    print(json.dumps({'upload': 'passed', 'worker': 'completed', 'reports': ['json', 'html', 'pdf']}))


if __name__ == '__main__':
    main()
