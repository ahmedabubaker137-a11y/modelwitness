"""Exercise a running container's real upload, worker and report routes."""

import csv
import io
import json
import os
import random
import time
import urllib.request


def main():
    base = os.environ.get('MODELWITNESS_SMOKE_URL', 'http://127.0.0.1:8000')
    key = os.environ['MODELWITNESS_API_KEY']

    def request(path, body=None, method=None, content_type='application/json'):
        headers = {'x-api-key': key, 'content-type': content_type}
        req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as response:
            payload = response.read()
            return json.loads(payload) if response.headers.get_content_type() == 'application/json' else payload

    generator = random.Random(42)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['signal', 'noise', 'target'])
    for _ in range(160):
        signal, noise = generator.gauss(0, 1), generator.gauss(0, 1)
        writer.writerow([signal, noise, int(signal + .2 * noise > 0)])
    dataset = request('/api/datasets', stream.getvalue().encode(), 'POST', 'text/csv')
    job = request('/api/audits', json.dumps({
        'dataset_id': dataset['id'], 'target': 'target', 'model_families': ['logistic'],
        'n_reference': 2, 'n_perturbations': 2,
    }).encode(), 'POST')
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
    print(json.dumps({'upload': 'passed', 'worker': 'completed', 'reports': ['json', 'html', 'pdf']}))


if __name__ == '__main__':
    main()
