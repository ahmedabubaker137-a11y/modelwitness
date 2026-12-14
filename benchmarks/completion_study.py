"""Execute the 0.3 gap-closure studies; never regenerate old benchmark outcomes."""

import ctypes
import hashlib
import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from modelwitness import InterventionPlan, ModelAuditor, __version__
from modelwitness.cache import prediction_cache
from modelwitness.consensus import finite_consensus
from modelwitness.reporting import assemble_audit_report, write_report


def controlled_shortcut_study():
    from modelwitness.failures import failure_audit
    rng = np.random.default_rng(46773)
    train = rng.normal(size=(800, 4))
    evaluate = rng.normal(size=(300, 4))
    train_y = (rng.random(800) < expit(1.2*train[:, 0])).astype(int)
    eval_y = (rng.random(300) < expit(1.2*evaluate[:, 0])).astype(int)
    # The proxy is deliberately label-dependent during generation, then reverses.
    # It is a controlled shortcut challenge, not an admissible real-data feature.
    train[:, 1] = np.where(rng.random(800) < .95, train_y, 1-train_y)
    evaluate[:, 1] = np.where(rng.random(300) < .95, 1-eval_y, eval_y)
    columns = ['stable_signal', 'synthetic_label_proxy', 'noise', 'context']
    X, current = pd.DataFrame(train, columns=columns), pd.DataFrame(evaluate, columns=columns)
    auditor = ModelAuditor(model_families=['logistic', 'extra_trees'], n_reference=4,
        n_perturbations=4, random_state=92).fit(X, train_y)
    findings = failure_audit(auditor.deployed_model_.predict_proba, current, y=eval_y,
        reference=auditor.X_train_, reference_labels=auditor.y_train_, seed=46773, repeats=199)
    return {'seed':46773, 'training_rows':800, 'independent_evaluation_rows':300,
        'generation':'P(proxy=y)=.95 in training; P(proxy=1-y)=.95 in evaluation; stable signal law unchanged',
        'training_holdout_performance':auditor.evaluate(), 'reversed_proxy_performance':auditor.evaluate(current, eval_y),
        'findings':findings, 'proxy_reversal_detected':any(record['kind']=='association_reversal_probe' and
            'synthetic_label_proxy' in record.get('affected_features', []) for record in findings['findings']),
        'scope':'Known synthetic proxy reversal; detection is operational evidence, not proof of universal causal shortcut detection'}


def peak_memory_bytes():
    if sys.platform != 'win32':
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == 'darwin' else value*1024)
    from ctypes import wintypes
    class Memory(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak_working_set', 'working_set', 'peak_paged',
            'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    record = Memory()
    record.cb = ctypes.sizeof(record)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(record), record.cb):
        raise OSError(ctypes.get_last_error(), 'Process memory measurement failed')
    return int(record.peak_working_set)


def consensus_on_recorded_public_audits():
    path = Path('benchmarks/extended_results.json')
    payload = path.read_bytes().replace(b'\r\n', b'\n')
    original = json.loads(payload)
    rows = []
    for dataset, data in original['datasets'].items():
        for repeat, run in enumerate(data['runs']):
            for query, entry in enumerate(run['audits']):
                audit = entry['verification']
                result = finite_consensus(audit['all_attributions'], [f['feature'] for f in audit['features']],
                    reference_id=hashlib.sha256(json.dumps({'dataset':audit['dataset_sha256'],
                        'reference_indices':run['reference_indices']}, sort_keys=True).encode()).hexdigest())
                rows.append({'dataset':dataset, 'repeat':repeat, 'query':query,
                    'original_experiment_id':audit['experiment_id'],
                    'comparison_scope':'Full recorded attribution matrix; direct ERE comparison only if eligibility/agreement include every model',
                    'comparable_to_ere_model_mask':len(audit['all_attributions']) == audit['eligible_agreeing_models'],
                    'eligible_agreeing_models':audit['eligible_agreeing_models'],
                    'ere_empirical_reasons':audit['empirically_supported_reasons'], 'consensus':result})
    return {'input':'benchmarks/extended_results.json', 'input_sha256':hashlib.sha256(payload).hexdigest(),
            'original_recorded_at':original['timestamp_utc'], 'audits':rows, 'count':len(rows),
            'same_mask_cases':sum(row['comparable_to_ere_model_mask'] for row in rows),
            'comparison_scope':'Full recorded matrices; direct ERE comparison only when all models are eligible and decision agreeing. No superiority claim.'}


def run():
    rng = np.random.default_rng(30571)
    raw = rng.normal(size=(1400, 4))
    y = (rng.random(1400) < expit(1.4*raw[:, 0]-.8*raw[:, 1])).astype(int)
    X = pd.DataFrame(raw, columns=['signal_a', 'signal_b', 'noise', 'context'])
    protected = rng.integers(0, 2, size=(1400, 2))
    auditor = ModelAuditor(model_families=['logistic', 'extra_trees'], random_state=81,
        n_reference=4, n_perturbations=4, top_k=2,
        hyperparameters={'extra_trees':{'n_estimators':30}}).fit(X.iloc[:1000], y[:1000])
    evaluation, truth = X.iloc[1000:].reset_index(drop=True), y[1000:]
    groups = [tuple(map(int, row)) for row in protected[1000:]]
    group_report = assemble_audit_report(auditor, evaluation, truth, groups,
        max_verifications=100)
    demonstration = assemble_audit_report(auditor, evaluation.head(12), truth[:12], groups[:12], max_verifications=6)
    write_report(demonstration, 'benchmarks/completion-audit.json')
    write_report(demonstration, 'benchmarks/completion-audit.html')
    write_report(demonstration, 'benchmarks/completion-audit.pdf')
    intervention = auditor.intervention_test(evaluation, truth,
        plan=InterventionPlan(repeats=2, max_cases=6, verification_cases=3, seed=3791))
    query = evaluation.head(12)
    timings = []
    for repeat in range(3):
        for enabled in ((False, True) if repeat % 2 == 0 else (True, False)):
            tracemalloc.start()
            clock = time.perf_counter()
            if enabled:
                with prediction_cache(auditor, maximum_bytes=8*1024**2) as cache:
                    values = [auditor._attributions(auditor.deployed_model_, query) for _ in range(5)]
                    cache_stats = {'hits':cache.hits, 'misses':cache.misses, 'tracked_bytes':cache.stored_bytes}
            else:
                values = [auditor._attributions(auditor.deployed_model_, query) for _ in range(5)]
                cache_stats = None
            seconds = time.perf_counter()-clock
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert all(np.array_equal(values[0], value) for value in values)
            timings.append({'repeat':repeat, 'cached':enabled, 'wall_seconds':seconds,
                'python_traced_peak_bytes':peak, 'process_cumulative_peak_bytes':peak_memory_bytes(),
                'output_sha256':hashlib.sha256(values[0].tobytes()).hexdigest(), 'cache':cache_stats})
    assert len({row['output_sha256'] for row in timings}) == 1
    return {'recorded_at':datetime.now(UTC).isoformat(), 'source_package_version':__version__,
        'seed':30571, 'hardware':{'os':platform.system(), 'release':platform.release(),
            'machine':platform.machine(), 'processor':platform.processor(), 'logical_cpus':os.cpu_count()},
        'packages':{name:version(name) for name in ('modelwitness', 'numpy', 'scipy', 'pandas', 'scikit-learn')},
        'independent_evaluation':{'training_rows':1000, 'evaluation_rows':400, 'audited_rows':100,
            'design':'Independent synthetic Bernoulli outcomes; fixed logistic signal coefficients 1.4,-.8; two independent binary group labels',
            'ground_truth_scope':'Known generating probability, not a universal reference for explanation correctness',
            'group_evidence':group_report['group_explanation_reliability'],
            'fairness':group_report['fairness'], 'verification_coverage':group_report['verification_coverage']},
        'intervention_experiment':intervention, 'cache_measurements':timings,
        'memory_scope':'Process cumulative peak includes imports and previous stages; traced peaks omit native allocations. Repeated-query cache workload does not establish general scalability.',
        'public_consensus_baseline':consensus_on_recorded_public_audits(),
        'controlled_shortcut':controlled_shortcut_study()}


if __name__ == '__main__':
    output = Path('benchmarks/completion_results.json')
    result = run()
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({'output':str(output), 'public_consensus_cases':result['public_consensus_baseline']['count'],
        'interventions':list(result['intervention_experiment']['interventions']),
        'group_counts':[row['n_audited'] for row in result['independent_evaluation']['group_evidence']],
        'cached_seconds':[r['wall_seconds'] for r in result['cache_measurements'] if r['cached']],
        'uncached_seconds':[r['wall_seconds'] for r in result['cache_measurements'] if not r['cached']]}))
