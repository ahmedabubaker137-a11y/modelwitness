"""Durable bounded process jobs; only trusted package code executes in workers."""

import json
import multiprocessing as mp
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

from .storage import now


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False), encoding='utf-8')
    # Windows briefly refuses replacement while the supervisor reads a progress
    # file. Retry that sharing violation without ever exposing a partial JSON.
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.01*(attempt+1))


def read_json_retry(path):
    """Retry transient Windows sharing locks while retaining atomic-file semantics."""
    for attempt in range(10):
        try:
            return json.loads(Path(path).read_text(encoding='utf-8'))
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.01*(attempt+1))


def _worker_limits():
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    for name in [name for name in os.environ if name in ('MODELWITNESS_API_KEY', 'MODELWITNESS_ADMIN_PASSWORD', 'MODELWITNESS_ENDPOINTS')
                 or name.startswith('MODELWITNESS_ENDPOINT_')]:
        os.environ.pop(name, None)
    from .execution_limits import apply_memory_limit
    return apply_memory_limit()


def run_job(state, identifier, operation, params):
    state = Path(state)
    directory = state / 'jobs' / identifier
    directory.mkdir(exist_ok=True)

    def progress(phase, fraction):
        atomic_json(directory / 'progress.json', {'phase': phase, 'progress': fraction})

    try:
        execution_limits = _worker_limits()
        import numpy as np
        import pandas as pd

        from .auditor import ModelAuditor
        from .engine import EREConfig
        progress('loading_data', .02)
        source = pd.read_csv(state / f'{params["dataset_id"]}.csv')
        target = params['target']
        X, y = source.drop(columns=[target]), source[target]
        config = EREConfig(confidence_level=params.get('confidence_level', .95), top_k=params.get('top_k', 3))
        auditor = ModelAuditor(config=config, random_state=params.get('seed', 42),
            performance_tolerance=params.get('performance_tolerance', .02),
            model_families=params.get('model_families'), optimize=params.get('optimize', False),
            hyperparameters=params.get('hyperparameters'),
            preprocessing=params.get('preprocessing'),
            n_perturbations=params.get('n_perturbations', 16), n_reference=params.get('n_reference', 8))
        progress('training_models', .1)
        auditor.fit(X, y)
        if operation == 'monitoring':
            from .monitoring import MonitoringHistory
            current_source = pd.read_csv(state / f'{params["current_id"]}.csv')
            current = current_source.drop(columns=[target], errors='ignore')
            count = params.get('window_size', 40)
            reference = auditor.X_test_.head(count)
            current = auditor._frame(current.head(count))
            if list(current.columns) != list(reference.columns):
                raise ValueError('Monitoring schemas differ')
            progress('monitoring_explanations', .5)
            reference_audits = auditor.verify(reference)
            current_audits = auditor.verify(current)
            if isinstance(reference_audits, dict):
                reference_audits = [reference_audits]
            if isinstance(current_audits, dict):
                current_audits = [current_audits]
            labels_current = None
            labels_reference = None
            if target in current_source and not current_source[target].isna().any():
                values = current_source[target].head(len(current)).to_numpy()
                if set(np.unique(values)) - set(auditor.classes_):
                    raise ValueError('Current labels have unknown classes')
                labels_current = (values == auditor.classes_[1]).astype(int)
                labels_reference = auditor.y_test_[:len(reference)]
            history = MonitoringHistory(state / params['history_path'])
            group_metrics = None
            if params.get('group_feature') and labels_current is not None:
                groups_current = current_source[params['group_feature']].head(len(current)).fillna('<missing>').astype(str)
                group_metrics = auditor.evaluate_fairness(current,
                    np.asarray(auditor.classes_)[labels_current], groups_current)
            window = history.record(reference, current,
                reference_probabilities=auditor.deployed_model_.predict_proba(reference)[:, 1],
                current_probabilities=auditor.deployed_model_.predict_proba(current)[:, 1],
                reference_explanations=auditor._attributions(auditor.deployed_model_, reference),
                current_explanations=auditor._attributions(auditor.deployed_model_, current),
                reference_coverage=[bool(a['empirically_supported_reasons']) for a in reference_audits],
                current_coverage=[bool(a['empirically_supported_reasons']) for a in current_audits],
                reference_labels=labels_reference, current_labels=labels_current,
                seed=params.get('seed', 42), window_id=params['current_id'],
                metadata={'reference_id': params['dataset_id'], 'current_id': params['current_id'],
                          'current_group_fairness': group_metrics,
                          'window_selection': 'first configured window_size rows; reference is a training-disjoint final holdout',
                          'stream_scope': 'Fixed owner/reference/target/seed/window size/label-availability mode; error budget is per stream, not across adaptively created streams',
                          'observational_disjointness': 'Different dataset artifacts required; case identity independence remains a caller assumption'})
            result = {'monitoring': window, 'operation': 'monitoring'}
        else:
            from .constraints import validate_dependencies
            from .reporting import assemble_audit_report
            progress('auditing_holdout', .35)
            groups = None
            group_columns = params.get('group_features') or ([params['group_feature']] if params.get('group_feature') else [])
            if group_columns:
                values = source[group_columns].iloc[auditor.split_indices_['test']].fillna('<missing>').astype(str)
                groups = values.iloc[:, 0].tolist() if len(group_columns) == 1 else list(values.itertuples(index=False, name=None))
            result = assemble_audit_report(auditor, groups=groups, max_verifications=params.get('cohort_audit_cases', 20),
                                            stress_severity=params.get('severity', .1))
            result['cohort_verifications'] = result['verification']
            sample = X.iloc[[params.get('row', 0)]]
            constraints = {'immutable': params.get('immutable', []), 'bounds': params.get('bounds')}
            dependencies = params.get('dependencies')

            def feasible(row):
                if not validate_dependencies(row, dependencies):
                    return False
                if any(row[name] not in values for name, values in (params.get('categorical') or {}).items()):
                    return False
                if any(pd.isna(row[name]) or not low <= row[name] <= high for name, (low, high) in (params.get('bounds') or {}).items()):
                    return False
                for name, action in (params.get('actions') or {}).items():
                    if action == 'increase' and (pd.isna(row[name]) or row[name] < sample[name].iloc[0]):
                        return False
                    if action == 'decrease' and (pd.isna(row[name]) or row[name] > sample[name].iloc[0]):
                        return False
                return True

            validator = feasible if any(params.get(key) for key in ('dependencies', 'categorical', 'bounds', 'actions')) else None
            progress('verifying_selected_case', .65)
            result['verification'] = auditor.verify(sample, shifted=result['drift']['shifted'],
                                                    dependency_validator=validator, **constraints)
            if params.get('independent_draws', 0):
                from .sampling import ModelProposal
                budget = params['independent_draws']
                families = tuple(params.get('model_families') or ['logistic', 'random_forest', 'extra_trees'])
                sampler = auditor.independent_sampler(ModelProposal(families=families, hyperparameter_choices=(),
                    seed=params.get('seed', 42)+709))
                stages = tuple(sorted({n for n in (min(30, budget), min(100, budget), budget) if n > 0}))
                progress('sampling_independent_models', .7)
                formal = sampler.verify_until(sample, stages=stages,
                    perturbation_draws=max(64, params.get('n_perturbations', 16)),
                    shifted=result['drift']['shifted'], dependency_validator=validator, **constraints)
                result['empirical_verification'] = result['verification']
                result['verification'] = formal
            cf_options = {**constraints, 'categorical': params.get('categorical'),
                          'dependency_validator': validator, 'actions': params.get('actions'),
                          'interpolation_steps': 5, 'min_diversity': .25}
            try:
                result['counterfactual'] = auditor.counterfactual(sample, **cf_options)
            except ValueError:
                result['counterfactual'] = {'status': 'unavailable', 'reason': 'No complete feasible counterfactual query/donors'}
            try:
                result['stress_test'] = auditor.stress_test(y=np.asarray(auditor.classes_)[auditor.y_test_],
                    severity=params.get('severity', .1), immutable=params.get('immutable', ()),
                    bounds=params.get('bounds'), categorical=params.get('categorical'), dependencies=dependencies,
                    actions=params.get('actions'))
            except ValueError:
                result['stress_test'] = {'status': 'unavailable', 'reason': 'Evaluation cohort is incompatible with supplied feasibility constraints'}
            if operation == 'stress':
                from .interventions import InterventionPlan
                progress('running_intervention_plan', .8)
                cases = params.get('intervention_cases', 8)
                result['stress_test'] = auditor.intervention_test(
                    plan=InterventionPlan(kinds=tuple(params.get('stress_interventions', ['input'])),
                        repeats=params.get('intervention_repeats', 2), max_cases=cases,
                        verification_cases=min(4, cases), seed=params.get('seed', 42)+714),
                    severity=params.get('severity', .1), immutable=params.get('immutable', ()),
                    bounds=params.get('bounds'), categorical=params.get('categorical'), dependencies=dependencies,
                    actions=params.get('actions'))
            result['configured_constraints'] = {key: params.get(key) for key in ('immutable', 'bounds', 'actions', 'categorical', 'dependencies')}
            result['monitoring'] = {'comparison': 'training reference versus held-out sample; single window', 'drift': result['drift']}
            result['row'], result['seed'], result['operation'] = params.get('row', 0), params.get('seed', 42), operation
            result['selected_case_scope'] = 'Uploaded row selected by caller; may occur in training data. Holdout evaluation and cohort coverage are reported separately.'
            result['counterfactuals'] = [{'row': params.get('row', 0), 'result': result['counterfactual']}]
            result['stress'] = result['stress_test']
            result['failures'] = result['failure_discovery']['findings']
            progress('registering_models', .9)
            exports = []
            pending_paths = []
            for record in auditor.compare_models():
                model_id = uuid4().hex
                relative = f'models/{model_id}.onnx'
                pending_paths.append(relative)
                atomic_json(directory / 'pending_exports.json', pending_paths)
                metadata = {'training': record, 'features': auditor.feature_names_, 'classes': auditor.classes_,
                            'experiment_id': auditor.experiment_id_, 'dataset_sha256': auditor.dataset_sha256_}
                try:
                    exported = auditor.save_model(state / relative, model=record['name'])
                    exports.append({'id': model_id, 'name': record['name'], 'path': relative,
                                    'sha256': exported['sha256'], 'metadata': {**metadata, 'export': exported['metadata']}})
                except (ValueError, ImportError, RuntimeError, NotImplementedError) as exc:
                    exports.append({'id': model_id, 'name': record['name'], 'path': None, 'sha256': None,
                                    'metadata': {**metadata, 'export_status': 'unavailable', 'reason': type(exc).__name__}})
            result['_model_exports'] = exports
        result['execution_limits'] = execution_limits
        progress('completed', 1.)
        atomic_json(directory / 'result.json', result)
    except Exception as exc:  # noqa: BLE001 - redact all worker-boundary failures
        atomic_json(directory / 'result.json', {'error': type(exc).__name__,
                                               'detail': f'{operation} failed; inspect input schema and operation constraints'})


def predict_worker(path, digest, rows, result_path):
    try:
        _worker_limits()
        from .model_io import load_onnx
        model = load_onnx(path, trusted_sha256=digest, backend='reference')
        atomic_json(result_path, {'probabilities': model.predict_proba(rows).tolist(),
                                  'predictions': model.predict(rows).tolist(),
                                  'classes': model.classes_, 'runtime_backend': model.metadata['runtime_backend']})
    except Exception as exc:  # noqa: BLE001 - preserve redaction at process boundary
        atomic_json(result_path, {'error': type(exc).__name__, 'detail': 'Model prediction failed'})


class JobManager:
    def __init__(self, registry, timeout=600, max_queue=4):
        if not 1 <= timeout <= 3600:
            raise ValueError('Worker timeout must be in 1..3600 seconds')
        self.registry, self.timeout, self.max_queue = registry, timeout, max_queue
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.process = None
        self.active_id = None
        self.started = 0.
        self.thread = None

    def start(self):
        self.stop.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def enqueue(self, owner, dataset_id, operation, params):
        with self.lock, self.registry.db() as db:
            count = db.execute("SELECT COUNT(*) FROM jobs WHERE status='queued'").fetchone()[0]
            if count >= self.max_queue:
                raise OverflowError('Job queue is full')
            identifier = uuid4().hex
            db.execute('INSERT INTO jobs(id,dataset_id,status,result_json,created,owner,operation,params_json,phase,progress,updated) VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (identifier, dataset_id, 'queued', None, now(), owner, operation,
                        json.dumps(params, allow_nan=False), 'queued', 0., now()))
        self.kick()
        return identifier

    def kick(self):
        with self.lock:
            if self.process is not None or self.stop.is_set():
                return
            with self.registry.db() as db:
                db.execute('BEGIN IMMEDIATE')
                job = db.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
                if job is None:
                    return
                db.execute("UPDATE jobs SET status='running',phase='starting',updated=? WHERE id=? AND status='queued'", (now(), job['id']))
            self._cleanup_pending(job['id'])
            directory = self.registry.artifact(f'jobs/{job["id"]}')
            if directory.is_dir():
                for filename in ('result.json', 'progress.json'):
                    (directory / filename).unlink(missing_ok=True)
            process = mp.get_context('spawn').Process(target=run_job,
                args=(str(self.registry.state), job['id'], job['operation'], json.loads(job['params_json'])), daemon=True)
            try:
                process.start()
            except Exception:  # noqa: BLE001 - failed launch is persisted, never silently queued forever
                with self.registry.db() as db:
                    db.execute("UPDATE jobs SET status='failed',phase='launch_failed',result_json=? WHERE id=?",
                               (json.dumps({'error': 'WorkerLaunchError'}), job['id']))
                return
            self.process, self.active_id, self.started = process, job['id'], time.monotonic()

    def _finish(self, status, result, phase):
        identifier = self.active_id
        with self.registry.db() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (identifier,)).fetchone()
            if row and row['status'] == 'running':
                exports = result.pop('_model_exports', [])
                for model in exports:
                    db.execute('INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?)',
                        (model['id'], row['owner'], row['dataset_id'], identifier, model['name'], model['sha256'],
                         model['path'], json.dumps(model['metadata'], allow_nan=False), now()))
                db.execute("UPDATE jobs SET status=?,phase=?,progress=?,result_json=?,updated=? WHERE id=? AND status='running'",
                    (status, phase, 1. if status == 'completed' else 0., json.dumps(result, allow_nan=False), now(), identifier))
                verification = result.get('verification', {})
                if status == 'completed' and isinstance(verification, dict) and verification.get('human_review_recommended'):
                    db.execute('INSERT OR IGNORE INTO reviews VALUES (?,?,?,?,?,?)',
                               (identifier, row['owner'], 'pending', '', None, now()))
        self._cleanup_pending(identifier)
        process = self.process
        if process is None:
            raise RuntimeError('Worker completion requires an active process')
        process.join(timeout=1)
        process.close()
        self.process, self.active_id = None, None

    def _cleanup_pending(self, identifier):
        tracker = self.registry.artifact(f'jobs/{identifier}/pending_exports.json')
        if not tracker.exists():
            return
        paths = read_json_retry(tracker)
        with self.registry.db() as db:
            for path in paths:
                if db.execute('SELECT 1 FROM models WHERE path=?', (path,)).fetchone() is None:
                    self.registry.remove(path)
        tracker.unlink(missing_ok=True)

    def _loop(self):
        while not self.stop.wait(.1):
            with self.lock:
                if self.process is None:
                    self.kick()
                    continue
                with self.registry.db() as db:
                    row = db.execute('SELECT status FROM jobs WHERE id=?', (self.active_id,)).fetchone()
                if not row or row['status'] == 'cancelled':
                    if self.process.is_alive():
                        self.process.terminate()
                        self.process.join(timeout=3)
                    self._finish('cancelled', {}, 'cancelled')
                    continue
                directory = self.registry.state / 'jobs' / self.active_id
                progress = directory / 'progress.json'
                if progress.exists():
                    try:
                        data = read_json_retry(progress)
                    except PermissionError:
                        # Progress is advisory. A locked progress file must never
                        # prevent checking the process deadline or its final result.
                        data = None
                    if data is not None:
                        with self.registry.db() as db:
                            db.execute("UPDATE jobs SET phase=?,progress=?,updated=? WHERE id=? AND status='running'",
                                       (data['phase'], data['progress'], now(), self.active_id))
                if self.process.is_alive() and time.monotonic()-self.started > self.timeout:
                    self.process.terminate()
                    self.process.join(timeout=3)
                    self._finish('failed', {'error': 'ExecutionDeadlineExceeded'}, 'timed_out')
                elif not self.process.is_alive():
                    path = directory / 'result.json'
                    try:
                        result = read_json_retry(path) if path.stat().st_size <= 32*1024*1024 else {'error': 'ResultLimitExceeded'}
                    except (OSError, ValueError):
                        result = {'error': 'WorkerExitedWithoutResult'}
                    self._finish('failed' if 'error' in result else 'completed', result,
                                 'failed' if 'error' in result else 'completed')

    def cancel(self, identifier):
        with self.lock:
            with self.registry.db() as db:
                cursor = db.execute("UPDATE jobs SET status='cancelled',phase='cancelled',updated=? WHERE id=? AND status IN ('queued','running')", (now(), identifier))
                changed = bool(cursor.rowcount)
            if changed and self.active_id == identifier and self.process is not None:
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=3)
                self._finish('cancelled', {}, 'cancelled')
            return changed

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        with self.lock:
            if self.process is not None:
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=3)
                with self.registry.db() as db:
                    db.execute("UPDATE jobs SET status='queued',phase='recoverable_shutdown' WHERE id=? AND status='running'", (self.active_id,))
                self._cleanup_pending(self.active_id)
                self.process.close()
                self.process = None
