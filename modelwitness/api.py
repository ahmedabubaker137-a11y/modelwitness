"""Owner-scoped tabular audit API with durable process jobs and reviewed ONNX files."""

import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.background import BackgroundTask

from .interventions import Intervention
from .jobs import JobManager, predict_worker
from .security import AccessControl, Identity, RedactFilter
from .storage import Registry, now


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


def default_stress_interventions() -> list[Intervention]:
    return ['input']


class AuditRequest(StrictModel):
    dataset_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    target: str = Field(min_length=1, max_length=100)
    row: int = Field(default=0, ge=0)
    seed: int = Field(default=42, ge=0, le=2**31-1000)
    group_feature: str | None = Field(default=None, max_length=100)
    group_features: list[str] | None = Field(default=None, min_length=1, max_length=3)
    model_families: list[Literal['logistic', 'random_forest', 'extra_trees', 'hist_gradient', 'svm', 'mlp', 'xgboost', 'lightgbm', 'catboost', 'ebm']] | None = Field(default=None, min_length=1, max_length=10)
    top_k: int = Field(default=3, ge=1, le=30)
    confidence_level: float = Field(default=.95, gt=.5, lt=1)
    performance_tolerance: float = Field(default=.02, ge=0, le=1)
    n_perturbations: int = Field(default=16, ge=1, le=256)
    n_reference: int = Field(default=8, ge=2, le=64)
    independent_draws: int = Field(default=0, ge=0, le=200)
    optimize: bool = False
    hyperparameters: dict[str, dict[str, int | float | str | bool | None]] = Field(default_factory=dict)
    preprocessing: dict | None = None
    severity: float = Field(default=.1, gt=0, le=1)
    stress_interventions: list[Intervention] = Field(default_factory=default_stress_interventions, min_length=1, max_length=6)
    intervention_repeats: int = Field(default=2, ge=1, le=3)
    intervention_cases: int = Field(default=8, ge=1, le=40)
    cohort_audit_cases: int = Field(default=20, ge=1, le=100)
    immutable: list[str] = Field(default_factory=list, max_length=30)
    bounds: dict[str, tuple[float, float]] | None = None
    actions: dict[str, Literal['increase', 'decrease', 'any']] | None = None
    categorical: dict[str, list[str | int | float | bool]] | None = None
    dependencies: list[dict] | None = Field(default=None, max_length=30)
    operation: Literal['audit', 'explain', 'stress', 'fairness', 'counterfactual'] = 'audit'

    @model_validator(mode='after')
    def valid_rules(self):
        from .ingestion import preprocessing_config
        self.preprocessing = preprocessing_config(self.preprocessing)
        if len(set(self.stress_interventions)) != len(self.stress_interventions):
            raise ValueError('Choose unique stress intervention kinds')
        if self.model_families and len(set(self.model_families)) != len(self.model_families):
            raise ValueError('Duplicate model families')
        for low, high in (self.bounds or {}).values():
            if low > high:
                raise ValueError('Bounds must be ordered')
        limits: dict[str, dict[str, tuple[float, float, bool]]] = {'logistic': {'C': (.001, 1000., False)}, 'svm': {'C': (.001, 1000., False)},
            'random_forest': {'n_estimators': (10, 300, True), 'max_depth': (1, 20, True), 'min_samples_leaf': (1, 50, True)},
            'extra_trees': {'n_estimators': (10, 300, True), 'max_depth': (1, 20, True), 'min_samples_leaf': (1, 50, True)},
            'hist_gradient': {'max_iter': (10, 200, True), 'max_leaf_nodes': (2, 31, True)},
            'xgboost': {'n_estimators': (10, 300, True), 'max_depth': (1, 20, True)},
            'lightgbm': {'n_estimators': (10, 300, True), 'max_depth': (1, 20, True)},
            'catboost': {'iterations': (10, 300, True), 'depth': (1, 10, True)},
            'mlp': {'max_iter': (10, 200, True)}, 'ebm': {'max_rounds': (10, 200, True)}}
        selected = set(self.model_families or ['logistic', 'random_forest', 'extra_trees', 'hist_gradient', 'svm'])
        for family, parameters in self.hyperparameters.items():
            if family not in selected or family not in limits:
                raise ValueError('Hyperparameters must apply to a selected supported family')
            for parameter, value in parameters.items():
                if parameter not in limits[family]:
                    raise ValueError('Unknown or resource-unsafe hyperparameter')
                low, high, integer = limits[family][parameter]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or (integer and not isinstance(value, int)) or not low <= value <= high):
                    raise ValueError('Hyperparameter is outside the allowed range/type')
        if self.group_features and (len(set(self.group_features)) != len(self.group_features)
                or (self.group_feature is not None and self.group_feature not in self.group_features)):
            raise ValueError('Group feature definitions must be unique and compatible')
        for rule in self.dependencies or []:
            if (set(rule) - {'left', 'op', 'right', 'value'} or 'left' not in rule
                    or rule.get('op') not in {'<', '<=', '>', '>=', '==', '!='}
                    or ('right' in rule) == ('value' in rule)):
                raise ValueError('Invalid dependency rule')
        return self


class LoginRequest(StrictModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=512)


class UserRequest(LoginRequest):
    role: Literal['viewer', 'auditor', 'admin'] = 'auditor'


class TokenRequest(StrictModel):
    name: str = Field(min_length=1, max_length=80)


class ReviewRequest(StrictModel):
    status: Literal['pending', 'reviewed']
    note: str = Field(default='', max_length=2000)


class PredictRequest(StrictModel):
    rows: list[dict[str, str | float | bool | None]] = Field(min_length=1, max_length=1000)


class EndpointPredictRequest(PredictRequest):
    consent_to_transfer: Literal[True]


class MonitorRequest(StrictModel):
    reference_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    current_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    target: str = Field(min_length=1, max_length=100)
    group_feature: str | None = Field(default=None, max_length=100)
    seed: int = Field(default=42, ge=0, le=2**31-1000)
    window_size: int = Field(default=40, ge=10, le=200)


async def bounded_body(request, limit):
    body = bytearray()
    async for chunk in request.stream():
        if len(body)+len(chunk) > limit:
            raise HTTPException(413, 'Upload exceeds the byte limit')
        body.extend(chunk)
    return bytes(body)


def parse_dataset(body, suffix):
    if suffix == '.csv':
        import csv
        header = next(csv.reader(io.StringIO(body.decode('utf-8-sig'))), [])
        if not header or any(not name.strip() for name in header) or len(set(header)) != len(header):
            raise ValueError('CSV requires unique nonempty column names')
        frame = pd.read_csv(io.BytesIO(body), nrows=2001)
    elif suffix == '.parquet':
        import pyarrow.parquet as pq
        source = pq.ParquetFile(io.BytesIO(body))
        if (source.metadata.num_rows > 2000 or source.metadata.num_columns > 31
                or sum(source.metadata.row_group(i).total_byte_size for i in range(source.metadata.num_row_groups)) > 64*1024*1024):
            raise ValueError('Parquet exceeds expanded dimensions or bytes')
        frame = source.read().to_pandas()
    else:
        raise HTTPException(415, 'Only CSV and Parquet data are supported')
    if not 40 <= len(frame) <= 2000 or not 2 <= len(frame.columns) <= 31:
        raise ValueError('Use 40..2000 rows and 2..31 columns including target')
    if frame.columns.duplicated().any() or any(not str(c).strip() or len(str(c)) > 100 for c in frame.columns):
        raise ValueError('Invalid column names')
    if frame.select_dtypes(exclude='number').nunique().max() > 100:
        raise ValueError('Categorical cardinality limit is 100')
    for column in frame.select_dtypes(exclude='number'):
        if frame[column].dropna().map(lambda value: len(str(value)) > 1024).any():
            raise ValueError('Categorical values are limited to1024characters')
    if np.isinf(frame.select_dtypes('number').to_numpy()).any():
        raise ValueError('Infinite values are unsupported')
    return frame


def create_app(state_dir=None, api_key=None, worker_timeout=600):
    from .endpoint_registry import configured_endpoints
    from .endpoints import EndpointError
    endpoints = configured_endpoints()
    registry = Registry(state_dir or os.getenv('MODELWITNESS_STATE', '.modelwitness'))
    secret = api_key or os.getenv('MODELWITNESS_API_KEY')
    access = AccessControl(registry.path, api_key=secret)
    jobs = JobManager(registry, timeout=worker_timeout)
    prediction_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        with registry.lease():
            registry.initialize()
            access.initialize()
            for name in ('uvicorn.error', 'uvicorn.access', 'modelwitness'):
                logger = logging.getLogger(name)
                if not any(isinstance(item, RedactFilter) for item in logger.filters):
                    logger.addFilter(RedactFilter())
            with access.db() as db:
                if secret and len(secret) >= 24:
                    db.execute('INSERT OR IGNORE INTO users(id,username,password_hash,role) VALUES (?,?,?,?)',
                               ('local', 'local-operator', access.dummy_hash, 'admin'))
                count = db.execute("SELECT COUNT(*) FROM users WHERE id!='local'").fetchone()[0]
            if not count and os.getenv('MODELWITNESS_ADMIN_USER') and os.getenv('MODELWITNESS_ADMIN_PASSWORD'):
                access.add_user(os.environ['MODELWITNESS_ADMIN_USER'], os.environ['MODELWITNESS_ADMIN_PASSWORD'], 'admin')
            jobs.start()
            try:
                yield
            finally:
                jobs.close()

    app = FastAPI(title='ModelWitness', version='0.3.0', lifespan=lifespan)
    app.state.access, app.state.registry, app.state.jobs = access, registry, jobs

    def auth(request: Request):
        return access.authenticate(request)

    authentication = Depends(auth)

    def own(table, identifier, identity):
        record = registry.get(table, identifier, identity)
        if record is None:
            raise HTTPException(404, 'Resource not found')
        return record

    def queue(identity, dataset_id, operation, params):
        identity.require('auditor')
        try:
            identifier = jobs.enqueue(identity.id, dataset_id, operation, params)
        except OverflowError as exc:
            raise HTTPException(429, 'Job queue is full') from exc
        result = registry.job_result(identifier)
        return {'id': identifier, 'status': result['status'], 'phase': result['phase']}

    @app.middleware('http')
    async def security_headers(request, call_next):
        if request.method in {'POST', 'PUT', 'PATCH'}:
            limit = (17*1024*1024 if request.url.path == '/api/models' else
                     8*1024*1024 if request.url.path == '/api/datasets' else 256*1024)
            try:
                request._body = await bounded_body(request, limit)
            except HTTPException:
                return JSONResponse({'detail': 'Request exceeds the byte limit'}, status_code=413)
        response = await call_next(request)
        response.headers.update({'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY',
                                 'Referrer-Policy': 'no-referrer', 'Cache-Control': 'no-store'})
        return response

    @app.get('/health')
    def health():
        return {'status': 'ok', 'algorithm': 'ERE-0.1'}

    @app.get('/api/endpoints')
    def list_endpoints(identity: Identity = authentication):
        identity.require('auditor')
        return [{'alias':entry.alias, 'features':list(entry.features), 'requires_transfer_consent':True}
                for entry in endpoints.values()]

    @app.post('/api/endpoints/{alias}/predict')
    def endpoint_predict(alias: str, payload: EndpointPredictRequest, identity: Identity = authentication):
        identity.require('auditor')
        entry = endpoints.get(alias)
        if entry is None:
            raise HTTPException(404, 'Reviewed endpoint not found')
        try:
            probabilities = entry.predictor.predict_proba(payload.rows)
        except ValueError:
            raise HTTPException(422, 'Rows differ from the reviewed endpoint schema') from None
        except EndpointError:
            raise HTTPException(502, 'Reviewed endpoint inference failed or exceeded its deadline') from None
        return {'endpoint_alias':alias, 'probabilities':probabilities,
                'predictions':[int(pair[1] >= .5) for pair in probabilities],
                'scope':'External endpoint probability contract; provenance/performance are operator responsibilities'}

    @app.post('/api/auth/login')
    def login(payload: LoginRequest, request: Request, response: Response):
        origin = request.headers.get('origin')
        if origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
            raise HTTPException(403, 'Cross-origin login refused')
        identity, token, csrf, expires = access.login(payload.username, payload.password,
                                                     request.client.host if request.client else 'local')
        secure = request.url.scheme == 'https' or os.getenv('MODELWITNESS_SECURE_COOKIES', '').lower() == 'true'
        response.set_cookie('mw_session', token, httponly=True, secure=secure, samesite='strict',
                            max_age=access.session_seconds, expires=datetime.fromtimestamp(expires, UTC), path='/')
        return {'csrf_token': csrf, 'user': {'id': identity.id, 'username': identity.username, 'role': identity.role}}

    @app.get('/api/auth/me')
    def me(identity: Identity = authentication):
        return {'id': identity.id, 'username': identity.username, 'role': identity.role}

    @app.post('/api/auth/logout', status_code=204)
    def logout(response: Response, identity: Identity = authentication):
        access.logout(identity)
        response.delete_cookie('mw_session', path='/')

    @app.get('/api/users')
    def users(identity: Identity = authentication):
        identity.require('admin')
        with access.db() as db:
            return [dict(row) for row in db.execute('SELECT id,username,role,active FROM users')]

    @app.post('/api/users', status_code=201)
    def create_user(payload: UserRequest, identity: Identity = authentication):
        identity.require('admin')
        try:
            created = access.add_user(payload.username, payload.password, payload.role)
        except ValueError as exc:
            raise HTTPException(422, 'Invalid or duplicate user configuration') from exc
        return {'id': created.id, 'username': created.username, 'role': created.role}

    @app.get('/api/auth/tokens')
    def tokens(identity: Identity = authentication):
        with access.db() as db:
            return [dict(row) for row in db.execute('SELECT id,name,created FROM api_tokens WHERE user_id=?', (identity.id,))]

    @app.post('/api/auth/tokens', status_code=201)
    def create_token(payload: TokenRequest, identity: Identity = authentication):
        token = access.create_token(identity, payload.name)
        return {'token': token, 'name': payload.name, 'scope': 'Same role and ownership as this account; shown once'}

    @app.delete('/api/auth/tokens/{identifier}', status_code=204)
    def revoke_token(identifier: str, identity: Identity = authentication):
        if not access.revoke_token(identity, identifier):
            raise HTTPException(404, 'Token not found')

    @app.post('/api/datasets', status_code=201)
    async def upload(request: Request, filename: str = 'dataset.csv', identity: Identity = authentication):
        identity.require('auditor')
        body = await bounded_body(request, 8*1024*1024)
        try:
            frame = parse_dataset(body, Path(filename).suffix.lower())
        except HTTPException:
            raise
        except (ValueError, UnicodeError, ImportError, OSError) as exc:
            raise HTTPException(422, 'Invalid or unsupported dataset schema') from exc
        from .ingestion import dataset_quality
        identifier = uuid4().hex
        csv = frame.to_csv(index=False).encode()
        registry.artifact(f'{identifier}.csv').write_bytes(csv)
        quality = dataset_quality(frame)
        with registry.db() as db:
            db.execute('INSERT INTO datasets(id,filename,sha256,rows,schema_json,owner,created) VALUES (?,?,?,?,?,?,?)',
                (identifier, Path(filename).name[:120], hashlib.sha256(csv).hexdigest(), len(frame),
                 json.dumps(quality, allow_nan=False), identity.id, now()))
        return {'id': identifier, 'rows': len(frame), 'columns': list(frame.columns), 'quality': quality,
                'sha256': hashlib.sha256(csv).hexdigest(), 'preview': json.loads(frame.head(5).to_json(orient='records'))}

    @app.get('/api/datasets')
    def datasets(identity: Identity = authentication):
        return registry.list('datasets', identity)

    @app.get('/api/datasets/{identifier}')
    def dataset(identifier: str, identity: Identity = authentication):
        record = own('datasets', identifier, identity)
        frame = pd.read_csv(registry.artifact(f'{identifier}.csv'), nrows=5)
        return {**record, 'columns': list(frame.columns), 'quality': json.loads(record['schema_json']),
                'preview': json.loads(frame.to_json(orient='records'))}

    @app.delete('/api/datasets/{identifier}', status_code=204)
    def delete_dataset(identifier: str, identity: Identity = authentication):
        identity.require('auditor')
        own('datasets', identifier, identity)
        with jobs.lock, registry.db() as db:
            related = []
            for row in db.execute('SELECT * FROM jobs'):
                params = json.loads(row['params_json'] or '{}')
                if identifier in {row['dataset_id'], params.get('current_id')}:
                    if row['status'] in {'queued', 'running'}:
                        raise HTTPException(409, 'Cancel active jobs before deleting their dataset')
                    related.append(row['id'])
            for model in db.execute('SELECT * FROM models WHERE dataset_id=?', (identifier,)).fetchall():
                if model['path']:
                    registry.remove(model['path'])
            db.execute('DELETE FROM models WHERE dataset_id=?', (identifier,))
            for stream in db.execute('SELECT * FROM monitor_streams WHERE reference_id=?', (identifier,)).fetchall():
                registry.remove(stream['path'])
            db.execute('DELETE FROM monitor_streams WHERE reference_id=?', (identifier,))
            from .monitoring import MonitoringHistory
            for stream in db.execute('SELECT * FROM monitor_streams').fetchall():
                path = registry.artifact(stream['path'])
                if path.exists():
                    MonitoringHistory(path).purge_dataset(identifier)
            for job_id in related:
                directory = registry.artifact(f'jobs/{job_id}')
                if directory.is_dir():
                    for item in directory.iterdir():
                        if item.is_file():
                            registry.remove(str(item.relative_to(registry.state)))
                    directory.rmdir()
                db.execute('DELETE FROM jobs WHERE id=?', (job_id,))
                db.execute('DELETE FROM reviews WHERE audit_id=?', (job_id,))
            db.execute('DELETE FROM datasets WHERE id=?', (identifier,))
        registry.remove(f'{identifier}.csv')

    @app.post('/api/audits', status_code=202)
    def start_audit(payload: AuditRequest, identity: Identity = authentication):
        identity.require('auditor')
        own('datasets', payload.dataset_id, identity)
        frame = pd.read_csv(registry.artifact(f'{payload.dataset_id}.csv'))
        features = set(frame) - {payload.target}
        if payload.target not in frame or payload.row >= len(frame):
            raise HTTPException(422, 'Unknown target or sample row')
        if frame[payload.target].isna().any() or frame[payload.target].nunique() != 2 or frame[payload.target].value_counts().min() < 12:
            raise HTTPException(422, 'Binary target requires >=12 examples per class')
        constrained = set(payload.immutable) | set(payload.bounds or {}) | set(payload.actions or {}) | set(payload.categorical or {})
        constrained |= {rule['left'] for rule in payload.dependencies or []}
        constrained |= {rule['right'] for rule in payload.dependencies or [] if 'right' in rule}
        group_features = set(payload.group_features or ([] if payload.group_feature is None else [payload.group_feature]))
        if not constrained.issubset(features) or not group_features.issubset(features):
            raise HTTPException(422, 'Constraints/group labels must use raw input features')
        if any(not pd.api.types.is_numeric_dtype(frame[name]) for name in (payload.bounds or {})):
            raise HTTPException(422, 'Numerical bounds require numerical raw features')
        return queue(identity, payload.dataset_id, payload.operation, payload.model_dump())

    @app.get('/api/audits')
    def audits(identity: Identity = authentication):
        return [{key: value for key, value in row.items() if key not in {'result_json', 'params_json'}}
                for row in registry.list('jobs', identity)]

    @app.get('/api/audits/{identifier}')
    def get_audit(identifier: str, identity: Identity = authentication):
        own('jobs', identifier, identity)
        return registry.job_result(identifier)

    @app.delete('/api/audits/{identifier}', status_code=204)
    def cancel_audit(identifier: str, identity: Identity = authentication):
        identity.require('auditor')
        record = own('jobs', identifier, identity)
        if record['status'] not in {'queued', 'running', 'cancelled'}:
            raise HTTPException(409, 'Only queued/running jobs can be cancelled')
        jobs.cancel(identifier)

    @app.get('/api/audits/{identifier}/report')
    def report(identifier: str, format: Literal['json', 'html', 'pdf'] = 'json', identity: Identity = authentication):
        own('jobs', identifier, identity)
        record = registry.job_result(identifier)
        if record['status'] != 'completed':
            raise HTTPException(409, 'Job has not completed')
        from .reporting import write_report
        path = registry.artifact(f'report-{uuid4().hex}.{format}')
        write_report(record['result'], path)
        return FileResponse(path, filename=f'modelwitness-audit.{format}', background=BackgroundTask(path.unlink))

    def review_row(job, record=None):
        result = json.loads(job['result_json'] or '{}')
        verification = result.get('verification', {})
        if not isinstance(verification, dict):
            verification = {}
        return {'job_id': job['id'], 'audit_id': job['id'], 'owner': job['owner'],
                'status': record['status'] if record else 'pending',
                'note': record['note'] if record else '',
                'reviewer_id': record['reviewer_id'] if record else None,
                'updated_at': record['updated'] if record else job['updated'] or job['created'],
                'verification_status': verification.get('status'),
                'human_review_recommended': bool(verification.get('human_review_recommended'))}

    @app.get('/api/reviews')
    def reviews(identity: Identity = authentication):
        result = []
        for job in registry.list('jobs', identity):
            if job['status'] != 'completed':
                continue
            with registry.db() as db:
                record = db.execute('SELECT * FROM reviews WHERE audit_id=?', (job['id'],)).fetchone()
            row = review_row(job, record)
            if row['human_review_recommended']:
                result.append(row)
        return result

    @app.post('/api/reviews/{identifier}')
    def update_review(identifier: str, payload: ReviewRequest, identity: Identity = authentication):
        identity.require('auditor')
        job = own('jobs', identifier, identity)
        if job['status'] != 'completed':
            raise HTTPException(409, 'Only completed audits can be reviewed')
        with registry.db() as db:
            db.execute('INSERT INTO reviews VALUES (?,?,?,?,?,?) ON CONFLICT(audit_id) DO UPDATE SET status=excluded.status,note=excluded.note,reviewer_id=excluded.reviewer_id,updated=excluded.updated',
                       (identifier, job['owner'], payload.status, payload.note, identity.id, now()))
            record = db.execute('SELECT * FROM reviews WHERE audit_id=?', (identifier,)).fetchone()
        return review_row(job, record)

    @app.get('/api/models')
    def models(identity: Identity = authentication):
        return [{**{k: v for k, v in row.items() if k != 'path'}, 'metadata': json.loads(row['metadata_json'])}
                for row in registry.list('models', identity)]

    @app.get('/api/models/{identifier}')
    def model(identifier: str, identity: Identity = authentication):
        record = own('models', identifier, identity)
        record.pop('path', None)
        return {**record, 'metadata': json.loads(record['metadata_json'])}

    @app.post('/api/models', status_code=201)
    async def import_model(request: Request, identity: Identity = authentication):
        identity.require('admin')
        content_type = request.headers.get('content-type', '')
        if not content_type.startswith('multipart/form-data;'):
            raise HTTPException(415, 'Use multipart/form-data with a reviewed .onnx file')
        body = await bounded_body(request, 17*1024*1024)
        message = BytesParser(policy=policy.default).parsebytes(
            b'Content-Type: '+content_type.encode()+b'\r\nMIME-Version: 1.0\r\n\r\n'+body)
        fields = {}
        for part in message.iter_parts():
            name = part.get_param('name', header='content-disposition')
            if name in fields or name not in {'file', 'trusted_sha256', 'feature_names'} or part.is_multipart():
                raise HTTPException(422, 'Invalid multipart fields')
            part_body = part.get_payload(decode=True)
            if not isinstance(part_body, bytes):
                raise HTTPException(422, 'Multipart fields must decode to bytes')
            fields[name] = (part_body, part.get_filename())
        if 'file' not in fields or 'trusted_sha256' not in fields:
            raise HTTPException(422, 'File and independently reviewed trusted_sha256 are required')
        payload, filename = fields['file']
        if not filename or Path(filename).suffix.lower() != '.onnx' or not 1 <= len(payload) <= 16*1024*1024:
            raise HTTPException(422, 'Use an .onnx file within 16 MiB')
        identifier = uuid4().hex
        relative = f'models/{identifier}.onnx'
        path = registry.artifact(relative)
        path.write_bytes(payload)
        try:
            from .model_io import load_onnx
            trusted = fields['trusted_sha256'][0].decode().strip()
            imported = load_onnx(path, trusted_sha256=trusted, backend='reference')
            if 'feature_names' in fields:
                names = json.loads(fields['feature_names'][0].decode())
                if names != imported.feature_names_:
                    raise ValueError('Feature schema differs from reviewed metadata')
            metadata = imported.metadata
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise HTTPException(422, 'Reviewed artifact failed schema, integrity or graph validation') from exc
        with registry.db() as db:
            db.execute('INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?)',
                       (identifier, identity.id, None, None, Path(filename).name[:120], hashlib.sha256(payload).hexdigest(),
                        relative, json.dumps(metadata, allow_nan=False), now()))
        return {'id': identifier, 'sha256': hashlib.sha256(payload).hexdigest(), 'metadata': metadata}

    @app.get('/api/models/{identifier}/download')
    def download_model(identifier: str, identity: Identity = authentication):
        record = own('models', identifier, identity)
        if not record['path']:
            raise HTTPException(409, 'This trained family has no supported exported artifact')
        return FileResponse(registry.artifact(record['path']), filename=f'{identifier}.onnx', media_type='application/octet-stream')

    @app.delete('/api/models/{identifier}', status_code=204)
    def delete_model(identifier: str, identity: Identity = authentication):
        identity.require('auditor')
        record = own('models', identifier, identity)
        if record['path']:
            registry.remove(record['path'])
        with registry.db() as db:
            db.execute('DELETE FROM models WHERE id=?', (identifier,))

    @app.post('/api/models/{identifier}/predict')
    def predict_model(identifier: str, payload: PredictRequest, identity: Identity = authentication):
        identity.require('auditor')
        record = own('models', identifier, identity)
        if not record['path']:
            raise HTTPException(409, 'No supported exported artifact is available')
        if not prediction_lock.acquire(blocking=False):
            raise HTTPException(429, 'One imported-model prediction at a time')
        result_path = registry.artifact(f'prediction-{uuid4().hex}.json')
        process = mp.get_context('spawn').Process(target=predict_worker,
            args=(str(registry.artifact(record['path'])), record['sha256'], payload.rows, str(result_path)), daemon=True)
        try:
            process.start()
            process.join(timeout=min(worker_timeout, 30))
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
                raise HTTPException(408, 'Prediction exceeded execution deadline')
            if not result_path.exists():
                raise HTTPException(422, 'Prediction worker failed')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            if 'error' in result:
                raise HTTPException(422, 'Model prediction failed; verify numeric feature schema')
            return result
        finally:
            if process.pid is not None and not process.is_alive():
                process.close()
            result_path.unlink(missing_ok=True)
            prediction_lock.release()

    @app.post('/api/monitoring', status_code=202)
    def monitor(payload: MonitorRequest, identity: Identity = authentication):
        identity.require('auditor')
        reference = own('datasets', payload.reference_id, identity)
        current = own('datasets', payload.current_id, identity)
        if reference['sha256'] == current['sha256']:
            raise HTTPException(422, 'Reference and current observations require separate dataset evidence')
        frame = pd.read_csv(registry.artifact(f'{payload.reference_id}.csv'), nrows=2001)
        current_frame = pd.read_csv(registry.artifact(f'{payload.current_id}.csv'), nrows=5)
        if (payload.target not in frame or frame[payload.target].nunique() != 2
                or frame[payload.target].isna().any() or frame[payload.target].value_counts().min() < 12
                or set(frame)-{payload.target} != set(current_frame)-{payload.target}):
            raise HTTPException(422, 'Binary reference target and matching feature schemas are required')
        if payload.group_feature is not None and payload.group_feature not in set(frame)-{payload.target}:
            raise HTTPException(422, 'Group labels must name a raw feature')
        current_quality = json.loads(current['schema_json'])
        label_mode = any(column['name'] == payload.target and column['missing'] == 0
                         for column in current_quality['columns'])
        stream_id = hashlib.sha256(f'{identity.id}:{payload.reference_id}:{payload.target}:{payload.seed}:{payload.window_size}:{label_mode}'.encode()).hexdigest()[:32]
        relative = f'monitoring/{stream_id}.sqlite'
        with registry.db() as db:
            db.execute('INSERT OR IGNORE INTO monitor_streams VALUES (?,?,?,?,?,?,?)',
                       (stream_id, identity.id, payload.reference_id, payload.target, payload.seed, relative, now()))
        params = payload.model_dump()
        params.update({'dataset_id': payload.reference_id, 'history_path': relative})
        return queue(identity, payload.reference_id, 'monitoring', params)

    @app.get('/api/monitoring')
    def monitoring(identity: Identity = authentication):
        from .monitoring import MonitoringHistory
        results = []
        for stream in registry.list('monitor_streams', identity):
            path = registry.artifact(stream['path'])
            if path.exists():
                results.extend([{**row, 'stream_id': stream['id'], 'reference_id': stream['reference_id']}
                                for row in MonitoringHistory(path).history()])
        return sorted(results, key=lambda row: row['created_at'], reverse=True)

    @app.get('/api/demo')
    def demo():
        path = Path(__file__).parent.parent / 'benchmarks' / 'demo-audit.json'
        if not path.exists():
            raise HTTPException(404, 'Recorded demo unavailable')
        return json.loads(path.read_text(encoding='utf-8'))

    frontend = Path(__file__).parent.parent / 'frontend' / 'out'
    if frontend.is_dir():
        app.mount('/', StaticFiles(directory=frontend, html=True), name='dashboard')
    return app


app = create_app()
