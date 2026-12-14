"""Owner-scoped SQLite metadata and opaque on-disk artifact paths."""

import json
import sqlite3
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def now():
    return datetime.now(UTC).isoformat()


class Registry:
    def __init__(self, state):
        from sqlalchemy import URL, create_engine
        from sqlalchemy.pool import NullPool
        self.state = Path(state).resolve()
        self.path = self.state / 'registry.sqlite'
        self.engine = create_engine(URL.create('sqlite+pysqlite', database=str(self.path)),
            poolclass=NullPool, connect_args={'timeout':30, 'check_same_thread':True})

    @contextmanager
    def db(self):
        proxy = self.engine.raw_connection()
        connection = proxy.driver_connection
        if not isinstance(connection, sqlite3.Connection):
            proxy.close()
            raise TypeError('Registry requires the configured SQLite DBAPI driver')
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            proxy.close()

    def initialize(self):
        self.state.mkdir(parents=True, exist_ok=True)
        (self.state / 'jobs').mkdir(exist_ok=True)
        (self.state / 'models').mkdir(exist_ok=True)
        (self.state / 'monitoring').mkdir(exist_ok=True)
        with self.db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''CREATE TABLE IF NOT EXISTS datasets
                (id TEXT PRIMARY KEY,filename TEXT,sha256 TEXT,rows INTEGER,schema_json TEXT,owner TEXT NOT NULL DEFAULT 'local',created TEXT);
                CREATE TABLE IF NOT EXISTS jobs
                (id TEXT PRIMARY KEY,dataset_id TEXT,status TEXT,result_json TEXT,created TEXT,
                 owner TEXT NOT NULL DEFAULT 'local',operation TEXT NOT NULL DEFAULT 'audit',params_json TEXT,
                 phase TEXT,progress REAL DEFAULT 0,updated TEXT);
                CREATE TABLE IF NOT EXISTS models
                (id TEXT PRIMARY KEY,owner TEXT NOT NULL,dataset_id TEXT,job_id TEXT,name TEXT,
                 sha256 TEXT,path TEXT,metadata_json TEXT,created TEXT);
                CREATE TABLE IF NOT EXISTS monitor_streams
                (id TEXT PRIMARY KEY,owner TEXT NOT NULL,reference_id TEXT,target TEXT,seed INTEGER,path TEXT,created TEXT);
                CREATE TABLE IF NOT EXISTS reviews
                (audit_id TEXT PRIMARY KEY,owner TEXT NOT NULL,status TEXT NOT NULL,note TEXT,
                 reviewer_id TEXT,updated TEXT NOT NULL);''')
            migrations = {'datasets': {'owner': "TEXT NOT NULL DEFAULT 'local'", 'created': 'TEXT'},
                          'jobs': {'owner': "TEXT NOT NULL DEFAULT 'local'", 'operation': "TEXT NOT NULL DEFAULT 'audit'",
                                   'params_json': 'TEXT', 'phase': 'TEXT', 'progress': 'REAL DEFAULT 0', 'updated': 'TEXT'}}
            for table, columns in migrations.items():
                present = {row['name'] for row in db.execute(f'PRAGMA table_info({table})')}
                for column, definition in columns.items():
                    if column not in present:
                        db.execute(f'ALTER TABLE {table} ADD COLUMN {column} {definition}')
            db.execute("UPDATE jobs SET status='queued',phase='recovered_after_restart',progress=0 WHERE status='running' AND params_json IS NOT NULL")
            db.execute("UPDATE jobs SET status='failed',phase='interrupted_legacy_job' WHERE status='running' AND params_json IS NULL")

    @contextmanager
    def lease(self):
        """One application owner per state directory, including recovery/migrations."""
        self.state.mkdir(parents=True, exist_ok=True)
        handle = (self.state / '.service.lock').open('a+b')
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        locked = False
        try:
            try:
                if sys.platform == 'win32':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError as exc:
                raise RuntimeError('State directory already belongs to a running ModelWitness service') from exc
            yield
        finally:
            if locked:
                handle.seek(0)
                if sys.platform == 'win32':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()

    def artifact(self, relative):
        result = (self.state / relative).resolve()
        if not result.is_relative_to(self.state):
            raise ValueError('Artifact path escaped the state directory')
        return result

    def remove(self, relative):
        path = self.artifact(relative)
        if path.is_file():
            path.unlink()

    def get(self, table, identifier, identity):
        if table not in {'datasets', 'jobs', 'models', 'monitor_streams'}:
            raise ValueError('Unsupported registry collection')
        with self.db() as db:
            row = db.execute(f'SELECT * FROM {table} WHERE id=?', (identifier,)).fetchone()
        return dict(row) if row is not None and identity.owns(row['owner']) else None

    def list(self, table, identity):
        if table not in {'datasets', 'jobs', 'models', 'monitor_streams'}:
            raise ValueError('Unsupported registry collection')
        with self.db() as db:
            query = f'SELECT * FROM {table}'
            rows = db.execute(query+' ORDER BY created DESC' if identity.role == 'admin'
                              else query+' WHERE owner=? ORDER BY created DESC',
                              () if identity.role == 'admin' else (identity.id,)).fetchall()
        return [dict(row) for row in rows]

    def job_result(self, identifier):
        with self.db() as db:
            row = db.execute('SELECT * FROM jobs WHERE id=?', (identifier,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result['result'] = json.loads(result.pop('result_json')) if result['result_json'] else None
        result.pop('params_json', None)
        return result
