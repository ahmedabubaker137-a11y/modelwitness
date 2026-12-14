"""Local identities, bounded sessions, role checks and redacted request logging."""

import hashlib
import hmac
import logging
import re
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import HTTPException, Request

ROLES = {"viewer": 0, "auditor": 1, "admin": 2}
PASSWORDS = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1)


@dataclass(frozen=True)
class Identity:
    id: str
    username: str
    role: str
    session_id: str | None = None

    def require(self, role):
        if ROLES[self.role] < ROLES[role]:
            raise HTTPException(403, "This operation is not allowed for your role")

    def owns(self, owner):
        return self.role == "admin" or self.id == owner


class RateLimiter:
    def __init__(self, limit=120, window=60, max_keys=10000):
        if limit < 1 or window <= 0:
            raise ValueError("Invalid rate limit")
        self.limit, self.window, self.max_keys = limit, window, max_keys
        self.hits = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, key, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            if len(self.hits) >= self.max_keys:
                self.hits = defaultdict(deque, {k: q for k, q in self.hits.items() if q and q[-1] > now-self.window})
                if key not in self.hits and len(self.hits) >= self.max_keys:
                    raise HTTPException(429, "Request capacity exceeded", headers={"Retry-After": str(self.window)})
            queue = self.hits[key]
            while queue and queue[0] <= now-self.window:
                queue.popleft()
            if len(queue) >= self.limit:
                raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": str(self.window)})
            queue.append(now)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


class AccessControl:
    def __init__(self, database, api_key=None, session_seconds=8*3600):
        self.path = Path(database)
        self.api_key = api_key
        self.session_seconds = session_seconds
        self.login_limit = RateLimiter(8, 60)
        self.api_limit = RateLimiter(120, 60)
        self.dummy_hash = PASSWORDS.hash(secrets.token_urlsafe(24))

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS users
                (id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
                 role TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1);
                CREATE TABLE IF NOT EXISTS sessions
                (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, csrf_hash TEXT NOT NULL, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS api_tokens
                (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL);
                CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
                CREATE INDEX IF NOT EXISTS tokens_user ON api_tokens(user_id);''')
            db.execute('DELETE FROM sessions WHERE expires <= ?', (time.time(),))

    def add_user(self, username, password, role="auditor"):
        if not re.fullmatch(r'[A-Za-z0-9_.-]{3,64}', username) or role not in ROLES:
            raise ValueError("Username must contain 3..64 letters, digits, dots, underscores or hyphens")
        if not isinstance(password, str) or not 12 <= len(password) <= 512:
            raise ValueError("Password length must be 12..512 characters")
        identifier = uuid4().hex
        try:
            with self.db() as db:
                db.execute('INSERT INTO users(id,username,password_hash,role) VALUES (?,?,?,?)',
                           (identifier, username, PASSWORDS.hash(password), role))
        except sqlite3.IntegrityError as exc:
            raise ValueError("Username already exists") from exc
        return Identity(identifier, username, role)

    def login(self, username, password, client="local"):
        self.login_limit.check(client)
        if len(username) > 64 or len(password) > 512:
            raise HTTPException(401, "Invalid username or password")
        with self.db() as db:
            user = db.execute('SELECT * FROM users WHERE username=? AND active=1', (username,)).fetchone()
        try:
            verified: bool = PASSWORDS.verify(user['password_hash'] if user else self.dummy_hash, password)
        except (VerificationError, InvalidHashError):
            verified = False
        if not user or not verified:
            raise HTTPException(401, "Invalid username or password")
        token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        expires = time.time()+self.session_seconds
        with self.db() as db:
            db.execute('INSERT INTO sessions VALUES (?,?,?,?)', (digest(token),user['id'],digest(csrf),expires))
            if PASSWORDS.check_needs_rehash(user['password_hash']):
                db.execute('UPDATE users SET password_hash=? WHERE id=?', (PASSWORDS.hash(password),user['id']))
        return Identity(user['id'],user['username'],user['role'],digest(token)),token,csrf,expires

    def authenticate(self, request: Request):
        key = request.headers.get('x-api-key')
        if key:
            if self.api_key and len(self.api_key) >= 24 and hmac.compare_digest(key,self.api_key):
                identity = Identity('local','local-operator','admin')
            else:
                with self.db() as db:
                    user = db.execute('SELECT u.* FROM users u JOIN api_tokens t ON t.user_id=u.id WHERE t.id=? AND u.active=1', (digest(key),)).fetchone()
                if not user:
                    raise HTTPException(401,'Invalid API key')
                identity = Identity(user['id'],user['username'],user['role'])
        else:
            token = request.cookies.get('mw_session')
            if not token:
                raise HTTPException(401,'Authenticate with a session or API key')
            with self.db() as db:
                session = db.execute('SELECT u.*,s.id AS session_id,s.csrf_hash,s.expires FROM users u JOIN sessions s ON s.user_id=u.id WHERE s.id=? AND u.active=1', (digest(token),)).fetchone()
            if not session or session['expires'] <= time.time():
                raise HTTPException(401,'Session expired')
            if request.method not in {'GET','HEAD','OPTIONS'}:
                csrf = request.headers.get('x-csrf-token','')
                if not hmac.compare_digest(digest(csrf),session['csrf_hash']):
                    raise HTTPException(403,'Missing or invalid CSRF token')
                origin = request.headers.get('origin')
                if origin and origin.rstrip('/') != str(request.base_url).rstrip('/'):
                    raise HTTPException(403,'Cross-origin mutation refused')
            identity = Identity(session['id'],session['username'],session['role'],session['session_id'])
        self.api_limit.check(identity.id)
        return identity

    def logout(self, identity):
        if identity.session_id:
            with self.db() as db:
                db.execute('DELETE FROM sessions WHERE id=?', (identity.session_id,))

    def create_token(self, identity, name):
        if not name or len(name) > 80:
            raise ValueError('Token name must contain 1..80 characters')
        token = secrets.token_urlsafe(32)
        with self.db() as db:
            db.execute('INSERT INTO api_tokens VALUES (?,?,?,?)', (digest(token),identity.id,name,time.time()))
        return token

    def revoke_token(self, identity, identifier):
        with self.db() as db:
            cursor = db.execute('DELETE FROM api_tokens WHERE id=? AND user_id=?', (identifier,identity.id))
        return cursor.rowcount > 0


class RedactFilter(logging.Filter):
    patterns = (re.compile(r'(?i)(password|authorization|x-api-key|token|secret)(\s*[:=]\s*)[^\s,;]+'),
                re.compile(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'))

    def filter(self, record):
        message = record.getMessage()
        message = re.sub(r'(?i)(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+)?[^\s,;]+',r'\1[REDACTED]',message)
        message = re.sub(r'(\b(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+[^\s?]+)\?[^\s"]+',r'\1?[REDACTED]',message)
        message = self.patterns[0].sub(r'\1\2[REDACTED]',message)
        record.msg = self.patterns[1].sub('[REDACTED]',message)
        record.args = ()
        return True
