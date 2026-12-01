import logging

import pytest
from fastapi import HTTPException

from modelwitness.security import AccessControl, Identity, RateLimiter, RedactFilter


def test_argon_hash_login_session_expiry_and_token_revocation(tmp_path):
    access=AccessControl(tmp_path/'auth.sqlite')
    access.initialize()
    user=access.add_user('auditor-one','correct horse battery staple')
    with access.db() as db:
        stored=db.execute('SELECT password_hash FROM users').fetchone()[0]
    assert stored.startswith('$argon2id$') and 'correct horse' not in stored
    with pytest.raises(HTTPException):
        access.login(user.username,'incorrect password')
    identity,token,csrf,expires=access.login(user.username,'correct horse battery staple')
    import time
    assert expires > time.time()
    assert len(token)>24 and len(csrf)>24 and identity.id==user.id
    api=access.create_token(identity,'test-sdk')
    assert len(api)>24
    from modelwitness.security import digest
    assert access.revoke_token(identity,digest(api))
    access.logout(identity)
    with access.db() as db:
        assert db.execute('SELECT count(*) FROM sessions').fetchone()[0]==0


def test_rate_limit_boundary_and_role():
    limiter=RateLimiter(2,10)
    limiter.check('caller',now=0)
    limiter.check('caller',now=1)
    with pytest.raises(HTTPException) as exc:
        limiter.check('caller',now=2)
    assert exc.value.status_code==429
    limiter.check('caller',now=11)
    with pytest.raises(HTTPException):
        Identity('x','viewer','viewer').require('auditor')


def test_log_redaction():
    record=logging.LogRecord('test',logging.INFO,'',0,'password=topsecret x-api-key=token123 user@example.com',(),None)
    assert RedactFilter().filter(record)
    assert 'topsecret' not in record.msg and 'token123' not in record.msg and 'user@example.com' not in record.msg
    record=logging.LogRecord('test',logging.INFO,'',0,'Authorization: Bearer private-token GET /api/datasets?filename=private-customer.csv HTTP/1.1',(),None)
    RedactFilter().filter(record)
    assert 'private-token' not in record.msg and 'private-customer.csv' not in record.msg
