from pathlib import Path

import pytest

from modelwitness.jobs import atomic_json, read_json_retry


def test_transient_reader_sharing_lock_is_retried(tmp_path,monkeypatch):
    path=tmp_path/'progress.json'
    atomic_json(path,{'phase':'training','progress':.1})
    original=Path.read_text
    calls=0
    def locked(self,*args,**kwargs):
        nonlocal calls
        if self==path:
            calls+=1
            if calls<4:
                raise PermissionError('Transient file sharing lock')
        return original(self,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',locked)
    assert read_json_retry(path)['phase']=='training'
    assert calls==4


def test_persistent_sharing_failure_and_corruption_remain_errors(tmp_path,monkeypatch):
    path=tmp_path/'progress.json'
    path.write_text('not valid json')
    with pytest.raises(ValueError):
        read_json_retry(path)
    def locked(*args,**kwargs):
        raise PermissionError('Persistent lock')
    monkeypatch.setattr(Path,'read_text',locked)
    monkeypatch.setattr('modelwitness.jobs.time.sleep',lambda _:None)
    with pytest.raises(PermissionError):
        read_json_retry(path)
