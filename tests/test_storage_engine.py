import pytest

from modelwitness.storage import Registry


def test_registry_engine_commits_rolls_back_and_releases_file_handles(tmp_path):
    registry = Registry(tmp_path)
    registry.initialize()
    with registry.db() as db:
        db.execute('CREATE TABLE engine_probe(value TEXT)')
        db.execute('INSERT INTO engine_probe VALUES (?)', ('committed',))
    with pytest.raises(RuntimeError), registry.db() as db:
        db.execute('INSERT INTO engine_probe VALUES (?)', ('rolled back',))
        raise RuntimeError('Abort the operation')
    with registry.db() as db:
        assert [row[0] for row in db.execute('SELECT value FROM engine_probe')] == ['committed']
    renamed = registry.path.with_suffix('.moved')
    registry.path.rename(renamed)
    renamed.rename(registry.path)
