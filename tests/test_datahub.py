import hashlib
import json

import pytest

from modelwitness.datahub import PINNED_ARCHIVES, load_public_dataset


def test_bundled_dataset_is_available_without_network_or_cache(tmp_path):
    cache = tmp_path / "not-created"
    X, y, metadata = load_public_dataset("breast_cancer", cache, download=False)
    assert X.shape == (569, 30) and len(y) == 569
    assert metadata["license"] == "CC-BY-4.0"
    assert not cache.exists()


def test_public_dataset_allowlist_rejects_paths_and_urls(tmp_path):
    for name in ["../../secret", "https://127.0.0.1/", "GiveMeSomeCredit"]:
        with pytest.raises(ValueError, match="Unknown public dataset"):
            load_public_dataset(name, tmp_path)
    assert not list(tmp_path.iterdir())


def test_cached_data_cannot_change_its_own_integrity_digest(tmp_path):
    body = b"feature,target\n1,0\n2,1\n"
    (tmp_path / "german_credit.csv").write_bytes(body)
    (tmp_path / "german_credit.metadata.json").write_text(
        json.dumps(
            {
                "archive_sha256": PINNED_ARCHIVES["german_credit"],
                "normalized_sha256": hashlib.sha256(body).hexdigest(),
            }
        )
    )
    with pytest.raises(ValueError, match="integrity"):
        load_public_dataset("german_credit", tmp_path, download=False)


def test_missing_dataset_never_downloads_when_disabled(tmp_path):
    with pytest.raises(FileNotFoundError, match="download=False"):
        load_public_dataset("adult", tmp_path, download=False)
