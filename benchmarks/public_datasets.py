"""Repository benchmark wrapper around the installed public-data SDK."""

import argparse
import json
from pathlib import Path

from modelwitness.datahub import SOURCES, load_public_dataset, normalize  # noqa: F401 - compatibility import

ROOT = Path(__file__).resolve().parents[1]


def acquire(names=None, root=ROOT):
    manifest_path = root / "benchmarks" / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names or SOURCES:
        X, _y, metadata = load_public_dataset(name, root / "data" / "public", download=True)
        previous = manifest.get(name, {})
        if previous.get("acquired_utc"):
            metadata["acquired_utc"] = previous["acquired_utc"]
        manifest[name] = metadata
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(
            f"{name}: {len(X)} rows; archive SHA-256 {metadata.get('archive_sha256', 'bundled')}",
            flush=True,
        )
    return manifest


def load(name, root=ROOT):
    X, y, metadata = load_public_dataset(name, root / "data" / "public", download=False)
    manifest_path = root / "benchmarks" / "data_manifest.json"
    if manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())
        metadata = recorded.get(name, metadata)
    return X, y.to_numpy(), metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    acquire(args.datasets)
