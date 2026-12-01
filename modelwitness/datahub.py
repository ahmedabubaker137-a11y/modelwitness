"""Acquire attributed UCI datasets; never extract arbitrary archive paths.

Only fixed public dataset identifiers are accepted. Archive digests are pinned
to the reviewed UCI acquisitions. Raw records stay in the explicitly supplied
cache directory and are not package assets.
"""

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile

import pandas as pd

SOURCES = {
    "german_credit": {
        "url": "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip",
        "page": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
        "citation": "Hofmann, H. (1994). Statlog (German Credit Data). DOI:10.24432/C5NC77.",
    },
    "adult": {
        "url": "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "page": "https://archive.ics.uci.edu/dataset/2/adult",
        "citation": "Becker, B. and Kohavi, R. (1996). Adult. DOI:10.24432/C5XW20.",
    },
    "credit_default": {
        "url": "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "page": "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients",
        "citation": "Yeh, I. (2009). Default of Credit Card Clients. DOI:10.24432/C55S3H.",
    },
}
GERMAN_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_years",
    "property",
    "age",
    "installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "target",
]
ADULT_COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "target",
]


def _member(archive, suffix):
    matches = [info for info in archive.infolist() if info.filename.endswith(suffix)]
    if len(matches) != 1 or matches[0].file_size > 20 * 1024 * 1024:
        raise ValueError(f"Expected one archive member <=20 MiB ending in {suffix}")
    return io.BytesIO(archive.read(matches[0]))


def normalize(name, payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        if name == "german_credit":
            frame = pd.read_csv(
                _member(archive, "/german.data")
                if any(n.endswith("/german.data") for n in archive.namelist())
                else _member(archive, "german.data"),
                sep=r"\s+",
                names=GERMAN_COLUMNS,
            )
            frame["target"] = (frame.target == 2).astype(int)
            notes = "Original 20 raw columns. target=1 means bad credit. Cost matrix not optimized."
        elif name == "adult":
            frame = pd.read_csv(
                _member(archive, "adult.data"),
                names=ADULT_COLUMNS,
                skipinitialspace=True,
                na_values="?",
            )
            frame["target"] = (frame.target.str.strip() == ">50K").astype(int)
            notes = (
                "Original adult.data development file only; adult.test reserved and unused. "
                "target=1 means income >50K. fnlwgt retained as a feature; no survey weighting."
            )
        elif name == "credit_default":
            frame = pd.read_excel(_member(archive, ".xls"), header=1, engine="xlrd")
            frame = frame.drop(columns=["ID"]).rename(columns={frame.columns[-1]: "target"})
            notes = (
                "23 published input columns; ID removed. target=1 means default. "
                "Published integer categorical/status codes retain their numeric encoding; "
                "marginal numeric perturbations on these fields are not actionability claims."
            )
        else:
            raise ValueError(f"Unknown dataset {name}")
    if frame.target.nunique() != 2 or frame.target.isna().any():
        raise ValueError("Expected complete binary target")
    return frame, notes


PINNED_ARCHIVES = {
    "german_credit": "e12d9d5def6845c0622634a1cd2ab87fa470668c4298f1ec52a4e403376a435b",
    "adult": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    "credit_default": "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
}
PINNED_NORMALIZED = {
    "german_credit": "075a62dedf1054da66c2234c18d819c4c73421e71f72c3cbf78a668c5cfa4c03",
    "adult": "8ada134f34e48ddf8d7678f76965d910fc7a4b0a8c1d2237c65f09aeb8385594",
    "credit_default": "febb7438e64468a5fb175ace36bc4f718a1cc11c22555beced7bdedfc6d32a21",
}
PUBLIC_DATASETS = (*SOURCES, "breast_cancer")


class _UciRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        target = urlparse(newurl)
        if (
            target.scheme != "https"
            or target.hostname != "archive.ics.uci.edu"
            or target.port not in {None, 443}
            or target.username
            or target.password
        ):
            raise ValueError("Public acquisition redirect left the fixed HTTPS UCI origin")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def load_public_dataset(name, cache_dir=None, *, download=True):
    """Return (raw feature DataFrame, binary label Series, provenance metadata).

    Known names only; no arbitrary URL or executable deserialization interface.
    Downloaded archives must match pinned digests. Cache metadata also records the
    normalized CSV digest. Give Me Some Credit is excluded pending term review.
    """
    if name not in PUBLIC_DATASETS:
        raise ValueError(f"Unknown public dataset; choose one of {PUBLIC_DATASETS}")
    if name == "breast_cancer":
        from sklearn.datasets import load_breast_cancer

        data = load_breast_cancer(as_frame=True)
        digest = hashlib.sha256(
            data.data.to_csv(index=False).encode() + data.target.to_numpy().tobytes()
        ).hexdigest()
        return (
            data.data,
            data.target,
            {
                "page": "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
                "citation": "Wolberg et al. (1993). Breast Cancer Wisconsin Diagnostic. DOI:10.24432/C5DW2B.",
                "license": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "rows": len(data.data),
                "features": data.data.shape[1],
                "normalized_sha256": digest,
                "source": "scikit-learn bundled UCI dataset",
                "normalization": "Bundled numeric raw measurements; class1 means benign. No clinical suitability claim.",
            },
        )
    directory = Path(cache_dir) if cache_dir is not None else Path.cwd() / "data" / "public"
    archive_path = directory / f"{name}.zip"
    csv_path = directory / f"{name}.csv"
    metadata_path = directory / f"{name}.metadata.json"
    if metadata_path.exists() and csv_path.exists():
        if metadata_path.stat().st_size > 64 * 1024 or csv_path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Public cache exceeds metadata/data byte limits")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload = csv_path.read_bytes()
        if (
            metadata.get("archive_sha256") != PINNED_ARCHIVES[name]
            or metadata.get("normalized_sha256") != PINNED_NORMALIZED[name]
            or hashlib.sha256(payload).hexdigest() != PINNED_NORMALIZED[name]
        ):
            raise ValueError(f"Public cache integrity check failed: {name}")
        frame = pd.read_csv(io.BytesIO(payload))
        return frame.drop(columns=["target"]), frame.target, metadata
    downloaded = False
    if archive_path.exists():
        if archive_path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Cached public archive exceeds20MiB")
        payload = archive_path.read_bytes()
    elif download:
        request = Request(
            SOURCES[name]["url"], headers={"User-Agent": "ModelWitness/0.1 public data"}
        )
        with build_opener(_UciRedirects()).open(request, timeout=60) as response:
            payload = response.read(20 * 1024 * 1024 + 1)
        downloaded = True
        if len(payload) > 20 * 1024 * 1024:
            raise ValueError("Public archive exceeds20MiB")
    else:
        raise FileNotFoundError(f"Public dataset {name} is not cached and download=False")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != PINNED_ARCHIVES[name]:
        raise ValueError(
            f"Public archive changed: {name}; review source before updating its pinned digest"
        )
    frame, notes = normalize(name, payload)
    normalized = frame.to_csv(index=False).encode()
    if hashlib.sha256(normalized).hexdigest() != PINNED_NORMALIZED[name]:
        raise ValueError(
            "Normalized public data differ from the reviewed digest; inspect parser/version changes"
        )
    metadata = {
        **SOURCES[name],
        "license": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "archive_sha256": digest,
        "normalized_sha256": hashlib.sha256(normalized).hexdigest(),
        "acquired_utc": datetime.now(UTC).isoformat() if downloaded else None,
        "cache_prepared_utc": datetime.now(UTC).isoformat(),
        "rows": len(frame),
        "features": frame.shape[1] - 1,
        "normalization": notes,
    }
    directory.mkdir(parents=True, exist_ok=True)
    archive_path.write_bytes(payload)
    csv_path.write_bytes(normalized)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return frame.drop(columns=["target"]), frame.target, metadata
