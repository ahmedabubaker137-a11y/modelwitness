"""Persisted window monitoring and a local file-driven scheduling worker."""

import argparse
import glob
import hashlib
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, ks_2samp

from .analytics import _binary, _frame, drift_report
from .stats import binomial_bounds, holm_adjust


@contextmanager
def _database(path, timeout=120):
    connection = sqlite3.connect(path, timeout=timeout)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


class MonitoringHistory:
    """Aggregate-only SQLite history with an explicit sequential alpha budget.

    At window t, alpha_t=alpha/[t(t+1)]. Holm controls each window's family and
    the union bound spends at most alpha over a fixed stream. This requires valid
    per-window p-values and independent/exchangeable rows within reference/current
    comparisons. Overlapping future windows can be dependent; they must not overlap
    the fixed reference observations. Adaptive feature selection is unsupported.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _database(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitoring_windows (id INTEGER PRIMARY KEY AUTOINCREMENT,window_id TEXT UNIQUE NOT NULL,created_at TEXT NOT NULL,result TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS monitoring_stream_state (singleton INTEGER PRIMARY KEY CHECK(singleton=1),next_index INTEGER NOT NULL,stream_alpha REAL NOT NULL,reference_fingerprint TEXT NOT NULL)"
            )
            if (
                connection.execute("SELECT singleton FROM monitoring_stream_state").fetchone()
                is None
            ):
                existing = connection.execute(
                    "SELECT result FROM monitoring_windows ORDER BY id"
                ).fetchall()
                if existing:
                    records = [json.loads(row[0]) for row in existing]
                    connection.execute(
                        "INSERT INTO monitoring_stream_state VALUES(1,?,?,?)",
                        (
                            max(row["window_index"] for row in records) + 1,
                            records[0]["stream_alpha"],
                            records[0]["reference_fingerprint"],
                        ),
                    )

    def purge_dataset(self, dataset_id):
        """Remove related aggregate records while retaining the spent-alpha ledger.

        The retained state has no row contents or dataset identifier: only the
        next hypothesis index, stream alpha, and fixed-reference fingerprint.
        Deleting a visible record never allows its error budget to be reused.
        """
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("A nonempty dataset identifier is required")
        with _database(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute("SELECT id,result FROM monitoring_windows").fetchall()
            identifiers = []
            for row_id, encoded in rows:
                metadata = json.loads(encoded).get("metadata", {})
                if dataset_id in (metadata.get("reference_id"), metadata.get("current_id")):
                    identifiers.append((row_id,))
            connection.executemany("DELETE FROM monitoring_windows WHERE id=?", identifiers)
        return len(identifiers)

    def history(self, limit=100):
        if not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("History limit must be in 1..10000")
        with _database(self.path) as connection:
            rows = connection.execute(
                "SELECT result FROM monitoring_windows ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def record(
        self,
        reference,
        current,
        *,
        reference_probabilities=None,
        current_probabilities=None,
        reference_explanations=None,
        current_explanations=None,
        reference_coverage=None,
        current_coverage=None,
        reference_labels=None,
        current_labels=None,
        alpha=0.05,
        window_id=None,
        metadata=None,
        joint_permutations=199,
        seed=42,
    ):
        reference, current = _frame(reference), _frame(current)
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0,1)")
        version = hashlib.sha256(current.to_csv(index=False).encode()).hexdigest()

        def digest(frame, parts):
            payload = [
                frame.to_csv(index=False),
                *[None if v is None else np.asarray(v).tolist() for v in parts],
            ]
            return hashlib.sha256(json.dumps(payload, allow_nan=False).encode()).hexdigest()

        reference_fingerprint = digest(
            reference,
            [reference_probabilities, reference_explanations, reference_coverage, reference_labels],
        )
        current_fingerprint = digest(
            current, [current_probabilities, current_explanations, current_coverage, current_labels]
        )
        window_id = window_id or current_fingerprint
        with _database(self.path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            state = connection.execute(
                "SELECT next_index,stream_alpha,reference_fingerprint FROM monitoring_stream_state WHERE singleton=1"
            ).fetchone()
            if state and state[1] != alpha:
                raise ValueError("A monitoring stream must retain its original alpha budget")
            if state and state[2] != reference_fingerprint:
                raise ValueError(
                    "Reference evidence must remain fixed within one monitoring stream"
                )
            old = connection.execute(
                "SELECT result FROM monitoring_windows WHERE window_id=?", (window_id,)
            ).fetchone()
            if old:
                old = json.loads(old[0])
                if (
                    old["current_fingerprint"] != current_fingerprint
                    or old["reference_fingerprint"] != reference_fingerprint
                ):
                    raise ValueError("window_id already identifies different evidence")
                return old
            t = state[0] if state else 1
            window_alpha = alpha / (t * (t + 1))
            drift = drift_report(
                reference,
                current,
                alpha=window_alpha,
                joint_permutations=joint_permutations,
                seed=seed,
            )
            diagnostics: list[dict[str, Any]] = []

            def vector(values, n, name, binary=False):
                a = _binary(values, name) if binary else np.asarray(values, float)
                if a.shape != (n,) or not np.isfinite(a).all():
                    raise ValueError(f"{name} must match window length and be finite")
                return a

            def paired(left, right, name, binary=False):
                if (left is None) != (right is None):
                    raise ValueError(f"Both reference and current {name} are required")
                if left is None:
                    return None
                return vector(left, len(reference), "reference " + name, binary), vector(
                    right, len(current), "current " + name, binary
                )

            probabilities = paired(reference_probabilities, current_probabilities, "probabilities")
            if probabilities:
                p, q = probabilities
                if ((p < 0) | (p > 1)).any() or ((q < 0) | (q > 1)).any():
                    raise ValueError("Probabilities must be in [0,1]")
                test = ks_2samp(p, q)
                diagnostics.append(
                    {
                        "kind": "prediction_distribution",
                        "pvalue": float(test.pvalue),
                        "statistic": float(test.statistic),
                        "reference_mean": float(p.mean()),
                        "current_mean": float(q.mean()),
                    }
                )
            if (reference_explanations is None) != (current_explanations is None):
                raise ValueError("Both explanation windows are required")
            if reference_explanations is not None:
                a, b = (
                    np.asarray(reference_explanations, float),
                    np.asarray(current_explanations, float),
                )
                if (
                    a.ndim != 2
                    or b.ndim != 2
                    or a.shape[0] != len(reference)
                    or b.shape[0] != len(current)
                    or a.shape[1] != b.shape[1]
                    or not np.isfinite(a).all()
                    or not np.isfinite(b).all()
                ):
                    raise ValueError("Compatible finite [case,feature] explanations required")
                for j in range(a.shape[1]):
                    test = ks_2samp(a[:, j], b[:, j])
                    diagnostics.append(
                        {
                            "kind": "explanation_distribution",
                            "feature_index": j,
                            "pvalue": float(test.pvalue),
                            "statistic": float(test.statistic),
                            "reference_mean_absolute": float(np.abs(a[:, j]).mean()),
                            "current_mean_absolute": float(np.abs(b[:, j]).mean()),
                        }
                    )
            coverage = paired(reference_coverage, current_coverage, "coverage", True)
            labels = paired(reference_labels, current_labels, "labels", True)
            if labels and probabilities is None:
                raise ValueError("Performance monitoring requires probabilities and labels")
            rate_pairs = []
            if coverage:
                rate_pairs.append(("verification_coverage", *coverage))
            if labels:
                rate_pairs.append(
                    (
                        "error_rate",
                        (probabilities[0] >= 0.5) != labels[0],
                        (probabilities[1] >= 0.5) != labels[1],
                    )
                )
            for kind, a, b in rate_pairs:
                matrix = [
                    [int(a.sum()), len(a) - int(a.sum())],
                    [int(b.sum()), len(b) - int(b.sum())],
                ]
                diagnostics.append(
                    {
                        "kind": kind,
                        "pvalue": float(fisher_exact(matrix).pvalue),
                        "reference_rate": float(a.mean()),
                        "current_rate": float(b.mean()),
                        "reference_count": int(a.sum()),
                        "current_count": int(b.sum()),
                    }
                )
            raw = (
                [
                    value
                    for row in drift["features"]
                    for value in (row["pvalue"], row["missing_pvalue"])
                ]
                + [drift["joint_correlation"]["pvalue"]]
                + [row["pvalue"] for row in diagnostics]
            )
            adjusted = holm_adjust(raw)
            offset = 2 * len(drift["features"])
            for i, row in enumerate(drift["features"]):
                row.update(
                    {
                        "adjusted_pvalue": float(adjusted[2 * i]),
                        "missing_adjusted_pvalue": float(adjusted[2 * i + 1]),
                        "shifted": bool(min(adjusted[2 * i : 2 * i + 2]) <= window_alpha),
                    }
                )
            drift["joint_correlation"].update(
                {
                    "adjusted_pvalue": float(adjusted[offset]),
                    "shifted": bool(adjusted[offset] <= window_alpha),
                }
            )
            drift["shifted"] = (
                any(r["shifted"] for r in drift["features"])
                or drift["joint_correlation"]["shifted"]
            )
            for i, row in enumerate(diagnostics):
                row["adjusted_pvalue"] = float(adjusted[offset + 1 + i])
                row["alert"] = row["adjusted_pvalue"] <= window_alpha
                if row["kind"] in {"error_rate", "verification_coverage"}:
                    nref, ncurrent = len(reference), len(current)
                    local_alpha = window_alpha / (2 * len(diagnostics))
                    row["reference_interval"] = list(
                        binomial_bounds(row["reference_count"], nref, local_alpha)
                    )
                    row["current_interval"] = list(
                        binomial_bounds(row["current_count"], ncurrent, local_alpha)
                    )
                    row["deterioration"] = row["alert"] and (
                        (row["current_rate"] > row["reference_rate"])
                        if row["kind"] == "error_rate"
                        else (row["current_rate"] < row["reference_rate"])
                    )
            result = {
                "window_id": window_id,
                "window_index": t,
                "created_at": datetime.now(UTC).isoformat(),
                "stream_alpha": alpha,
                "window_alpha": window_alpha,
                "n_reference": len(reference),
                "n_current": len(current),
                "current_sha256": version,
                "reference_sha256": hashlib.sha256(
                    reference.to_csv(index=False).encode()
                ).hexdigest(),
                "current_fingerprint": current_fingerprint,
                "reference_fingerprint": reference_fingerprint,
                "drift": drift,
                "diagnostics": diagnostics,
                "alert": drift["shifted"] or any(row["alert"] for row in diagnostics),
                "severity": "alert"
                if drift["shifted"] or any(row["alert"] for row in diagnostics)
                else "no_detected_change",
                "metadata": metadata or {},
                "limitations": [
                    "Unlabeled shifts do not establish concept drift",
                    "Holm covers all raw tests in this window; alpha/[t(t+1)] spends a fixed stream budget",
                    "Rate confidence intervals have a separate simultaneous window error budget",
                    "Sparse categorical chi-square inference is approximate; no unconditional exact stream guarantee for those tests",
                    "Finite permutation resolution limits detection in late low-alpha windows; increase permutations in the prespecified policy",
                ],
            }
            encoded = json.dumps(result, allow_nan=False)
            connection.execute(
                "INSERT INTO monitoring_windows(window_id,created_at,result) VALUES(?,?,?)",
                (window_id, result["created_at"], encoded),
            )
            connection.execute(
                "INSERT INTO monitoring_stream_state VALUES(1,?,?,?) ON CONFLICT(singleton) DO UPDATE SET next_index=excluded.next_index",
                (t + 1, alpha, reference_fingerprint),
            )
        return result


def run_monitor_schedule(config_path, once=False, stop_event=None):
    """Read configured CSV windows repeatedly. No deserialization or remote code.

    Configuration keys: reference_csv,current_glob,store_path,feature_columns,
    optional probability_column,coverage_column,label_column,explanation_columns,
    interval_seconds,alpha,joint_permutations,seed. Paths resolve beside config.
    Each content-addressed file version is processed once; failures propagate.
    """
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))

    def resolve(value):
        return str((path.parent / value).resolve())

    columns = config.get("feature_columns")
    if not isinstance(columns, list) or not columns:
        raise ValueError("Explicit feature_columns are required")

    def read(csv_path):
        if Path(csv_path).stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Monitoring input exceeds20MB")
        frame = pd.read_csv(csv_path, nrows=100001)
        if len(frame) > 100000:
            raise ValueError("Monitoring input exceeds100000rows")
        return frame

    reference = read(resolve(config["reference_csv"]))
    store = MonitoringHistory(resolve(config["store_path"]))
    interval = float(config.get("interval_seconds", 60))
    if not np.isfinite(interval) or interval < 0.1:
        raise ValueError("interval_seconds must be >=0.1")
    stop = stop_event or threading.Event()
    processed = []
    while not stop.is_set():
        for csv_path in sorted(glob.glob(resolve(config["current_glob"]))):
            current = read(csv_path)
            version = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
            kwargs = {}
            for option, plural in [
                ("probability_column", "probabilities"),
                ("coverage_column", "coverage"),
                ("label_column", "labels"),
            ]:
                if config.get(option):
                    kwargs["reference_" + plural] = reference[config[option]].to_numpy()
                    kwargs["current_" + plural] = current[config[option]].to_numpy()
            if config.get("explanation_columns"):
                kwargs["reference_explanations"] = reference[
                    config["explanation_columns"]
                ].to_numpy()
                kwargs["current_explanations"] = current[config["explanation_columns"]].to_numpy()
            result = store.record(
                reference[columns],
                current[columns],
                window_id=str(Path(csv_path).resolve()) + ":" + version,
                alpha=config.get("alpha", 0.05),
                joint_permutations=config.get("joint_permutations", 199),
                seed=config.get("seed", 42),
                metadata={"source": Path(csv_path).name},
                **kwargs,
            )
            processed.append(result)
            if not once:
                processed = processed[-100:]
        if once:
            return processed
        stop.wait(interval)
    return processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ModelWitness local monitoring worker")
    parser.add_argument("config")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_monitor_schedule(args.config, once=args.once), indent=2))
