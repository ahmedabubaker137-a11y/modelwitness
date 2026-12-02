import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).parents[1] / "scripts" / "release_gate.py"
spec = importlib.util.spec_from_file_location("release_gate", path)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def evidence(sha="a" * 40):
    return [
        {
            "id": i,
            "path": path,
            "head_sha": sha,
            "event": "push",
            "head_branch": "main",
            "status": "completed",
            "conclusion": "success",
        }
        for i, path in enumerate(sorted(gate.REQUIRED), 1)
    ]


def test_release_rejects_pending_failed_wrong_source_and_pull_request_runs():
    target = "a" * 40
    assert len(gate.check_runs(evidence(), target)) == 2
    for field, value in [
        ("head_sha", "b" * 40),
        ("event", "pull_request"),
        ("head_branch", "unreviewed"),
        ("status", "in_progress"),
        ("conclusion", "failure"),
    ]:
        runs = evidence()
        runs[0][field] = value
        with pytest.raises(ValueError):
            gate.check_runs(runs, target)


def test_release_does_not_use_an_older_success_over_a_newer_failure():
    runs = evidence()
    runs.append(dict(runs[0], id=9, conclusion="failure"))
    with pytest.raises(ValueError):
        gate.check_runs(runs, "a" * 40)
