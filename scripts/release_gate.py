"""Require successful validation and security runs for an explicitly selected commit."""

import json
import os
import re
import subprocess
import tomllib
import urllib.request
from pathlib import Path

REQUIRED = {".github/workflows/ci.yml", ".github/workflows/security.yml"}


def check_runs(runs, target):
    latest = {}
    for run in runs:
        path = run.get("path")
        if (
            path not in REQUIRED
            or run.get("head_sha") != target
            or run.get("event") != "push"
            or run.get("head_branch") != "main"
        ):
            continue
        if path not in latest or run["id"] > latest[path]["id"]:
            latest[path] = run
    if set(latest) != REQUIRED:
        raise ValueError("Both validation and dependency-audit runs are required")
    if any(r["status"] != "completed" or r["conclusion"] != "success" for r in latest.values()):
        raise ValueError("Every required workflow must have completed successfully")
    return [latest[path] for path in sorted(REQUIRED)]


def main():
    request = json.loads(Path(".github/release-request.json").read_text(encoding="utf-8"))
    if set(request) != {"commit", "version"}:
        raise ValueError("Release request must contain exactly commit and version")
    target, version = request["commit"], request["version"]
    if not isinstance(target, str) or not re.fullmatch("[0-9a-f]{40}", target):
        raise ValueError("A complete lowercase commit SHA is required")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("A numeric package version is required")
    subprocess.run(["git", "merge-base", "--is-ancestor", target, "HEAD"], check=True)
    metadata = subprocess.check_output(["git", "show", target + ":pyproject.toml"]).decode()
    if tomllib.loads(metadata)["project"]["version"] != version:
        raise ValueError("Requested version differs from the selected source")
    repository = os.environ["GITHUB_REPOSITORY"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid repository identifier")
    url = (
        "https://api.github.com/repos/"
        + repository
        + "/actions/runs"
        + "?head_sha="
        + target
        + "&event=push&per_page=100"
    )
    headers = {
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    with urllib.request.urlopen(
        urllib.request.Request(url, headers=headers), timeout=30
    ) as response:
        payload = response.read(4 * 1024 * 1024 + 1)
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError("Workflow evidence response exceeds its limit")
    runs = check_runs(json.loads(payload)["workflow_runs"], target)
    notes = [
        f"ModelWitness {version} development release",
        "",
        "CPU binary-tabular explanation auditing SDK, CLI, authenticated API and dashboard.",
        f"Exact source commit: {target}",
        "",
        "Observed remote acceptance:",
        "",
    ]
    notes.extend("- " + run["name"] + ": " + run["html_url"] for run in runs)
    notes.extend(
        [
            "",
            "The validation workflow includes Python 3.11/3.12/3.13, browser integration,",
            "Docker build, actual container upload/training/exports and all CPU model factories.",
            "",
            "Scientific and operational limits:",
            "- Default model collections provide empirical support, not iid population certificates.",
            "- Formal inference requires the declared independent frozen sampling protocol.",
            "- Operational challenge risk is not causal explanation correctness.",
            "- The private hosted viewer handles demo/import evidence; Python training remains local.",
            "- Native ONNX acceleration is optional; the official reference fallback is supported.",
            "- Development release: no production, regulatory, fairness or safety certification.",
            "",
            "Install the wheel with pip; see README, REQUIREMENTS and PROJECT_STATUS for details.",
            "The bundled Git history records GitHub publication commits; the separate local delivery",
            "also retains the original development history bundle.",
        ]
    )
    Path(os.environ["RUNNER_TEMP"], "modelwitness-release-notes.md").write_text(
        "\n".join(notes) + "\n", encoding="utf-8"
    )
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"target={target}\nversion={version}\n")
    print("Validated required workflows for", target)


if __name__ == "__main__":
    main()
