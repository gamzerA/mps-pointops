"""Require successful main push checks on the exact commit being published."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from urllib.parse import urlencode

WORKFLOWS = {
    "ci.yml": {
        "test (macos-latest, Python 3.10, torch latest)",
        "test (macos-latest, Python 3.12, torch latest)",
        "test (macos-latest, Python 3.10, torch 2.7.0)",
        "test (ubuntu-latest, Python 3.12, torch latest)",
        "package",
        "PyG 2.8 MPS operators",
    },
    "chamfer-upstream-parity.yml": {"PyTorch3D Chamfer MPS parity"},
}


def api(path):
    return json.loads(subprocess.check_output([
        "gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/{path}",
    ]))


def check(commit, fetch=api):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("expected a full release commit SHA")
    evidence = {}
    for workflow, required in WORKFLOWS.items():
        query = urlencode(dict(head_sha=commit, branch="main", event="push", per_page=100))
        eligible = [
            run for run in fetch(f"workflows/{workflow}/runs?{query}")["workflow_runs"]
            if run["event"] == "push" and run["head_branch"] == "main" and run["head_sha"] == commit
        ]
        if not eligible:
            raise ValueError(f"{workflow} missing on main at {commit}")
        run = max(eligible, key=lambda item: item["run_number"])
        if run["status"] != "completed" or run["conclusion"] != "success":
            raise ValueError(f"{workflow} has not passed on {commit}")
        jobs = fetch(f"runs/{run['id']}/jobs?filter=latest&per_page=100")["jobs"]
        passed = {job["name"] for job in jobs
                  if job["head_sha"] == commit and job["conclusion"] == "success"}
        if required - passed:
            raise ValueError(f"{workflow} missing successful jobs: {sorted(required - passed)}")
        evidence[workflow] = {"run_id": run["id"], "attempt": run["run_attempt"],
                              "jobs": sorted(required)}
    return {"commit": commit, "workflows": evidence}


if __name__ == "__main__":
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if sha != os.environ["GITHUB_SHA"]:
        sys.exit("The checked-out tag does not match the release event SHA")
    print(json.dumps(check(sha), indent=2))
