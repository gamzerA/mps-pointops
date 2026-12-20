"""Require complete Chamfer parity reports from the current CI checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# One report per process. Counts include shape and gradient-presence checks.
MATRICES = {
    "chamfer": (480, 3240, ("safe", "fast")),
    "chamfer-nd": (384, 3360, ("cpu", "safe", "fast")),
    "chamfer-extended": (252, 3720, ("safe", "fast")),
}


def validate_report(report: dict, matrix: str, mode: str, commit: str, upstream: str) -> None:
    expected_cases, expected_checks, modes = MATRICES[matrix]
    device = "cpu" if mode == "cpu" else "mps"
    env = report["environment"]
    if mode not in modes or set(report["summary"]) != {device}:
        raise ValueError("wrong target")
    if report["port"]["commit"] != commit or report["upstream"]["commit"] != upstream:
        raise ValueError("wrong port or upstream commit")
    if env["torch"] != "2.14.1" or env["mps_fallback"] != "0":
        raise ValueError("unexpected torch version or fallback setting")
    if device == "mps" and env["mps_fast_math"] != ("1" if mode == "fast" else "0"):
        raise ValueError("wrong MPS math mode")
    base = matrix == "chamfer"
    tolerance = report["test_design" if base else "tolerance"]
    if (tolerance["atol"], tolerance["rtol"]) != (2e-5, 2e-4):
        raise ValueError("unexpected numeric tolerance")
    summary = report["summary"][device]
    if summary["cases"] != expected_cases or len(report["cases"]) != expected_cases:
        raise ValueError(f"expected {expected_cases} cases")
    if summary["failed_tensors" if base else "failed_checks"] or summary["failed_elements"]:
        raise ValueError("summary reports failures")

    seen = set()
    count = 0
    for case in report["cases"]:
        # The original 3D verifier writes the case fields at the top level.
        spec = {key: value for key, value in case.items() if key != "checks"} if base else case["spec"]
        key = json.dumps(spec, sort_keys=True)
        if key in seen:
            raise ValueError(f"duplicate case {key}")
        seen.add(key)
        checks = case["checks"][device]
        if not checks or any(c["pass"] is not True or c["mismatches"] for c in checks.values()):
            raise ValueError(f"missing or failed checks for {key}")
        count += len(checks)
    if count != expected_checks or summary["checked_tensors" if base else "checks"] != count:
        raise ValueError(f"expected {expected_checks} checks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    for matrix, (_, _, modes) in MATRICES.items():
        for mode in modes:
            path = args.directory / f"{matrix}-{mode}.json"
            try:
                report = json.loads(path.read_text())
                validate_report(report, matrix, mode, args.commit, args.upstream)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                parser.error(f"{path.name}: {exc}")
            print(f"{path.name} passed")


if __name__ == "__main__":
    main()
