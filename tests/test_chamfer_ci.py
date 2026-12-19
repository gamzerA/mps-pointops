"""Exercise the report gate offline with the archived PyTorch3D matrices."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("chamfer_ci", ROOT / "tools/validate_chamfer_ci.py")
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
UPSTREAM = "88e182f989c80836f4bd744e0d9cb1852762ce01"
M1 = "ef07a9337b40065c18a6c950bda4240c789f31f1"
ND = "1dc07c9c91d01f427edae23150ff20108361ff6f"


def archived(matrix, mode):
    if matrix == "chamfer-nd":
        name = "cpu" if mode == "cpu" else f"mps-{mode}"
        path = ROOT / f"docs/evidence/chamfer-variable-dim/{name}.json"
    else:
        path = ROOT / f"docs/evidence/chamfer-v090-m1-upstream/{matrix}-{mode}.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("matrix,mode", [
    ("chamfer", "safe"), ("chamfer", "fast"),
    ("chamfer-nd", "cpu"), ("chamfer-nd", "safe"), ("chamfer-nd", "fast"),
    ("chamfer-extended", "safe"), ("chamfer-extended", "fast"),
])
def test_accepts_archived_matrix(matrix, mode):
    report = archived(matrix, mode)
    if mode == "cpu":
        # This historical CPU-only run predates CI's job-wide fallback flag.
        report["environment"]["mps_fallback"] = "0"
    gate.validate_report(report, matrix, mode, ND if matrix == "chamfer-nd" else M1, UPSTREAM)


def test_missing_report_fails(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "validate_chamfer_ci.py", str(tmp_path), "--commit", M1, "--upstream", UPSTREAM,
    ])
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code != 0
    assert "chamfer-safe.json" in capsys.readouterr().err


@pytest.mark.parametrize("fault,reason", [
    ("truncate", "252 cases"), ("duplicate", "duplicate case"),
    ("skip_gradient", "3720 checks"), ("failed", "failed checks"),
    ("mode", "math mode"), ("fallback", "fallback"), ("commit", "commit"),
    ("oracle", "commit"), ("tolerance", "tolerance"),
])
def test_rejects_incomplete_or_stale_report(fault, reason):
    report = archived("chamfer-extended", "safe")
    rows = report["cases"]
    if fault == "truncate":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "skip_gradient":
        del rows[0]["checks"]["mps"]["normal_only_gradient_2"]
    elif fault == "failed":
        rows[0]["checks"]["mps"]["normals"]["pass"] = False
    elif fault == "mode":
        report["environment"]["mps_fast_math"] = "1"
    elif fault == "fallback":
        report["environment"]["mps_fallback"] = "1"
    elif fault == "commit":
        report["port"]["commit"] = ND
    elif fault == "oracle":
        report["upstream"]["commit"] = ND
    elif fault == "tolerance":
        report["tolerance"]["atol"] = 0.1
    with pytest.raises(ValueError, match=reason):
        gate.validate_report(report, "chamfer-extended", "safe", M1, UPSTREAM)
