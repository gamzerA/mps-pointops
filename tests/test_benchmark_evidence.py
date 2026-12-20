"""Offline tests for the measured source and the generated timing tables."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _bench(name):
    file = Path(__file__).resolve().parents[1] / "bench" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def checker(monkeypatch):
    evidence = _bench("evidence")
    monkeypatch.setitem(sys.modules, "evidence", evidence)
    return evidence, _bench("check_evidence")


def test_cwd_and_source_pinning(checker, tmp_path, monkeypatch):
    evidence, check = checker
    root = tmp_path / "checkout"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    script = root / "bench" / "my_run.py"
    source = root / "mps_pointops" / "sample.metal"
    for p in [script, source, root / "bench" / "evidence.py"]:
        p.parent.mkdir(exist_ok=True)
        p.write_text("old")
    for args in (["init"], ["add", "."], ["-c", "user.name=Test", "-c", "user.email=test@example.org",
                                        "commit", "-m", "fixture"]):
        subprocess.run(["git", *args], cwd=root, check=True)
    snapshot = evidence.source_snapshot(script, root)
    assert not snapshot["dirty"]
    source.write_text("later source")
    check.verify_source(snapshot, root)
    with pytest.raises(ValueError, match="dirty"):
        check.verify_source(evidence.source_snapshot(script, root), root)
    snapshot["sha256"]["mps_pointops/sample.metal"] = "f" * 64
    with pytest.raises(ValueError, match="stale hash"):
        check.verify_source(snapshot, root)


@pytest.mark.parametrize("kind,field", [
    ("feature_knn", "mps_fallback"), ("feature_knn", "device"),
    ("flat_public", "mps_fast_math"), ("flat_public", "chip"),
    ("fps_production", "pytorch_mps_fast_math"),
])
def test_conflicting_runtime(checker, kind, field):
    import json
    folder = Path(__file__).resolve().parents[1] / "bench/results/2026-12-19-m5pro-2b9c1f8"
    record = json.loads((folder / f"{kind}-safe.json").read_bytes())
    check = checker[1].check_runtime
    legacy = record if kind == "flat_public" else record["environment"]
    runtime = record["provenance"]["runtime"]
    check(kind, legacy, runtime)
    legacy[field] = "changed"
    with pytest.raises(ValueError, match=field):
        check(kind, legacy, runtime)


def test_flat_sampling_and_query_shapes(checker):
    _, check = checker
    case = {"n": 1024, "fps_ratio": 1 / 64, "queries": 32}
    assert check.flat_label(case, "fps") == "flat fps N=1024, ratio=1/64"
    for op in ("knn", "radius"):
        assert check.flat_label(case, op) == f"flat {op} N=1024, Q=32"
    with pytest.raises(ValueError, match="FPS ratio"):
        check.flat_label(dict(case, fps_ratio=1 / 32), "fps")
    with pytest.raises(ValueError, match="query count"):
        check.flat_label(dict(case, queries=16), "knn")


def test_tensor_hash_accounts_for_shape_and_order(checker):
    evidence, _ = checker
    a = torch.arange(6)
    assert evidence.input_hash(a) != evidence.input_hash(a.reshape(2, 3))
    assert evidence.input_hash(a, a+1) != evidence.input_hash(a+1, a)
    assert evidence.input_hash(a[::2]) == evidence.input_hash(a[::2].contiguous())


@pytest.mark.parametrize("values,expected", [([1, 2], 1), ([1], 1), ([0, 1], 0.5),
                                              ([float("nan"), 1], 1), ([True, 2], 1.5)])
def test_invalid_sample_series(checker, values, expected):
    with pytest.raises(ValueError):
        checker[1].median(values, expected, 2)


def test_capture_refuses_overwrite_and_midrun_change(checker, monkeypatch, tmp_path):
    from argparse import Namespace
    evidence, _ = checker
    output = tmp_path / "out.json"
    monkeypatch.setattr(evidence, "source_snapshot", lambda s: {"dirty": False, "commit": "one"})
    monkeypatch.setattr(torch.backends.mps, "get_name", lambda: "test", raising=False)
    args = Namespace(require_clean=True, output=output)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    monkeypatch.setenv("PYTORCH_MPS_FAST_MATH", "0")
    capture = evidence.Capture(__file__, args, torch, "test")
    monkeypatch.setattr(evidence, "source_snapshot", lambda s: {"dirty": False, "commit": "two"})
    with pytest.raises(RuntimeError, match="changed"):
        capture.finish({})
    assert not output.exists()
    output.write_text("previous")
    with pytest.raises(FileExistsError):
        evidence.Capture(__file__, args, torch, "test")
    assert output.read_text() == "previous"
