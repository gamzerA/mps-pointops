"""Check stage accounting, synthetic inputs and fail-closed evidence handling."""

import importlib.util
import json
import statistics
from pathlib import Path

import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "bench_flat_stages.py"
SPEC = importlib.util.spec_from_file_location("bench_flat_stages", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


@pytest.mark.parametrize("layout,lengths", [
    ("uniform", [64, 64]),
    ("ragged", [96, 32]),
    ("ragged_empty", [96, 0, 32]),
])
def test_fixture_and_global_indices(layout, lengths):
    x, y, bx, by = bench._fixture(128, layout)
    assert torch.equal(x, bench._fixture(128, "uniform")[0])
    assert torch.equal(y, x[::32])
    assert bx.bincount().tolist() == lengths
    assert torch.equal(by, bx[::32])
    calls = bench._calls((x, y, bx, by), len(lengths))
    selected = calls["fps"]()
    assert bx[selected].bincount().tolist() == [(n + 63) // 64 for n in lengths]
    for op in ("knn", "radius"):
        queries, refs = calls[op]()
        assert torch.equal(queries.unique(), torch.arange(len(y)))
        assert torch.equal(bx[refs], by[queries])


def test_invalid_inputs_and_corrupt_output():
    with pytest.raises(ValueError):
        bench._fixture(96, "ragged")
    with pytest.raises(ValueError):
        bench._fixture(128, "unknown")
    with pytest.raises(AssertionError):
        bench._total(lambda: torch.tensor([2]), "cpu", torch.tensor([1]), 0, 1)


def test_dirty_git_snapshot(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: " M flat.py")
    with pytest.raises(RuntimeError, match="clean Git"):
        bench._snapshot()


def test_save_requires_stable_source_and_new_file(tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    source = {"source_commit": "original"}
    monkeypatch.setattr(bench, "_snapshot", lambda: source)
    with pytest.raises(RuntimeError, match="source changed"):
        bench._save(output, {"source_commit": "different"}, {})
    assert not output.exists()
    bench._save(output, source, {"cases": []})
    with pytest.raises(FileExistsError):
        bench._save(output, source, {"cases": ["duplicate"]})
    assert json.loads(output.read_text()) == {**source, "cases": []}


def test_diagnostic_cleanup_on_error(monkeypatch):
    def fail(stage):
        raise RuntimeError(stage)

    monkeypatch.setattr(bench._flat_search_mps, "_library", lambda: bench.SimpleNamespace(
        flat_knn_indices=None))
    helpers = (bench.flat._pair_ptrs, bench.flat._ptr_from_batch,
               bench._flat_search_mps._library, bench._flat_search_mps._check_inputs)
    with pytest.raises(RuntimeError, match="validation"):
        with bench._instrument("knn", fail):
            bench._calls(bench._fixture(128, "uniform"), 2)["knn"]()
    assert helpers == (bench.flat._pair_ptrs, bench.flat._ptr_from_batch,
                       bench._flat_search_mps._library, bench._flat_search_mps._check_inputs)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_real_stage_counts_and_parity():
    case = bench._case(128, "ragged_empty", warmups=1, repeats=2)
    assert case["reference_lengths"] == [96, 0, 32]
    assert case["query_lengths"] == [3, 0, 1]
    assert set(case["timings"]) == set(bench.OPS)
    for op, stats in case["timings"].items():
        assert stats["exact_cpu_mps_parity"]
        diag = stats["mps_diagnostic"]
        stages = diag["stages"]
        assert list(stages) == [
            "validation", "batch_to_ptr", "fps_counts_and_starts" if op == "fps" else "ptr_validation",
            "backend_setup", "dispatch", "return" if op == "fps" else "edge_compaction",
        ]
        for values in (stats["cpu_public"], stats["mps_public"], diag["instrumented_total"], *stages.values()):
            assert len(values["samples_ms"]) == 2
            assert values["median_ms"] == statistics.median(values["samples_ms"])
        for i, elapsed in enumerate(diag["instrumented_total"]["samples_ms"]):
            assert sum(v["samples_ms"][i] for v in stages.values()) == pytest.approx(elapsed)
