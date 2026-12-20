"""CPU checks for matched spatial reuse fixtures and timing boundaries."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "bench_spatial_reuse.py"
SPEC = importlib.util.spec_from_file_location("bench_spatial_reuse", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


@pytest.mark.parametrize("distribution", ["uniform", "mixed"])
def test_batches_share_a_prefix(distribution):
    points, batches = bench._fixture(1000, 17, distribution, 71, 4)
    short_points, short_batches = bench._fixture(1000, 17, distribution, 71, 2)
    assert points.dtype == np.float32
    np.testing.assert_array_equal(points, short_points)
    np.testing.assert_array_equal(batches[:2], short_batches)
    assert len({q.tobytes() for q in batches}) == 4
    if distribution == "mixed":
        assert (points[:900] >= 512).all() and (points[:900] <= 513).all()
        for batch in batches:
            assert (batch[:8] >= 512).all() and (batch[:8] <= 513).all()


@pytest.mark.parametrize("args", [
    (1_000_001, 1, 1, [1], 3), (32, 4097, 1, [1], 3), (32, 2, 33, [1], 3),
    (32, 1, 16, [0], 3), (32, 1, 16, [1, 1], 3),
    (32, 1, 16, [6, 7, 8], 3), (32, 1, 16, [2], 6),
])
def test_reject_unbounded_or_invalid_runs(args):
    with pytest.raises(ValueError):
        bench._bound(*args)


def test_fresh_build_reused_and_warm_query_excluded(monkeypatch):
    calls = []
    index = object()

    def build():
        calls.append("build")
        return index

    def search(tree, query):
        assert tree is index
        calls.append(query)
        return query

    ticks = iter([0, 8_000_000, 10_000_000, 11_000_000])
    monkeypatch.setattr(bench.time, "perf_counter_ns", lambda: next(ticks))
    total, warm, output = bench._sample(build, search, [1, 2, 3], 4, lambda: calls.append("sync"))
    assert calls == ["sync", "build", 1, 2, 3, "sync", "sync", 4, "sync"]
    assert output == [1, 2, 3, 4]
    assert (total, warm) == (8.0, 1.0)


def test_tie_differences_recorded_only_for_scipy():
    points = np.array([[-1, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32)
    query = np.zeros((1, 3), dtype=np.float32)
    expected = np.ones((1, 1), dtype=np.float32), np.zeros((1, 1), dtype=np.int64)
    actual = np.ones(1), np.ones(1, dtype=np.int64)
    assert bench._compare(actual, expected, metal=False, points=points, query=query) == (1, 0.0)
    with pytest.raises(AssertionError, match="MPS slots"):
        bench._compare((torch.ones(1, 1), torch.ones(1, 1, dtype=torch.long)),
                       expected, metal=True, points=points, query=query)
    with pytest.raises(AssertionError):
        bench._compare((np.ones(1), np.array([2])), expected, metal=False, points=points, query=query)


@pytest.mark.parametrize("workers", [1, -1])
def test_ckdtree_matches_brute_force_on_separated_inputs(workers):
    scipy = pytest.importorskip("scipy.spatial")
    points, batches = bench._fixture(250, 7, "uniform", 23, 3)
    result = bench._sample(lambda: scipy.cKDTree(points),
                           lambda t, q: t.query(q, k=4, workers=workers),
                           batches[:2], batches[2], lambda: None)
    for batch, actual in zip(batches, result[2]):
        d = np.linalg.norm(points[None, :] - batch[:, None], axis=2)
        order = np.argsort(d, axis=1, kind="stable")[:, :4]
        expected = np.take_along_axis(d, order, axis=1), order
        assert bench._compare(actual, expected, metal=False, points=points, query=batch)[0] == 0
