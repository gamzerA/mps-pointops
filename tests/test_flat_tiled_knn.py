"""Opt-in ragged XYZ search keeps global indices and per-cloud widths."""

import itertools

import pytest
import torch

from mps_pointops import flat, pyg
from mps_pointops import _flat_tiled_knn as tiled


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")


def test_aggregate_preflight_checks_cost_before_search():
    # Both individual searches fit but their combined cost exceeds the bound.
    with pytest.raises(ValueError, match="total query-reference pairs"):
        tiled._schedule([0, 500000, 1000000], [0, 20, 40], 512)
    with pytest.raises(ValueError, match="128 MiB"):
        tiled._schedule([0, 1024, 2048], [0, 1024, 2048], 1024)
    with pytest.raises(ValueError, match="1024"):
        tiled._schedule([0, 7, 1032], [0, 1, 2], 1025)
    assert tiled._schedule([0, 1, 1026], [0, 3, 3], 10000) == {(1, 3, 1): [0]}
    assert tiled._schedule([0, 1025], [0, 3], 0) == {}


def test_inputs_require_mps_and_nonnegative_k():
    x = torch.zeros((1, 3))
    for call in (flat.knn_tiled, pyg.knn_tiled):
        with pytest.raises(ValueError, match="MPS"):
            call(x, x, k=257)
        for k in (True, -1, 1.5):
            with pytest.raises(ValueError, match="non-negative integer"):
                call(x, x, k=k)
        with pytest.raises(NotImplementedError, match="cosine"):
            call(x, x, k=257, cosine=True)


def _batch(lengths, dtype=torch.long):
    return torch.tensor([b for b, n in enumerate(lengths) for _ in range(n)], dtype=dtype)


def _ptr(lengths):
    return torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="mps")


@mps
@pytest.mark.parametrize("k", [0, 256, 257, 512, 1024, 2048])
def test_mixed_widths_global_order_and_strided_views(k):
    # Repeated nonadjacent tiled shapes and empty, unmatched and short clouds.
    ns = [0, 2, 1024, 256, 257, 1024, 1025, 3]
    ms = [3, 2, 3, 2, 1, 3, 0, 0]
    generator = torch.Generator().manual_seed(743)
    x = torch.randint(-2, 3, (sum(ns), 3), generator=generator).float()
    y = torch.randint(-2, 3, (sum(ms), 3), generator=generator).float()
    bx, by = _batch(ns, torch.int32), _batch(ms)
    expected = flat.knn(x, y, k, bx, by, batch_size=len(ns))
    xm = torch.stack((x + 42, x), -1).flatten(1).to("mps")[:, 1::2]
    ym = torch.cat((torch.ones(2, 3), y)).to("mps")[2:]
    for actual in (
        flat.knn_tiled(xm, ym, k, bx.to("mps"), by.to("mps"), batch_size=len(ns)),
        pyg.knn_tiled(xm, ym, _ptr(ns), _ptr(ms), k),
    ):
        assert actual.device.type == "mps"
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@mps
def test_equal_shapes_share_one_tiled_launch(monkeypatch):
    x = torch.ones(3 * 3073, 3)
    x[3072::3073] = 0
    y = torch.zeros(3, 3)
    bx, by = _batch([3073] * 3), _batch([1] * 3)
    calls = []
    original = tiled._tiled_knn._search_checked

    def count(query, ref, width):
        calls.append((tuple(query.shape), tuple(ref.shape), width))
        return original(query, ref, width)

    monkeypatch.setattr(tiled._tiled_knn, "_search_checked", count)
    actual = flat.knn_tiled(x.to("mps"), y.to("mps"), 1024, bx.to("mps"), by.to("mps"))
    assert calls == [((3, 1, 3), (3, 3073, 3), 1024)]
    assert torch.equal(actual.cpu(), flat.knn(x, y, 1024, bx, by))


@mps
def test_empty_and_width_boundary():
    x = torch.zeros(1025, 3, device="mps")
    assert flat.knn_tiled(x[:0], x, 1025).shape == (2, 0)
    assert pyg.knn_tiled(x, x[:0], k=1025).shape == (2, 0)
    with pytest.raises(ValueError, match="1024"):
        flat.knn_tiled(x, x[:1], 1025)
    with pytest.raises(ValueError, match="256"):
        flat.knn(x, x[:1], 257)
    with pytest.raises(ValueError, match="256"):
        flat.knn_graph(x, 256, loop=False)
    assert torch.equal(pyg.knn_tiled(x, x[:1], k=257)[1].cpu(), torch.arange(257))


@mps
@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 2.0**61])
def test_domain_checked_once_even_for_small_widths(bad):
    x = torch.ones(6, 3, device="mps")
    x[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        flat.knn_tiled(x, x[2:], 257)
    with pytest.raises(ValueError, match="finite"):
        pyg.knn_tiled(x[2:], x, k=1)


@mps
def test_invalid_offsets_and_batch_size_before_large_allocation():
    x = torch.zeros(2, 3, device="mps")
    for ptr in ([1, 2], [0, 1], [0, 2, 1, 2]):
        bad = torch.tensor(ptr, device="mps")
        with pytest.raises(ValueError, match="CSR"):
            pyg.knn_tiled(x, x, bad, bad)
    with pytest.raises(ValueError, match="int64"):
        pyg.knn_tiled(x, x, _ptr([2]).int(), _ptr([2]))
    with pytest.raises(ValueError, match="batch slots"):
        flat.knn_tiled(x, x, 1, batch_size=2**35)
    huge = torch.tensor([0, 2**35], device="mps")
    with pytest.raises(ValueError, match="batch slots"):
        flat.knn_tiled(x, x, 1, huge, huge)
    with pytest.raises(ValueError, match="points per input"):
        flat.knn_tiled(x[:1].expand(1000001, -1), x, 1)


@mps
def test_per_cloud_limit_and_unmatched_queries():
    x = torch.zeros(257, 3, device="mps")
    y = torch.zeros(3, 3, device="mps")
    bx = _batch([1, 128, 128]).to("mps")
    by = torch.tensor([0, 2, 3], device="mps")
    edges = flat.knn_tiled(x, y, 257, bx, by)
    assert edges[0].cpu().tolist() == [0] + [1] * 128
    assert edges[1].cpu().tolist() == [0] + list(range(129, 257))
    assert torch.equal(edges, pyg.knn_tiled(x, y, _ptr([1, 128, 128, 0]), _ptr([1, 0, 1, 1]), 257))
    with pytest.raises(ValueError, match="256"):
        flat.knn(x, y, 257, bx, by)
