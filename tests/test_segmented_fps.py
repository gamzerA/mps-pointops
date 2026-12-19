"""Exact public FPS checks for the opt-in, two-dispatch segmented scheduler."""

from itertools import accumulate

import pytest
import torch

from mps_pointops import flat, furthest_point_sample, ops, reference
from mps_pointops._segmented_fps import _schedule


mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


def _ptr(lengths):
    return list(accumulate(lengths, initial=0))


def _clouds(lengths):
    # Small integer coordinates give exactly representable squared distances.
    generator = torch.Generator().manual_seed(1437)
    return torch.randint(-80, 81, (sum(lengths), 3), generator=generator).float()


def test_group_intervals_and_output_order():
    ptr = _ptr([0, 4097, 1, 0, 80000, 300, 0])
    out = _ptr([0, 3, 1, 0, 9, 3, 0])
    rows, owners = _schedule(ptr, out, global_indices=True)
    assert [s.batch for s in rows] == [4, 1, 5, 2]
    assert [s.output_start for s in rows] == [4, 0, 13, 3]
    assert [s.index_base for s in rows] == [4098, 0, 84098, 4097]
    assert owners == [0] * 20 + [1, 1, 2, 3]
    for i, s in enumerate(rows):
        assert owners[s.first_group:s.end_group] == [i] * ((s.length + 4095) // 4096)


@pytest.mark.parametrize("ptr,out", [
    ([1, 3], [0, 2]), ([0, 1, 2], [0, 1]), ([0, 0], [0, 1]),
    ([0, 3, 2], [0, 1, 1]), ([0, 1], [0, -1]), ([0, 2**32], [0, 2]),
])
def test_invalid_schedule(ptr, out):
    with pytest.raises(ValueError):
        _schedule(ptr, out, global_indices=True)


def test_flat_strategy_validation_on_cpu():
    x = _clouds([3, 0, 7])
    kwargs = dict(ptr=[0, 3, 3, 10], random_start=False)
    with pytest.raises(ValueError, match="strategy"):
        flat.fps(x, **kwargs, strategy="other")
    assert torch.equal(flat.fps(x, **kwargs), flat.fps(x, **kwargs, strategy="multigroup"))


@mps
@pytest.mark.parametrize("lengths,ratio", [
    ([1000, 80000], 1 / 2048), ([8193, 8193, 8193], 1 / 256),
    ([0, 4095, 1, 4096, 0, 4097, 2, 0], 1 / 512),
    ([2, 0, 5, 1], 2.5), ([0, 3, 0, 15], 1 / 64), ([0, 0], 1), ([2, 8], 0),
])
def test_ragged_indices_match_both_paths(lengths, ratio):
    ptr = _ptr(lengths)
    x = _clouds(lengths)
    expected = flat.fps(x, ptr=ptr, ratio=ratio, random_start=False)
    # A storage offset and non-unit stride exercise the public input conversion.
    device_x = x.repeat_interleave(2, dim=0).to("mps")[1::2]
    offsets = torch.tensor(ptr, dtype=torch.int32, device="mps")
    legacy = flat.fps(device_x, ptr=offsets, ratio=ratio, random_start=False)
    selected = flat.fps(device_x, ptr=offsets, ratio=ratio, random_start=False, strategy="multigroup")
    assert selected.dtype == torch.long and selected.device.type == "mps"
    assert torch.equal(selected.cpu(), expected)
    assert torch.equal(selected.cpu(), legacy.cpu())


@mps
def test_flat_random_start_matches_original_batch_order():
    lengths = [3, 0, 9000, 1, 1024]
    batch = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).to("mps")
    x = _clouds(lengths).to("mps")
    saved = torch.mps.get_rng_state()
    try:
        torch.mps.manual_seed(921)
        expected = flat.fps(x, batch, ratio=1 / 512, strategy="single")
        torch.mps.manual_seed(921)
        actual = flat.fps(x, batch, ratio=1 / 512, strategy="multigroup")
    finally:
        torch.mps.set_rng_state(saved)
    assert torch.equal(actual.cpu(), expected.cpu())


@mps
@pytest.mark.parametrize("skip", [False, True])
def test_dense_ties_across_chunks_all_skipped_and_nonzero_start(skip):
    xyz = torch.zeros(3, 8194, 3)
    xyz[0, 2, 0] = 2
    xyz[0, 4097, 0] = -2
    xyz[0, 8193, 1] = 2
    xyz[1, 4098, 1] = 3
    xyz[1, 1, 1] = 1
    # Third cloud contains only zeros. Local index 0 repeats after the start.
    reference_idx = reference.furthest_point_sample(xyz, 12, 77, skip)
    x = xyz.repeat_interleave(2, dim=1).to("mps")[:, 1::2]
    actual = furthest_point_sample(x, 12, 77, skip, strategy="multigroup")
    assert actual.dtype == torch.long and actual.shape == (3, 12)
    assert torch.equal(actual.cpu(), reference_idx)
    assert torch.equal(actual.cpu(), furthest_point_sample(x, 12, 77, skip).cpu())
    assert actual[0, 1].item() == 2
    assert actual[2].cpu().tolist() == [77] + [0] * 11


@mps
def test_second_pass_strides_across_more_than_256_chunks():
    # Group 256 holds the farthest point. The preceding singleton shifts
    # all three global indices selected from the large segment.
    n = 256 * 4096 + 1
    x = torch.zeros(n + 1, 3)
    x[2, 1] = 1
    x[-1, 2] = 4
    kwargs = dict(ptr=[0, 1, n + 1], ratio=1 / (1 << 19), random_start=False)
    actual = flat.fps(x.to("mps"), strategy="multigroup", **kwargs)
    assert actual.cpu().tolist() == [0, 1, n, 2]


@mps
def test_finished_clouds_leave_both_dispatch_grids(monkeypatch):
    library = ops._library("fps_segmented")
    launched = []

    class Trace:
        def fps_segment_update(self, *args, **kwargs):
            launched.append(("update", kwargs["threads"] // kwargs["group_size"]))
            library.fps_segment_update(*args, **kwargs)

        def fps_segment_reduce(self, *args, **kwargs):
            launched.append(("reduce", kwargs["threads"] // kwargs["group_size"]))
            library.fps_segment_reduce(*args, **kwargs)

    monkeypatch.setattr(ops, "_library", lambda name: Trace())
    lengths = [4096, 0, 8192, 1, 4097]
    x = _clouds(lengths)
    kwargs = dict(ptr=_ptr(lengths), ratio=1 / 2048, random_start=False)
    result = flat.fps(x.to("mps"), strategy="multigroup", **kwargs)
    assert torch.equal(result.cpu(), flat.fps(x, **kwargs))
    # Requested counts 2, 0, 4, 1 and 3. Chunks per cloud 1, 0, 2, 1 and 2.
    assert launched == [
        ("update", 6), ("reduce", 3),
        ("update", 4), ("reduce", 2),
        ("update", 2), ("reduce", 1),
    ]
