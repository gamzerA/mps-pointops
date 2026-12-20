"""Research-only checks for the Chamfer gradient ablation."""

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "bench_chamfer_segments.py"
spec = importlib.util.spec_from_file_location("bench_chamfer_segments", SCRIPT)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
DEVICES = ["cpu", pytest.param("mps", marks=mps)]


@pytest.mark.parametrize("batch,n,full", [
    (0, 1, False), (1, 0, False), (1, 65537, False),
    (5, 65536, False), (2, 65536, True),
])
def test_guard_rejects_oversized_cases(batch, n, full):
    with pytest.raises(ValueError):
        bench.guard(batch, n, full)
    bench.guard(1, 65536, True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", bench.PATTERNS)
def test_fixed_maps_and_bidirectional_gradients(device, pattern):
    cpu = bench.fixture(2, 67, pattern)
    x, y, xy, yx = cpu
    distance = (x[:, :, None].double() - y[:, None].double()).square().sum(-1)
    assert torch.equal(distance.argmin(-1), xy)
    assert torch.equal(distance.argmin(1), yx)
    data = tuple(t.to(device) for t in cpu)
    expected = bench.oracle(cpu)
    for reducer in (bench.native, bench.grouped):
        bench.errors(bench.gradient_pair(*data, reducer), expected[1:])
    if device == "mps":
        bench.verify_full(data, expected)
        for reducer in (bench.native, bench.grouped):
            bench.errors(bench.full_loss(data[0], data[1], reducer), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_isolated_segments_preserve_small_values_and_zero_empty_rows(device):
    # A global prefix followed by subtraction would erase the small values.
    source = torch.tensor([[[2**29, -(2**28), 2**30], [1, 2, 3], [2, 3, 4], [1, 1, 1]],
                           [[0, 2, 3], [1, 0, 3], [3, 1, 0], [1, 2, 1]]], dtype=torch.float32)
    index = torch.tensor([[0, 3, 2, 3], [1, 1, 1, 1]])
    expected = bench.native(index, source.double()).float()
    assert expected[0, 3].tolist() == [2, 3, 4]
    actual = bench.grouped(index.to(device), source.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_nonuniform_signed_contributions_and_strided_inputs(device):
    generator = torch.Generator().manual_seed(1529)
    values = torch.randint(-64, 65, (3, 2050, 3), generator=generator).float()
    index = torch.randint(0, 87, (3, 2050), generator=generator)
    expected = bench.native(index[:, ::2], values[:, ::2].double()).float()
    result = bench.grouped(index.to(device)[:, ::2], values.to(device)[:, ::2])
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
