"""Research-only paired native and sorted reductions for 3D Chamfer gradients.

Default timings cover the entire fixed-neighbor gradient calculation. The
optional --full-loss comparison recomputes the two nearest-neighbor searches
and measures the same restricted loss and autograd wrapper for both reducers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
METAL = Path(__file__).with_name("chamfer_segments.metal")
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from mps_pointops.chamfer import _nearest_mps, chamfer_distance  # noqa: E402

PATTERNS = ("uniform", "random", "mixed", "concentrated")
RTOL, ATOL = 5e-4, 2e-6
MAX_POINTS = 65536
MAX_TOTAL_POINTS = 262144
MAX_SEARCH_PAIRS = 2 * MAX_POINTS**2


def guard(batch, n, full_loss=False):
    if batch < 1 or not 1 <= n <= MAX_POINTS or batch * n > MAX_TOTAL_POINTS:
        raise ValueError("require positive B, 1 <= N <= 65536 and B*N <= 262144")
    if full_loss and 2 * batch * n**2 > MAX_SEARCH_PAIRS:
        raise ValueError("full loss exceeds the bidirectional search pair cap")


def fixture(batch, n, pattern, seed=8042):
    """CPU tensors with an analytic nearest map. No dense distance matrix."""
    guard(batch, n)
    if pattern not in PATTERNS:
        raise ValueError("unknown pattern")
    rows = torch.arange(n)
    xy = rows.repeat(batch, 1)
    if pattern == "random":
        for b in range(batch):
            xy[b] = torch.randperm(n, generator=torch.Generator().manual_seed(seed + b))
    yx = xy.argsort(dim=1)
    x = torch.zeros((batch, n, 3))
    y = torch.zeros_like(x)
    x[:, :, 0] = 4 * xy.float() + 0.5
    y[:, :, 0] = 4 * rows.float()
    # Match the earlier concentration probe. In the mixed fixture, 7/8 of
    # points target zero while the remaining points retain one-to-one maps.
    hot = n if pattern == "concentrated" else 7 * n // 8 if pattern == "mixed" else 0
    if hot:
        x[:, :hot, 0] = 0.5 + rows[:hot].float() / 1_000_000
        y[:, :hot, 0] = -rows[:hot].float() / 1_000_000
        xy[:, :hot] = yx[:, :hot] = 0
    return x, y, xy, yx


def native(index, source):
    return torch.zeros_like(source).scatter_add_(1, index[..., None].expand_as(source), source)


@cache
def _shader():
    from mps_pointops._ball_query_mps import _check_simd_width

    _check_simd_width()
    return torch.mps.compile_shader(METAL.read_text())


def grouped(index, source):
    """Inputs are validated fixed-neighbor maps and float32 3-vectors."""
    batch, n = index.shape
    keys, order = torch.sort(index, dim=1, stable=True)
    boundaries = torch.arange(n + 1, device=index.device).repeat(batch, 1)
    offsets = torch.searchsorted(keys, boundaries)
    if source.device.type == "cpu":
        values = source.gather(1, order[..., None].expand_as(source))
        return torch.segment_reduce(values, "sum", offsets=offsets, axis=1)

    out = torch.empty_like(source, memory_format=torch.contiguous_format)
    _shader().chamfer_segment_sum(
        source.contiguous(), order.contiguous(), offsets.contiguous(), out,
        n, batch, threads=((batch * n + 7) // 8) * 256, group_size=256,
    )
    return out


def gradient_pair(x, y, xy, yx, reducer):
    """Both directions of mean squared-L2 Chamfer for equal, nonempty clouds."""
    scale = 2 / (x.shape[0] * x.shape[1])
    dx = (x - y.gather(1, xy[..., None].expand_as(x))) * scale
    dy = (y - x.gather(1, yx[..., None].expand_as(y))) * scale
    return dx + reducer(yx, -dy), dy + reducer(xy, -dx)


class _Directed(torch.autograd.Function):
    """Benchmark-only fixed contract shared by both full-loss variants."""

    @staticmethod
    def forward(ctx, x, y, lengths, reducer):
        distance, index = _nearest_mps(x, y, lengths, lengths)
        ctx.save_for_backward(x, y, index)
        ctx.reducer = reducer
        return distance

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, y, index = ctx.saved_tensors
        dx = (x - y.gather(1, index[..., None].expand_as(x))) * (2 * grad[..., None])
        return dx, ctx.reducer(index, -dx), None, None


def full_loss(x, y, reducer):
    x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
    lengths = torch.full((len(x),), x.shape[1], dtype=torch.long, device=x.device)
    dx = _Directed.apply(x, y, lengths, reducer)
    dy = _Directed.apply(y, x, lengths, reducer)
    loss = (dx.mean(1) + dy.mean(1)).mean()
    return loss.detach(), *torch.autograd.grad(loss, (x, y))


def oracle(cpu):
    """CPU float64 differentiation through the two gather operations."""
    x, y, xy, yx = cpu
    x, y = x.double().requires_grad_(), y.double().requires_grad_()
    dxy = x - y.gather(1, xy[..., None].expand_as(x))
    dyx = y - x.gather(1, yx[..., None].expand_as(y))
    loss = (dxy.square().sum(-1) + dyx.square().sum(-1)).mean()
    return loss.detach(), *torch.autograd.grad(loss, (x, y))


def errors(result, expected):
    maxima = []
    for tensor, target in zip(result, expected, strict=True):
        actual = tensor.detach().cpu().double()
        torch.testing.assert_close(actual, target.double(), rtol=RTOL, atol=ATOL)
        maxima.append(float((actual - target).abs().max()))
    return maxima


def verify_full(data, expected):
    x, y, xy, yx = data
    lengths = torch.full((len(x),), x.shape[1], dtype=torch.long, device=x.device)
    for a, b, ids in ((x, y, xy), (y, x, yx)):
        _, measured = _nearest_mps(a, b, lengths, lengths)
        torch.testing.assert_close(measured.cpu(), ids.cpu(), rtol=0, atol=0)
    x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
    public, _ = chamfer_distance(x, y)
    return errors((public, *torch.autograd.grad(public, (x, y))), expected)


def _snapshot():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError("a clean checkout is required")
    files = [Path(__file__).resolve(), METAL.resolve(),
             ROOT / "mps_pointops/chamfer.py", ROOT / "mps_pointops/_ball_query_mps.py",
             ROOT / "mps_pointops/kernels/chamfer_nn.metal"]
    return {
        "commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
        "dirty": False,
        "sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in files},
    }


def _timed_pair(calls, expected, args):
    samples = {name: [] for name in calls}
    maxima = {name: errors(fn(), expected) for name, fn in calls.items()}
    for step in range(-args.warmups, args.repeats):
        for name in (list(calls) if step % 2 == 0 else list(calls)[::-1]):
            torch.mps.synchronize()
            start = time.perf_counter_ns()
            result = calls[name]()
            torch.mps.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            maxima[name] = [max(a, b) for a, b in zip(maxima[name], errors(result, expected))]
            del result
            if step >= 0:
                samples[name].append(elapsed)
    return {
        name: {"median_ms": statistics.median(times), "samples_ms": times,
               "max_abs_errors": maxima[name]} for name, times in samples.items()
    }


def _driver_guard():
    value = torch.mps.driver_allocated_memory()
    if value > 2 * 2**30:
        raise RuntimeError("MPS driver allocation exceeds 2 GiB")
    return value


def _case(args, n, pattern):
    _driver_guard()
    cpu = fixture(args.batch, n, pattern, args.seed)
    expected = oracle(cpu)
    data = tuple(t.to("mps") for t in cpu)
    x, y, xy, yx = data
    row = {
        "pattern": pattern, "n": n, "batch": args.batch,
        "max_fanin": [int(torch.bincount(ids[0]).max()) for ids in cpu[2:]],
        "sha256": {name: hashlib.sha256(t.numpy().tobytes()).hexdigest()
                   for name, t in zip(("x", "y", "xy", "yx"), cpu)},
        "fixed_gradient": _timed_pair({
            "native": lambda: gradient_pair(x, y, xy, yx, native),
            "grouped": lambda: gradient_pair(x, y, xy, yx, grouped),
        }, expected[1:], args),
    }
    if args.full_loss:
        row["public_max_abs_errors"] = verify_full(data, expected)
        row["exact_nearest_maps"] = True
        row["full_loss"] = _timed_pair({
            "native": lambda: full_loss(x, y, native),
            "grouped": lambda: full_loss(x, y, grouped),
        }, expected, args)
    row["driver_bytes_after_case"] = _driver_guard()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2048, 16384])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seed", type=int, default=8042)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--full-loss", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        parser.error("choose a new output JSON file")
    if args.warmups < 0 or args.repeats <= 0:
        parser.error("warmups must be nonnegative and repeats positive")
    for size in args.sizes:
        guard(args.batch, size, args.full_loss)
    mode = os.getenv("PYTORCH_MPS_FAST_MATH")
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or mode not in ("0", "1"):
        parser.error("set PYTORCH_ENABLE_MPS_FALLBACK=0 and PYTORCH_MPS_FAST_MATH=0 or 1")
    if not torch.backends.mps.is_available():
        parser.error("MPS device required")
    source = _snapshot()
    report = {
        "date_utc": datetime.now(timezone.utc).isoformat(), "source": source,
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "torch": str(torch.__version__), "python": platform.python_version(),
        "macos": platform.mac_ver()[0], "fast_math": mode, "fallback": "0",
        "rtol": RTOL, "atol": ATOL, "oracle": "CPU float64 fixed-map gather autograd",
        "method": "MPS resident inputs, synchronized host ms, alternating order, sort and grouping included",
        "parameters": {k: v for k, v in vars(args).items() if k != "output"},
        "cases": [_case(args, n, pattern) for n in args.sizes for pattern in PATTERNS],
    }
    if source != _snapshot():
        raise RuntimeError("benchmark source changed during execution")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(report['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
