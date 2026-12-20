# Sorted gradient accumulation for squared-L2 Chamfer

**Keep native PyTorch scatter on M5 Pro.** In this experiment, the native
fixed-map gradient median was lower than the sorted candidate in all 24
cases. The [earlier M1 fan-in study](chamfer-large-contention-2026-10-02.md)
motivates a separate M1 comparison. These measurements do not identify a
hardware cause or predict the outcome on M1.

## Experiment

The [probe](../bench/bench_chamfer_segments.py) and its
[Metal kernel](../bench/chamfer_segments.metal) live in the benchmark
directory. The package API and dispatch are unchanged.

For two equally sized 3D clouds, let `a` be the nearest y indices for x and
`b` the reverse map. For batch size B and N points in each cloud, the
two mean squared-distance contributions are

```text
dx[i] = 2 (x[i] - y[a[i]]) / (B N)
dy[j] = 2 (y[j] - x[b[j]]) / (B N)
grad_x[i] = dx[i] - sum(dy[j] for j where b[j] == i)
grad_y[j] = dy[j] - sum(dx[i] for i where a[i] == j)
```

The native path uses `scatter_add_`. The candidate stable-sorts destinations
within each batch row and uses `searchsorted` at all N+1 boundaries. One
32-lane SIMD group accumulates the three components of each destination and
writes its result once. Empty rows get zero. Each sum starts from zero at
the segment boundary. This avoids subtracting two global prefixes, which
can erase small contributions after an unrelated segment with a large sum.
The shader requests safe math for this accumulation in both process modes.
The reduction order differs from native scatter. Cancellation *within* a
segment remains possible.

- **Fixed gradient** measures both directional gradient calculations,
  including gathering, scaling, allocation, accumulation and combining the
  two contributions. The maps are resident. Each grouped call pays for both
  sorts, offsets and reduction kernels.
- **Full loss** recomputes nearest neighbors in each direction using the
  package's Metal search, computes the bidirectional loss and calls
  `torch.autograd.grad`. The two variants share a restricted benchmark
  wrapper. The public `chamfer_distance` loss and gradients are checked
  separately outside timing. Neither timing measures public API validation.
- The CPU oracle differentiates the fixed-map objective in float64. Every
  measured output, warmup and initial check must satisfy `rtol=5e-4`,
  `atol=2e-6`. With `--full-loss`, the probe also checks both MPS nearest
  maps exactly against the analytic indices. JSON `max_abs_errors` arrays
  contain the maxima over calls in the order `[grad_x, grad_y]` or
  `[loss, grad_x, grad_y]`. The [unit tests](../tests/test_chamfer_segments_probe.py)
  additionally cover mixed signs, all three channels, two or more batch
  rows, noncontiguous inputs, empty destinations and a large preceding sum.
- Synthetic input patterns are an ordered bijection, a random permutation,
  mixed fan-in (the first 7/8 of points map to zero, the rest map to
  themselves) and concentrated fan-in (all points map to zero). Both maps
  have the same pattern. Timed coordinates vary on one axis. The experiment
  does not cover arbitrary training workloads, unequal lengths, padding,
  weights, normals, L1 or higher derivatives.

## M5 Pro observations

[Safe JSON](../bench/results/2026-12-19-chamfer-segments-7dd8642/safe.json)
and [Fast JSON](../bench/results/2026-12-19-chamfer-segments-7dd8642/fast.json)
were measured on clean `7dd864285a34ce5ff6132da8ede48ecd81de0cba`, M5 Pro
48 GiB, macOS 26.5.2, Python 3.12 and PyTorch 2.14.1. Each mode ran in a
fresh process with MPS fallback disabled. B=1. Values below are median
synchronized host wall milliseconds for 65,536 points. Each method ran
two warmups and six measured calls with alternating order and resident
inputs. Checks and host readback are outside timing.

| Math | Pattern | Native gradient | Grouped gradient | Native full loss | Grouped full loss |
| --- | --- | ---: | ---: | ---: | ---: |
| Safe | Uniform | 0.529 | 0.748 | 106.379 | 112.717 |
| Safe | Random | 0.498 | 0.788 | 109.259 | 113.289 |
| Safe | Mixed | 1.375 | 2.277 | 103.120 | 107.635 |
| Safe | Concentrated | 0.754 | 2.054 | 105.760 | 109.646 |
| Fast | Uniform | 0.513 | 0.927 | 106.361 | 109.018 |
| Fast | Random | 0.458 | 0.848 | 105.989 | 109.880 |
| Fast | Mixed | 1.706 | 2.606 | 107.073 | 109.424 |
| Fast | Concentrated | 0.661 | 2.896 | 105.095 | 111.335 |

All 24 cases across the three sizes and two modes passed the numerical
checks. The largest observed absolute coordinate gradient differences
against the CPU oracle across both benchmark wrappers were 1.49e-4
(native, rounded up) and 6.86e-8 (grouped, rounded up). The native full-loss
median was lower in 22 cases. In the other two cases, random permutations
at N=16,384, the grouped full-loss median was lower by less than 1%.
These measurements establish neither a statistical ranking at those small
differences nor general gradient error bounds.

## Reproduction and limits

Use a clean checkout and new output paths. The default fixed-gradient mode
requires no quadratic search. For a first M1 run, omit `--full-loss` and
start at `--sizes 2048`. Reproduce the full matrix separately as follows.

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
for mode in 0 1; do
  PYTORCH_MPS_FAST_MATH=$mode python -m pytest -q tests/test_chamfer_segments_probe.py
  PYTORCH_MPS_FAST_MATH=$mode python bench/bench_chamfer_segments.py \
    --sizes 2048 16384 65536 --full-loss --output "../chamfer-segments-$mode.json"
done
```

The probe caps each cloud at 65,536 points, total points per side at
262,144 and full-search work at 8,589,934,592 pairs per bidirectional
search. It checks MPS driver allocation against 2 GiB at case boundaries.
These samples cannot detect every transient allocation. The two
algorithms use linear-size tensors and never construct a dense N×N matrix.
