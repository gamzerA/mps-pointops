# Experimental tiled feature kNN

Use the explicit entry point for dense float32 MPS features. The ordinary
`knn`, flat and PyG calls keep their existing execution paths.

```python
from mps_pointops.feature_knn import tiled_knn

distance, index = tiled_knn(query, ref, k=20)
```

Inputs are `[B,M,D]` and `[B,N,D]` with `D=64` or `128` and
`0 <= k <= min(N,256)`. This forward-only search returns float32 Euclidean
distances and int64 local indices of shape `[B,M,k]`. It uses the
[direct feature search contract](feature-knn.md), including exact ties by
lowest reference index and Safe Math padding of invalid candidates.
The kernel reads raw storage. Inputs with a lazy negative bit raise
`TypeError` because a contiguous view can still carry a deferred sign.

The kernel reads groups of four features directly from `[B,N,D]` using
scalar-aligned `packed_float4` loads. Only noncontiguous inputs require a
contiguous copy. One SIMD group computes two query rows for k up to 32 and
one for larger k. Each reference feature load contributes to all active
rows in the tile. Each lane accumulates
coordinate differences in increasing dimension order with FP contraction
disabled. It ranks the squared distances before applying the square root.

The running list consists of `ceil(k/32)` pages of 32 keys. A new tile can
be discarded when no key precedes the current kth key. Otherwise a bitonic
network sorts the tile in descending order. Against each ascending page,
pairwise minima and maxima split the union into two bitonic halves. The
group keeps the lower half sorted ascending and sends the upper half
descending to the next page. Only the first k final entries are returned.
No full pairwise distance matrix is stored.

## Reproduce

From a clean checkout with PyTorch and NumPy installed, choose an unused
output path outside the tree for each run.

```bash
for mode in 0 1; do
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=$mode \
    python -m pytest -q tests/test_feature_knn_tiled.py tests/test_feature_knn.py
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=$mode \
    python bench/bench_tiled_feature_knn.py --output "../feature-tiled-$mode.json"
done
```

The benchmark requires exact agreement with the existing direct Metal
outputs on its seeded fixtures. It reports differences from MPS
`cdist+topk` separately because that path can use another distance
expression. It rotates the order of synchronized resident calls, includes
workspace and output allocation, and excludes initial compilation and input
transfer. No performance threshold or automatic selection is implied.

## M5 Pro measurements, 2026-12-19

The table gives synchronized per-call medians in milliseconds on one
Apple M5 Pro, macOS 26.5.2, Python 3.12.13 and PyTorch 2.14.1. Each run
used contiguous float32 inputs, `B=1`, `Q=N`, `k=20`, five warmups and 30
samples per method. All three calls ran on MPS with fallback disabled.
The seed was 1601 plus D. The query and reference byte hashes match across
both implementations and both math modes for each shape.

- Run A at `1701d7fb788e1eda86910d4fd5f2ecb26b29ddd5` packed a fresh
  `[B,D,N]` copy per call and processed four queries per group at k=20.
  Its tiled median exceeded the corresponding direct median in all 12 rows.
  [Safe A](../bench/results/2026-12-19-apple-m5-pro-feature-tiled-1701d7f-safe.json)
  and [Fast A](../bench/results/2026-12-19-apple-m5-pro-feature-tiled-1701d7f-fast.json)
  include the original control timings and all samples.
- Run B at `bb9cdaddf13294486619b485421d487a5f4e742e` used the vector
  loads and two-query tile described above. Both changes were made together,
  so their individual contributions remain unmeasured.
  [Safe B](../bench/results/2026-12-19-apple-m5-pro-feature-tiled-bb9cdad-safe.json)
  and [Fast B](../bench/results/2026-12-19-apple-m5-pro-feature-tiled-bb9cdad-fast.json)
  include the second set of direct and `cdist+topk` controls.

Ratios divide each **run B** control median by its tiled median before
rounding. The last column counts differing neighbor slots between
`cdist+topk` and direct Metal. Tiled and direct Metal returned equal
indices and distances at zero tolerance for every measured input in both runs.

| Mode | N | D | Direct A | Tiled A | Direct B | Tiled B | cdist+topk B | Direct/tiled B | cdist/tiled B | cdist slots differing B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Safe | 64 | 64 | 0.233 | 0.357 | 0.214 | 0.172 | 0.488 | 1.24× | 2.84× | 0 |
| Safe | 64 | 128 | 0.215 | 0.304 | 0.245 | 0.169 | 0.357 | 1.44× | 2.11× | 0 |
| Safe | 1,024 | 64 | 0.621 | 0.850 | 0.636 | 0.433 | 0.815 | 1.47× | 1.88× | 2 |
| Safe | 1,024 | 128 | 1.074 | 1.915 | 1.041 | 0.555 | 1.017 | 1.87× | 1.83× | 0 |
| Safe | 2,048 | 64 | 2.105 | 2.260 | 1.898 | 1.038 | 3.275 | 1.83× | 3.16× | 2 |
| Safe | 2,048 | 128 | 4.019 | 4.221 | 3.706 | 1.623 | 3.426 | 2.28× | 2.11× | 2 |
| Fast | 64 | 64 | 0.193 | 0.247 | 0.215 | 0.162 | 0.384 | 1.33× | 2.36× | 0 |
| Fast | 64 | 128 | 0.205 | 0.287 | 0.235 | 0.176 | 0.343 | 1.34× | 1.95× | 0 |
| Fast | 1,024 | 64 | 0.623 | 0.807 | 0.634 | 0.426 | 0.844 | 1.49× | 1.98× | 2 |
| Fast | 1,024 | 128 | 1.079 | 1.686 | 1.060 | 0.534 | 0.854 | 1.99× | 1.60× | 0 |
| Fast | 2,048 | 64 | 2.112 | 2.305 | 1.963 | 0.994 | 3.056 | 1.97× | 3.07× | 2 |
| Fast | 2,048 | 128 | 4.100 | 4.427 | 3.783 | 1.590 | 3.455 | 2.38× | 2.17× | 2 |

The measurements cover these random inputs on this device. They leave
other k values, noncontiguous input costs, power-state variability,
model accuracy and end-to-end DGCNN latency open. The correctness tests
also exercise offset and strided inputs, empty shapes, ties across page
boundaries and all eight page counts. The two test files above passed
52 tests in Safe Math and 50 in Fast Math, which skipped two Safe-only
nonfinite-input cases.
