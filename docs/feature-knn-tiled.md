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
