# Opt-in tiled kNN for ragged XYZ point clouds

Use `flat.knn_tiled` with sorted batch IDs or `pyg.knn_tiled` with CSR
offsets. Both return an MPS int64 tensor shaped `(2, E)`. Row zero
contains global query IDs in `y` and row one contains global reference
IDs in `x`. The two calls below describe three clouds with an empty
middle cloud.

```python
import torch
from mps_pointops import flat, pyg

x = torch.rand(1300, 3, device="mps")
y = torch.rand(10, 3, device="mps")
batch_x = torch.tensor([0] * 300 + [2] * 1000, device="mps")
batch_y = torch.tensor([0] * 4 + [2] * 6, device="mps")
ptr_x = torch.tensor([0, 300, 300, 1300], device="mps")
ptr_y = torch.tensor([0, 4, 4, 10], device="mps")

edges = flat.knn_tiled(x, y, 512, batch_x, batch_y)
via_ptr = pyg.knn_tiled(x, y, ptr_x, ptr_y, k=512)
assert torch.equal(edges, via_ptr)
assert edges.shape == (2, 4 * 300 + 6 * 512)
```

## Selection contract

* `x` and `y` are strided float32 XYZ tensors on the same MPS device.
  Lazy negatives are rejected. A nonempty search requires every input
  coordinate to be finite with magnitude at most 2⁶⁰. Selection is
  forward-only. Cosine search is unsupported. `num_workers` is accepted
  for call compatibility and has no scheduling effect.
* Batch vectors must be nondecreasing int32 or int64 vectors on MPS with
  nonnegative IDs. The optional `batch_size` includes empty slots.
  For multiple slots supply both vectors. The pointer API takes matching
  nondecreasing int64 MPS offsets starting at zero and ending at the two
  tensor lengths. Supply both pointers when providing `ptr_x`. Omitting
  `ptr_x` searches one cloud and ignores `ptr_y`, as in pyg-lib.
* For a nonnegative integer request `k`, cloud b has Nᵦ references and
  Mᵦ queries. Each query in it gets wᵦ = min(k, Nᵦ) edges. A cloud
  with no queries or references contributes no edges. Zero k gives an
  empty result. Batch metadata is checked even on empty searches.
* Results follow the original query order. Within each query the key
  is the computed float32 squared distance followed by global reference
  ID. Ties favor lower IDs. The [dense contract](knn-tiled.md) describes
  near ties and subnormal behavior. There is no padding or implicit
  self-exclusion.
* Widths through 256 use dense XYZ search, widths 257 through 1,024 use
  the tiled merge. For a given request, clouds with identical input
  lengths share one search. Adjacent equal shapes use views. Separated
  equal shapes are stacked, then the global edge order is restored.
  The implementation reads offsets on the host and checks the coordinate
  domain once before searching. CPU/MPS synchronization and packing
  costs can outweigh the savings on small workloads.

## Limits and migration

A request fails before search if a queried cloud needs more than 1,024
neighbors. For example, k=2,048 is valid for two clouds with 512 and
1,024 references each. A queried cloud with 1,025 references would
reject that same request. Each input has at most 1,000,000 points.
The batch has at most 4,096 slots. Active clouds together may scan at
most 2²⁴ query-reference pairs, computed as the sum of Mᵦ × Nᵦ
over clouds with positive widths.

The guard budgets 128 MiB in total for explicit output and workspace.
For P = len(x) + len(y), B batch slots and E = Σ Mᵦ wᵦ, the estimate
is `48 * P + 128 * (B + 1) + 1024 + 72 * E` bytes. It allows for
input copies and grouping, batch metadata, local distances and indices,
global rebasing, partial edges and concatenation. It excludes existing
inputs, Python objects, library internals, threadgroup memory and driver
caches. Actual allocation peaks vary.

Both calls are explicit Python entry points. `pyg.knn_tiled` accepts
the `pyg::knn` argument order without requiring global registration.
`pyg.register_mps()`, the torch_cluster shim and `flat.knn` retain
their existing effective width limit of `min(k, len(x)) <= 256`.
The default graph wrappers still request `k + 1` before removing self
edges with `loop=False`. On a 257-point graph this means a request
for 256 neighbors still exceeds that limit.

## Cost of grouping equal shapes

On an Apple M5 Pro with PyTorch 2.14.1 and macOS 26.5.2, grouping 32
identical clouds reduced the Safe median from 2.141 to 1.350 ms at
k=512. The extra peak tensor allocation grew from 4.05 to 5.50 MiB.
With 32 distinct shapes both schedules issued the same searches.

Each pair below reports **grouped / per cloud**. The control splits
each scheduled group into singletons and retains the same batch checks,
coordinate validation and global edge assembly. Timings cover the full
`flat.knn_tiled` call on resident inputs, synchronized before and after.
Each median uses 16 alternating trials after four warmups per schedule.

| Cloud shapes (references, queries) | Safe ms | Fast ms | Extra peak KiB |
| --- | ---: | ---: | ---: |
| 1 × (1025, 8) | 0.775 / 0.744 | 0.743 / 0.732 | 176.8 / 176.8 |
| 8 × (1025, 8) | 0.854 / 1.052 | 0.837 / 1.024 | 1408.8 / 1072.8 |
| 32 × (1025, 8) | 1.350 / 2.141 | 1.334 / 2.123 | 5633.2 / 4145.2 |
| 4 interleaved shapes × 8 | 1.653 / 2.941 | 1.661 / 2.937 | 3785.5 / 3723.8 |
| 32 distinct (1025–1056, 8) | 2.151 / 2.134 | 2.162 / 2.133 | 4145.2 / 4145.2 |
| 32 ragged slots, 20 active | 1.126 / 1.257 | 1.137 / 1.228 | 247.0 / 186.5 |

A separate call sampled the PyTorch allocation peak above resident
inputs, including outputs. Peaks matched across modes. The driver
snapshot is taken after the call and cannot establish a physical peak.
All flat calls and one `pyg.knn_tiled` call per case per mode matched
CPU stable sorting exactly on XYZ coordinates drawn in steps of 1/16.
These measurements cover scheduling only on this device.

[Safe data](../bench/results/flat-tiled-0.json) and
[Fast data](../bench/results/flat-tiled-1.json) include all shapes and
samples. To reproduce the recorded revision, save the
[benchmark](../bench/bench_flat_tiled_knn.py) outside the repository
and run from a clean checkout of `d35ace6` with fresh output paths.

```sh
for mode in 0 1; do
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=$mode \
    python ../bench_flat_tiled_knn.py --output "../flat-tiled-$mode.json"
done
```
