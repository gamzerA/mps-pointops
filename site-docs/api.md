# Public API and bounded research paths

Signatures below refer to the current repository source. Install a tagged release
for a frozen package snapshot. Unless stated otherwise, MPS coordinate kernels
use float32 inputs and keep their outputs on the input device.

## Dense tensors

| Call | Input | Result | Boundary |
| --- | --- | --- | --- |
| `furthest_point_sample(xyz, npoint, start_idx=0, skip_near_origin=False, *, strategy="auto")` | `[B,N,3]` | `[B,npoint]` int64 indices | Exact smaller-index tie rule. Explicit `multigroup` supports experimental segmented dispatch for multiple clouds. Automatic selection is limited to the measured single-cloud M5 Pro policy. |
| `knn(query, ref, k)` | `[B,Q,D]`, `[B,N,D]`, `D>=1` | Euclidean float32 distances and int64 indices, each `[B,Q,k]` | MPS `k<=256`; ties use the smaller reference index. Neighbor selection has no coordinate gradient. |
| [`knn_tiled(query, ref, k)`](https://github.com/gamzerA/mps-pointops/blob/main/docs/knn-tiled.md) | MPS float32 `[B,Q,3]`, `[B,N,3]` | Euclidean distances and local indices, each `[B,Q,k]` | Forward-only, `257 <= k <= min(N,1024)`, at most 2²⁴ pairs and 128 MiB for explicit output and tensor workspace. |
| `ball_query(query, ref, radius, K)` | `[B,Q,3]`, `[B,N,3]` | Squared float32 distances and int64 indices, each `[B,Q,K]` | Strict radius, first `K` **in input order**, `(0,-1)` padding. Selected distances propagate coordinate gradients. |
| `three_nn(unknown, known)` | `[B,N,3]`, `[B,M,3]` | Euclidean float32 distances and int32 indices, each `[B,N,3]` | Requires at least three known points for nonempty queries. Selection and distances do not differentiate coordinates. |
| `three_interpolate(features, indices, weights)` | `[B,C,M]`, `[B,N,3]`, `[B,N,3]` | Float32 features `[B,C,N]` | Caller supplies weights. Backward accumulates feature gradients; requested weight gradient is zero by the PointNet++ wrapper contract. |
| `chamfer_distance(x, y, ..., norm=2, ...)` | `[B,P,D]`, `[B,Q,D]` | Loss and optional normal loss | Bounded PyTorch3D-style subset: `norm=1` or `2`, optional lengths/weights/reductions; normals only for `D=3`. MPS float32. Check the [contract](https://github.com/gamzerA/mps-pointops/blob/main/docs/chamfer-contract.md) before assuming a particular `Pointclouds` or reduction combination. |

The experimental [`mps_pointops.feature_knn.tiled_knn(query, ref, k)`](https://github.com/gamzerA/mps-pointops/blob/main/docs/feature-knn-tiled.md)
takes dense float32 MPS tensors with D=64 or 128 and
`0 <= k <= min(N, 256)`. It returns the same shapes and dtypes as dense
kNN. It is forward-only and requires materialized signs. See the
[migration notes](migration.md) for view and offset restrictions.

The separate `mps_pointops.pytorch3d.ball_query` adapter accepts the documented
PyTorch3D argument names and returns a `KNN(dists, idx, knn)` tuple. Its input
and dimensional scope is narrower than all of PyTorch3D. The
[Ball Query contract](https://github.com/gamzerA/mps-pointops/blob/main/docs/ball-query-math.md)
specifies dtype, padding, lengths, backward, and the cube-filter hint.

## Flat tensors and graph adapters

`mps_pointops.flat.fps`, `.knn`, and `.radius` accept `[total_points,D]`
coordinates with batch vectors or offsets. Their edge result is `[2,E]` with
row 0 holding global query indices and row 1 holding global reference indices.
`flat.fps` instead returns global sample indices. Use `strategy="multigroup"`
to try [segmented FPS](https://github.com/gamzerA/mps-pointops/blob/main/docs/segmented-fps.md)
on uneven cloud sizes. The default retains a single threadgroup per cloud.
`flat.knn` accepts feature
dimension `D>=1`, while `flat.radius` is 3D. MPS effective kNN width above 256
raises an error rather than copying the work to CPU. Flat radius uses the
`torch_cluster` threshold rule, which differs by one ULP from dense Ball Query
for some decimal radii. See [numerical contracts](numerical.md).

Use [`flat.knn_tiled(x, y, k, batch_x, batch_y)` or
`pyg.knn_tiled(x, y, ptr_x, ptr_y, k=k)`](https://github.com/gamzerA/mps-pointops/blob/main/docs/flat-tiled-knn.md)
for MPS float32 XYZ searches with up to 1,024 neighbors per queried cloud.
Both return global edges in query order. Empty segments produce no edges.
The input and workspace limits apply across the entire batch.

The opt-in `mps_pointops.compat` shim and `mps_pointops.pyg` registration cover
documented subsets of `torch_cluster` and PyG 2.8 operators. They are not a
promise that arbitrary imports, versions, or models are drop-in compatible.
The pinned [compatibility matrix](https://github.com/gamzerA/mps-pointops/blob/main/docs/phase3-compatibility-matrix.md)
states the tested calls.

## Voxel and spatial modules

`mps_pointops.voxel.voxelize(pos, size, batch=None, *, start=None, end=None)`
returns compact cell rows, inverse indices, and CSR mappings. The
`voxel_downsample(..., features=None, feature_reduce="mean",
pool_backend="index_add")` path aggregates positions and optional features;
`pool_backend="fused_csr"` is an **experimental opt-in** MPS reducer. Integer
cell maps have an exact ordering contract; floating-point reductions are
compared with tolerances. See the [voxel contract](https://github.com/gamzerA/mps-pointops/blob/main/docs/voxel-api-contract.md).

`SpatialIndex(points, backend="auto")` borrows one `[N,3]` cloud and exposes
`.knn(query, k)` and `.ball_query(query, radius, K)`. Its explicit BVH path is
**experimental opt-in scope** in v1.0.0, limited to MPS float32, `N<=1,000,000`,
`K<=32`, bounded finite coordinates, and Safe Math explicitly set before
Python starts. Automatic routing uses the BVH only for a narrow measured M5
Pro kNN case; other calls retain the scan path. Read the
[spatial API contract](https://github.com/gamzerA/mps-pointops/blob/main/docs/spatial-api-v090.md).

The sparse convolution rulebook, SubM, strided/inverse Metal, and local
OpenPCDet adapter modules are **private prototypes**. They are not exported
as a public `spconv` replacement. Strided/inverse coordinates still build on
CPU; `SparseConvTranspose3d`, general `spconv` CUDA parity, and a trained
model check remain open. The pinned Windows CUDA probe covers three toy
fixtures against the private CPU reference, while the M5 Pro model check is
a separate fixed synthetic CPU–MPS comparison. See the
[sparse convolution scope](https://github.com/gamzerA/mps-pointops/blob/main/docs/sparse-conv-foundation-v0.10.md)
and [model fixture](https://github.com/gamzerA/mps-pointops/blob/main/docs/sparse-openpcdet-local-integration.md).
