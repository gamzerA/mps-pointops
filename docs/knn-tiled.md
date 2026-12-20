# Dense 3D kNN for 257 to 1,024 neighbors

Use `mps_pointops.knn_tiled(query, ref, k)` for large neighborhoods on MPS.
The standard `knn` keeps its 256-neighbor MPS limit. Callers choose the
tiled path explicitly. There is no automatic CPU fallback.

Both inputs must be strided float32 tensors on the same MPS device, with
shapes `(B, M, 3)` and `(B, N, 3)` and no lazy negative bit. Selection is
forward-only. Both outputs have shape `(B, M, k)`. The first holds float32
Euclidean distances, the second batch-local int64 reference indices.
Empty batches or zero queries return empty tensors after metadata and budget
checks. For feature vectors with 64 or 128 channels and k ≤ 256, see the
[feature-space operator](feature-knn.md).

```python
import torch
from mps_pointops import knn_tiled

q = torch.rand(2, 128, 3, device="mps")
x = torch.rand(2, 4096, 3, device="mps")
distances, indices = knn_tiled(q, x, 512)
```

One 256-thread group processes a query. Each tile retains **all** 1,024
keys sorted by squared distance and original reference index within the
batch. Sorting uses a bitonic network. The previous best 1,024 keys in
ascending order and the next tile in descending order form a bitonic run.
Comparing opposite halves puts the smallest 1,024 keys in the lower half.
The group finishes the merge on that half. No discarded key can enter any
later top-k because at least 1,024 earlier keys rank ahead of it.
Invalid tail entries receive the maximum unsigned key. Ties select the
smaller index before taking square roots.

For nonempty output, a separate Metal check rejects any coordinate outside
[-2^60, 2^60], including NaN and infinities. The largest squared distance
is bounded by 3 × 2^122. The three squared terms accumulate in XYZ order
with contraction disabled. Exact ties use the computed float32 distance.
Near ties and subnormals can depend on math mode or the device.

## Bounds

- Integer 257 ≤ k ≤ min(N, 1024), N ≤ 1,000,000 and B × M × N ≤ 2^24.
- The explicit tensor budget is 128 MiB including output (12 × B × M × k
  bytes), any contiguous input copies, and the four-byte validation flag.
  This excludes existing inputs, runtime overhead, compiler and allocator
  caches. Each active threadgroup uses 16 KiB for its two arrays.
- The kernel does not allocate an M × N distance tensor. The comparison
  CPU implementation uses PyTorch cdist and topk. CPU ties may differ.

## Upstream comparison

The [PyTorch3D CI job](../.github/workflows/chamfer-upstream-parity.yml)
runs the [tiled search verifier](../tools/verify_tiled_knn.py) in separate
Safe and Fast processes. Each checks 54 cases and 207,360 output slots
against the pinned [PyTorch3D CPU build](chamfer-upstream-ci.md). Seeds
120–122 cover exact ties, a fine coordinate grid and unique distances at
k = 257, 511, 512, 513, 1,023 and 1,024. The input grids keep float32
squared distances exact, including the intermediate additions.

The verifier requires the same neighbor set as `knn_points` and the same
squared distance at every rank. PyTorch3D can reorder ties when sorting
distances. A separate stable sort requires our exact index order within
each tie. Euclidean distances must match the square root of the upstream
squared distances at rtol=1e-6 and atol=0. This gate covers MPS forward
search against CPU. It excludes CUDA and rounding-sensitive near ties.

The job uploads both reports under `knn-tiled-parity-<run-id>`. Each records
the tested checkout, installed files, extension hash, upstream revision,
math mode, per-case tie permutations and maximum distance errors.

## Reproduce

Use macOS with MPS and PyTorch accelerator peak-memory counters. Start
in a clean checkout and choose unused output paths outside that checkout.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/bench_tiled_knn.py --output ../large-k-safe.json
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=1 \
  python bench/bench_tiled_knn.py --output ../large-k-fast.json
```

The default B=1, M=128, N=4096 run covers k=257, 512 and 1024. Each backend
and k uses a fresh worker. Timings include allocation and MPS coordinate
validation, with inputs resident and synchronization around the whole MPS
call. Raw samples exclude shader compilation and output readback. Process
peak RSS includes startup and warmup through a separate verification call,
before the CPU oracle runs. The report also records PyTorch tensor peak and
a driver snapshot for the MPS verification call. These have different scopes.
None measures total GPU physical memory.

The CPU and MPS workers independently reproduce the same dyadic inputs
and compare their SHA-256 hashes. An independent row-wise direct float32
oracle checks sorted distances and unique, in-range indices. CPU tie
permutations are counted separately. Any MPS slot difference or distance
error outside rtol=1e-6, atol=0 fails the benchmark.

## M5 Pro measurements, 2026-12-19

The [Safe](../bench/results/2026-12-19-apple-m5-pro-knn-tiled-safe.json) and
[Fast](../bench/results/2026-12-19-apple-m5-pro-knn-tiled-fast.json) records
use clean commit `bc04f73b949684086d935ab5a2c912cf6a238e6b` on one Apple M5 Pro
with 48 GiB, macOS 26.5.2, PyTorch 2.14.1, five CPU threads and fallback
disabled. All rows use the default fixture above, seed 714, three warmups
and ten measured calls. Times are medians.

| Math | k | CPU ms | MPS ms | CPU process peak MiB | MPS process peak MiB | MPS tensor peak KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Safe | 257 | 0.967 | 0.797 | 198.0 | 313.0 | 435.25 |
| Safe | 512 | 1.354 | 0.934 | 201.5 | 312.5 | 817.75 |
| Safe | 1024 | 1.519 | 0.886 | 199.0 | 312.0 | 1585.75 |
| Fast | 257 | 0.893 | 0.861 | 197.6 | 312.5 | 435.25 |
| Fast | 512 | 1.214 | 0.791 | 198.6 | 312.3 | 817.75 |
| Fast | 1024 | 1.541 | 0.826 | 199.5 | 312.2 | 1585.75 |

The MPS medians were lower on this fixture, with a small gap at k=257 in
Fast Math. Peak process RSS was higher in every MPS worker. The CPU distance
matrix alone has a logical size of 2 MiB. These measurements establish no
general crossover or memory advantage.

All MPS indices matched the stable oracle. The maximum absolute distance
error was zero in Safe Math and 4.77 × 10⁻⁷ in Fast Math. CPU topk returned
different indices in 4,731, 11,029 and 24,352 slots at k=257, 512 and 1024
respectively in each run. Every differing CPU candidate tied in squared
distance with the corresponding oracle candidate.

## Additional M5 Pro measurements, 2026-12-20

The following runs used the tiled implementation at
[`b3660eb`](https://github.com/gamzerA/mps-pointops/tree/b3660ebb422ec672e8105755cf69fb5fdf08d650),
before its public export. Each used the machine and versions above, batch
size one, seed 120, three warmups and eleven timed calls per backend and k.
To reproduce, add `--queries M --references N --seed 120 --repeats 11` to
each benchmark invocation above, substituting the table values.

| Queries M | References N | k | Safe CPU / MPS ms | Fast CPU / MPS ms |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 65,537 | 257 | 0.785 / 1.437 | 0.939 / 1.381 |
| 16 | 65,537 | 512 | 1.018 / 1.169 | 1.033 / 1.913 |
| 16 | 65,537 | 1,024 | 1.291 / 1.222 | 1.384 / 1.190 |
| 1,024 | 4,096 | 257 | 6.077 / 1.685 | 6.518 / 1.601 |
| 1,024 | 4,096 | 512 | 8.143 / 1.836 | 8.070 / 2.024 |
| 1,024 | 4,096 | 1,024 | 11.936 / 1.622 | 11.392 / 1.646 |

For 16 queries, the CPU had a lower median at k = 257 and 512.
For 1,024 queries the MPS median was lower at all three widths. Both
the query and reference counts changed between groups. These observations
do not isolate a query-count threshold. MPS IDs matched the stable oracle
in every run.

- 16 queries, [Safe](../bench/results/2026-12-20-m5pro-knn-tiled-q16-safe.json)
  and [Fast](../bench/results/2026-12-20-m5pro-knn-tiled-q16-fast.json)
- 1,024 queries, [Safe](../bench/results/2026-12-20-m5pro-knn-tiled-q1024-safe.json)
  and [Fast](../bench/results/2026-12-20-m5pro-knn-tiled-q1024-fast.json)
