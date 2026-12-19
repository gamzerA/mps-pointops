# Experimental dense 3D kNN for 257 to 1,024 neighbors

This opt-in research entry point leaves the dense, flat, PyG and spatial
index dispatch policies unchanged. Use finite strided float32 MPS inputs
with the same batch count, three coordinates per point and no lazy negative
bit. The output consists of Euclidean distances and local int64 reference
indices. Selection is forward-only.

```python
import torch
from mps_pointops._tiled_knn import knn_tiled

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
