# Experimental batched multi-threadgroup FPS

Use `strategy="multigroup"` to split large clouds into independent 4,096-point
chunks. The default `auto` keeps one group per cloud for every flat call and
every dense batch with more than one cloud. The established single-cloud
dense policy is unchanged. `strategy="single"` gives the baseline for both
APIs. CPU inputs use the PyTorch reference for all three strategies.

```python
import torch
from mps_pointops import flat, furthest_point_sample

x = torch.randn(81_000, 3, device="mps")
idx = flat.fps(x, ptr=[0, 1000, 1000, 81000], ratio=1/512,
               random_start=False, strategy="multigroup")
# Two global indices in [0, 1000), then 157 in [1000, 81000).
xyz = torch.randn(2, 80_000, 3, device="mps")
local = furthest_point_sample(xyz, 128, start_idx=17, strategy="multigroup")
```

## Execution and correctness

- Flat calls reuse the offsets read by the public wrapper. Dense calls
  derive offsets from the tensor shape. Counts, start selection and original
  input order follow the existing APIs. A cloud with zero requested samples
  receives no group. A cloud requesting just one gets its start on step zero.
- [The schedule](../mps_pointops/_segmented_fps.py) sorts metadata by
  decreasing sample count. Coordinates and output slices stay in place.
  Each cloud owns a disjoint interval of partial maxima. Completed clouds
  form a suffix of both grids, so shrinking the dispatch sizes removes them
  without device readback between sampling steps.
- In [the shader](../mps_pointops/kernels/fps_segmented.metal) a group of
  256 threads updates the running minimum squared distances for one chunk.
  The second dispatch uses one group per active cloud to select the largest
  partial distance. Both reductions prefer the smallest local index on ties.
  This also preserves repeated index zero after exhaustion, and the dense
  origin filter falls back to index zero if every point was skipped.
- Flat outputs add the input offset to each local winner. Dense outputs
  retain local indices. All outputs are int64. Cloud sizes must fit in
  uint32 and the update grid must fit in `2**32 - 1` threads. The Metal
  path requires float32 coordinates and a 32-lane SIMD group.
- For N total points, G update groups and A nonempty output segments, GPU
  scratch for minimum distances, group owners, partial pairs and segment
  metadata occupies `4*N + 12*G + 64*A` logical bytes. This excludes
  input conversion, output and start tensors, allocator overhead and host
  scheduling data. Group and segment lists are built once per public call.
  Each additional sample requires two dispatches. Small clouds can be
  sensitive to that cost. No automatic threshold is proposed.

## Reproduction

[Regression tests](../tests/test_segmented_fps.py) include a 1,000 / 80,000
pair, empty clouds, uneven counts, ties across chunks, a nonzero start,
random starts and shrinking dispatch grids. Run in separate processes with
fallback disabled.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
for mode in 0 1; do
    PYTORCH_MPS_FAST_MATH=$mode python -m pytest -q tests/test_segmented_fps.py tests/test_fps.py tests/test_flat.py tests/test_flat_ragged_mps.py tests/test_compat.py
    PYTORCH_MPS_FAST_MATH=$mode python bench/bench_segmented_fps.py --output "../segmented-fps-$mode.json"
done
```

The [benchmark](../bench/bench_segmented_fps.py) requires a clean source
checkout and a new output path. It alternates full synchronized public calls
with resident inputs, including schedule construction, both dispatches for
each new sample and output allocation. Setup, shader compilation, transfer
of input points and the exact result comparison are outside the timer.
It records raw timings, the measured commit, source tree and file digests,
input and output hashes, and environment. Compare workloads separately.
No device-wide performance policy follows from a single benchmark run.
