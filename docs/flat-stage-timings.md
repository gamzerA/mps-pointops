# Flat API stage timings

Use [bench_flat_stages.py](../bench/bench_flat_stages.py) to test where time
goes in `flat.fps`, `flat.knn` and `flat.radius` before changing a kernel.
Run each math mode in its own process on an otherwise idle MPS device.
The default matrix has two sizes and three batch layouts.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python bench/bench_flat_stages.py --sizes 1024 4096 --warmups 5 --repeats 20 \
  --output ../flat-stages-safe.json
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=1 \
  python bench/bench_flat_stages.py --sizes 1024 4096 --warmups 5 --repeats 20 \
  --output ../flat-stages-fast.json
```

Choose new output paths outside the checkout. The script requires a clean Git
tree and compares its commit, tree ID, and script and package file hashes
before and after profiling. A dirty tree, source change, output mismatch or
existing report prevents writing results. For a smoke test, use
`--sizes 128 --warmups 0 --repeats 1`.

## Fixtures

Each size must be a positive multiple of 128. A CPU generator seeded with
`7102 + N` draws float32 3D points on a 1/16 grid. Queries use every 32nd
point starting at index 0. Both clouds receive queries. The three runs at
each size reuse identical coordinate values and vary the sorted batch IDs.

| Layout | Reference lengths | Purpose |
| --- | --- | --- |
| `uniform` | N/2, N/2 | Equal work per cloud |
| `ragged` | 3N/4, N/4 | Imbalanced work |
| `ragged_empty` | 3N/4, 0, N/4 | Same live clouds with a gap in batch IDs |

The third layout reproduces the [public flat fixture](flat-api-bench-2026-10-02.md).
FPS starts at each cloud's first point and uses ratio 1/64. kNN uses 16
neighbors. Radius search uses radius 2 and caps the result at 16 neighbors.
Every run records per-input SHA-256 hashes. All timed calls, including
instrumented runs, must match the CPU reference exactly in shape, dtype,
values and ordering. Readback and comparisons take place outside timing.

## Reading a report

Use `cases[].timings.<operation>.mps_public` and `cpu_public` for public-call
latencies. The CPU baseline is this package's PyTorch implementation. Inputs
already reside on the target device. An initial parity call keeps shader
compilation outside timing. The public MPS measurements add synchronization
only before and after each call. Each timing stores a median and raw samples
in milliseconds measured with the host monotonic clock.

`mps_diagnostic` runs the same public call separately. The single-threaded
benchmark temporarily wraps private helpers and the compiled shader call,
restoring them on exit. Each boundary synchronizes MPS.

| Stage | Included work |
| --- | --- |
| `validation` | Public checks, batch ID checks and batch sizing |
| `batch_to_ptr` | Offset construction for the input batch vector or both search vectors |
| `fps_counts_and_starts` | Offset readback, sample counts, output offsets and starting indices |
| `ptr_validation` | Search backend pointer checks including scalar reads |
| `backend_setup` | Remaining argument checks and output allocation, plus FPS backend validation and scratch allocation |
| `dispatch` | Shader submission through host synchronization |
| `edge_compaction` | Conversion from padded search indices to global edges and return |
| `return` | FPS return after dispatch |

Each diagnostic sample spans six stages. The diagnostic total includes
additional waits and Python instrumentation, so it can differ from the
public latency. The dispatch interval also includes host overhead. Use these
observations to choose a controlled experiment, and measure any performance
change with the uninstrumented public call. Comparing equal and uneven
layouts changes the search work as well as scheduling. Comparing the two
ragged layouts holds the live cloud and query lengths fixed.

## M5 Pro run on December 19, 2026

The [Safe](../bench/results/2026-12-19-flat-stages-7a376f9/safe.json)
and [Fast](../bench/results/2026-12-19-flat-stages-7a376f9/fast.json) reports
pin source `7a376f9c7a381d9828b26c6490a9728b4283e05f`, torch 2.14.1,
and the inputs for both sizes and all three layouts. All 36 operation and
layout comparisons across both modes matched the CPU outputs exactly.

For 4,096 points and 128 queries with an empty middle segment, the following
Safe Math medians are in ms. The first two columns measure complete calls.
The remaining columns come from separate synchronized diagnostic runs.

| Operation | CPU public | MPS public | Validation | Pointer validation | Dispatch | Edge compaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FPS | 1.574 | 1.284 | 0.435 | included in setup | 0.188 | n/a |
| kNN | 23.184 | 2.752 | 0.980 | 0.972 | 0.195 | 0.542 |
| Radius | 3.694 | 2.840 | 1.074 | 1.021 | 0.181 | 0.641 |

The search checks took longer than dispatch in these instrumented runs.

## Batching validation reads on M5 Pro

The [Safe](../bench/results/2026-12-19-flat-validation-b9f0023/safe.json)
and [Fast](../bench/results/2026-12-19-flat-validation-b9f0023/fast.json)
follow-up reports pin clean source `b9f002371e6c323eba620c47de2f064f34ddc90e`.
Both revisions use identical script and Metal file hashes, fixtures, input
hashes, public timing boundaries, five warmups and 20 measurements per cell.
Every candidate call matched the CPU reference exactly.

The changed MPS validation code combines batch endpoints and ordering flags
into a single host read. A second read checks both search pointer arrays,
including their per-segment size limits. For explicit FPS pointers the code
reuses the host offsets already required for sample counts. PyG direct
search calls validate incoming pointers once, even for zero-width outputs.
The [regression cases](../tests/test_flat_validation.py) cover malformed
pointers and batch IDs, strided vectors, mixed integer dtypes and repeated
offsets. These timings use public flat calls with batch vectors. They do
not measure the direct PyG or explicit FPS pointer path.

The following rows use 4,096 points, 128 queries and an empty middle segment.
Public medians in milliseconds and their ratios use separate before and after
runs. Diagnostic stage medians refer to the candidate.

| Mode | Operation | MPS before | MPS after | Before / after | CPU after | Validation | Pointer validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Safe | FPS | 1.284 | 1.220 | 1.05× | 1.496 | 0.194 | included in setup |
| Safe | kNN | 2.752 | 1.163 | 2.37× | 20.594 | 0.200 | 0.235 |
| Safe | Radius | 2.840 | 1.095 | 2.60× | 3.268 | 0.200 | 0.247 |
| Fast | FPS | 1.382 | 1.125 | 1.23× | 1.449 | 0.193 | included in setup |
| Fast | kNN | 3.260 | 1.272 | 2.56× | 20.877 | 0.228 | 0.295 |
| Fast | Radius | 2.541 | 1.351 | 1.88× | 3.281 | 0.288 | 0.263 |

Across both sizes, three layouts and two math modes, the ratio of public
MPS medians ranged from 1.05× to 1.77× for FPS, 1.79× to 2.78× for kNN,
and 1.88× to 3.60× for radius. At 4,096 points all 18 candidate MPS medians
were below the corresponding package CPU medians. At 1,024 points the CPU
remained faster for every FPS and radius fixture. These samples come from
separate processes on one machine. Background activity, thermal state and
sample variation can affect small differences. The data do not establish
a universal crossover or a speed advantage over optimized CPU extensions.
