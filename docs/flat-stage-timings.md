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
