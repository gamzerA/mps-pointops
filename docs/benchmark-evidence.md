# Recording and checking benchmark evidence

Use a clean Git checkout of the code being measured. Run each math mode in
a separate process and write results outside the source tree. For example,

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=0
export PYTORCH_MPS_FAST_MATH=0
python bench/bench_fps_production.py --require-clean --output ../fps-safe.json
python bench/bench_flat_public.py --warmups 5 --repeats 20 --require-clean --output ../flat-safe.json
python bench/bench_feature_knn.py --require-clean --output ../feature-safe.json
python bench/check_evidence.py ../fps-safe.json ../flat-safe.json ../feature-safe.json > ../safe.md
python bench/check_evidence.py ../fps-safe.json ../flat-safe.json ../feature-safe.json --check-table ../safe.md
```

Use new output names for Fast Math. The scripts refuse to overwrite a report.
They retain their existing output fields and add a common `provenance` object
with the script, parameters, start and end timestamps, device, thread count,
software versions, explicit MPS flags, measured commit, Git tree and SHA-256
of every package source, shader and the capture code. Each input digest
covers the ordered CPU tensors, their dtype, shape and contiguous bytes.
Digests and Git checks run outside the timed calls. Without `--require-clean`
exploratory measurements can record dirty state. Only clean measurements
with explicit math and fallback settings qualify for the generated table.

The checker needs Git objects for each measured commit. It compares the
manifest with that tree even if a later commit added the JSON. It rejects
missing or invalid timing series and recomputes medians and ratios. Ratios
are baseline median divided by candidate median. Feature kNN records the
observed CPU/MPS index differences because near ties can change ranking.
A timing comparison against MPS cdist does not establish selection parity.
The checker cannot authenticate the machine or replay the inputs. Rerun the
pinned code and compare input digests when reproducing a measurement.

The October 1 FPS report remains a historical, dirty-tree observation. Keep
it unchanged. A later run and its generated report need their own filenames,
measured commit and input hashes.

## December 19, 2026 reference run

The [generated table](../bench/results/2026-12-19-m5pro-2b9c1f8/timings.md)
covers six M5 Pro reports. FPS used three warmups and five paired iterations.
Flat used five warmups and twenty repeats. Feature kNN used four warmups and
twenty repeats. Both math modes used the same input digests for the matching
fixtures. Regenerate from a checkout containing the measured commit.

```sh
dir=bench/results/2026-12-19-m5pro-2b9c1f8
python bench/check_evidence.py "$dir"/*.json --check-table "$dir/timings.md"
```
