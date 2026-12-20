# Direct and tiled feature kNN in pretrained DGCNN

On an Apple M5 Pro, changing three graph rebuilds to tiled feature kNN
preserved all 2,468 ModelNet40 predictions. Within each math mode, the
direct and tiled runs agreed on all 151,633,920 ordered neighbor IDs
and distances at those stages. All 98,720 logits were numerically equal
(maximum absolute difference 0).

| Graph rebuild | D | Baseline | Candidate | Slots per mode | Different IDs | Different distances |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | 3 | Direct | Direct | 50,544,640 | 0 | 0 |
| 2 | 64 | Direct | Tiled | 50,544,640 | 0 | 0 |
| 3 | 64 | Direct | Tiled | 50,544,640 | 0 | 0 |
| 4 | 128 | Direct | Tiled | 50,544,640 | 0 | 0 |

The first stage controls for unchanged 3D search and is excluded from the
three-stage total. Each stage covers 2,468 shapes × 1,024 points × 20
neighbors. Both paths classified 2,295 shapes correctly (92.9903% accuracy,
90.1494% mean recall over 40 classes). The prediction digests also agree
with the [earlier CPU and MPS evaluation](dgcnn-modelnet40.md), where the
largest CPU–MPS logit gap was 0.141080. The zero gap here compares two MPS
implementations in the same mode. Cross-mode elementwise equality, CUDA
parity, training and end-to-end speed remain untested in this experiment.

## Protocol and archived results

[Safe Math](parity/dgcnn-tiled/safe.json) and
[Fast Math](parity/dgcnn-tiled/fast.json) ran in separate processes with
MPS fallback disabled, macOS 26.5.2, Python 3.12.13, PyTorch 2.14.1 and
h5py 3.16.0. Each run used the same evaluation-mode model and input tensor
for both paths in every batch. The baseline calls `mps_pointops.knn` for
all graph rebuilds. The candidate switches to
[`feature_knn.tiled_knn`](feature-knn-tiled.md) at D=64 and D=128.
Each run covered 309 batches of up to eight shapes. A separate
[nine-shape Safe Math run](parity/dgcnn-tiled/smoke.json) checked a
singleton final batch and contributes no samples to the table.

The [input and checkpoint instructions](dgcnn-modelnet40.md#inputs-and-provenance)
identify the external model, weights and two mirrored HDF5 test shards.
The drivers verify their hashes. Identity with the original Stanford ZIP
remains unconfirmed. This archive contains only the comparison drivers,
checksums and aggregate results.

## Reproduce

These measurements used a local merge
`a2ec0d2bef753f1fa705a4b8f21a01c508602f35` of the
[labeled DGCNN evaluation](https://github.com/gamzerA/mps-pointops/pull/95)
and [tiled search](https://github.com/gamzerA/mps-pointops/pull/88).
The merge is local to the measurement machine. From a full clone with both
parents, recreate the measured source tree in a detached worktree. The
new local merge commit and timestamps may differ. Check the tree ID and
the 50 file digests in the reports before comparing outputs.

```bash
set -e
BUNDLE="$PWD/docs/parity/dgcnn-tiled"
(cd "$BUNDLE" && shasum -a 256 -c SHA256SUMS)
git worktree add --detach ../dgcnn-tiled-replay 386c1f9208c97d96623626eb4fe8d6f3f3b7a0fa
cd ../dgcnn-tiled-replay
git merge --no-ff --no-edit 0567fee6f21d3accd903c548862b40010cace91e
test "$(git rev-parse 'HEAD^{tree}')" = 0d9159bc4fb9605ec7ac52cbf0dcd4f2d725e39b
python - "$BUNDLE" <<'PY'
import hashlib, json, sys
from pathlib import Path
for run in ("safe", "fast"):
    source = json.loads((Path(sys.argv[1]) / f"{run}.json").read_text())["source"]
    for path, digest in source["files"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Source mismatch in {path}")
PY
```

Use absolute paths for `DGCNN` and `MODELNET40` as described in
[the original evaluation](dgcnn-modelnet40.md#reproduction).
From the same shell and worktree, run the byte-preserved
[Safe](parity/dgcnn-tiled/compare.py) and
[Fast](parity/dgcnn-tiled/compare_fast.py) drivers with Python assertions
enabled. Choose fresh output paths outside the worktree.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=0 \
  python "$BUNDLE/compare.py" --upstream "$DGCNN" --data "$MODELNET40" \
    --out ../recheck-safe.json
PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=1 \
  python "$BUNDLE/compare_fast.py" --upstream "$DGCNN" --data "$MODELNET40" \
    --out ../recheck-fast.json
```

For a short replay, add `--limit 9` to the Safe command. Inspect the
reported mismatch counts and maximum differences even when the process
exits successfully. In the release checkout,
`pytest -q tests/test_dgcnn_tiled_evidence.py` checks the archived
counts, hashes and earlier prediction summaries offline.
