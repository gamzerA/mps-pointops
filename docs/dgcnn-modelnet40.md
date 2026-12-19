# DGCNN on the ModelNet40 test split

This [evaluation](../tools/dgcnn_modelnet40.py) measures top-1 classification
with the [authors' 1,024-point PyTorch classifier](https://github.com/WangYueFt/dgcnn/tree/f765b469a67730658ba554e97dc11723a7bab628/pytorch).
It complements the [small forward and backward fixture](feature-knn.md).
No training, convergence, throughput or CUDA-model comparison is measured.

## Full test results

Source `b504f8ebf6fbe69403964b2a991aaf9703976d50` ran on an Apple M5 Pro,
macOS 26.5.2, Python 3.12.13, PyTorch 2.14.1, NumPy 2.5.5 and h5py 3.16.0.
The two processes evaluated the same 2,468 labeled shapes across 40 classes,
with CPU fallback disabled on MPS. Accuracy counts all samples. Mean class
recall gives each class equal weight.

| Target | Correct | Accuracy | Mean class recall | Top-1 disagreements vs CPU | Max absolute logit gap vs CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 2,295 / 2,468 | 92.9903% | 90.1494% | — | — |
| [MPS Safe](parity/dgcnn-modelnet40-m5-pro-safe.json) | 2,295 / 2,468 | 92.9903% | 90.1494% | 0 | 0.141080 |
| [MPS Fast](parity/dgcnn-modelnet40-m5-pro-fast.json) | 2,295 / 2,468 | 92.9903% | 90.1494% | 0 | 0.141080 |

All four prediction vectors (including the repeated CPU evaluation) have the
same SHA-256. The CPU and MPS classifiers share 173 classification errors.
The logits differ. This result establishes agreement for the predicted
classes of this checkpoint and test split only.

## Safe Math replay of the largest logit gap

An [additional full run](parity/dgcnn-modelnet40-m5-pro-safe-replay.json)
at `e07c500a022b1cbedfb464a34001e7d577275724` reproduced the Safe Math
predictions and maximum gap. For each shape we took the largest absolute
difference over 40 logits. Across 2,468 shapes, the median was
`1.93389e-6` and the 99th percentile was `0.0483002`. The largest gap
occurred at zero-based row 273 in the batch starting at row 272.

The harness reran that batch and recorded the neighbor IDs selected at
each graph rebuild. For row 273 the two measures distinguish reordered
slots from changes to the selected set.

| EdgeConv stage | Feature dimension | Differing ordered slots / 20,480 | Queries with different neighbor sets / 1,024 |
| ---: | ---: | ---: | ---: |
| 1 | 3 | 1 | 1 |
| 2 | 64 | 83 | 7 |
| 3 | 64 | 303 | 14 |
| 4 | 128 | 894 | 56 |

Supplying the CPU neighbor lists at all four MPS stages reduced this
row's maximum absolute logit gap from `0.141080` to `4.52995e-6`.
CPU, MPS and the forced-graph replay all predicted class 14. This
intervention changes the entire sequence of graph rebuilds. It leaves
the cause of the first different neighbor and the contribution of each
stage unresolved. This replay covers one selected row in Safe Math only.

## Inputs and provenance

The [checkpoint](https://github.com/WangYueFt/dgcnn/blob/f765b469a67730658ba554e97dc11723a7bab628/pytorch/pretrained/model.1024.t7)
is the authors' 40-class state dictionary at
`f765b469a67730658ba554e97dc11723a7bab628`. The harness checks the source,
license and checkpoint hashes, loads tensors on CPU with `weights_only=True`,
strips the common DataParallel `module.` prefix and requires a strict
parameter match. The MPS model receives a copy of that loaded model.

The [DGCNN data loader](https://github.com/WangYueFt/dgcnn/blob/f765b469a67730658ba554e97dc11723a7bab628/pytorch/data.py)
points to the Stanford `modelnet40_ply_hdf5_2048` distribution. The download
host timed out for this run. We took the two test files from the
[PointMLP benchmark mirror](https://github.com/ma-xu/pointMLP-pytorch/releases/tag/Modenet40_dataset)
and verified each file's ZIP CRC and SHA-256. Both digests match the
[independent test shard records](https://huggingface.co/datasets/SZUChangMa/PointCloudCorruption/tree/60d879ef6c2594fe8a7972ec658242bd751458ae/modelnet40_ply_hdf5_2048).
This identifies the mirrored test files. The archive size differs from the
[TensorFlow Graphics checksum record](https://github.com/tensorflow/graphics/blob/master/tensorflow_graphics/datasets/modelnet40/checksums.tsv)
for the Stanford ZIP, so we cannot establish byte identity with that archive.

| External file | Rows | SHA-256 |
| --- | ---: | --- |
| `model.1024.t7` | — | `f366f60ca9dacf42cff5b747ba86020f10a6480ab31bb8122a8a609152ce4baa` |
| `ply_data_test0.h5` | 2,048 | `fb1631826ff4102aac03ee8a59ed309f8ce839a210b6da1a40a2e4d45bba9d56` |
| `ply_data_test1.h5` | 420 | `dc002c8e9e168cedd22afbdfa8f1fae19d0f2fafb6efa993e4c88fbcaee8f353` |

The repository contains no upstream model, checkpoint or point clouds.
Provide the external inputs under their respective terms. The two test
files contain 2,048 XYZ points per shape and one integer label in 0–39.
The harness checks both hashes before evaluation, even for a short run.

## Protocol

- Use the first 1,024 stored points per shape without augmentation. Process
  test shards and rows in ascending order so each row has a reproducible
  index. The upstream evaluation shuffles batches. Keep the final short batch.
- Use `k=20`, embedding dimension 1,024, batch size 8, evaluation mode and
  inference mode. Replace the pinned model's hard-coded CUDA device with
  `x.device` in memory. CPU retains the original GEMM and top-k neighbor
  selection. MPS uses the existing direct `mps_pointops.knn` through the
  [pinned loader](../tools/dgcnn_upstream_parity.py). The newer opt-in
  tiled kernel is outside this experiment.
- Compute argmax on CPU for both sets of finite logits. Record overall
  accuracy, mean recall across classes with nonzero support, per-class
  sample and correct counts, prediction disagreement rows, the digest
  of each prediction vector and the maximum absolute paired logit gap.
  A successful process means that evaluation completed. Read
  `predictions_equal` and the reported gaps to assess agreement.

## Reproduction

Install PyTorch 2.14.1 on an MPS-capable Mac, plus NumPy and h5py. Set
`MODELNET40` to the directory containing the two matching test shards.
Run from a clean checkout with unused output paths.

```bash
git clone https://github.com/WangYueFt/dgcnn.git ../dgcnn
git -C ../dgcnn checkout --detach f765b469a67730658ba554e97dc11723a7bab628
for mode in 0 1; do
  PYTORCH_ENABLE_MPS_FALLBACK=0 PYTORCH_MPS_FAST_MATH=$mode \
    python tools/dgcnn_modelnet40.py --upstream ../dgcnn \
      --data "$MODELNET40" --output "../dgcnn-modelnet40-$mode.json"
done
```

The default checkpoint is `pytorch/pretrained/model.1024.t7` in that
checkout. `--checkpoint` accepts a separate copy with the same digest.
Use `--limit 9` to exercise a complete batch and a singleton tail. The
report marks a prefix separately, and its observed-class recall cannot
substitute for a full 40-class evaluation.
