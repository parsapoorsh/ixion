# Ixion

A photo rotation detector trained to sort ~500k personal photos for a self-hosted
[Immich](https://immich.app/) instance. The goal is a model that can reliably identify
whether a photo is upright — so misrotated images can be detected and corrected at
scale before or after ingestion into Immich.

## What it does

Trains an EfficientNet-B0 binary classifier (single output neuron, BCEWithLogitsLoss)
to predict P(upright) for any input image. At inference time, the four 90° rotations
are scored with the **same geometry as training** (eval transform, then `TF.rotate`
on the tensor). The view with the highest upright probability (`best_deg`) is the
correction; `margin` (top1 − top2) supports abstaining on ambiguous images.
Ship **EMA** weights. Training uses SAM over AdamW and `torch.compile`.

Training data is ImageNet + COCO (general-purpose image corpora), which gives the
model diverse texture/content without needing a labelled rotation dataset. Each base
image yields 4 samples: 1 upright (label 1) + 3 rotated (label 0).

**Product metric:** `group4_acc` (`cli.py validate`) — for each base image, argmax over the
four rotation scores should pick the upright view. Prefer this over binary single-view
accuracy when comparing checkpoints. Multi-view ranking **loss** is not used in the
train loop (would multiply step cost); ranking is eval/infer only.

## Source layout

```
src/
  cli.py         — argument parser for `train` / `finetune` / `validate` /
                   `browse` / `gradcam` / `dfr` / `export` / `adversarial`;
                   imports dispatch only after parsing so `--help` stays torch-free
  dispatch.py    — command -> run_* handler table and logging setup
  stats.py       — dataset mean/std computation with JSON caching
  data.py        — transform factories, RotationPairDataset, build_dataset,
                   build_loader
  checkpoint.py  — checkpoint load/save and weight-name selection
  inference.py   — four-view scoring (RotationVote, predict_rotations)
  training.py    — SAM training loop, LR schedule, compile check, run_train
  validation.py  — group-4 validation and run_validate
  dfr.py         — DFR head retraining and run_dfr
  gradcam.py     — GradCAM / guided-GradCAM computation and run_gradcam
  rendering.py   — matplotlib heatmap overlays and rotation-grid figures
  browse.py      — tkinter browser worker and run_browse
  export.py      — ONNX export and run_export
  adversarial.py — minimal-L2 four-view rotation attack and run_adversarial
  constants.py   — paths, sizes, rotation list; no imports from config so models can depend on it safely
  config.py      — DatasetSpec + build_dataset_specs(root) for the ImageNet+COCO layout
  model/
    rotation.py  — RotationModel (EfficientNet-B0 + LayerNorm/Dropout/Linear head)
    attention.py — SpatialAttentionPool
    ema.py       — ModelEMA (exponential moving average shadow)
    sam.py       — SAM optimizer + BatchNorm running-stat helpers
  utils/
    image_io.py  — PIL open with JXL plugin + EXIF orientation + truncated-image tolerance
    index.py     — recursive file scanner with compressed JSON cache
    logsetup.py  — timestamped log file + stderr handler
scripts/
  run_onnx.py    — standalone ONNX inference CLI + importable `OnnxRotationModel`
  bench_onnx.py  — ONNX throughput benchmark for CPU/CUDA providers
```

## Running

All commands are run from the project root with `venv/bin/python src/cli.py <subcommand>`.

**Train:**
```
venv/bin/python src/cli.py train \
    --data-root /path/to/datasets \
    --device cuda --batch-size 256 --num-workers 8 \
    --prefetch-factor 4 --seed 0
```

**Fine-tune (ImageNet-pretrained backbone, short schedule):**
```
venv/bin/python src/cli.py finetune \
    --data-root /path/to/datasets \
    --device cuda --batch-size 256 --num-workers 8 \
    --prefetch-factor 4 --seed 0
```
The `finetune` subcommand implies `--pretrain` (timm ImageNet weights + ImageNet
mean/std) and sets a 5-epoch preset (peak `--lr 1e-3`, `--backbone-lr-mult 0.1`,
`--warmup-epochs 0.5`, `--weight-decay 0.05`). Any flag passed explicitly overrides
the preset; `train --pretrain` alone uses the same pretrained init but keeps the
from-scratch schedule defaults.

**Validate a checkpoint:**
```
venv/bin/python src/cli.py validate \
    --checkpoint checkpoints/epoch_010.pt \
    --data-root /path/to/datasets \
    --device cuda --batch-size 256 --num-workers 4 \
    --prefetch-factor 4 --weights ema
```
Logs binary loss/acc/per_class plus `group4_acc` and mean margins on correct vs
incorrect 4-way picks (same forward count as binary val).

**Browse a directory (optional margin abstain):**
```
venv/bin/python src/cli.py browse \
    --dir /path/to/photos \
    --checkpoint checkpoints/epoch_010.pt \
    --device cuda --abstain-margin 0.15
```

**GradCAM visualisation:**
```
venv/bin/python src/cli.py gradcam \
    --checkpoint checkpoints/epoch_010.pt \
    --device cuda --images examples/*.jpg --out-dir gradcam_out
```

**DFR head retraining (frozen features, in-domain images):**
```
venv/bin/python src/cli.py dfr \
    --checkpoint checkpoints/epoch_029.pt \
    --data-root /path/to/hard_images \
    --device cuda --batch-size 256 --num-workers 8 --prefetch-factor 4
```

**ONNX export:**
```
venv/bin/python src/cli.py export \
    --checkpoint checkpoints/epoch_008.pt
```
Writes `checkpoints/onnx/ixion-efficientnet-e8-ema.onnx` by default. The
normalization, input size, rotation list, and input/output names are embedded
in the ONNX file itself.

**Run an ONNX model standalone:**
```
python scripts/run_onnx.py \
    checkpoints/onnx/ixion-efficientnet-e8-ema.onnx photo.jpg
```
`scripts/run_onnx.py` needs only `onnxruntime`, `numpy`, and `Pillow`. It reads
metadata from the ONNX file, falls back to a sidecar `.json` with the same stem,
then to built-in ImageNet defaults. Pass `--output-dir` to write corrected
images, `--abstain-margin` to leave ambiguous images alone, or `--json` for
machine-readable output. `OnnxRotationModel` is importable for reuse.

**Benchmark ONNX throughput:**
```
python scripts/bench_onnx.py \
    checkpoints/onnx/ixion-efficientnet-e8-ema.onnx \
    /path/to/photos --device cuda
```
Timing covers preprocessing and inference, not image decode. The CUDA path
needs `onnxruntime-gpu` (the default `onnxruntime` package is CPU-only); use
`--device cpu` to compare.

## Key design decisions

- **From scratch by default.** `training.train` builds the backbone with `pretrained=False`.
  `--pretrain` opts into timm's ImageNet weights, and the `finetune` subcommand is a
  short-schedule preset over them (see Running).
- **SAM is the optimizer.** Every step wraps AdamW in Sharpness-Aware
  Minimization (`--sam-rho`, two forward/backward passes); there is no plain
  AdamW training path.
- **Label-safe augmentation only.** No spatial flips/rotations (would corrupt the
  binary label). Train uses ColorJitter, RandomGrayscale, and RandomErasing after
  normalize; backbone uses stochastic depth (`drop_path_rate=0.1`).
- **Train–serve geometry match.** Train and multi-view infer both do
  transform → tensor rotate (not PIL-rotate then transform).
- **EMA weights are the production weights.** Raw training weights are also saved but
  EMA is what you should validate and ship.
- **Abstain on low margin.** Prefer leaving ambiguous images alone over a forced wrong
  90° correction (`margin` / browse `--abstain-margin`).
- **JXL support.** `pillow-jxl-plugin` is registered at import time in `utils/image_io.py`
  so both `.jxl` and standard formats work everywhere without any per-callsite setup.
- **Stats caching.** Dataset mean/std are computed once, cached to `cache/stats_*.json`,
  and reloaded on subsequent runs. Use `--invalidate-cache` to force a recompute.
- **Checkpoint portability.** `torch.compile` wraps parameters under `_orig_mod.*`;
  `checkpoint.save_checkpoint` unwraps to the raw module before saving so checkpoints
  load correctly whether or not `torch.compile` is active.

## Dataset paths

Pass the datasets root with `--data-root` on the `train`, `finetune`, and
`validate` subcommands of `cli.py`.
`config.build_dataset_specs(root)` expands the standard ImageNet 2017 + COCO 2017
layout under it:

```
<root>/ILSVRC2017/Data/CLS-LOC/{train,test,val}/
<root>/coco/{train2017,test2017,val2017}/
```

## Dependencies

Python 3.12, PyTorch 2.11 + CUDA 12.8, torchvision, timm, Pillow + pillow-jxl-plugin,
onnx + onnxruntime. See `requirements.txt` for pinned versions.
