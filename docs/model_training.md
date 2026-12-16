# YOLO training and evaluation

## Prepare the dataset

Start with matching images and YOLO text labels below `images/` and `labels/`, preserving the relative subpaths. Each nonblank label row is `0 x_center y_center width height` with values normalized to the image. Use an empty label file for a verified logo-free image. Assign class zero to each visible logo regardless of identity. Tight boxes should cover visible marks, including transparent watermarks. Sample varied backgrounds, resolutions, motion blur, logo sizes and transparency. Record rights and provenance for the source assets.

Create `sources.json` at the same level as `images/` and `labels/`. Keys are relative image paths. Reuse the original source-video ID across excerpts, recuts and nearby frames from the same source. Supply one stable logo-design ID per label row if you want to separate unfamiliar designs. The optional `tags` array can include `small`, `transparent`, and `moving`. Choose tag definitions consistently across your dataset.

```json
{
  "images/clip-a/frame-001.png": {
    "source_video": "clip-a",
    "logo_ids": ["station-a"],
    "tags": ["transparent", "small"]
  }
}
```

```sh
.venv/bin/video-logo-masker dataset-split \
  --source datasets/annotated --output datasets/logo --seed 42 \
  --val-fraction 0.2 --test-fraction 0.2 --holdout-logo station-z
.venv/bin/video-logo-masker dataset-check --dataset datasets/logo/data.yaml
```

`dataset-split` creates `images/{train,val,test}`, parallel labels, `data.yaml`, and a split manifest with the seed and fingerprints. Fractions target groups of source videos. It reserves a positive source for each split and puts all clips containing an explicitly held-out design in test. Omit `--holdout-logo` for a split based solely on source-video groups. Validation rejects missing or orphan labels, bad boxes, corrupt images, exact duplicate decoded pixels and source-group leakage. Near-duplicate detection still depends on correct source IDs and dataset curation.

## Run training

Set the dataset path, trusted local YOLO11 starting checkpoint, and a new output directory in `configs/training.yaml`. Paths are relative to that configuration file. The default plan uses YOLO11s, a fixed seed, and CUDA device 0. Set `device: cpu` explicitly for CPU execution. Use the image size, batch, epochs, patience and augmentation settings to record the plan you intend to run.

```sh
.venv/bin/video-logo-masker train --config configs/training.yaml --dry-run
UV_PROJECT_ENVIRONMENT=.venv-training uv sync --locked --no-dev --extra training --python .venv/bin/python
.venv-training/bin/video-logo-masker train --config configs/training.yaml
```

The dry run validates data and configuration and reports whether the checkpoint exists. The training profile is isolated because Ultralytics and the headless tracking package provide competing OpenCV distributions. The locked Linux x86-64 training target uses Python 3.11, Ultralytics 8.4.223, PyTorch 2.11.0 and TorchVision 0.26.0 from the CUDA 12.8 index. Check CUDA visibility on the target host before training. The selected CUDA device is required for a CUDA run. Mixed precision is disabled in the baseline. Review the dependency and model licenses before distributing a trained model. [Official PyTorch build matrix](https://pytorch.org/get-started/previous-versions/#v2110) · [Ultralytics training API and options](https://docs.ultralytics.com/modes/train) · [Ultralytics licensing](https://pypi.org/project/ultralytics/8.4.223/#license)

Each run writes `run.json` with the dataset fingerprint, initial checkpoint hash, settings, versions, device, elapsed time, outcome and validation metrics. The trainer's results CSV and `best.pt` and `last.pt` remain under the run directory. Use a fresh output path for each experiment.

```sh
.venv/bin/video-logo-masker export-checkpoint \
  --checkpoint runs/yolo11s-baseline/fit/weights/best.pt \
  --output models/releases/logo-v1
```

The export bundles `model.pt` and its verified SHA-256 in `checkpoint.json`. Use a trusted checkpoint from a completed training run.

## Evaluate detector quality

```sh
.venv-training/bin/video-logo-masker evaluate \
  --dataset datasets/logo/data.yaml --split test --device 0 \
  --model runs/yolo11s-baseline/fit/weights/best.pt \
  --output runs/eval-yolo11s
```

Repeat `--model` to compare YOLO11n, YOLO11s and YOLO11m checkpoints on the same split. The JSON report contains Ultralytics precision, recall, mAP50 and mAP50–95, and false positive and negative counts from the one-class confusion matrix. It records the confidence floor, NMS IoU, and confusion matching IoU. Tagged cohorts and a wholly unfamiliar-logo cohort are evaluated separately when they contain positive examples. The unfamiliar cohort covers images with identities absent from train and requires IDs for the annotated training logos. [Ultralytics validation metrics](https://docs.ultralytics.com/modes/val)

## Evaluate the masks on a video timeline

```sh
.venv/bin/video-logo-masker evaluate-masks \
  --source data/input/synthetic-vfr.mp4 \
  --video data/output/synthetic-vfr-masked.mp4 \
  --annotations data/output/synthetic-vfr-labels.json \
  --report data/output/mask-quality.json
```

Use one annotation record per source frame with exact source PTS, a stable unique name for each visible logo, and its bounding box. The evaluator decodes both videos and checks frame counts, dimensions, and PTS alignment. It measures the fraction of each box that is near-white in the output, the number of observations below target, and the longest consecutive gap in frames and seconds. Frame durations weight coverage on VFR footage. The source comparison estimates excess masking as newly near-white pixels outside the union of annotated boxes divided by newly near-white pixels. The centroid jitter statistic measures frame-to-frame change in the white footprint within the box relative to its annotated center. White content already present in a logo box can inflate the coverage score.

Use `--target`, `--white-threshold`, and `--timing-tolerance-ms` to record the evaluation criteria. The report contains the per-frame measurements, so detection scores and final mask gaps can be inspected independently.
