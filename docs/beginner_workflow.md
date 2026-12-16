# Train a logo detector and mask a video

Work from the repository root in the VS Code terminal. You'll build a labeled image dataset, train a model, test it on images from a separate video, and then run it on an MP4. A trained model is a `.pt` file called a checkpoint. It predicts rectangles around logos. The video pipeline uses those rectangles to paint solid white masks.

## 1. Set up the Linux environments

```bash
bash scripts/setup_linux.sh
mkdir -p data/temp data/output
UV_PROJECT_ENVIRONMENT=.venv-training uv sync --locked --python 3.11 --extra training --extra media
.venv-training/bin/video-logo-masker doctor --json
nvidia-smi
.venv-training/bin/python -c 'import torch; print(torch.cuda.is_available())'
```

`.venv` handles dataset checks and CPU media tools. `.venv-training` supplies PyTorch, Ultralytics, and video processing for the trained model. Use CUDA when PyTorch prints `True` and the GPU has free memory. The configurations below show where to select CPU when needed. Keep a trusted YOLO11s starting checkpoint at `models/yolo11s.pt`. [Environment and checkpoint setup](gpu_runtime.md)

## 2. Prepare and check the labels

If you're using the existing pilot dataset, run the first command below and go to step 3. To add new footage, keep the original annotations under `datasets/annotated`.

```bash
.venv/bin/video-logo-masker dataset-check --dataset datasets/logo-pilot/data.yaml
```

For a new source named `clip_a`, sample a frame every four seconds. For a logo that appears briefly, also sample frames around its appearance and disappearance.

```bash
mkdir -p datasets/annotated/images/clip_a datasets/annotated/labels/clip_a
ffmpeg -nostdin -v error -n -i data/input/clip_a.mp4 -map 0:v:0 -an \
  -vf 'fps=1/4' datasets/annotated/images/clip_a/clip_a_%04d.png
```

Open the images in an annotation tool, draw a tight box around each target logo, and export YOLO text labels. For example, `images/clip_a/clip_a_0001.png` goes with `labels/clip_a/clip_a_0001.txt`. Each row contains the class ID `0` for `logo`, then center X, center Y, width, and height, each divided by the corresponding image dimension. Use one row per box. Save an empty file for a frame you have checked and found free of target logos.

For example, on a 1920×1080 image, a 192×108 box centered at pixel (1824, 918) is `0 0.95 0.85 0.10 0.10`.

Add one entry per image to `datasets/annotated/sources.json`. The example below shows one entry. Keep the same `source_video` value for frames and excerpts from the same original video. Review box previews and check that the dataset contains the kinds of logos you want to cover, including small and translucent watermarks.

```json
{
  "images/clip_a/clip_a_0001.png": {"source_video": "clip_a"}
}
```

Generate a new split after adding or changing labels. Use a fresh output directory name. Inspect `split_manifest.json` in that directory and verify that the source videos you intend to hold out ended up in the test split.

```bash
.venv/bin/video-logo-masker dataset-split \
  --source datasets/annotated --output datasets/logo-next --seed 42
.venv/bin/video-logo-masker dataset-check --dataset datasets/logo-next/data.yaml
```

The training split teaches the model. The validation split helps select a checkpoint and tune settings. The test split measures performance on unseen sources. Split by **source video** so nearby frames can't appear in both training and evaluation. Keep a fresh test source for a final check after you've used a clip such as VOA to guide development.

## 3. Train a checkpoint

In VS Code, create `configs/training-local.yaml` with the following example. Training paths are relative to this file. Use `../datasets/logo-next/data.yaml` if you created the new split, and choose a new `output` directory for each run.

```yaml
dataset: ../datasets/logo-pilot/data.yaml
model: ../models/yolo11s.pt
output: ../runs/yolo11s-next
device: "0"
imgsz: 640
epochs: 40
batch: 4
seed: 42
patience: 10
workers: 2
notes: "YOLO11s logo experiment"
augmentation:
  mosaic: 0.5
  fliplr: 0.5
```

| Setting | What to consider |
| --- | --- |
| `device` | `"0"` selects the first NVIDIA GPU. `cpu` works when CUDA is busy or unavailable. |
| `imgsz` | 640 is a starting point. Compare a higher size such as 960 on validation when small logos are missed. It takes more time and memory. |
| `batch` | Number of images processed in a training batch. Lower it if training exhausts GPU memory. |
| `epochs` and `patience` | An epoch is a pass over the training data. Patience sets how long to wait for a validation improvement before stopping. |
| `seed` and `workers` | Fix the seed when comparing runs. Workers load data in the background where the backend supports them. |
| `mosaic` and `fliplr` | Mosaic combines images. Horizontal flipping mirrors logos and text. Compare changes on validation if either transformation makes your samples less representative. |

```bash
.venv-training/bin/video-logo-masker train --config configs/training-local.yaml --dry-run
.venv-training/bin/video-logo-masker train --config configs/training-local.yaml
```

The dry run should show valid data, the intended split fingerprint, and `initial_checkpoint_exists: true`. After training, open `runs/yolo11s-next/run.json` and check for `COMPLETED`. Use `fit/weights/best.pt`, the checkpoint selected on validation. `fit/weights/last.pt` is the checkpoint from the last epoch. Open `fit/results.csv` to see the metrics at each epoch.

## 4. Evaluate the detector

This command compares two checkpoints on the same images. Select `--split val` when choosing settings. Use `--split test` once you have chosen the settings. For a different dataset, update `--dataset` so both checkpoints are scored on the same split. Use a fresh output directory and set `--device 0` when you want to evaluate on CUDA.

```bash
.venv-training/bin/video-logo-masker evaluate \
  --dataset datasets/logo-pilot/data.yaml --split test --device cpu --imgsz 640 \
  --model runs/yolo11s-pilot/fit/weights/best.pt \
  --model runs/yolo11s-next/fit/weights/best.pt \
  --output runs/eval-yolo11s-next
```

Open `runs/eval-yolo11s-next/evaluation.json` and look at these metrics.

- **Recall** measures how many labeled logos the detector finds. Low recall leads to logo exposure.
- **Precision** measures how many predicted boxes match labeled logos. Low precision can lead to white rectangles over unrelated content.
- **mAP50** summarizes precision and recall across confidence thresholds, counting a match when box intersection over union (IoU) reaches 0.50. IoU is the overlap area divided by the combined area of the two boxes. **mAP50–95** averages across stricter overlap thresholds too.
- **Loss** in `results.csv` shows how the training objective is changing. If training loss falls while validation quality stalls or drops, the model may be learning the training footage better than it generalizes.

Compare runs on the same split and image size. Review errors on the frames you care about. The reported detector metrics aggregate different confidence levels. The masking command below uses a specific runtime threshold.

## 5. Mask an MP4 with the trained model

Place a short test MP4 at `data/input/clip.mp4`, or substitute the path of your MP4. Create `data/temp/yolo-local.yaml`. Paths in this runtime overlay resolve from the terminal's working directory. Set `device: cpu` if CUDA is unavailable, and keep `half: false` on CPU.

```yaml
detection:
  backend: yolo
  device: cuda
  checkpoint: runs/yolo11s-next/fit/weights/best.pt
  confidence: 0.25
  image_size: 640
  half: false
masking:
  padding_pixels: 5
```

```bash
mkdir -p data/output
.venv-training/bin/video-logo-masker --config data/temp/yolo-local.yaml process \
  --input data/input/clip.mp4 --output data/output/clip-masked.mp4
```

Choose a fresh output filename. The runtime supports MP4 input and MP4 output. Native WebM-to-WebM is still open. YOLO runs with tracking by default. To check whether tracking affects gaps, rerun on the same clip with `--no-tracking` and a fresh output filename. You can add `--debug-dir data/output/clip-debug --debug-every 10` to save sampled box and track overlays in a new directory.

Higher `confidence` can reduce false masks and miss more faint logos. Lower it on validation clips while checking for both gaps and extra white area. `padding_pixels` expands valid boxes when the mask misses the edges of an otherwise detected logo. FP16 is a CUDA performance setting, so measure its effect on coverage and speed before using it.

## 6. Check the resulting video

Open the MP4 and look through scene changes, moving logos, and reappearances. `validated: true` in the CLI report means the video and audio checks passed. Check coverage separately.

For a quantitative check, annotate every decoded frame of a short source clip. The following command creates a JSON timeline with the exact frame timestamps. It starts with empty `logos` arrays. Save a new timeline filename if you already have annotations.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from video_logo_masker.video.decoder import PyAVVideoReader

reader = PyAVVideoReader()
frames = []
try:
    reader.open(Path("data/input/clip.mp4"))
    while (frame := reader.read_next()) is not None:
        frames.append({
            "frame_index": frame.index,
            "timestamp": {"pts": frame.timestamp.pts, "time_base": str(frame.timestamp.time_base)},
            "logos": [],
        })
finally:
    reader.close()
with Path("data/output/clip-timeline.json").open("x") as file:
    json.dump({"frames": frames}, file, indent=2)
PY
```

Add each visible logo to its frame's `logos` array. For example, `{"name": "corner-watermark", "bbox": {"x1": 1708, "y1": 948, "x2": 1841, "y2": 1008}}` uses original-frame pixel coordinates. The right and bottom edges are exclusive. Keep the name stable across frames, and leave an empty array for verified logo-free frames. The sampled YOLO training labels use a separate format.

```bash
.venv/bin/video-logo-masker evaluate-masks \
  --source data/input/clip.mp4 --video data/output/clip-masked.mp4 \
  --annotations data/output/clip-timeline.json --report data/output/clip-mask-quality.json \
  --target 0.98
```

Inspect `observations_below_target`, each logo's longest gap in frames and seconds, and `excess_mask_fraction`. The 98% threshold is the required near-white share inside each annotated logo box. Excess area estimates how much newly white area lands outside the boxes. Naturally white content can contribute to the coverage measurement, so also inspect the source and output visually.

## Where the code runs

- **Training and scoring.** The CLI reads and validates the dataset, invokes Ultralytics, and writes the run manifest, checkpoints and evaluation report. [CLI commands](../src/video_logo_masker/cli/training.py) · [Training and evaluation](../src/video_logo_masker/training/yolo.py)
- **Frame processing.** The runtime opens the selected checkpoint on demand. PyAV reads timestamped frames. YOLO returns boxes in source-frame coordinates. The tracker updates every frame and requests detection again when needed. The rectangle masker fills eligible boxes with white. [YOLO adapter](../src/video_logo_masker/detection/yolo.py) · [Frame loop](../src/video_logo_masker/pipeline/single_video.py)
- **Media and quality checks.** The media path encodes a temporary MP4, retains audio, checks the streams and timing, and publishes the validated result. The separate evaluator measures mask coverage from the decoded output. SAM2 is optional and outside this path. [Media pipeline](../src/video_logo_masker/video/roundtrip.py) · [Mask evaluation](../src/video_logo_masker/training/mask_quality.py)
