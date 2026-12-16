# Linux NVIDIA runtime

Use a Linux x86-64 host with an NVIDIA driver that supports the locked CUDA 12.8 build and FFmpeg/ffprobe on PATH. Keep the CPU development environment separate from the GPU environment. The training extra supplies Ultralytics, CUDA-enabled PyTorch and OpenCV. The media extra supplies PyAV and NumPy. On the GPU environment, select these two extras together because the headless tracking extra supplies a competing OpenCV distribution. [PyTorch build matrix](https://pytorch.org/get-started/previous-versions/#v2110)

Run the following from the repository root. The sync command also makes pytest available for verification. Add `--no-dev` for a runtime-only environment.

```bash
nvidia-smi
UV_PROJECT_ENVIRONMENT=.venv-training uv sync --locked --python 3.11 --extra training --extra media
.venv-training/bin/video-logo-masker doctor --json
.venv-training/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Use a trusted local fine-tuned `.pt` file with one detection class named `logo` at index zero. Keep weights and machine-specific paths out of version control. Use the training manifest to verify a checkpoint's provenance and hash. See [the training guide](model_training.md) for the dataset and export workflow.

Save a local settings overlay such as `data/temp/yolo-runtime.yaml`. Relative paths are resolved from the repository root when run from there.

```yaml
detection:
  backend: yolo
  device: cuda
  checkpoint: runs/yolo11s-pilot/fit/weights/best.pt
  confidence: 0.25
  image_size: 640
  half: false
```

`cuda` requires CUDA device zero. Use `CUDA_VISIBLE_DEVICES` to select the physical GPU on a multi-GPU host. `auto` prefers CUDA and can use CPU when CUDA is unavailable. FP16 requires CUDA. Lower `image_size` if the configured model runs out of memory and measure the effect on small-logo coverage. OpenCV tracking runs on the CPU.

## Single video and batch

```bash
.venv-training/bin/video-logo-masker --config data/temp/yolo-runtime.yaml process \
  --input data/input/clip.mp4 --output data/output/clip-masked.mp4

.venv-training/bin/video-logo-masker --config data/temp/yolo-runtime.yaml batch \
  --input-dir data/input --output-dir data/output --enqueue-only
.venv-training/bin/video-logo-masker batch-run
```

YOLO processing enables tracking by default. Supply `--no-tracking` to detect on every frame. Batch retries use the saved detector and tracking settings and check the queued checkpoint hash when loading weights. Each worker keeps at most one loaded checkpoint. Each video starts with fresh tracking state. Both commands use the same white masking, timed MP4 encoding and audio validation pipeline. Choose a fresh MP4 output path. [Video I/O constraints](video_io.md)

## Verification and benchmarks

```bash
VLM_TEST_CHECKPOINT=runs/yolo11s-pilot/fit/weights/best.pt \
  .venv-training/bin/python -m pytest -m gpu -rs

.venv-training/bin/video-logo-masker --config data/temp/yolo-runtime.yaml benchmark \
  --input data/input/clip.mp4 --output data/output/clip-benchmark-fp32.mp4 --no-tracking

.venv-training/bin/video-logo-masker evaluate-masks \
  --source data/input/clip.mp4 --video data/output/clip-benchmark-fp32.mp4 \
  --annotations data/input/clip-timeline.json --report data/output/clip-mask-quality.json
```

Benchmark output includes elapsed wall time through media validation, processing speed relative to the clip duration, detector calls, emergency redetections and reported track losses. Peak RAM is the Linux process's peak resident set size, excluding child processes. Peak VRAM is PyTorch's allocated-memory high-water mark for the selected CUDA device. Compare runs from fresh processes using the same input and settings, changing one factor at a time when isolating its effect. Use timestamped manual annotations and decoded output to measure coverage, gaps and excess white area. [Timeline annotation format](model_training.md#evaluate-the-masks-on-a-video-timeline)

## Milestone 7 pilot verification

The test host ran Ubuntu 26.04.1 LTS x86-64, NVIDIA driver 595.99.02 and an RTX 5070. The locked environment used Python 3.11.18, Ultralytics 8.4.223, PyTorch 2.11.0+cu128, TorchVision 0.26.0+cu128, OpenCV 5.1.0.95 and PyAV 18.1.1. FFmpeg was 8.0.1-3ubuntu2. The YOLO11s pilot checkpoint matched the training manifest SHA-256 and loaded as a one-class model on the GPU.

The pilot checkpoints used the same dataset split, five epochs, 640-pixel model input, batch size four and seed 42. The 57 training images came from two source videos. The 32 validation images came from Artemis, and the 17 test images with 18 boxes came from the separate VOA source. The test metadata had no examples tagged moving, small or transparent and no unfamiliar-logo cohort report. The 11n and 11m starter weights came from the official release, with SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` and `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` respectively. [Official 11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [Official 11m weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt) · [Ultralytics licensing](https://docs.ultralytics.com/help/license/)

| Model | Held-out mAP50 | Held-out mAP50–95 |
| --- | ---: | ---: |
| YOLO11n | 0.0029% | 0.0017% |
| YOLO11s | 0% | 0% |
| YOLO11m | 0.349% | 0.080% |

The raw detector evaluation is in the local ignored run directory `runs/eval-yolo11-m7`. These values measure bounding-box detection on the single held-out source.

The full-video test used a 1,696-frame, 67.84-second 1080p version of the same held-out VOA clip. The source MP4 retained the video timestamps from the WebM. Preparation decoded the original audio to 32-bit PCM with a continuous sample timeline and fixed-size packets. The original WebM, prepared MP4 and both decoded outputs had identical audio sample SHA-256 digests. The runtime passed video timestamp, audio offset, packet timing and decoded-sample validation at zero tolerance against the prepared MP4. This exercised the native MP4 pipeline. Native WebM input and output are still open.

Both runs used the same YOLO11s checkpoint at 640 pixels and 0.25 confidence. Peak memory figures are from one run in a fresh process for each mode.

| Processing mode | Wall time | Speed vs. real time | Detector calls | Peak RAM | Peak CUDA allocation |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 on every frame | 142.89 s | 0.475× | 1,696 | 1.96 GiB | 94.7 MiB |
| FP16 with tracking | 138.59 s | 0.490× | 689 | 2.32 GiB | 63.4 MiB |

FP32 returned 498 detections. The tracked run returned 118 detections and recorded 27 track losses and 34 emergency redetections. The combined mode reduced detector calls by 59.4% and wall time by 3.0% in this comparison. Precision and scheduling both changed between the two runs.

The CPU suite passed 73 tests. One real CUDA test passed with FP16 and exact VFR and delayed-audio validation. A real GPU SQLite worker resumed two previously enqueued synthetic clips, processed 16 frames per clip and completed both jobs. The synthetic cases exercise execution and media validity. Detector generalization is measured on the separate held-out source above.

At the 98% near-white coverage threshold, **both held-out outputs failed on all 1,696 frames**. The longest gap was the entire 67.84-second clip. Mean near-white coverage in the annotated box was 0.20% with FP32 and 0.16% with FP16 and tracking. More than 99.99% of newly near-white pixels fell outside the annotated logo box in both outputs. The pilot fails the held-out masking target.

An eight-second EP_07 excerpt from a training source served as a positive control. It used a lossless, video-only edit with timestamps rebased to zero. The real FP16 tracker processed 200 frames in 41 detector calls. The decoded logo region from the first training annotation was at least 98% near white on 195 frames. This confirms that valid model predictions reached the encoded mask path on familiar footage. The held-out VOA measurement determines the reported pilot generalization result.

Local evidence is under `data/temp/milestone7`, including `benchmark-fp32.json`, `benchmark-fp16.json`, `mask-quality-fp32.json`, `mask-quality-fp16.json`, `audio-sample-hashes.txt` and `batch-completed.json`.
