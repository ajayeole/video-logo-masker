# Experimental SAM2 recovery

The default pipeline uses YOLO, optical flow, and Kalman tracking. The recovery experiment uses the SAM2.1 Tiny image predictor in the existing locked Ultralytics environment. It takes a box prompt from a recently lost track after a YOLO refresh fails to match that track. It handles frames in presentation order and resets when a video finishes. It uses single-frame prompts without video-memory propagation, so it does not buffer a clip or reuse masks across videos.

SAM2 may try up to two recent prompts per frame. The default recovery window is three frames since the last YOLO detection of that track. The candidate mask must have a bounding rectangle that overlaps at least half of the prompt by IoU. The masker still paints a white rectangle. A SAM2 result does not refresh the track or extend its lifetime. A scene cut clears the original track and removes its eligibility for prompting. Recovery requires an initial YOLO detection.

## Run the paired experiment

Use the locked GPU environment from the [deployment guide](gpu_runtime.md). Download Meta's official SAM2.1 Tiny checkpoint to `models/sam2.1_t.pt`, the basename the Ultralytics wrapper uses to choose the architecture. Verify SHA-256 before loading it. The checkpoint has Apache-2.0 terms. Ultralytics remains governed by its own terms. Keep weights outside Git. [Meta SAM2](https://github.com/facebookresearch/sam2) · [Meta checkpoint and checksum](https://huggingface.co/facebook/sam2.1-hiera-tiny/commit/36f406a75c9be63c7f429da63246273f028c6fd4) · [Ultralytics licensing](https://docs.ultralytics.com/help/license/)

```bash
mkdir -p models data/temp data/output
curl --fail --location \
  'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt' \
  --output data/temp/sam2.1_t.pt.download
printf '%s  %s\n' \
  7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69 \
  data/temp/sam2.1_t.pt.download | sha256sum --check &&
  mv --no-clobber data/temp/sam2.1_t.pt.download models/sam2.1_t.pt
```

Use an existing YOLO runtime overlay as the baseline. Copy it to another overlay and add this block for the treatment. Set the same input, detection settings, padding, tracking settings, and validation tolerance in both runs. SAM2 is available for single-video `process` and `benchmark`.

```yaml
segmentation:
  enabled: true
  checkpoint: models/sam2.1_t.pt
  max_gap_frames: 3
```

```bash
.venv-training/bin/video-logo-masker --config data/temp/yolo-runtime.yaml benchmark \
  --input data/input/clip.mp4 --output data/output/clip-baseline.mp4 \
  > data/output/clip-baseline-benchmark.json

.venv-training/bin/video-logo-masker --config data/temp/yolo-sam2.yaml benchmark \
  --input data/input/clip.mp4 --output data/output/clip-sam2.mp4 \
  > data/output/clip-sam2-benchmark.json

for mode in baseline sam2; do
  .venv-training/bin/video-logo-masker evaluate-masks \
    --source data/input/clip.mp4 --video "data/output/clip-${mode}.mp4" \
    --annotations data/input/clip-timeline.json \
    --report "data/output/clip-${mode}-quality.json" --target 0.98
done
```

Read the count of SAM2 attempts and accepted recoveries, then compare the decoded coverage gaps and newly white pixels outside the annotations. An accepted box does not count as improved coverage unless it actually covers the logo in the encoded output. Compare wall time and peak allocations alongside the coverage result. The benchmark JSON includes input and checkpoint hashes, resolved settings, environment details, and whether the output passed timing and audio validation.

For scheduling comparisons, use `--no-tracking` for every-frame YOLO. Use `tracking.fixed_interval: 5` or `10` for a tracking schedule with a fixed frame interval. A media-time deadline and emergency redetections can call YOLO earlier. The adaptive run uses `fixed_interval: null`. In a 25 fps comparison, a 400 ms deadline and a 12-frame expiry let all three tracking schedules use the same limits.

## Verification

```bash
VLM_TEST_CHECKPOINT=runs/yolo11s-pilot/fit/weights/best.pt \
VLM_TEST_SAM2_CHECKPOINT=models/sam2.1_t.pt \
  .venv-training/bin/python -m pytest -m gpu -rs
```

## Measured results

The RTX 5070 runs used the same YOLO11s pilot checkpoint and locked Ultralytics 8.4.223, PyTorch 2.11.0+cu128, and PyAV 18.1.1 environment as Milestone 7. The local SAM2 checkpoint matched Meta's published SHA-256. All outputs passed zero-tolerance timing and audio validation against their respective MP4 inputs. EP_07 used an eight-second 200-frame training-source excerpt with a PCM test tone. Mountaintop used a six-second silent 180-frame training-source excerpt. The fixed Mountaintop reference box came from the earlier masking run and the footage begins with an animated reveal. The table counts only the 110 frames after the animation has revealed the complete logo for that source.

The recovery comparisons used higher YOLO and motion-confidence thresholds to expose short recovery opportunities. This measures behavior under those conditions on familiar footage. Broader video generalization remains unverified.

| Clip and recovery mode | Frames meeting 98% coverage | Longest gap | Wall time | Peak CUDA allocation | SAM2 accepted / tried |
| --- | ---: | ---: | ---: | ---: | ---: |
| EP_07, YOLO + tracking | 162 / 200 | 0.72 s | 7.02 s | 94.7 MiB | 0 / 0 |
| EP_07, SAM2 with a three-frame window | 162 / 200 | 0.72 s | 7.19 s | 94.7 MiB | 0 / 0 |
| EP_07, SAM2 with an eight-frame window | 165 / 200 | 0.68 s | 7.79 s | 605.8 MiB | 3 / 3 |
| Mountaintop, YOLO + tracking | 0 / 110 | All scored frames | 6.11 s | 94.7 MiB | 0 / 0 |
| Mountaintop, SAM2 with a three-frame window | 0 / 110 | All scored frames | 6.79 s | 607.0 MiB | 4 / 4 |

The wider EP_07 window reduced excess masking from 16.76% to 16.68%, saved three frames and cost 0.76 seconds and 511 MiB in this run. On Mountaintop, the fully rendered region averaged 59.25% coverage without SAM2 and 59.24% with SAM2. The measured coverage gain does not justify enabling recovery by default.

The separate scheduling comparison used the normal detector threshold of 0.25 on EP_07. Each row represents one fresh process on the same 200 frames.

| Schedule | YOLO calls | Wall time | Frames meeting 98% coverage | Excess white area |
| --- | ---: | ---: | ---: | ---: |
| Every frame | 200 | 10.39 s | 195 / 200 | 14.83% |
| Adaptive | 41 | 6.91 s | 195 / 200 | 16.42% |
| Fixed 5 | 41 | 7.30 s | 195 / 200 | 16.42% |
| Fixed 10 | 21 | 7.39 s | 200 / 200 | 16.72% |

Adaptive scheduling saved wall time on this excerpt. The existing adaptive default still applies. The measured fixed-interval results vary with motion, scene changes, and media timing. NVENC parity and temporal SAM2 propagation were not evaluated.

The CPU suite passed 74 tests, including injected recovery and expiry on VFR video with audio. Two real GPU integration tests passed with the verified YOLO and SAM2 checkpoints. The local machine-readable comparison is `data/temp/milestone8/comparison.json`. Each run also has its original benchmark JSON, output MP4 and decoded per-frame coverage report in the same directory.
