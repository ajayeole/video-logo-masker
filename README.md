# Video Logo Masker

This project finds and masks one persistent screen logo in MP4, MOV, MKV or WebM. It also accepts a reference image or manual coordinates and supports generic-logo and annotation-driven batches with SQLite progress, failure history, and retries. The single-target workflow offers solid color, blur, and pixelize masks; solid white remains the default. Outputs preserve source resolution, presentation timing, and audio.

## Linux setup

Use Python 3.11 and uv. If Python 3.11 is missing, uv can install it for your user with `uv python install 3.11`. Run the following commands from the repository root. [uv documentation](https://docs.astral.sh/uv/)

```sh
bash scripts/setup_linux.sh
.venv/bin/video-logo-masker doctor
.venv/bin/python -m video_logo_masker.cli.commands doctor --json
.venv/bin/python -m pytest -m 'not gpu and not model_quality and not benchmark'
```

The setup script creates or updates the repository's `.venv` with the locked media, tracking, and test dependencies. Set `PYTHON_BIN` to select a Python 3.11 executable explicitly. Have FFmpeg and ffprobe on PATH for MP4 processing and the media integration tests. Run `doctor` to check their availability.

## Mask one target logo

To inspect multiple possible overlays without changing the video, run:

```sh
.venv/bin/video-logo-masker analyze-overlays --input clip.mp4 \
  --report data/output/clip-candidates.json
```

The report includes source-pixel boxes, the scan strategy, sample support and contextual-text exclusions. Every candidate remains `needs_review` until a person decides whether it is digitally overlaid branding. The optional YOLO detector contributes candidates when a production profile with a trusted checkpoint is selected. Raw `strength` values are diagnostic within a scan strategy and are not calibrated probabilities. The analysis does not create a masked video.

Start with the MP4 alone. The CPU workflow samples across the timeline, looks for one graphic that stays in place while the surrounding image changes, and uses a crop from the video to track it. Discovery stops before publishing if it finds too little evidence or several similarly plausible graphics. Use a reference image or manual coordinates when you need to specify a target.

```sh
.venv/bin/video-logo-masker process-target --input clip.mp4 --output masked.mp4

.venv/bin/video-logo-masker process-target --input clip.mp4 --output red.mp4 \
  --color '#ff0000' --mask-type solid
.venv/bin/video-logo-masker process-target --input clip.mp4 --output blurred.mp4 \
  --mask-type blur
.venv/bin/video-logo-masker process-target --input clip.mp4 --output pixelized.mp4 \
  --mask-type pixelize

.venv/bin/video-logo-masker process-target --input clip.mp4 --output stable.mp4 \
  --bridge-gap-ms 1250

.venv/bin/video-logo-masker process-target --input clip.mp4 --output corner-masked.mp4 \
  --search-region bottom-right --bridge-gap-ms 1250

.venv/bin/video-logo-masker process-target --input clip.mp4 --output reference-masked.mp4 \
  --reference target.png

.venv/bin/video-logo-masker process-target --input clip.mp4 --output manual.mp4 \
  --box 42 18 180 66 --visible 2.1 11.6 --visible 20 35
```

Manual coordinates are source pixels with exclusive right and bottom edges. `--visible` takes start-inclusive, end-exclusive seconds from the first video frame. Omit it to mask the supplied box throughout the clip. A reference run reports `target_found: false` if no frame had sufficient evidence. `validated: true` refers to the output media checks. [Target selection, configuration, evaluation, and limits](docs/single_target.md)

Automatic and reference-guided processing check for the logo's edge pattern when confidence drops. A recently confirmed stationary box can stay masked while faint matching edges remain. For misses without enough visible structure, `--bridge-gap-ms` enables a separate fallback that fills short gaps bracketed by confirmations. Use a manual full-clip box when the logo is known to stay visible at fixed coordinates.

The command's JSON report includes `selection`: the selected source-pixel box, the seed time, sample support, and a short reason in automatic mode. `discovery` also records the scan strategy and any OCR-excluded candidates. In Python, use `output, report = RemoveLogo(path, return_report=True)` and inspect `report["discovery"]`. The algorithm identifies a persistent screen graphic by visual evidence; it does not determine the graphic's brand or object name. Reference and manual modes report the supplied selection instead.

If whole-frame discovery finds no target, automatic mode retries overlapping high-resolution tiles along all four borders. A separate top and bottom scan looks for wide wordmarks when those scans return no target or when the selected target has weak support across sampled frames. If a scan finds comparable graphics, it reports their boxes for review. An explicit `--search-region` focuses discovery and verification on a known corner.

When Tesseract with English data is available, automatic discovery checks candidate crops for datelines and recognizable personal-information fields before ranking. The report lists excluded regions by role and coordinates. On Ubuntu, `tesseract-ocr` and `tesseract-ocr-eng` provide this optional local check.

From Python, quote the path and color names:

```python
from video_logo_masker import RemoveLogo

output = RemoveLogo("/home/me/Documents/myvideo.mp4", "white", "solid")
# Writes /home/me/Documents/myvideo_masked.mp4 and returns its Path.
```

`color` accepts white, black, red, green, blue, yellow, cyan, magenta, `#RRGGBB`, or an RGB integer tuple in Python. It applies to solid masks. Blur and pixelize use the pixels in each logo region. Pass `output_path=` to choose a different new MP4. An existing output is never overwritten. Automatic discovery needs a persistent, distinguishable graphic; use `--reference` or `--box` in the CLI when it cannot choose a target.

## MP4 round-trip

```sh
mkdir -p data/output
.venv/bin/video-logo-masker generate-synthetic --output data/input/synthetic-vfr.mp4 \
  --vfr --audio --audio-delay-ms 125 > data/output/synthetic-vfr-labels.json
.venv/bin/video-logo-masker video-info --input data/input/synthetic-vfr.mp4
.venv/bin/video-logo-masker video-round-trip --input data/input/synthetic-vfr.mp4 \
  --output data/output/synthetic-vfr-round-trip.mp4
```

Use a new output filename for each run. The round-trip encodes H.264 on the source timeline, stream-copies all audio tracks, and publishes only after verification. See [video I/O and public samples](docs/video_io.md) for the validation policy, codec limits, and logo footage.

## Mask an annotated fixture

```sh
.venv/bin/video-logo-masker --profile development process \
  --input data/input/synthetic-vfr.mp4 \
  --detections data/output/synthetic-vfr-labels.json \
  --output data/output/synthetic-vfr-masked.mp4 \
  --debug-dir data/output/synthetic-vfr-debug --debug-every 5
```

The mock detector replays the annotations saved by `generate-synthetic`. Use the manifest for the corresponding input video. Leave out `--debug-dir` for normal processing. The `process` command prints the detector backend, frame count, detection count, and media validation result. [Masking and diagnostics](docs/video_io.md#mock-detection-and-white-masking)

Add `--tracking` to the `process` command to use CPU tracking between detector calls. Use a fresh output path and, if enabled, a fresh debug directory. The tracking report includes detector calls, emergency redetections, and track losses. [Tracking configuration and behavior](docs/video_io.md#tracking-and-recovery)

## Process a batch

Put each MP4 alongside its matching timestamped JSON manifest, such as `clip.mp4` and `clip.json`. Use a separate manifest directory with `--annotations-dir` when needed.

```sh
.venv/bin/video-logo-masker batch --input-dir data/input --output-dir data/output
.venv/bin/video-logo-masker status
.venv/bin/video-logo-masker status --job-id JOB_ID
```

Batch writes validated `*_masked` files in each input's container and stores jobs in `data/jobs.sqlite3` by default. Use `batch --enqueue-only` to queue jobs, `batch-run` to drain the queue, and `cancel --job-id JOB_ID` or `retry --job-id JOB_ID` to manage a job. Place a global `--db PATH` before the command to select another database. [Batch jobs, retry, and recovery](docs/batch_jobs.md)

## Prepare or evaluate a logo model

To prepare short, source-grouped clips and unlabeled frames for annotation, run:

```sh
.venv/bin/video-logo-masker prepare-training-clips \
  --input data/input/test_vid.mp4 --input data/input/sample_ep_07.mp4 \
  --output datasets/training-clips/pilot --chunk-seconds 45 --frame-every-seconds 2
```

Use `--input-dir data/input` instead of repeated `--input` options to prepare MP4, MOV, MKV and WebM inputs. Videos longer than 120 seconds are split into near-even MP4 clips targeting 40–50 seconds; shorter videos remain whole in their source container. Long clips omit audio for visual training, while whole files retain their original audio. The new output directory contains videos, sampled PNGs, `manifest.json` with source hashes and original time ranges, and `sources.json` mapping every image to its original source video. Frames have no training labels yet; review and annotate them before running `dataset-split` or `train`. A corrupt source or timing mismatch leaves no published bundle. Source videos are never modified.

To record explicit candidate reviews and freeze approved source crops, use `analyze-overlays` followed by `review-import` and `review-list`:

```sh
.venv/bin/video-logo-masker analyze-overlays --input data/input/test_vid.mp4 --report data/temp/test_vid_candidates.json
.venv/bin/video-logo-masker review-import --report data/temp/test_vid_candidates.json --db data/temp/reviews.sqlite
.venv/bin/video-logo-masker review-list --db data/temp/reviews.sqlite
```

Use `review-decide --candidate ID --decision approved --identity NAME --reviewer NAME` to approve a reviewed overlay; `--decision negative` records a physical logo or dateline, and `--decision rejected` records a false positive. `--box X1 Y1 X2 Y2` and repeated `--visible START END` correct its location and presence. Use `review-add --source SOURCE_ID --box X1 Y1 X2 Y2 --reviewer NAME --reason TEXT` for a missed overlay. After approval, `reference-add --candidate ID --at SECONDS --reviewer NAME --db data/temp/reviews.sqlite` extracts a crop from the unchanged source. `library-freeze --db data/temp/reviews.sqlite --output data/temp/library-v1 --exclude-source SOURCE_ID` creates a versioned snapshot without held-out source references. No candidate is approved automatically, and the resulting crops are not training labels until the reviewer supplies annotations.

If a crop duplicates another candidate's approved reference, `reference-add` reports the existing candidate. A reviewer may confirm a same-identity merge with `--confirm-merge`; different identities require correction before merging. Existing references cannot be silently relabeled or removed through a later decision.

For stationary overlays, finish every candidate decision and supply explicit `--visible START END` intervals for each approved box. Then sign off and export labels from the sampled source frames:

```sh
.venv/bin/video-logo-masker review-complete --db data/temp/reviews.sqlite --source SOURCE_ID --reviewer NAME
.venv/bin/video-logo-masker export-reviewed-labels --db data/temp/reviews.sqlite \
  --bundle datasets/training-clips/pilot --source SOURCE_ID --output datasets/reviewed-raw/pilot
```

The exporter rejects incomplete review, missing intervals, changed source footage, invalid labels, and existing output directories. A new decision or missed candidate invalidates source signoff. The result is a raw YOLO corpus for `dataset-split`; it is not a trained model. Moving logos need frame-specific annotation before they are suitable for this training export.

For visual decisions, generate a standalone board and open it locally in a browser:

```sh
.venv/bin/video-logo-masker review-board --db data/temp/reviews.sqlite \
  --source SOURCE_ID --output data/temp/review.html
```

The board displays a source frame and close-up for each candidate. Enter the reviewer, choose decisions, correct original-frame boxes and visible intervals, and download its JSON file. Import that file with `.venv/bin/video-logo-masker review-apply --db data/temp/reviews.sqlite --file overlay-decisions.json`. The importer validates the whole action batch against a temporary ledger copy before changing the real ledger. The board cannot approve anything by itself; keep the downloaded decision file as review provenance.

Use `--identity` as a stable design identifier, not a generic role such as `logo` or `watermark`. The generic YOLO model uses one class, `logo`; identity metadata helps reference reuse, deduplication and unfamiliar-design evaluation. When the brand is unknown, use a provisional distinct ID and merge variants only after review. The `test_vid.mp4` pilot uses `unknown-arabic-corner-mark-001` and `unknown-arabic-center-mark-001`; the ACA backdrop and printed microphone mark are physical negatives. Its reviewed raw corpus has 3 sampled frames and 6 positive boxes, and its frozen library has 6 source crops. This single source is insufficient for source-separated train, validation and test splits.

If a repository move invalidates the source path stored in a local review ledger, use `review-relocate-source --db DB --source SOURCE_ID --path MOVED_SOURCE --reviewer NAME`. It checks the source's SHA-256 and dimensions before updating the path. Reference crops resolve beside the database and survive moving that directory together.

For larger candidate lists, the offline board offers **Reject all pending candidates**. It changes dropdowns in the page only; inspect the panels, change genuine overlays to approved with identity and visible intervals, download the decision file, and import it explicitly. The CBC Sports and EP07 pilot boards are generated under `data/temp/milestone24/`; their user-confirmed decisions are now recorded in the local review ledger.

Run `evaluate-candidates --db DB --source SOURCE_ID --report REPORT.json` after source review to compare the original pre-review proposals with approved boxes at IoU 0.5. Reviewer-added overlays count as misses, and rejected original proposals count as false positives. The report is diagnostic only: it does not verify a held-out split, model checkpoint, frozen library, or human release approval. The reviewed `test_vid.mp4` pilot scored 2 true positives, 7 false positives and no misses (22.2% precision, 100% recall). It does not meet the 95% precision release target.

For exact review fields, visibility intervals, chunking, training commands, source-level splits and interim MP4 drafts, follow [the visual review, training and export workflow](docs/review_training_export_workflow.md).

## Export from an approved release

`export` runs without per-video review prompts. It loads the latest approved model and frozen references, verifies candidates on each source, masks every accepted region in one pass, and publishes only videos that pass decoded media checks. A held video gets a reason in the JSON report and SQLite attempt history; other files continue. The current three-source pilot has no approved release, so `export` correctly refuses to publish from it.

```sh
.venv/bin/video-logo-masker export --input data/input/clip.mp4 --output-dir data/handover \
  --mask-type solid --color '#FFFFFF'
.venv/bin/video-logo-masker export --input-dir data/input --first 10 --output-dir data/handover
.venv/bin/video-logo-masker export --input-dir data/input --all --output-dir data/handover
.venv/bin/video-logo-masker export --manifest selected-videos.json --output-dir data/handover
```

Use `--mask-type blur` or `pixelize`, `--area-profile NAME`, and `--release ID` when needed. The manifest can set per-video appearance and explicitly allow a validated unmasked copy for a confirmed logo-free file. [Manifest format and release requirements](docs/review_training_export_workflow.md)

For a first run, follow the [beginner workflow](docs/beginner_workflow.md) from labeling through mask verification.

Use `dataset-split` and `dataset-check` to prepare a source-video-separated YOLO dataset. Use `train --config WORKFLOW.yaml` for resumable candidate review and training, or `train-model --config configs/training.yaml --dry-run` to validate a low-level fit. Actual YOLO training and detector evaluation use the isolated training environment. `evaluate-masks` measures decoded output coverage against annotated source frames. [Dataset, training, and evaluation guide](docs/model_training.md)

## Run a trained model on Linux NVIDIA

Use the isolated GPU environment with a trusted generic-logo checkpoint. YOLO runs with tracking by default, and the benchmark command reports end-to-end runtime and memory for a validated output. [Linux deployment and GPU commands](docs/gpu_runtime.md)

## Configuration and diagnostics

The CLI defaults to the packaged development profile. Select another profile with `--profile production` or `VIDEO_LOGO_MASKER_PROFILE=production`. Overlay a local YAML file with `--config path/to/local.yaml` or `VIDEO_LOGO_MASKER_CONFIG=path/to/local.yaml`. CLI options take precedence over their environment equivalents. See the packaged [development](src/video_logo_masker/config/development.yaml) and [production](src/video_logo_masker/config/production.yaml) profiles for keys and values. Relative paths in configuration resolve from the current working directory.

```sh
.venv/bin/video-logo-masker --profile production --config local.yaml doctor --json
```

Logs use JSON on stderr and, when `application.log_file` is set, in a rotating file. Doctor reports discovered executables, package versions, NVIDIA driver visibility, checkpoint presence, and local storage. Use the GPU test and benchmark to verify real CUDA execution. Exit codes are 0 for success, 1 for configuration, operational, or batch job failures, and 2 for invalid CLI usage.

See the [architecture](docs/architecture.md) and [implementation plan](docs/implementation_plan.md) for the component boundaries and milestone sequence.

## Video Logo Masking Studio (GUI)

A local web GUI (React + TypeScript + Tailwind, FastAPI, SQLite job queue, separate training / video / dataset workers
with GPU scheduling) over the same services as the CLI: `scripts/studio.sh` then open http://127.0.0.1:8765.
See [docs/studio.md](docs/studio.md). The CLI (`python -m video_logo_masker.mvp process|batch`) is unchanged.
