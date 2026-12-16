# Review, training, and export workflow

This guide describes commands available in the current CLI. Run them from the repository root. Paths under `data/`, `datasets/training-clips/`, `runs/`, and `models/` contain local media or artifacts and are not committed.

```mermaid
flowchart TD
    A[Source videos] --> B{Longer than 120 seconds?}
    B -- Yes --> C[Near-even 40–50 second clips]
    B -- No --> D[Keep whole source]
    C --> E[Sample unlabeled frames with source ID]
    D --> E
    A --> F[Analyze overlay candidates]
    F --> G[Visual review: approve, reject, add misses, correct box and time]
    G --> H{Every candidate and interval reviewed?}
    H -- No --> G
    H -- Yes --> I[Signed-off source]
    I --> J[Reviewed labels and hard negatives]
    I --> K[Approved source crops]
    K --> L[Frozen reference library]
    J --> M[Split by original source video]
    M --> N[Dry run and train]
    N --> O[Held-out detector and decoded-mask evaluation]
    L --> O
    O --> P{Release gate and human approval}
    P -- Fail --> G
    P -- Pass --> Q[Approved release]
    Q --> R[Unattended export with per-video QA]
    R --> S[Validated handover files]
    R --> T[Held videos with reasons]
```

The unattended `export` command is implemented and requires an approved, immutable release. No release has been approved from the current three-source pilot, so it cannot yet publish a production video. `process-target` remains useful for exploratory drafts.

## Resumable `train` workbench

Create a versioned local workflow YAML. Paths are relative to the YAML; this example uses absolute paths for clarity. Use independent source videos; the existing three-source pilot is too narrow for a release.

```yaml
version: 1
input_dir: /path/to/data/input
workspace: /path/to/runs/workbench
training_config: /path/to/configs/local-training.yaml
seed: 42
```

`sources: [file1.mp4, file2.mp4]` can replace `input_dir`. Optional `rules`, `profiles` and `releases` paths choose versioned runtime rules, approved area profiles and the release directory. Defaults are created under the run, with releases beside the workbench directory. Keep the workflow and training YAML unchanged while resuming a run.

1. Run `video-logo-masker train --config WORKFLOW.yaml`. It saves a run ID and local HTML candidate boards, then returns `REVIEW_REQUIRED`. Review candidates, missed overlays, boxes, identities and visible intervals. Download the board's decisions JSON.
2. Run `video-logo-masker train --config WORKFLOW.yaml --resume RUN_ID --review-file overlay-decisions.json --reviewer NAME --dry-run`. Repeat for each source. Once all are signed off, the workbench exports labels, makes a source-level split, extracts representative crops from approved non-test marks, freezes the library without held-out sources, and validates the fit plan. If an exact crop merge needs approval, resume with `--confirm-reference-merge CANDIDATE_ID --reviewer NAME`.
3. Run the same `train --resume RUN_ID` without `--dry-run` in the training environment. It fits the model, runs held-out candidate inference, renders white-mask draft videos, measures decoded coverage and absent intervals, and returns an `OUTPUT_REVIEW_REQUIRED` board. Watch every sample output and download its review JSON.
4. Run `train --config WORKFLOW.yaml --resume RUN_ID --sample-review sample-review.json --reviewer NAME`. An approved review promotes the release only if the measured gates pass. A rejected output or failed gate needs corrections and another iteration: `train --config WORKFLOW.yaml --new-iteration RUN_ID --review-file corrections.json --reviewer NAME`. The previous approved release stays active.

The offline boards download JSON; passing it back to `train` applies the decision. `train-model --config TRAINING.yaml` retains the original low-level fit, and legacy unversioned training YAML still works with `train`. Advanced `evaluate-heldout-candidates` and `release-promote` commands remain available for diagnosis, while the normal loop uses only `train` and `export`. Promotion rejects diagnostic candidate scores, changed checkpoints, held-out reference leakage, **verified export-candidate** precision below 95% or recall below 90% at IoU 0.5, held or uncertain sources, decoded per-frame coverage below 98%, masked absent frames or short internal gaps, and missing or unapproved sample output. Raw review proposals remain visible as a separate diagnostic. The current pilot has no qualifying held-out evaluation or approved release.

For a useful next iteration, collect additional independent source videos with approved logos and reviewed in-video negatives, including examples resembling prior false positives. Do not include both MP4 and WebM encodes of the same footage as separate source groups. Review every new candidate and its visible interval before fitting. A compatible GPU host, a trusted starting checkpoint, a source-separated test split, and human approval of the decoded draft outputs are required before a release can be used by `export`.

## 1. Prepare training inputs

Keep the original source file and its provenance. `prepare-training-clips` accepts MP4, MOV, MKV and WebM. Each chunk and sampled PNG retains the original source-video ID. Chunks of one source must stay in the same train, validation, or test split.

```sh
.venv/bin/video-logo-masker prepare-training-clips \
  --input-dir data/input \
  --output datasets/training-clips/review-batch-001 \
  --chunk-seconds 45 --frame-every-seconds 2
```

Only videos **longer than 120 seconds** are cut. The target is 40–50 seconds, with near-even lengths to avoid a tiny tail; some source durations cannot divide into exact 40–50 second pieces. Files of 120 seconds or less remain whole in their source container. `--input` can be repeated instead of `--input-dir` to select particular supported videos. Outputs include `clips/`, unlabeled `images/`, `manifest.json`, and `sources.json`. Never train on these PNGs before review labels are supplied.

Prefer more **independent source videos** over many nearly identical chunks. Include unfamiliar brands, small corner marks, wide wordmarks, translucent center watermarks, changing backgrounds, true disappearance, motion, and logo-free frames. Review physical scene graphics and datelines as negatives. The sampled 2-second interval is a starting point; add frame-specific annotations for moving boxes and difficult transitions.

## 2. Analyze and review each source

```sh
.venv/bin/video-logo-masker analyze-overlays \
  --input data/input/example.mp4 --report data/temp/example_candidates.json
.venv/bin/video-logo-masker review-import \
  --report data/temp/example_candidates.json --db data/temp/reviews.sqlite
.venv/bin/video-logo-masker review-list --db data/temp/reviews.sqlite
.venv/bin/video-logo-masker review-board \
  --db data/temp/reviews.sqlite --source SOURCE_ID \
  --output data/temp/example_review.html
```

Open the HTML file locally. The board is a source-frame preview; it does not modify the ledger. Enter a reviewer name, make decisions, download `overlay-decisions.json`, then import it:

```sh
.venv/bin/video-logo-masker review-apply \
  --db data/temp/reviews.sqlite --file overlay-decisions.json
```

| Field | What to enter |
| --- | --- |
| **Decision: Approve overlay** | A genuine digital graphic to detect or mask. Include a tight original-frame box and visibility intervals. |
| **Decision: Physical logo or dateline** | A mark printed on a wall, microphone, clothing or other filmed object, or contextual on-screen text to exclude. This becomes a reviewed negative. |
| **Decision: False positive** | Edges, textures, duplicate noise, or any proposal that is not a useful overlay. |
| **Needs review** | Leave only while undecided; the source cannot be signed off. |
| **Identity** | A stable design or brand ID such as `goodshort` or `cbc-sports`, reused across source videos. It is metadata for references and unfamiliar-design tests; YOLO still uses class `0 logo`. Use a provisional ID when the brand is unknown. |
| **Box** | `x1,y1,x2,y2` in original-frame pixels; right and bottom edges are exclusive. Adjust it to contain the visible mark, not nearby scene content. |
| **Visible intervals** | One `START END` pair per line, in seconds **relative to the first decoded frame**. Start is included; end is excluded. Use multiple lines for disappearance and reappearance. |

If a wordmark is completely inside its full logo, both may be approved with the **same identity**. The reviewed-label exporter keeps one full-logo box per frame and retains the wordmark approval for review/reference use. EP07 uses `goodshort` for both candidates 001 (text) and 002 (icon plus text). CBC Sports uses `cbc-sports` for candidate 001; its other reviewed proposals are in-video negatives.

### Find interval boundaries

For an overlay present through the last decoded frame, use `0` and the probed video duration. For a mark that disappears, inspect source frames around the transition; use the **first absent frame's relative presentation timestamp** as `END`. For a reappearance, add another line beginning at the first visible frame. Avoid deriving times from `frame_index / fps` on VFR sources.

Use stills to narrow a transition, then print exact decoded timestamps:

```sh
ffmpeg -ss 44.6 -i data/input/cbcsports_sample.mp4 -frames:v 1 /tmp/logo-at-44_6.png
PYTHONPATH=src .venv/bin/python - <<'PY'
from pathlib import Path
from video_logo_masker.video.decoder import PyAVVideoReader
reader = PyAVVideoReader()
reader.open(Path('data/input/cbcsports_sample.mp4'))
origin = reader.get_metadata().start_time or 0
while (frame := reader.read_next()) is not None:
    if frame.index in (1337, 1338):
        print(frame.index, frame.timestamp.seconds - origin)
reader.close()
PY
```

Verified pilot intervals:

| Source | Approved candidates | Visible interval |
| --- | --- | --- |
| `test_vid.mp4` | Top-right and center | `0 147/25` (5.88 s) |
| `sample_ep_07.mp4` | GoodShort text and full logo | `0 2007/25` (80.28 s) |
| `cbcsports_sample.mp4` | CBC Sports wordmark | `0 223223/5000` (first absent frame, ≈44.6446 s) |

For each reviewed source, run `review-complete --db data/temp/reviews.sqlite --source SOURCE_ID --reviewer NAME`. Adding a missed candidate or changing a decision invalidates signoff until reviewed again.

## 3. Build labels, references, and a source-level split

```sh
.venv/bin/video-logo-masker export-reviewed-labels \
  --db data/temp/reviews.sqlite --bundle datasets/training-clips/review-batch-001 \
  --source SOURCE_ID_1 --source SOURCE_ID_2 --source SOURCE_ID_3 \
  --output data/temp/reviewed-raw-v1
.venv/bin/video-logo-masker dataset-split \
  --source data/temp/reviewed-raw-v1 --output data/temp/reviewed-split-v1 \
  --seed 42 --val-fraction 0.2 --test-fraction 0.2
.venv/bin/video-logo-masker dataset-check \
  --dataset data/temp/reviewed-split-v1/data.yaml
```

The raw export validates every PNG and YOLO label, includes empty labels on reviewed absent frames, and records a review fingerprint and hard-negative decisions. It refuses unreviewed sources or overwrite. `dataset-split` keeps all chunks of each original video together. Three positive source groups are the **minimum to run the split**, not enough for reliable generalization. The current three-source pilot has 69 images and 70 boxes: GoodShort alone supplies the 41-image training split, `test_vid.mp4` is validation, and CBC Sports is test. Collect substantially more independent, reviewed sources before a production fit.

Add 2–3 representative source crops per approved mark on different backgrounds with `reference-add --db DB --candidate ID --at SECONDS --reviewer NAME`. Then freeze them with `library-freeze --db DB --output NEW_DIRECTORY`. Use `--exclude-source SOURCE_ID` when the snapshot is used to evaluate that source; held-out videos must never supply their own references. No crop is learned from a masked output.

## 4. Dry run, train, and evaluate

Copy `configs/training.yaml` to a new local configuration and set `dataset`, `model`, and `output` to the validated split, trusted local `.pt` starting checkpoint, and a new run directory. Paths in the YAML are relative to that YAML file. Choose image size to retain small logos, compare model sizes on the same split, and record augmentation rather than changing settings between evaluations.

```sh
.venv/bin/video-logo-masker train-model --config LOCAL_TRAINING.yaml --dry-run
.venv-training/bin/python -c 'import torch; print(torch.cuda.is_available())'
.venv-training/bin/video-logo-masker train-model --config LOCAL_TRAINING.yaml
.venv-training/bin/video-logo-masker evaluate \
  --dataset data/temp/reviewed-split-v1/data.yaml --split test --device 0 \
  --model runs/EXPERIMENT/fit/weights/best.pt --output runs/EXPERIMENT-test
```

Run the fit and evaluation only when the selected device is available. The current host reports CUDA unavailable, so the three-source pilot ran **dry-run only**. Even with CUDA, this split is too small and narrow to justify promotion. `evaluate-candidates --db DB --source SOURCE_ID --report REPORT.json` scores stored pre-review proposals; it is diagnostic and does **not** verify a held-out model or library. The `train` workbench applies the versioned release gate after held-out inference, decoded mask evaluation, and named human output approval. Static reviewed boxes and visible intervals generate its held-out frame annotations; annotate moving overlays frame by frame before relying on their coverage score.

## 5. Interim video output and export status

The available single-target command creates an **MP4 draft** from one input. It accepts `solid`, `blur`, or `pixelize`; `--color` applies to solid. Use an approved box and interval, then inspect the output. The source is never overwritten.

```sh
.venv/bin/video-logo-masker process-target \
  --input data/input/test_vid.mp4 --output data/output/test_vid_corner_draft.mp4 \
  --box 1555 90 1743 255 --visible 0 147/25 \
  --mask-type solid --color '#FFFFFF'
```

For exploratory blur or pixelize drafts, change `--mask-type` and use a new output filename. `--reference IMAGE.png` or automatic discovery can replace `--box` for a single target, but inspect the candidate before accepting the draft. Current `process-target` handles one region per pass. A two-region `test_vid.mp4` pilot was made with two passes; it reached full decoded coverage in both approved boxes and kept the physical ACA graphic unmasked, but its audio start moved 2 ms relative to the original. It passes the configured 5 ms tolerance and fails zero-tolerance validation. It is **draft only**; do not publish it as final.

| Requested scenario | Command |
| --- | --- |
| One video, solid color | `export --input FILE --output-dir HANDOVER --mask-type solid --color '#FFFFFF'` |
| One video, blur or pixelize | `export --input FILE --output-dir HANDOVER --mask-type blur` (or `pixelize`) |
| Selected files | `export --manifest JOBS.json --output-dir HANDOVER` |
| First N in stable filename order | `export --input-dir INPUT --first N --output-dir HANDOVER` |
| All supported files in one directory | `export --input-dir INPUT --all --output-dir HANDOVER` |
| Reproduce an earlier release | Add `--release RELEASE_ID`; otherwise the latest approved release is used. |

The manifest is versioned and may choose an approved area profile and appearance per video:

```json
{"version": 1, "videos": [
  {"input": "clip.mp4", "mask_type": "solid", "color": "#FFFFFF", "area_profile": "default"},
  {"input": "verified-logo-free.webm", "allow_unmasked": true}
]}
```

Paths in the manifest are relative to the manifest file unless absolute. `allow_unmasked` is available only in the manifest; it authorizes a validated byte-for-byte copy when no overlay is verified. It does not bypass an uncertain candidate. Allowed and excluded rectangles are original-frame integer boxes with exclusive right and bottom edges, stored under a named profile in the approved release; new profile edits require a new release. The exporter masks all verified regions in one encode pass, checks the decoded video and audio timeline, records a SQLite attempt and JSON report, and publishes only accepted files. Failed or uncertain videos are held individually while the batch continues.

The current release gate still requires a real trained checkpoint, held-out candidate report, decoded mask report and human-approved representative outputs. Export-time evidence and media checks cannot measure true logo coverage on previously unseen, unannotated footage; collect more diverse reviewed sources and inspect held videos before approving a release.
