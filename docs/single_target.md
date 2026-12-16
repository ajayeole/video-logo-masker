# Single-target MP4 masking

## Repository assessment

The starting code already had two working processing paths. The development path replayed timestamped detections, and the GPU path used a generic YOLO11 detector with Lucas–Kanade optical flow, Kalman filtering, and optional SAM2. Both fed the shared RGB rectangle renderer and the PyAV/FFmpeg media path. The SQLite worker already provided per-video failure isolation, retries, and publication recovery. Training and detector evaluation ran separately. The starting CPU suite passed 74 tests in this checkout.

The generic detector has no information about which mark the operator intends to mask. The existing GPU pilot also reported below 0.4% mAP50 across the held-out split and zero frames meeting 98% target mask coverage on its evaluated held-out clip. The mock fixture knew every location in advance. Neither path made a single logical target safe to infer from arbitrary footage. [Pilot results](gpu_runtime.md) · [Prior SAM2 evaluation](sam2_evaluation.md)

The single-video command can discover a persistent screen graphic from the input MP4 and extract a reference crop in memory. An explicit reference or manual box can identify a specific target. The command reuses the media, masking, logging, and geometry code, with no model weights. The existing jobs, mock detector, training, and GPU adapters remain available for their existing workflows. The CPU profile already uses headless OpenCV. No dependencies were added or removed.

## Run and configure

Run `bash scripts/setup_linux.sh` on Linux with Python 3.11 and FFmpeg/ffprobe available. Run `.venv/bin/video-logo-masker doctor` to check the installation. Automatic and reference-guided modes use the locked `media` and `tracking` extras. Manual coordinates use the `media` extra. [Setup and commands](../README.md)

Run `video-logo-masker process-target --input clip.mp4 --output masked.mp4` for video-only discovery. It samples up to 32 frames by default, compares edge directions at fixed source positions across changed backgrounds, and requires evidence from at least four samples. Similar candidates cause the command to stop without publishing. The report's `selection` section gives the chosen source-pixel rectangle, seed timestamp, supporting sample count, and selection reason. `discovery` gives the scan strategy and excluded candidate regions. The method identifies screen overlays through persistence; it cannot name a brand or semantic object. Static scenes, brief appearances, moving marks that never settle, and other persistent graphics can defeat or mislead discovery.

A tightly cropped reference should contain the entire logo and have distinct grayscale detail. For a logo with cutouts, a transparent PNG can exclude much of the background. The loader trims clear outer margins and uses pixels with alpha of at least 32 as match support. Position and size are determined in the source frame. Start with a crop close to the target size, then adjust the search range if the video renders it larger or smaller. Reference runs take one image per video.

| Option | Default | Effect |
| --- | --- | --- |
| `--scale-range MIN MAX` | `0.5 2` | Search scales relative to the trimmed reference dimensions. Accepts ordered values from 0.05 to 20. |
| `--scale-steps N` | 9 | Number of geometrically spaced full-frame sizes, from 2 to 32. Equal min and max fix the coarse search scale. |
| `--confidence SCORE` | 0.82 | Minimum normalized template correlation for discovery, from 0.5 to 1. Local continuation can use a threshold up to 0.04 lower. SIFT uses its own geometric checks. |
| `--ambiguity-margin SCORE` | 0.04 | Reject distinct template peaks whose scores differ by no more than this value. |
| `--samples N` | 8 | Uniform presentation-time samples per discovery pass, up to 32. Zero skips preflight. |
| `--discovery-samples N` | 32 | Automatic crop discovery sample count, from 8 to 48. Increase it for shorter visible intervals in long footage. |
| `--search-region CORNER` | Whole frame | Select `top-left`, `top-right`, `bottom-left`, or `bottom-right` for discovery and verification of a stationary watermark. |
| `--global-every N` | 5 | Maximum number of frames between full-frame searches while absent. Use 1 for brief appearances in unknown positions. |
| `--bridge-gap-ms N` | 0 | Opt in to filling gaps of at most N milliseconds when confirmed boxes overlap by at least 0.80 IoU. |
| `--no-features` | SIFT enabled | Run template-only search for comparison or lower CPU cost. |

The shared YAML settings `masking.padding_pixels` and `masking.padding_percent` control how far each side of the rectangle extends. The defaults add five source pixels. `video.validation_tolerance_ms` controls timing validation. `tracking.scene_threshold` controls the scene-cut trigger. The `process-target` report includes processed and masked frame counts, visibility-state counts, sampled evidence, full and local search counts, feature recoveries, and stage timings. The manual box accepts a union of start-inclusive, end-exclusive visibility intervals in seconds from the first PTS. Negative upper-left coordinates are clipped, and a wholly out-of-frame box is rejected.

## Localization and lifecycle

1. Probe dimensions, average frame rate, duration, and available frame count before processing. With duration metadata, seek across the timeline and use the first presented frame at or after each sample time. A staggered discovery pass runs when fewer than two samples match. Only timestamps and candidate rectangles are kept for later use.
2. Process every output frame in source presentation order. A recent or sampled box narrows the search. A strong match in the previous crop keeps the box stationary. Otherwise, multiscale local matching updates its position and scale. A clipped edge match can follow a target at a known scale while enough of it remains visible. Scene cuts and uncertain tracks trigger full-frame relocalization. Short appearances in a new position can fall between full-frame searches.
3. Resolve difficult template misses with SIFT ratio matching and a RANSAC similarity fit. Require distinct supporting keypoints, geometric spread, plausible scale and rotation, and a visible projected rectangle. This fallback helps when a semi-transparent watermark blends differently with the background.
4. The visibility states are absent, entering, settled, exiting, and reappearing. Three identical observations settle a box. Shrinking, weakening, or the first unsupported frame can signal exiting. The renderer also checks retained edge structure at the last stable location to distinguish a low-confidence match from contradictory evidence.
5. Fill the clipped rectangle with exact white RGB before encoding. The H.264 output can have codec-dependent edge values. The writer keeps a bounded number of RGB frames, honors rational PTS and durations, remuxes all audio streams, and validates frame count, timing, geometry, audio hashes and packet timing before publication. It strips source tags and chapters by default.

The full-frame template cost depends on frame dimensions, scale count, and the smallest candidate. For stable content, verifying a crop avoids whole-frame grayscale conversion. SIFT and wide searches increase cost during frequent scene changes or long absences. The current CPU workflow does not use GPU inference. [Media and codec details](video_io.md)

Use a corner hint when you know roughly where a stationary watermark is. It analyzes the outer quarter of the frame along both axes at up to 640 pixels on the long edge. Median signed gradients retain edges that stay at the same screen position as the surrounding image changes. Candidate ranking uses recurring edge strength and declines similar alternatives. After discovery, it verifies the fixed box with the retained edge directions. Faint frames can still drop below the verification threshold. The gap bridge covers short bracketed misses, and `--box` covers the full clip when the graphic is intended to be masked continuously.

When the fast whole-frame scan finds no reliable target, the default automatic path retries eight overlapping tiles along the edges and corners. Each tile is sampled at up to 640 pixels on its long edge, providing a closer look without enlarging the source itself. Strong competing eligible regions prevent publication. An explicit `--search-region` limits that search to a known corner.

If automatic discovery returns no candidate, or its candidate appears in fewer than two thirds of the samples, the command checks overlapping top and bottom strips at up to 1,024 pixels on the long edge. This scan groups adjacent letter edges and looks for stationary wordmarks wider than 4:1 and up to 14:1. A wordmark needs support in at least two thirds of its samples and must beat an existing candidate by at least three supporting frames. Per-frame edge verification controls when the resulting fixed mask is applied. The report identifies this path as `high-resolution-wordmark`.

The optional English Tesseract check examines only discovered candidate regions. A recognizable date or dateline, a labeled contact, identity or address field, an email address, or a reporter-name credit with explicit context can exclude a box from logo selection. The same role must be recognized in at least two distinct sample frames. A bare number, ordinary wordmark, or unreadable crop remains eligible for the existing discovery checks. Reports record the role and its box and omit the recognized text. This filter preserves the excluded regions during watermark masking. Redacting personal information is a separate policy. With OCR unavailable, discovery falls back to visual evidence and still withholds comparable candidates for review. [Tesseract CLI and TSV output](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html)

The VOA border retry originally treated the dateline as a competing graphic. Local Tesseract 5.5.0 with English data excluded that box as a dateline and selected the lower-right VOA watermark. The verified environment used Ubuntu packages `tesseract-ocr` and `libtesseract5` at `5.5.0-1build1`, `tesseract-ocr-eng` at `1:4.1.0-2build1`, and `libleptonica6` at `1.86.0-1`. The packages were checked against the Ubuntu index SHA-256 values. No Python dependency was added. [Tesseract license](https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE)

On the prepared 1920 × 1080 VOA clip, whole-frame discovery rejected the input. The `bottom-right` hint located the watermark at `(1711, 950, 1840, 1007)` with support from 22 of 32 sampled frames. With 1.25-second gap bridging, 1,196 of 1,696 decoded frames met the 98% white coverage threshold in that region. A full-clip manual box of `(1692, 936, 1847, 1026)`, covering the extent of 17 annotated watermark boxes, reached 100% in the checked region on all frames. Both outputs passed zero-tolerance video timing and audio validation against the prepared MP4. [Earlier YOLO pilot on the same source](gpu_runtime.md)

### Keep a stationary mask through low contrast

After two nearby confirmations, the renderer can retain the last box for up to 1.25 seconds when weak edges still align with the expected logo contour. A merely uninformative crop does not qualify. Three consecutive frames with strong, mismatched edges confirm disappearance for the fallback and block it from filling that run. This is a test of visible structure in flattened frames, so a watermark with no measurable trace remains uncertain. The report separates `visibility_held_frames` from timer-bridged frames and raw detector lifecycle states.

For an overlay that stays in place while the background changes, `--bridge-gap-ms 1250` waits for reacquisition and covers both confirmed box estimates through a gap of up to 1.25 seconds. Time is measured using source presentation timestamps. Leading and trailing misses, longer gaps, and gaps followed by a substantially different box remain unmasked. The lookahead buffers at most 240 frames and spills to a temporary file alongside the output above 8 MiB. The CLI reports `bridged_frames` separately from the total `masked_frames` count.

The option is off by default because a brief genuine disappearance followed by reappearance at the same position can also meet these conditions. For a logo known to be present throughout the clip, `--box` provides a fixed full-clip mask. Use `--box` and `--visible` for known visibility intervals. This fallback works with the existing CPU detector and does not require YOLO training.

On the 2,007-frame EP_07 clip, the original automatic output dropped the mask on 74 frames in 13 intervals. The longest interval was 1.20 seconds. Automatic processing with `--bridge-gap-ms 1250` filled all 74 frames. Every decoded frame exceeded 99.9% near-white coverage in the checked logo region. Video presentation timestamps and decoded audio matched the source at zero tolerance. The VFR regression test verifies that long misses, shifted reacquisition, and leading or trailing misses remain unmasked.

With the edge-based visibility check enabled by default, EP_07 retained the mask on the same 74 frames without the optional timer bridge. All 2,007 decoded frames exceeded 99.9% near-white coverage in the checked logo region, and exact timing and audio validation passed again. Controlled tests cover a faint overlay followed by actual absence, an observable disappearance that blocks the bridge, and one or two small graphics near opposite frame edges.

## Detector and tracker selection

| Approach | Evidence and role |
| --- | --- |
| Multiscale grayscale template matching | Fast for stationary marks, including the controlled corner and fade cases. Binary alpha support handles synthetic cutouts. Similar grayscale patterns, background changes within a watermark, and large deformations can lower discrimination. |
| ORB with ratio matching and RANSAC | On the 13 sampled Artemis frames, standard ORB had 21 reference keypoints and reached at least four geometric inliers on three of eight visible samples. It lost support on the brighter interval. |
| SIFT with ratio matching and RANSAC | The same crop had 72 reference keypoints. In the exploratory comparison, all eight visible samples produced affine fits with at least 17 inliers before runtime geometry and ambiguity checks. The fallback requires no additional Python package. |
| Local templates versus optical flow, KCF, or CSRT | Local templates provide current-frame identity evidence and can reuse a fixed box. Optical flow and Kalman tracking remain in the generic route. The repository previously measured optical-flow recovery. KCF and CSRT were reviewed as tracker options. No paired quality or performance runs were made for them. |
| Custom RF-DETR Small or YOLOX | Candidate detectors for cases without suitable crop references. RF-DETR Small and YOLOX publish Apache-2.0 code and COCO starter checkpoints. A useful one-target model would need suitable target-aware logo labels, deployment rights, and a held-out comparison. No implementations, training, or measurements were added for these models. [RF-DETR checkpoints](https://rfdetr.roboflow.com/latest/learn/pretrained/) · [YOLOX upstream](https://github.com/Megvii-BaseDetection/YOLOX) |

Reference matching and geometry use the existing locked OpenCV wheel. [Template matching](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html) · [OpenCV license](https://github.com/opencv/opencv/blob/4.x/LICENSE)

## License and provenance review

| Item | Review |
| --- | --- |
| Repository source | The current tree has no LICENSE/COPYING file or project license in `pyproject.toml`. The owner needs to establish distribution terms. |
| CPU runtime | PyYAML 6.0.4 is MIT. PyAV 18.1.1 declares BSD-3-Clause. NumPy 2.4.6 reports BSD-3-Clause, 0BSD, MIT, Zlib, and CC0-1.0 for its wheel components. Headless OpenCV 4.14.0.94 uses Apache-2.0 for OpenCV and MIT for packaging scripts, with separate notices for bundled components. [Foundation dependency evidence](architecture_decisions.md) |
| Media binaries | The system FFmpeg build enables GPL and libx264. PyAV bundles separate FFmpeg libraries and exposes the libx264 encoder. Review bundled notices, GPL obligations, and codec rights for the exact binaries being distributed. [FFmpeg licensing](https://ffmpeg.org/legal.html) |
| Dataset and development | Pillow 13.0.0 reports MIT-CMU. pytest and Setuptools report MIT, as do pluggy and iniconfig. Pygments is BSD-2-Clause and packaging is Apache-2.0 or BSD-2-Clause. Exact dependency and artifact versions are in `uv.lock`. [Existing dependency review](architecture_decisions.md) |
| Optional GPU and training | Ultralytics 8.4.223 and its THOP package report AGPL-3.0. Ultralytics offers separate Enterprise terms for its code and models. PyTorch reports BSD-3-Clause, TorchVision BSD, Triton MIT, and NVIDIA CUDA runtime components have separate NVIDIA terms. Important training runtime dependencies reviewed from wheel metadata include Matplotlib (PSF-style license), Polars (MIT), SymPy and NetworkX (BSD), Requests (Apache-2.0), and psutil (BSD-3-Clause). The optional SAM2.1 checkpoint comes from Meta. The existing adapter uses it through the Ultralytics stack. [Ultralytics terms](https://www.ultralytics.com/license) · [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) · [TorchVision license](https://github.com/pytorch/vision/blob/main/LICENSE) · [SAM2 upstream](https://github.com/facebookresearch/sam2) |
| Inputs and weights | Use local references and footage with documented permissions. The Artemis footage was verified against the Commons SHA-1 and used only for local evaluation. NASA's identifiers have separate usage rules. Existing pilot sources such as EP_07 and Mountaintop lack a redistribution grant in the inspected dataset manifest. The derived pilot weights need a redistribution review covering base weights, training stack, and underlying footage and annotations. [Commons source and footage license](https://commons.wikimedia.org/wiki/File:Artemis_I_Complete_mp4_(720p)_(1107991200674).webm) · [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/) |

## Verification

The CPU integration tests generate known source boxes, presentation timestamps and visibility intervals offline. They decode the actual MP4 to check at least 98% near-white coverage on each visible target, zero mask pixels on controlled absent frames, and an upper bound on added pixels outside the padded rectangle. Coverage includes all four corners, different sizes and resolutions, a distractor, moving and scaling entrance and exit, partial clipping, fades, semitransparency over a changing background, disappearance, and reappearance at a new position. Additional checks cover duplicate matches, incorrect references, geometric feature recovery, manual intervals, corrupt input, preserved VFR and delayed AAC, and stripped location tags.

The 16-frame VFR lifecycle fixture had ten visible observations and six absent frames. Decoded target coverage was 100% on all ten observations. Missed and false masking durations were both zero. The contiguous gap and mean overlap-centroid jitter relative to the annotated logo were zero. With five-pixel padding, 47.8% of the pixels whitened by the mask were outside the small annotated target boxes. The padding setting trades coverage against surrounding area.

```sh
.venv/bin/python -m pytest -m 'not gpu and not model_quality and not benchmark'
.venv/bin/python scripts/benchmark_target.py
```

### Real footage comparison

The Artemis I Complete excerpt ran from 01:29 to 01:42 of the local WebM, transcoded to H.264/AAC for input. The reference was the `84 × 82` crop at source coordinates `(952, 162)` three seconds into the excerpt. Both runs used `--confidence 0.70 --scale-range 0.85 1.65 --global-every 3`. Both outputs validated at zero timing tolerance. FFprobe reported H.264 at 1280 × 720, 312 video frames, 24000/1001 average FPS, and one AAC track. The reference, prepared input, and clip use the same source, so this is an exploratory comparison of reference methods.

The decoded comparison used 13 independently boxed sample frames, one at or immediately after each `n + 0.5` second mark. Eight samples contained the target. With SIFT fallback, all eight visible boxes reached 98% near-white coverage, compared with five using templates alone. Neither run added a connected white region of at least 500 pixels on any of the five absent samples. The combined path masked 179 frames over the full clip and used SIFT on 44 of them. The template-only path masked 120 frames. Full-clip mask counts are operational measurements. The quality labels cover the 13 samples. [Machine-readable measurements](single_target_results.json)

The video-only run on the same excerpt found the NASA Live overlay without a supplied image or coordinates. Twelve of 32 discovery samples supported the selected source-pixel box `(1104, 104, 1230, 222)`. The encoded output met the 98% coverage threshold on seven of the eight visible evaluation samples. It missed the sample at 3.5035 seconds, when the overlay appeared smaller and farther left. None of the five absent samples gained a connected white region of at least 500 pixels. The output passed zero-tolerance media validation. [Video-only run data](single_target_results.json)

### CPU resource measurements

Each run used a synthetic 5 FPS MP4 with one stationary logo, a constant background, and an AAC tone on an Intel Core Ultra 7 265K. Wall time includes publication checks and excludes fixture generation. CPU is the process-tree CPU time divided by wall time, with one fully used core equal to 100%. RSS is the largest process peak reported by GNU time. The media column includes masking, decode, encode, audio, setup, and validation. All outputs passed media validation and all 24,300 frames were marked for masking.

| Scenario | Discovery (s) | Local verification (s) | Media pipeline (s) | Wall (s) | CPU | Peak RSS (MiB) | Output (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 min, 720p | 0.21 | 0.11 | 2.08 | 2.57 | 276% | 159 | 0.58 |
| 10 min, 1080p | 0.18 | 4.73 | 33.48 | 38.55 | 260% | 221 | 6.13 |
| 60 min, 1080p | 0.19 | 31.58 | 200.16 | 232.07 | 247% | 233 | 36.79 |
| 10 min, 4K | 0.42 | 1.29 | 72.17 | 74.01 | 388% | 435 | 6.83 |

On the matching 4K workload, crop verification reduced local processing time from 34.12 s to 1.29 s and total wall time from 108.22 s to 74.01 s. The 60-minute and 10-minute 1080p workloads differed by about 12 MiB in peak RSS. These measurements characterize stationary 5 FPS footage. Full-frame recovery over changing backgrounds incurs additional cost. The real 24 FPS Artemis clip took 12.43 s with the fallback enabled and 6.53 s with templates alone. [Run data and hashes](single_target_results.json)

### Remaining acceptance work

The evaluation covers controlled fixtures and one real source. Deployment across unfamiliar logos, hard transparency, frequent scene changes, or codecs outside this MP4 path needs a representative, source-separated acceptance set with dense visibility annotations. Fully transparent marks, lookalike references, tight crop errors, heavy blur, and visibility with less than two-thirds of an edge-clipped target can leave coverage gaps. Confirm critical outputs with annotated QA or supply a manual box and verified visibility intervals. When a reliable reference is unavailable, a target-aware model needs additional rights-cleared labeled footage.

The Python 3.11 CPU suite passed 88 tests, including controlled video-only discovery, refusal on ambiguous or missing evidence, and decoded VFR mask verification. Ruff, mypy on the revised runtime modules, and the baseline diff whitespace check passed. GPU tests were deselected for this run. The earlier reference milestone collected both GPU cases with real local checkpoints and skipped them after the CUDA availability check.

## Change inventory

| Change | Files |
| --- | --- |
| New runtime modules | `detection/discovery.py`, `detection/reference.py`, `tracking/lifecycle.py`, `pipeline/target_video.py` under `src/video_logo_masker` |
| New verification | `tests/unit/test_reference.py`, `tests/integration/test_target_video.py`, `scripts/benchmark_target.py` |
| New documentation and measurements | `docs/single_target.md`, `docs/single_target_results.json` |
| Updated runtime | `cli/commands.py`, `core/models.py`, `video/audio.py`, `video/decoder.py`, `video/metadata.py` under `src/video_logo_masker` |
| Updated documentation | `README.md`, `docs/architecture.md`, `docs/implementation_plan.md`, `docs/video_io.md` |

The session's working tree had an empty `.git` directory. A read-only comparison used the matching sibling checkout's `master` baseline, `cad14f8`. The existing README addition, training configuration changes, and beginner workflow guide were preserved. No files were removed and no dependency or lock-file changes were needed.
