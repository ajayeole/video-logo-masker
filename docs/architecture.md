# Architecture

## Milestone 0 assessment

The repository is initialized on the unborn `master` branch. The index and working tree held no project files at inspection. There was no implementation, configuration, dataset, checkpoint, or test suite to preserve. Keep existing user work intact if it appears during later milestones.

| Area | Observed in the Linux workspace |
| --- | --- |
| OS | Ubuntu 26.04.1 LTS, Linux x86_64 |
| Python | System CPython 3.14.4 with pip 25.1.1. A user-managed CPython 3.12.16 is also installed. Python 3.11 was absent from PATH and the local interpreter inventory. |
| Python packages | System PyYAML 6.0.3 and SQLite 3.46.1 via `sqlite3`. The system environment lacked pytest, NumPy, PyAV, OpenCV, Pydantic, PyTorch, TorchVision, Ultralytics, and SAM2. |
| Media | FFmpeg and ffprobe 8.0.1. A temporary one-second 96×64 H.264/AAC MP4 encoded, probed, and fully decoded with the system CLI. |
| GPU | `nvidia-smi` is installed but could not communicate with the driver in this session. NVIDIA device nodes were unavailable here. The FFmpeg build lists NVENC. |
| Disk | About 1.7 TiB available at inspection. |

At Milestone 0 the FFmpeg smoke check verified the system CLI with a simple constant-rate file. See the implementation plan for later verification results.

## Components and data flow

The `analyze-overlays` command is a read-only candidate pass for the planned reviewed multi-overlay workflow. It scans overlapping full-frame tiles at higher resolution, including the center, plus wide border strips. An explicitly configured generic detector can add candidates. Spatial duplicates merge, contextual-text OCR can exclude candidates, and every remaining candidate is marked for human review. Persistence alone never authorizes a mask because physical scene graphics can appear stationary. The existing `process-target` path retains its single-target behavior.

The `process-target` command and Python `RemoveLogo` function compose a separate single-target workflow with the shared media pipeline. `detection.reference` localizes a supplied reference using grayscale multiscale correlation and optional SIFT geometry. `tracking.lifecycle` carries one observation and its visibility state. It verifies the current crop each frame and requests a wider search on cuts, weak matches, or scheduled discovery. The manual path uses the same rectangle renderer with caller-supplied source coordinates and time intervals. `process` and the SQLite worker continue to expose generic detections, optical flow, Kalman tracking, and optional SAM2. [Single-target behavior and assessment](single_target.md)

```mermaid
flowchart TD
    CLI[CLI and validated configuration] --> Batch[Batch coordinator]
    Batch <--> DB[(SQLite job history)]
    Batch --> Pipeline[Video processor]
    Pipeline --> Read[Probe and timestamped decode]
    Read --> Localize[Detection scheduler and tracker]
    Localize <--> Detect[Mock or YOLO detector]
    Localize -. optional .-> Recognize[Known-logo recognition]
    Localize -. optional .-> Segment[SAM2 recovery or refinement]
    Localize --> Mask[Rectangle masker]
    Mask --> Encode[Timestamped encode and audio remux]
    Encode --> Output[Validate and publish MP4]
    Pipeline --> Monitor[Job logs, progress and metrics]
    Dataset[Dataset validation and training] --> Checkpoint[Versioned checkpoint and metadata]
    Checkpoint --> Detect
```

- `cli` and `config` validate options and compose adapters. `core` owns typed contracts and errors. Keep hardware and library imports in adapters.
- `video` handles metadata, decoding, encoding, audio and validation. `infrastructure` owns tool discovery, subprocesses and device selection. `masking` owns padded, clipped solid fills, blur, and pixelization and applies every eligible box independently of identity. White solid remains the default. Color is RGB for solid fills; blur and pixelize derive pixels from the original region.
- `detection` emits validated generic-logo detections in original-frame coordinates. `tracking` updates every frame and owns association, confidence, expiry, scene changes and recovery signals. The adaptive scheduler detects at start and on scene cuts or uncertainty, decreases the interval on motion, and backs off for stable tracks. Use elapsed media time when frame intervals would obscure timing.
- `recognition` optionally labels detected crops. `segmentation` optionally refines or recovers prompted tracks. Both are independently injectable, and unrecognized logos remain eligible for masking.
- `pipeline` orchestrates one streaming video at a time, with bounded buffers. Inject the reader, writer, detector, tracker, masker, optional segmenter, and job repository. `storage` owns SQLite and file operations. `monitoring` emits structured, rotating job logs and progress plus stage timings, track losses, speed ratio (media duration divided by processing time), peak RAM, and peak VRAM when available. Frame dumps are opt-in and sampled.
- `training` validates annotations, splits by source video, trains, evaluates, and exports versioned checkpoints and experiment metadata outside runtime inference.

## Core contracts

| Contract | Rules |
| --- | --- |
| `VideoMetadata`, `VideoFrame`, `VideoTimestamp` | Metadata describes streams, dimensions, and timing. Each decoded frame carries a presentation-order index, RGB pixels and integer PTS with a rational time base. Carry duration when available and define missing-timestamp handling explicitly. |
| `LogoDetection`, `Track`, `TrackState` | Use `(x1, y1, x2, y2)` in source pixels with exclusive right and bottom edges. Clip to frame bounds and reject zero-area or otherwise invalid boxes. Preserve confidence, provenance, and optional identity. Track states are NEW, ACTIVE, UNCERTAIN, RECOVERY, LOST and COMPLETED. |
| `ProcessingJob`, `JobStatus`, `ProcessingProgress`, `ProcessingMetrics`, `ProcessingError` | Persist state, attempt and timestamps, source/output, model/config snapshot, frame and time progress, diagnostics, and failure details. Unknown frame totals are valid. |
| `ModelMetadata`, `TrainingRun`, `ValidationReport` | Record checkpoint and dataset provenance, reproducibility data, metrics, and validation failures. Use serializable reports for jobs and evaluations. |

The core protocols define explicit open, read or write, and close behavior for `VideoReader` and `VideoWriter`, including the distinction between EOF and decode failure. `LogoDetector` loads explicitly and exposes detection, health and close. `LogoTracker` exposes initialization, per-frame updates, active/lost tracks, redetection and reset. `LogoSegmenter` exposes load, per-video initialization, box refinement, reset and close. `Masker` applies one or many boxes. `VideoProcessor` accepts paths and a job context. `BatchProcessor` supports submit, run, status, cancel and retry.

## Video and output contract

Probe stream metadata before decoding. Decode video with PyAV and rescale timestamps to the encoder and muxer time bases. Retain relative presentation intervals and the video-to-audio start offset under any timestamp normalization. Average FPS is metadata only for VFR sources. Use FFmpeg for explicit audio stream mapping and remuxing where necessary. Prefer stream copy when compatible, and surface unsupported audio as a job error unless an explicit fallback is configured and validated. Support silent inputs, preserve video dimensions by default, and report malformed files or codec failures.

Stage output alongside the destination on the same filesystem and publish it with an atomic hard link after validation. This refuses an existing destination even if it appeared after validation began. Verify that the file opens, the required streams decode, and dimensions, duration, frame timestamps and audio synchronization meet configured tolerances. Compare decoded audio samples after remuxing. Clean up after errors or cancellation. [Video I/O and fixtures](video_io.md)

## Jobs and recovery

Successful jobs progress through PENDING → VALIDATING → PROCESSING → ENCODING → VALIDATING_OUTPUT → COMPLETED. Encoding overlaps frame processing, and ENCODING records final flush and remux. FAILED and CANCELLED end unsuccessful attempts. Keep claims and transitions transactional, enforce duplicate protection, and preserve attempt history across retries. Isolate failures by video and cancel at safe stage or frame boundaries. Reconcile interrupted work against validated outputs before requeueing. Publish only validated output and record COMPLETED after publication.
