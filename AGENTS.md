# Project instructions

## Architecture

- Keep a Linux-first Python modular monolith with a CLI, typed core contracts and injected adapters. Keep training separate from runtime inference. Add modules as milestones need them.
- Keep detection, optional identity recognition, tracking, optional segmentation, masking, video I/O, storage and monitoring separate. The baseline is a generic-logo YOLO11 detector with optical-flow and Kalman tracking. Valid detections are eligible for masking regardless of identity.
- Keep SAM2 optional, disabled by default and isolated behind a lazy segmenter interface. Enable it only when paired evaluation shows a measurable benefit that justifies its resource cost.
- Use original-frame pixel boxes with exclusive right and bottom edges. Clip boxes, reject invalid areas, and apply solid white rectangles to every eligible output frame. Update tracking each frame, trigger redetection on uncertainty or scene change, and expire stale tracks.
- Prioritize video I/O before model optimization. Use PyAV and FFmpeg for media timing, encoding and audio. Use OpenCV for tracking and image operations. Carry rational presentation timestamps and preserve VFR spacing, dimensions by default, and audio synchronization. Surface corrupt input and codec errors.
- Protect sources and write temporary outputs alongside the destination. Validate stream integrity, timing and audio before atomic publication. Use SQLite for job state and attempt history, isolate per-video failures, and keep frame buffers bounded with one worker initially.
- Keep detector metrics separate from end-to-end mask quality. Evaluate the decoded output on annotated timelines. Report per-frame coverage, contiguous gaps, excess masked area, tracking failures and stability.

## Testing

- Use pytest with deterministic synthetic inputs and interface-compatible mocks. Separate pure unit, CPU integration, GPU integration, model quality and benchmark tests. Run the applicable tests for each milestone.
- Keep the default development test path runnable without CUDA, model weights, or SAM2. Explicitly mark GPU tests and run them only in a compatible Linux NVIDIA environment with real checkpoints. Skip when prerequisites are unavailable and report skipped or unexecuted tests accordingly.
- Distinguish passed, failed, skipped and not executed checks. Label mocked verification and record missing prerequisites and commands for deferred checks. Report real model quality, CUDA support and performance only after executing and measuring them. Never create placeholder weights or fabricate results.
- Exercise VFR/CFR timing, audio and silent inputs, corruption, box clipping, track recovery, job retries and failure isolation as those paths are implemented. Use source-video-level dataset splits to avoid leakage.

## Portability and dependencies

- Target Python 3.11 on Linux. Validate deployment on a supported Ubuntu NVIDIA host and keep CPU development independent of GPU availability.
- Use `pathlib.Path`, externalized configuration and subprocess argument lists. Isolate OS-specific behavior and executable discovery. Keep machine-specific absolute paths and secrets out of version control.
- Keep the core importable without CUDA, PyTorch or SAM2. Select devices and load models explicitly inside adapters. Isolate base, CPU, GPU, training and development dependencies. Confirm upstream compatibility before selecting pins, then record verified versions and a reproducible lock or export.

## Development workflow

- Follow [the implementation plan](docs/implementation_plan.md). Work on one authorized milestone at a time and preserve existing user changes. Use typed interfaces, small focused modules, explicit errors and structured job logging.
- Verify the milestone's acceptance criteria, record results and limitations, and update architecture decisions and operational documentation when behavior changes. Record provenance and licensing for dependencies, datasets and checkpoints before use or distribution.
- Review the diff and stage only milestone changes. Commit each completed milestone with `Complete milestone N: <description>` before beginning the next one. Milestone 1 uses `Complete milestone 1: project foundation`.
