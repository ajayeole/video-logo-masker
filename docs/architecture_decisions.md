# Architecture decision records

## ADR 001 — Linux-first modular monolith

Use a typed Python package with a CLI, injectable adapters, SQLite, and initially one processing worker. Target Python 3.11 on Linux for CPU development and Ubuntu 22.04 or 24.04 with NVIDIA for production. The observed Ubuntu 26.04 and Python 3.14 pairing is a local environment observation. Validate the target interpreter and binary dependencies in an isolated environment. SQLite simplifies setup and job history while transactional claims and state changes guard duplicate work. Revisit parallel workers and external queues only when measured workload requires them.

## ADR 002 — Preserve media timelines before optimizing inference

Use PyAV for decoded frame timing and timestamp-aware encoding, ffprobe for metadata and validation, and FFmpeg for audio remuxing. Keep the first encoder on CPU. OpenCV handles image operations and tracking. Explicitly manage rational time bases, encoder rounding, and any timeline offsets. Validate VFR intervals and audio alignment because an MP4 can open successfully even when its timing has drifted. Add hardware encoding only after parity with the CPU baseline is measured. [PyAV time bases](https://pyav.basswood.io/docs/stable/api/time.html) · [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html)

## ADR 003 — YOLO11 and per-frame tracking

Start with YOLO11s fine-tuned for one generic logo class. Compare 11n, 11s and 11m with the same splits and held-out videos. Unknown identity never blocks masking. Generalization to unfamiliar designs depends on training coverage and must be measured. Use pyramidal Lucas–Kanade optical flow, a Kalman estimate and IoU association, with immediate redetection on uncertainty or scene changes and bounded track expiry. Tracking lowers detector cost but can drift, so compare with detection on every frame. Reassess tracker alternatives against their time and frame-update assumptions. [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11)

The runtime loads Ultralytics on demand from a trusted local one-class checkpoint. A batch worker reuses one loaded detector and verifies the queued checkpoint digest when loading weights. Each video has independent tracking state. The GPU runtime uses CUDA device zero and explicit FP16 selection. [Linux runtime and measurements](gpu_runtime.md)

## ADR 004 — SAM2 is an optional, measured extension

Keep SAM2 disabled by default and lazily loaded behind a segmenter interface. A prompted session may refine or recover a track. Validate frame sequence and per-video state behavior before adopting its temporal predictor. Consider SAM2.1 Tiny or Small only after a paired evaluation against the YOLO-plus-tracking baseline shows better coverage or fewer gaps within an acceptable latency and VRAM budget. Compare on the same hard clips and keep the ordinary path independent of SAM2. [Meta SAM2](https://github.com/facebookresearch/sam2)

## ADR 005 — Evaluate the masked video independently of the detector

Report detector precision, recall, mAP50 and mAP50–95 separately from end-to-end coverage on annotated video timelines. Match source and output frames by presentation time and evaluate every annotated frame, including frames between detector calls. Record coverage, contiguous gaps in frames and seconds, unnecessary background masking, and stability. Select thresholds using validation clips and confirm them on held-out videos. Preserve source-video grouping and use a separate unfamiliar-logo evaluation cohort.

## ADR 006 — Validate and pin dependency profiles

| Profile | Planned dependencies and dependencies on the host |
| --- | --- |
| Base | Python 3.11, PyYAML for layered configuration, typed standard-library dataclasses and protocols, and standard-library SQLite and logging. |
| Linux CPU | Base plus the `media` extra (PyAV and NumPy) and system FFmpeg/ffprobe. The `tracking` extra provides headless OpenCV. Mock processing runs without PyTorch, model weights or CUDA. |
| Development | pytest in the uv `dev` dependency group. CPU integration additionally uses the Linux CPU profile. |
| Linux NVIDIA runtime | Linux CPU profile plus a supported NVIDIA driver, compatible CUDA-enabled PyTorch/TorchVision, Ultralytics and the selected checkpoint. Validate real GPU behavior on the production target. |
| Training | Validated model stack plus dataset and reporting tools selected in Milestone 6. Use a separately reproducible profile. |
| Optional segmentation | A SAM2 installation and checkpoint compatible with the validated GPU stack. Install only when explicitly selected. |

Keep central metadata in `pyproject.toml` and record exact, tested versions and a reproducible lock or export per supported profile. The foundation uses `uv.lock` and a pinned Setuptools build backend. The tested baseline is CPython 3.11.18, PyYAML 6.0.4, pytest 9.2.0 and Setuptools 84.2.1. Before pinning the model stack, check upstream Python, PyTorch/TorchVision, CUDA, driver and SAM2 requirements together and verify installation on the target. Record the actual FFmpeg build and available codecs separately from PyAV's libraries. Review and document licenses and provenance of libraries, datasets and weights before use or commercial distribution. [PyTorch installation](https://pytorch.org/get-started/locally/) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) · [Meta SAM2](https://github.com/facebookresearch/sam2)

The foundation packages came from PyPI. Their installed distribution metadata reports MIT for PyYAML, Setuptools, pytest, iniconfig and pluggy, BSD-2-Clause for Pygments, and Apache-2.0 OR BSD-2-Clause for packaging. Exact runtime and test versions and artifact hashes are in `uv.lock`.

Milestone 2 verified PyAV 18.1.1 with bundled libavcodec 62.28.103 and libavformat 62.12.103, and used system FFmpeg and ffprobe 8.0.1-3ubuntu2 separately. PyAV's package metadata reports BSD-3-Clause for the binding. The Ubuntu FFmpeg build enables GPL and libx264, and the PyAV wheel also exposes the libx264 encoder. Review the exact bundled binary licenses and applicable codec rights before redistribution. [PyAV 18.1.1 package](https://pypi.org/project/av/18.1.1/) · [FFmpeg licensing](https://ffmpeg.org/legal.html)

Milestone 3 uses locked NumPy 2.4.6 for CPU RGB rectangle fills and overlay rendering. The distribution reports BSD-3-Clause, 0BSD, MIT, Zlib, and CC0-1.0 in its package license expression. [NumPy 2.4.6 package metadata](https://pypi.org/project/numpy/2.4.6/)

Milestone 4 locks the PyPI headless OpenCV wheel at 4.14.0.94 for pyramidal flow and Kalman filtering. OpenCV uses Apache 2.0. The wheel publisher documents MIT for its packaging scripts and separate notices for bundled components. [Pinned OpenCV wheel and license notes](https://pypi.org/project/opencv-python-headless/4.14.0.94/#licensing) · [OpenCV tracking APIs](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html)

Milestone 6 verifies locked Pillow 13.0.0 for CPU dataset auditing. Its distribution declares MIT-CMU. The separate training lock resolves Ultralytics 8.4.223 and the official PyTorch 2.11.0 and TorchVision 0.26.0 CUDA 12.8 pair on Linux x86-64. Ultralytics documents AGPL-3.0 and Enterprise licensing options. Actual CUDA execution is deferred until the training host and user-supplied assets are available. [Pillow package metadata](https://pypi.org/project/pillow/13.0.0/) · [PyTorch build matrix](https://pytorch.org/get-started/previous-versions/#v2110) · [Ultralytics licensing](https://pypi.org/project/ultralytics/8.4.223/#license)

## ADR 007 — Source-grouped training clips

Prepare short MP4 clips with FFmpeg video re-encoding and the input stream's time base so VFR spacing survives. Omit audio from visual training clips. Decode each source once to record original frame timestamps and sample unlabeled PNGs for review. Validate every clip's decoded frame count and relative PTS against its source interval before publishing the bundle. Use a content-derived source ID for all chunks and images from one video; the existing source-video split then keeps related frames together. Never turn predictions into ground-truth labels without review.

## ADR 008 — Reviewed source references

Store candidate evidence, explicit reviewer decisions, corrected boxes and intervals, manual additions, negatives, and event history in a local SQLite ledger. A reference crop is decoded from the unchanged source video only after approval. Freeze selected, content-hashed reference crops into an immutable versioned directory; explicitly exclude evaluation sources to prevent leakage. This library is evidence for future candidate matching, not a replacement for on-video verification. Candidate import and crop storage remain separate from runtime inference.

## ADR 009 — Gate training labels on source review

Treat sampled PNGs as unlabeled until every candidate on a selected source has an explicit decision, every approved stationary overlay has visible intervals, and a reviewer signs off that source. Corrections invalidate signoff. Export normalized YOLO boxes only on sampled frames inside approved visible intervals; rejected and physical candidates produce no positive label. Validate the raw corpus before publication, then use the existing source-video split. Moving overlays and frame-varying boxes need per-frame annotation in a later review workflow; this exporter is for stationary reviewed boxes only.

## ADR 010 — Offline visual review handoff

Generate a self-contained local HTML board with decoded source-frame and crop previews, candidate evidence, editable decisions, boxes and visible intervals. The page downloads a JSON decision file and does not write to the review database. An explicit CLI import preflights the actions on a temporary SQLite copy before applying them to the ledger. This keeps review local, works without a web service, and preserves a clear human action boundary. The board previews source frames only; frame-specific tracking labels and direct browser editing of the ledger remain future work.

## ADR 011 — Preserve reviewed training provenance across moves

Keep a review fingerprint separate from the image/label fingerprint so changing a physical negative or reviewer decision changes provenance even when YOLO box rows remain identical. Include candidate status, boxes, identities, intervals, source hashes, reviewer signoff and hard-negative counts in each raw export manifest. Resolve reference crops beside their SQLite review database, and permit explicit source-path rebinding only after hash and dimension checks. No source or draft output is overwritten when a corrected reviewed corpus is exported.

## ADR 012 — Diagnose proposals before release gating

Score the original uncorrected proposal boxes against signed-off human positives using maximum-cardinality, one-to-one IoU matching at 0.5. Count extra proposals as false positives and reviewer-added positive boxes as misses. OCR-excluded proposals are suppressed before scoring. Retain source-level IDs for error analysis. This local diagnostic does not assert that the source was held out from model training or the frozen reference library; therefore its threshold flag is never itself release eligibility. A separate provenance-checked held-out evaluation and human approval remain mandatory.

## ADR 013 — One training box per nested brand instance

An approved wordmark may be wholly inside an approved full-logo box. Keep both human decisions and source crops with the same stable brand identity. When both are visible on a sampled frame, export the largest containing box once as the one-class YOLO target. This prevents two nested labels for one overlay instance while preserving the wordmark as a reviewed reference. Distinct non-nested marks retain separate boxes. This rule does not supply per-frame locations for moving logos; those still need frame-specific review.

## ADR 014 — Verify container and stream compatibility as one media path

MP4, MOV, MKV and WebM use one rational-timestamp reader, bounded encoder and decoded-output validator. Probe the actual demuxed container and streams rather than accepting an extension alone; reject a mismatched family, unsupported extra streams or multiple main video streams. Preserve the input extension for output. Use H.264 for MP4/MOV/MKV and VP9 for WebM. Select audio copy or a container-native conversion independently per track, and check decoded video timing and audio synchronization before atomic publication. A converted audio track cannot have identical decoded sample hashes, so validate its decodability and start/end alignment; copied tracks retain packet and decoded-hash checks. Short training inputs keep their source container, while long inputs produce source-linked MP4 chunks.

## ADR 015 — Release approval before unattended export

Runtime export loads a hash-verified approved release before creating output. It combines generic detector and approved-reference evidence, verifies proposed regions on sampled source frames, and applies masks to all eligible regions in one encode pass. A manifest alone can authorize a logo-free copy; weak candidates, absent verification, output failures and short internal mask gaps hold an individual video with a recorded reason. Named allowed and excluded area profiles belong to the approved release, so a per-video export cannot silently introduce an unreviewed region. These checks are proxies on unseen footage; real mask coverage still requires annotated held-out evaluation during release approval.

## ADR 016 — Promote only after sample output review

The train workbench pauses for candidate decisions, then fits from source-separated labels. It derives reference crops only from approved non-test sources, freezes a test-excluded library, runs held-out candidate inference, and renders solid-white masked drafts for decoded frame evaluation. A local board asks a person to watch each draft and approve or reject it; an approved decision is bound to the exact evaluated file hash before promotion. Rejected samples and corrections create a new run that reuses immutable source clips and copied human decisions while resetting reference crops, labels, model and evaluation. Existing approved releases remain exportable until a later iteration passes the gate.

## ADR 017 — Measure candidate quality after runtime verification

The high-resolution scans intentionally produce broad review proposals, including ambiguous edges and in-video graphics. Their raw proposal precision is useful diagnostic evidence but does not describe which regions unattended export would mask. Held-out release scoring therefore passes proposals through the same model and approved-reference verifier used by export, measures the accepted boxes at IoU 0.5, and retains raw proposal counts separately. A held source fails promotion even if aggregate accepted-box precision looks good. Candidate reports carry an explicit stage field so earlier raw-proposal reports cannot qualify under the revised gate.
