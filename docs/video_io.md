# Video I/O and fixtures

The MP4 writer creates a fresh video stream and omits source container and stream metadata and chapters during remux, including location tags. Audio is stream-copied and standard three-letter audio language tags are carried forward. Encoded geometry, sample aspect ratio, and display rotation are validated independently. Container tags and chapters are distinct from information visible or audible in the source content.

## Media pipeline

1. Probe local MP4-family files with ffprobe. Select the first video stream that represents footage and collect all audio streams. PyAV decodes the selected video in presentation order, using integer PTS and rational time bases.
2. Convert decoded frames to packed RGB24 for image operations. Encode CPU H.264 using the video stream's timestamps. The next PTS determines the current frame's duration, so variable intervals survive encoding. For the final frame use its decoded duration or the known stream end. The encoded stream retains coded dimensions, sample aspect ratio, and the display matrix.
3. Copy each audio bitstream into the MP4 with explicit FFmpeg stream mapping. Preserve the source timestamp offsets, including AAC priming. Silent sources produce silent outputs.
4. Before publication, fully decode the source and output video in parallel and compare every PTS, frame count, geometry, and end time. Compare audio track count, codecs, start and end offsets, and packet timing. Fully decode both sets of audio tracks and compare SHA-256 hashes of their PCM samples. Set the timing tolerance using `video.validation_tolerance_ms`. It defaults to 5 ms and can be set to zero.
5. Stage files under the output directory and atomically publish with a same-filesystem hard link. An existing destination, including a symlink or alias of the input, results in an error. The job removes staging files after normal completion or failure.

The H.264 output is a lossy 8-bit re-encode. It uses 4:2:0 chroma for even dimensions and 4:4:4 for odd dimensions. The pipeline carries one footage stream and all audio tracks. Additional video streams, subtitles, and other container data are outside this milestone. Audio that cannot be copied and decoded in MP4 causes a job error. Missing or non-increasing video timestamps, negative video PTS, midstream resolution changes, and unreadable frames are rejected. The validation pass adds CPU and I/O cost and retains bounded frame memory.

## Deterministic fixtures

The generator produces 16 frames and writes per-frame annotations to stdout. Each annotation gives a presentation timestamp and ground-truth pixel boxes with stable identities. The clip contains a stationary rectangle, a moving rectangle, and an intermittent rectangle clipped at the lower-right boundary. VFR mode cycles through 40, 60, 20 and 80 ms frame durations. The optional AAC tone can start late. AAC priming and the output muxer may affect the exact probed start time.

The CPU integration suite covers generated CFR and VFR media, silent and AAC-bearing inputs, odd dimensions, fractional-rate input with frame reordering, display rotation and aspect ratio, multiple audio tracks, out-of-sync audio, truncation, and source protection. Run `python -m pytest -m cpu_integration` from the configured virtual environment.

## Mock detection and white masking

Use the development profile and pass the JSON returned by `generate-synthetic` to `process --detections`. The manifest includes a contiguous zero-based record for every frame, an integer PTS and rational time-base string, and a `logos` array of boxes. An empty array represents a frame without detections. The adapter checks the decoded frame indices, presentation times and final frame count, and returns class-zero mock detections with unknown identity. It replays supplied boxes on the video timeline. Real YOLO inference is scheduled for Milestone 7.

The processor clips each valid detection to the frame and applies a white RGB fill to every eligible box. `masking.padding_pixels` defaults to 5 and `masking.padding_percent` defaults to 0. The percentage uses the clipped rectangle's width and height independently and rounds outward on each side. The masker preserves all RGB pixels outside the union before H.264 compression.

Set `--debug-dir` to a new directory outside the output MP4 path and `--debug-every` to a positive frame interval to save PNGs. Sampled frames include frame 0 and subsequent multiples of the interval. Yellow outlines show the clipped detections on the original frame. Overlays are separate PNGs and can remain available for diagnosis if the MP4 pipeline fails. The MP4 is published only after media validation.

## Tracking and recovery

Enable tracking with `process --tracking`. Headless OpenCV estimates logo motion using pyramidal Lucas–Kanade with forward and backward checks. A constant-velocity Kalman filter uses elapsed presentation time to predict box center and size. Valid detections correct the track and supply the exact box on detection frames. Only tracks backed by a detection or sufficiently coherent optical flow produce masks. Manifest frame indices and timestamps are checked on every frame.

The scheduler detects at the first frame and on the current frame after weak flow or a scene cut. Otherwise, the defaults are every two frames during search or visible motion, every five frames for stable tracks, and detection on the first frame to reach a 200 ms gap. The scene-cut check uses a downsampled grayscale difference. Timestamp gaps on VFR footage can exceed the time threshold between consecutive frames.

Detections are associated one-to-one using IoU, with overlapping duplicate detections suppressed. Tracks start in NEW, become ACTIVE with current evidence, and become UNCERTAIN when flow weakens. If same-frame detection does not recover an uncertain track, it becomes LOST and stops contributing masks. A recent lost track can regain its ID in RECOVERY when a new detection overlaps its predicted box. Unconfirmed tracks reach COMPLETED after the configured recovery window and are discarded. A scene cut clears old tracks. A new logo in an otherwise stable scene may wait until the next scheduled detection.

Override the `tracking` section in your YAML configuration to tune intervals, scene sensitivity, motion in pixels per second, confidence, association IoU, and the recovery window. Optional debug PNGs show cyan active track outlines and yellow detector outlines. The CLI counts all detector calls and reports subsequent calls as redetections, including an emergency subset.

## Public logo sample

NASA's *Artemis I Complete* footage was downloaded from Wikimedia Commons. The WebM is 1280×720 with VP9 and Opus, runs for 129.3 seconds, and matches the SHA-1 listed by Commons, `1d6db8360ddf29e3d2f896bbd51214b0285ec93f`. Commons identifies the footage as U.S. public domain. NASA publishes separate rules for its insignia and other identifiers. [Source and license](https://commons.wikimedia.org/wiki/File:Artemis_I_Complete_mp4_(720p)_(1107991200674).webm) · [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/)

| Local file in `data/input` | Source interval and observed logos |
| --- | --- |
| `nasa-artemis-i-logos.mp4` | 00:22–01:59, with all the cases below in a single MP4 |
| `nasa-artemis-i-launch-logo.mp4` | 00:22–00:32, with a blue NASA insignia that moves upward and exits the frame as the rocket rises, visible about 00:02–00:05 into the clip |
| `nasa-artemis-i-logo-sample.mp4` | 01:17–01:59, with the red NASA wordmark on the left side of Orion around 00:08–00:10, the NASA Live watermark in the upper right around 00:14–00:23 and 00:35, and the centered Artemis emblem around 00:39 |

The downloaded original is `nasa-artemis-i-complete.webm`. The excerpts were transcoded to H.264/AAC and passed a full FFmpeg audio and video decode. The full WebM emitted an Opus packet-header error during inspection, so the MP4 examples use source intervals that decode cleanly. Local media stays in the ignored data directory. Automated tests generate their own fixtures offline.
