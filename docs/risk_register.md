# Initial risk register

All risks are open at Milestone 0. Impact reflects the potential effect on correctness or delivery.

| ID | Risk | Impact | Mitigation and verification milestone |
| --- | --- | --- | --- |
| R01 | System Python differs from the project target and binary compatibility may differ across Ubuntu releases. | High | Verified an isolated Python 3.11 environment in M1. Test and pin the media dependencies in M2 and verify the production GPU profile on its target host in M7. |
| R02 | NVIDIA driver access depends on the execution environment. CUDA, FP16, NVENC and memory behavior are unknown. | High | M1 saw the driver on the host and verified startup with GPU access unavailable in the restricted session. Keep CPU and mock paths independent. Verify PyTorch, model inference and memory metrics in M7, and NVENC if evaluated in M8. |
| R03 | VFR, reordered frames, stream offsets or muxer timestamp rounding can cause A/V drift. | High | Preserve rational PTS and compare relative frame timing and audio start/end offsets on VFR, CFR, and delayed-audio cases in M2. |
| R04 | Truncation, incompatible codecs, audio mapping errors, disk exhaustion or aliased destinations can cause loss or partial output. | High | Add explicit input/output validation, filesystem and disk checks, temporary output, full decode validation, and atomic publication in M2. Exercise interruption, failures and cleanup in M5. |
| R05 | Good detector metrics can hide tracking gaps, stale boxes and excessive masks. | High | Evaluate decoded output per annotated frame and report contiguous gaps, excess masking and stability. Exercise scene cuts, loss and recovery in M3/M4 and repeat on real video in M7. |
| R06 | Dataset leakage and limited coverage can inflate quality estimates for unseen logos, watermarks or small logos. | High | Split by source video, audit duplicates and annotation quality, maintain held-out unfamiliar-logo and hard-case cohorts, and report sliced metrics in M6/M7. |
| R07 | Crashes between publication and SQLite status updates can strand jobs or duplicate outputs. | High | Use transactional claims, attempt history and reconciliation after restart. Exercise both sides of the publication boundary in M5. |
| R08 | Long or high-resolution files can exhaust RAM, disk or VRAM. | High | Stream frames, bound buffers, check disk space, use one worker, and record resource peaks. Verify out-of-memory handling and recovery without false completion in M7. |
| R09 | SAM2 can add GPU memory, latency or state-management failures for little rectangular-mask benefit. | Medium | Keep it disabled by default. Measure paired coverage and cost on difficult clips and verify per-video lifecycle in M8. |
| R10 | Dataset, weights and dependency licensing can constrain use or distribution. | High | Record provenance and licensing before using weights or datasets, including the actual FFmpeg build, and document commercial review needs before deployment. Address during M2 and M6–M8 as components are selected. |
| R11 | Different FFmpeg and PyAV builds can expose different codecs and timestamp behavior. | Medium | Record build and linked-library versions, validate required codecs at runtime, and replay media fixtures on supported Linux targets in M2 and M7. |
