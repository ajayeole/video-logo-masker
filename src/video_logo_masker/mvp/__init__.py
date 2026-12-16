"""MVP video logo masking: YOLO11 logo_watermark detection -> temporal verification/tracking -> solid mask -> FFmpeg.

Core logic (temporal, media) is importable without torch; the YOLO adapter imports Ultralytics lazily.
"""
