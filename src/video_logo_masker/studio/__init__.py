"""Video Logo Masking Studio: FastAPI backend + SQLite job queue + separate GPU workers over the MVP services.

The GUI never reimplements the pipeline: video jobs call `mvp.services.mask_videos`, training/eval jobs wrap
`mvp.services.TrainingJob` / `EvalJob` (scripts/train_mvp.py), and GPU access is serialised by `mvp.gpu.GpuLease`
plus a free-VRAM check (studio.scheduler). Start everything with `scripts/studio.sh`.
"""
