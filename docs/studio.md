# Video Logo Masking Studio (GUI)

A local web app over the same Python services the CLI uses (`video_logo_masker.mvp.services`). Nothing in the GUI
reimplements detection, tracking, masking or training: video jobs call `mask_videos`, training/eval jobs run
`scripts/train_mvp.py` through `TrainingJob` / `EvalJob`, and dataset import reuses `scripts/dataset/download_roboflow.py`.

```
browser (React + TS + Tailwind)  ──HTTP/WebSocket──>  FastAPI (studio.api)   requests only validate + enqueue
                                                          │  SQLite data/studio/studio.db  (jobs, events, datasets, models, exports)
          ┌───────────────────────────────┬──────────────┴───────────────┐
   worker --queue train             worker --queue video            worker --queue cpu
   training, evaluation,            video masking (GPU)              dataset import / validation /
   checkpoint comparison (GPU)                                       analytics / synthetic builds (CPU)
          └── queue policy + priority ─> GpuLease (~/.cache/video_logo_masker/gpu0.lock) ─> free-VRAM check ──┘
```

* Training and video processing are **separate worker processes on separate queues**. Before touching CUDA a job takes
  the cross-process `GpuLease` (shared with the CLI and `train_mvp.py`) and then checks free VRAM
  (`configs/studio.yaml: gpu.vram_*_mb`). A job that can't get the GPU stays in **Waiting for GPU** (the UI shows who
  holds it); it never crashes or competes for VRAM. For training, the lease fd is inherited by the training process,
  so the GPU stays reserved even if the worker dies.
* **GPU queue** (page *GPU Queue*): one GPU job at a time. When several jobs wait for the GPU the policy decides who
  goes first — `video_first` (default), `training_first` or `fifo` — then priority, then queue position. Running jobs
  are never pre-empted. Queued jobs can be moved up/down, re-prioritised, cancelled, and given a per-job VRAM
  admission threshold (e.g. a yolo11n run needs far less than the 9000 MB default). Each GPU job records wait time,
  time on the GPU, peak VRAM and mean utilisation (sampled every 3 s) in its history.
* Job state is persistent. If a worker is restarted, jobs it was running are marked **Interrupted**; training can be
  resumed from `weights/last.pt` (**Resume from last epoch**). There is no pause: Cancel + Resume is the supported path.
* Live progress: the API pushes job changes, GPU/RAM/CPU stats and worker heartbeats over `/ws` every 1.5 s.

## Install

Python deps (into the venv that has ultralytics/torch):

```bash
uv pip install --python .venv-training/bin/python -e ".[training,studio]"     # or: fastapi uvicorn websockets python-multipart psutil
```

Frontend (Node.js >= 20): `scripts/studio.sh build` (runs `npm ci` + `npm run build` in `frontend/`).

## Run

```bash
scripts/studio.sh            # foreground; Ctrl+C stops API + all workers
scripts/studio.sh start      # background;  scripts/studio.sh status | stop
# open http://127.0.0.1:8765
```

Environment: `VLM_PYTHON` (python to use; default `.venv-training/bin/python`, in a git worktree the main checkout's),
`VLM_ASSET_ROOT` (where `models/`, `datasets/`, `data/input/`, `runs/` live; auto-detected for worktrees),
`VLM_STUDIO_HOME` (default `data/studio`), `STUDIO_HOST` / `STUDIO_PORT`,
`ROBOFLOW_API_KEY` (read from the environment only; the launcher also picks up an `export ROBOFLOW_API_KEY=` line from
`~/.bashrc` without printing it). Logs: `data/studio/logs/{api,worker-*,job_<id>}.log`.

Development: `scripts/studio.sh start` then `npm --prefix frontend run dev` (Vite on :5173 proxies `/api` and `/ws`).

## Modules

| Page | What it does (all real backend calls) |
|---|---|
| Dashboard | dataset/image counts, active model + headline metric, latest training job, processed-video counts, live GPU (util, VRAM, temp, lease holder), RAM/CPU/disk, worker status, active jobs, recent activity |
| Datasets → Analytics | per split: images, labelled/negative counts, class balance, sources (synthetic background video/tint, Roboflow, real clips), box position + size heatmaps, aspect/area histograms; issues (tiny, huge, out-of-frame, overlapping boxes) with thumbnails; exact copies (sha1) and near-duplicate clusters (64-bit dHash, Hamming ≤ 4) with **cross-split leakage** called out |
| Datasets → Generate synthetic | UI over `scripts/dataset/build_mvp_dataset.py`: counts per split, seed, share of images with a logo, hard-negative overlay probability, second logo, opacity / logo-size / JPEG ranges, corner + partly-outside placement, tint-mode weights, background-video and logo-source filters, optional real clips / Roboflow conversions. **Preview 24 samples** renders a contact sheet with boxes (nothing is written to a dataset); **Build** runs as a CPU job with live progress, writes `data/studio/builds/<name>/config.yaml` (reproducible) + `data/studio/datasets/<name>/`, checks split leakage, registers the dataset and queues its analytics |
| Experiments | every Studio experiment + `runs/mvp` run; pick 2+ → overlaid loss/metric curves, test metrics table, config diff; **Measure on GPU** runs `scripts/compare_checkpoints.py` (false positives per background video on the logo-free synthetic test images) |
| Models | version chain per lineage (base → v1 → v2) with git commit, dataset fingerprints, config; notes + tags; **Approve for inference** (with note), **↶ Roll back active model** to the previous approved version, **Evaluate**, **Download .pt**, **Export bundle (.zip)** (.pt + model card + run files), delete with blockers (active/rollback target) |
| GPU Queue | active jobs of all queues with position, priority, ▲▼ reorder, VRAM need (editable) vs free VRAM ("fits now", "waiting its turn behind #N", "GPU busy: holder"), cancel; policy selector; GPU history table (waited, on GPU, peak VRAM, avg util, VRAM sparkline) |
| Datasets | existing datasets under `datasets/mvp` are **linked read-only**; import a local folder (Inspect shows layout, splits, original classes to keep), a ZIP (path or browser upload; the archive is kept byte-for-byte) or a Roboflow project/version. Every kept class is converted to `logo_watermark`, polygons become boxes, coordinates are clipped, a deterministic val split is created if missing. **Validate** checks labels, class ids, ranges, unreadable images and finds exact + perceptual (dHash) duplicates within and across splits (leakage). Gallery shows images with their boxes; select several datasets → **Train with selected** |
| Training & Models | dataset multi-select, base checkpoint (COCO YOLO11 n/s/m or a trained logo model), epochs, batch, imgsz, lr0, patience, optimizer, cache, mosaic/mixup/flip/HSV/scale/translate/rotation; live loss + metric charts (results.csv), GPU during training (resources.csv), log tail; Cancel / Resume; evaluation of the best checkpoint on each dataset's test/extra splits; model registry with sha256 + metrics, **Approve for inference**, **Evaluate**, **Remove** (Studio-trained, unapproved only) |
| Video Processing | add files / folders (browser or pasted path; ffprobe info shown), recursive, model, detection / temporal / tracking settings, **mask type** (solid colour + opacity / blur strength / pixel block size, extra padding; live one-frame preview), output folder, container (same/mp4/mkv/mov/webm/avi), codec, CRF; batch progress per video and stage |
| Export & History | every processed video with status, time, model + sha, mask style, config overrides, timing; before / after / detected-region frame previews at any time (with mask-segment shortcuts); source vs output properties (resolution, fps, frames, duration, audio); **Open output location** (xdg-open on this machine when a desktop session is available) and **Download**. **Processing diagnostics**: why the target was chosen (each candidate site's gates — hits, span, evidence — static/edge prior, presence coverage, final score), stage timings (decode+track, detector, presence verification, render+encode), a clickable timeline (detector confidence, how the target was seen: detector/template/verification, per-site presence scores, mask on/off, track spans), a frame scrubber with an overlay of raw detections, tracks, sites and the mask box, links to `report.json` and `diagnostics.json` |

Each experiment lives in `data/studio/experiments/<name>/` (generated `train.yaml`, merged `data.yaml`,
`dataset_manifest.json`, eval-set yamls, Ultralytics run, `run_record.json`, `eval.json`); its checkpoint is copied to
`data/studio/models/<name>.pt` and registered with its sha256 and metrics.

## Tests

```bash
PYTHONPATH=src .venv-training/bin/python -m pytest tests/studio -q          # CPU only: scripted detector, fake training job
npm --prefix frontend run typecheck && npm --prefix frontend run build
.venv-training/bin/python scripts/studio_ui_smoke.py --video data/input/clip.mp4 --train-dataset <name>   # headless Chrome, needs a running stack + GPU
```

`scripts/studio_ui_smoke_m2.py --part a` (analytics, experiment comparison, model versions) and `--part b --video
<clip>` (GPU queue with a tiny yolo11n training holding the GPU, reorder/priority/VRAM/policy/cancel, diagnostics,
synthetic preview + build) drive the Milestone 2 pages the same way (screenshots `data/studio/ui_smoke_m2/m2_*.png`).

The UI smoke test clicks through the real UI: validates and imports a dataset, starts a video job, starts a short
training run that must show *Waiting for GPU* until the video job finishes, cancels it after the first epoch, opens the
export previews and saves screenshots to `data/studio/ui_smoke/`.

## Cleaning up (delete APIs)

| Endpoint | Removes | Refuses |
|---|---|---|
| `DELETE /api/models/{id}[?delete_file=true]` | model from the registry (tombstone row). Studio-trained: the checkpoint file too. Scanned/pretrained: the file only with `delete_file=true` and only inside a configured model folder | the active/approved model, its rollback target, models used by a running job |
| `DELETE /api/datasets/{id}` | a dataset built or imported into `data/studio/datasets` (record, files, build workspace except its `*.log`) | linked datasets (they live outside the Studio folder and would be re-linked), datasets used by a running job |
| `DELETE /api/experiments/studio:{name}` | `data/studio/experiments/{name}` (the `train_{name}.log` stays for job history) | `runs:` experiments, folders a non-deleted model came from (delete the model first), running jobs |
| `DELETE /api/exports/{id}[?delete_files=false]` | a History row and, if inside the Studio folder and not shared with another row, the output video and its `.report.json` / `.diagnostics.json` | running exports |

The Models page also has a **Remove** button for scanned/pretrained weights (it asks whether to delete the file).

## Troubleshooting

* **Job stays "Waiting for GPU"**: the banner names the holder (`studio-video-worker`, `studio-training`, `training`,
  `video-worker` = CLI). If the holder pid is gone the lease is free again automatically (fcntl lock). A VRAM message
  means something outside the Studio uses GPU memory.
* **Worker shows offline**: check `data/studio/logs/worker-<queue>.log`; restart with `scripts/studio.sh stop && scripts/studio.sh start`.
* **"frontend not built"** at `/`: `scripts/studio.sh build`.
* **Roboflow import refused**: export `ROBOFLOW_API_KEY` before starting the Studio.
* **"Waiting its turn in the GPU queue"**: another GPU job goes first by policy/priority (see *GPU Queue*); change the
  policy or the priorities, or cancel the other job.
* **Training refused for VRAM**: lower batch/imgsz or set `gpu.vram_train_mb` (and `min_free_vram_mb` is copied into each experiment).

Per-video diagnostics are written by the pipeline next to the report as `<output>.diagnostics.json` (binned timeline
≤ 1500 bins, sampled raw detections, the 25 strongest tracks on the sampling grid, mask runs, presence scores); set
`diagnostics: false` in the pipeline config to skip it. Videos processed before Milestone 2 have no timeline (re-run).

## Mask styles

`configs/mvp_pipeline.yaml` ▸ `mask:` (GUI: Video Processing ▸ Mask type; CLI: `--mask-type --mask-color --mask-opacity
--blur-strength --pixel-size --mask-padding` on `process` and `batch`; API settings keys `mask.type`, `mask.color`,
`mask.opacity`, `mask.blur_strength`, `mask.pixel_size`, `mask.padding_px`). Default: opaque solid white, no extra
padding: the FFmpeg filter is byte-identical to the one used before mask styles existed. The legacy `mask_color: [r, g, b]`
key/override still works and wins over `mask.color`.

| type | native FFmpeg render | Python (pipe) render | output check (validation) |
|---|---|---|---|
| solid, opacity 1 | `drawbox ... t=fill` per run of identical boxes | fill | mean abs error vs colour <= 12 |
| solid, opacity < 1 | crop union of boxes → opaque colour layer → overlay with alpha = opacity (drawbox `@alpha` only blends luma) | numpy blend | mean abs error vs colour blended over the source <= 12 |
| blur | crop union → `gblur=sigma=S:steps=2` → alpha mask (frame-indexed drawbox runs) → overlay | `cv2.GaussianBlur` on the same union crop | detail (Laplacian variance) ratio out/src <= 0.9 |
| pixelate | crop union → `pixelize=width=P:height=P:mode=avg` → alpha mask → overlay | block average anchored at the union crop | same detail ratio |

Audio is still muxed from the source in the same FFmpeg process (stream copy when the container allows it).
`report.json` records `config.mask` (only the applicable parameters) and `encode.mask_filter` (`drawbox`, `complex`
or `python`); `diagnostics.json` records `mask`. `mask.padding_px` is applied to the timeline boxes after tracking (on
top of `temporal.box_pad_*`), so diagnostics, validation and previews see the padded box.

Speed, BelTA sample (`data/samples/test_videos/belta_lukashenko.mkv`, 120 s 1080p25 VP9 + Opus → MKV H.264 x264 fast
+ Opus copy, RTX 5070, logo masked in 100 % of frames), end to end incl. detection and validation:

| mode | x realtime | render (s) |
|---|---|---|
| solid white (default) | 3.73x | 10.6 |
| solid red, opacity 0.6 | 3.18x | 13.4 |
| blur, strength 20, +4 px | 3.00x | 14.9 |
| pixelate 16 px, +4 px | 3.14x | 13.6 |

The overlay graph costs ~3-4 s per 3000 frames over plain drawbox (~20 % end to end); no mode is dramatically slower.
The Python pipe renderer (only used when the timeline has more than `native_max_runs` box changes) pipes raw frames through Python and is slower; it was not benchmarked on this clip.
