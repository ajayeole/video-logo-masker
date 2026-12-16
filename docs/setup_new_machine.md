# Setting up the Studio on another machine

This is the checklist for recreating the Video Logo Masking Studio (`gui-studio` branch) on a fresh Linux box.
Measured on `gpu-node115` on 2026-12-08. Nothing here needs code changes.

## 0. What "the project" is made of

| Part | In git (`gui-studio`)? | Where it lives on the source machine | Size |
|---|---|---|---|
| Python source, tests, configs, docs, `uv.lock` | **yes** | worktree `video_logo_masking_v3_gui/` | ~2 MB tracked |
| React/TS frontend **source** (`frontend/src`, `package-lock.json`) | **yes** | worktree | small |
| `frontend/dist` (built UI), `frontend/node_modules` | no, rebuilt | worktree | 0.4 MB / 114 MB |
| Python venvs `.venv-training` (Studio + torch) and `.venv` (legacy CLI only) | no, rebuilt with `uv` | main checkout `video_logo_masking_v3/` | 7.3 GB / 0.4 GB |
| Model weights `models/*.pt` | no (`*.pt` ignored) | main checkout | 248 MB total |
| Datasets `datasets/mvp/...`, `datasets/annotated/...` images | no (ignored) | main checkout | 2.0 GB + 94 MB |
| Sample videos `data/input/` | no (`data/` ignored) | main checkout | 493 MB |
| Training run history `runs/mvp/` | no (`runs/` ignored) | main checkout | ~290 MB |
| Studio state `data/studio/` (SQLite job DB, outputs, experiments) | no | worktree | 460 MB (mostly smoke-test output) |

Important facts about the source layout:

* `video_logo_masking_v3_gui/` is a **git worktree** of `video_logo_masking_v3/` (`.git` there is a one-line file pointing at
  `video_logo_masking_v3/.git/worktrees/...`). Both share one object store. **Do not copy the worktree directory to
  another machine; its `.git` pointer breaks.** Clone or bundle instead (section 2).
* The worktree has no `models/`, `.venv-training`, `data/input` or real datasets. `scripts/studio.sh` detects this and
  falls back to the main checkout: it uses `$MAIN/.venv-training/bin/python` and exports `VLM_ASSET_ROOT=$MAIN`.
  There are **no symlinks**; resolution is through those env vars plus `configs/studio.yaml` (`asset_root: .`).
  On a new machine you will normally have just one checkout, so everything lives under the clone root and no env vars are needed.
* `.venv-training` on the source machine is an editable install pointing at the *main* checkout's `src/`, but `studio.sh`
  puts `$REPO/src` first on `PYTHONPATH`, so the worktree code is what actually runs. A fresh `uv sync` in the new clone makes this a non-issue.

## 1. Prerequisites

| Need | Version / note | Source machine |
|---|---|---|
| OS | Linux x86_64 (the torch cu128 pin only applies to `linux` + `x86_64`) | Ubuntu, 20 cores, 122 GB RAM |
| Python | **3.11 only** (`requires-python = ">=3.11,<3.12"`) | 3.11.18 (via uv) |
| uv | any recent (0.13.10 used) | 0.13.10 |
| Node.js / npm | **>= 20** (22 used) | v22.22.1 / npm 9.2.0 |
| FFmpeg + ffprobe | on PATH. Needs `libx264`; `libsvtav1`/`libaom-av1`/`libvpx-vp9` for AV1/WebM output; `h264_nvenc`/`hevc_nvenc`/`av1_nvenc` only if you want NVENC export | 8.0.1 (Ubuntu), `--enable-gpl libx264 libsvtav1 libaom libvpx libdav1d`, NVENC + CUVID present |
| NVIDIA driver | one that supports CUDA 12.8 (torch 2.11.0+cu128 bundles its own CUDA runtime; no system CUDA toolkit needed). Blackwell cards (RTX 50xx) need a recent driver | 595.112.07 |
| GPU | optional for inference, needed for training. Default VRAM gates in `configs/studio.yaml`: train 9000 MB, eval 3000, video 2500 | RTX 5070, 12 GB |
| Disk | ~10 GB for venvs + node_modules, + data you copy (section 4) | |
| Env var | `ROBOFLOW_API_KEY` **optional**; only for the Roboflow dataset import button. Export it before starting; never commit it | |

Pinned Python stack (from `uv.lock`, verified by `uv sync --locked --dry-run`): torch 2.11.0+cu128, torchvision 0.26.0,
ultralytics 8.4.223, opencv 5.1.0 in the training venv, fastapi 0.165, uvicorn 0.55.

Quick checks:

```bash
python3 --version; uv --version; node --version; ffmpeg -version | head -1
ffmpeg -hide_banner -encoders | grep -E "libx264|libsvtav1|av1_nvenc|h264_nvenc"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv python install 3.11        # if `uv python find 3.11` finds nothing
```

## 2. Get the code

**Read this first.** On the source machine `gui-studio` does **not** contain the last commit of the MVP branch:
`mvp-yolo11-pipeline` is at `692bb10` ("site box ignores weakly supported tracks", fixes the oversized `voa_news.webm`
mask, plus `docs/mvp_pipeline.md` and one `configs/mvp_pipeline.yaml` key), while `gui-studio` merged the MVP branch
earlier (`e5bedad`). `git merge-tree` shows the merge is clean (4 files: README.md, configs/mvp_pipeline.yaml,
docs/mvp_pipeline.md, src/video_logo_masker/mvp/temporal.py). Recommended, on the source machine, before moving anything
(this is advice; it has not been done):

```bash
cd ~/Desktop/Projects/video_logo_masking_v3_gui
git merge mvp-yolo11-pipeline          # in the gui-studio worktree; brings in 692bb10
```

Making the branch standalone for transfer. There is **no git remote** configured, so use one of:

```bash
# A) bundle (single file, full history of both branches)
cd ~/Desktop/Projects/video_logo_masking_v3
git bundle create /tmp/vlm.bundle gui-studio mvp-yolo11-pipeline
scp /tmp/vlm.bundle user@newhost:/tmp/
# on the new machine
git clone -b gui-studio /tmp/vlm.bundle ~/video_logo_masking && cd ~/video_logo_masking

# B) local clone then rsync (same result)
git clone --branch gui-studio ~/Desktop/Projects/video_logo_masking_v3 /tmp/vlm_clone
rsync -a /tmp/vlm_clone/ user@newhost:~/video_logo_masking/
```

If you want a branch that does not depend on `mvp-yolo11-pipeline` existing at all, the bundle already carries all
ancestors, so `gui-studio` on its own is self-contained. To also give it a tidy name: `git switch -c studio-standalone`
after the merge above. If you later set up a remote (`git remote add origin ...; git push -u origin gui-studio`), a plain
`git clone -b gui-studio <url>` replaces the bundle step.

All commands below run from the clone root (`cd ~/video_logo_masking`). The "old machine" root is
`~/Desktop/Projects/video_logo_masking_v3` (main checkout, where the assets live).

## 3. Create the environments (uv)

```bash
# Studio + training environment (this is the only one the GUI needs)
UV_PROJECT_ENVIRONMENT=.venv-training uv sync --locked --python 3.11 \
    --extra training --extra studio --group dev
.venv-training/bin/python -c "import torch,ultralytics,fastapi;print(torch.__version__, torch.cuda.is_available())"
#   expected: 2.11.0+cu128 True   (False = driver problem; Studio still runs on CPU)

# Optional: legacy CLI / test environment (scripts/setup_linux.sh creates .venv with media+tracking+dataset extras)
scripts/setup_linux.sh
```

`training` and `tracking` extras conflict (declared in `pyproject.toml`), which is why there are two venvs.
`--group dev` adds pytest and httpx. About 7 GB is downloaded for the training venv (torch + CUDA wheels).

## 4. Frontend build

```bash
scripts/studio.sh build      # = npm ci && npm run build in frontend/  -> frontend/dist
# (studio.sh start also builds automatically if frontend/dist/index.html is missing)
```

## 5. Copy the data artifacts

Choose what you need. `OLD=~/Desktop/Projects/video_logo_masking_v3` on the old machine, `NEW=user@newhost:~/video_logo_masking`.
Run from the old machine. Sizes were measured with `du`.

| Tier | Purpose | Paths | Size |
|---|---|---|---|
| **A. Minimum to process videos** | run a trained detector in the GUI | `models/logo_watermark_yolo11s_v1.pt` (18 MB) | 18 MB |
| **B. Train from the GUI** | A + base weights + existing dataset | `models/yolo11n.pt` 5 MB, `yolo11s.pt` 18 MB (`yolo11m.pt` is optional, only if you want it as a base in the GUI); `datasets/mvp/logo_watermark_v1/` (11,400 train + 1,107 val images, plus test sets) | +23 MB, +1.2 GB |
| **C. Build synthetic datasets in the GUI** | B + the sources the builder composes from | `datasets/mvp/frames` 97 MB, `datasets/mvp/logos` 237 MB, `datasets/mvp/roboflow` 459 MB, `datasets/annotated` 94 MB (images; manifests are tracked) | +0.9 GB |
| **D. Optional extras** | | `data/input/` sample videos (13 files) 493 MB; `runs/mvp/` run history (v1 41 MB, v2 42 MB, p5 200 MB, logs) ~290 MB | 0.9 GB |
| Do **not** copy | | `.venv*` (not relocatable, rebuild), `data/studio` (job DB holds absolute paths of the old machine; start fresh), `data/output` 1.3 GB, `data/temp` 2.5 GB, `datasets/external/raw` 5.3 GB (raw downloads, only needed to rebuild datasets from scratch), `runs/` other than `runs/mvp` | |

Total for tiers A+B+C+D: about 3.7 GB. Tier A+B only: about 1.3 GB.

```bash
OLD=~/Desktop/Projects/video_logo_masking_v3
NEW=user@newhost:~/video_logo_masking

# Tier A (+ base weights for B)
ssh user@newhost 'mkdir -p ~/video_logo_masking/models'
rsync -avh --progress $OLD/models/logo_watermark_yolo11s_v1.pt \
      $OLD/models/yolo11n.pt $OLD/models/yolo11s.pt  $NEW/models/

# Tier B dataset (1.2 GB)
rsync -avh --progress $OLD/datasets/mvp/logo_watermark_v1/ $NEW/datasets/mvp/logo_watermark_v1/

# Tier C (synthetic-builder sources, ~0.9 GB)
# one rsync per directory:
for d in frames logos roboflow; do rsync -avh $OLD/datasets/mvp/$d/ $NEW/datasets/mvp/$d/; done
rsync -avh --ignore-existing $OLD/datasets/annotated/ $NEW/datasets/annotated/   # keeps the tracked sources.json

# Tier D (optional)
rsync -avh $OLD/data/input/ $NEW/data/input/
rsync -avh --exclude 'p5/' $OLD/runs/mvp/ $NEW/runs/mvp/      # drop --exclude to include the 200 MB p5 bench
```

Fix the absolute paths baked into the dataset YAMLs (the four `data*.yaml` files in `logo_watermark_v1` contain
`path: /home/vivek3022/Desktop/Projects/video_logo_masking_v3/datasets/mvp/logo_watermark_v1`). On the **new** machine:

```bash
cd ~/video_logo_masking
sed -i "s#^path: .*#path: $PWD/datasets/mvp/logo_watermark_v1#" datasets/mvp/logo_watermark_v1/data*.yaml
grep -H '^path:' datasets/mvp/logo_watermark_v1/data*.yaml
```

Other dataset files (`synthetic_*.jsonl`, manifests) use repo-relative paths and need no change. `runs/mvp/*/args.yaml`
contain old absolute paths but are only read for metrics, so they are harmless.

## 6. Configs / paths to check

Nothing is mandatory when everything sits under the clone root. Review:

* `configs/studio.yaml`: `home: data/studio`, `asset_root: .`, `model_dirs: [models]`, `run_dirs: [runs/mvp]`,
  `dataset_dirs: [datasets/mvp]`, `input_dirs: [data/input]` (all relative to the asset root).
  Lower `gpu.vram_train_mb` (9000), `vram_eval_mb` (3000), `vram_video_mb` (2500) on a smaller GPU, or set `check_vram: false`.
  With no `nvidia-smi` on the machine the VRAM gate is skipped automatically.
* `configs/mvp_pipeline.yaml`: `detector.weights: models/logo_watermark_yolo11s_v1.pt` and `detector.device: auto`
  (auto uses CUDA if available, else CPU; the GUI also exposes it).
* `configs/mvp_train.yaml`: `model: models/yolo11s.pt`, `data: datasets/mvp/logo_watermark_v1/data.yaml`, `project: runs/mvp`.
* To keep big assets outside the clone: `export VLM_ASSET_ROOT=/data/vlm` (must contain `models/`, `datasets/`, `data/input/`, `runs/`),
  `export VLM_STUDIO_HOME=/data/vlm_studio` for the DB/outputs, `export VLM_PYTHON=/path/to/python`.
* `STUDIO_HOST` (default 127.0.0.1) / `STUDIO_PORT` (default 8765). To reach the UI from another machine prefer
  `ssh -L 8765:127.0.0.1:8765 user@newhost` over binding 0.0.0.0 (the API has no auth).
* `ROBOFLOW_API_KEY`: `export ROBOFLOW_API_KEY=...` in the shell that runs `studio.sh` (also picked up from an
  `export ROBOFLOW_API_KEY=` line in `~/.bashrc`). Only needed for Roboflow import.

## 7. Start

```bash
cd ~/video_logo_masking
scripts/studio.sh start        # API + 3 workers (train, video, cpu) in the background
scripts/studio.sh status
# open http://127.0.0.1:8765      stop with: scripts/studio.sh stop
# logs: data/studio/logs/{api,worker-train,worker-video,worker-cpu}.log
```

## 8. Verification checklist

1. `curl -s http://127.0.0.1:8765/api/health` returns `{"ok":true,"workers":{"video":{...,"alive":true},"cpu":{...},"train":{...}}}`; all three workers must show `"alive":true`.
2. `scripts/studio.sh status` shows `api`, `worker-train`, `worker-video`, `worker-cpu` running.
3. Dashboard shows the GPU name and VRAM (or no GPU card on a CPU-only box) and the three workers' heartbeats.
4. **Models** page lists `logo_watermark_yolo11s_v1` (auto-registered from `models/`) and the base yolo11 weights.
5. **Datasets** page lists `logo_watermark_v1`; open it and run validation (CPU queue) -> counts 11,400 / 1,107 and no missing files.
6. **Video processing**: pick a file from the `data/input` shortcut (or upload any short clip not used for training), choose the v1 model,
   run it; the job should reach *Done* and the output plays with the mask on the logo. Confirm `data/studio/outputs/` has the file.
7. Optional CPU test suite (no GPU, no datasets needed):
   `PYTHONPATH=src .venv-training/bin/python -m pytest tests/studio -q`
8. Optional GPU smoke: `.venv-training/bin/python -c "import torch;print(torch.cuda.get_device_name(0))"`.

## 9. CPU-only fallback

* Inference works on CPU (`detector.device: cpu` or `auto` with no CUDA; FP16 is switched off). Measured on the source
  machine's 20-core CPU, a 10 s 1080p29.97 clip (364 frames), same model/settings:
  **CPU 11.1 s (0.91x real time, 27 fps)** vs **GPU RTX 5070 7.2 s (1.40x, 42 fps)**; same result (302 masked frames both).
  So roughly 1 minute of video ~ 1 minute on a fast many-core CPU; scale up on slower CPUs. Decode/render are CPU in both cases.
* Training on CPU was **not measured** (training was out of scope) and is impractical: 11,400 train images at imgsz 960 over many
  epochs would take days, not hours. Train on a GPU box and copy `models/*.pt` back.
* The Studio itself (API, queue, dataset import/validation/analytics, synthetic builds) is CPU-only anyway.

## 10. Troubleshooting

* `torch.cuda.is_available()` is False: driver too old for CUDA 12.8 (`nvidia-smi` header must show CUDA >= 12.8).
* `uv sync` complains about Python: install 3.11 (`uv python install 3.11`).
* Job sits in "Waiting for GPU": another process holds `~/.cache/video_logo_masker/gpu0.lock` or free VRAM is below the per-job gate; lower the gate in `configs/studio.yaml`.
* Dataset validation says images missing: re-run the `sed` in section 5.
* UI shows a blank page / 404: `frontend/dist` missing -> `scripts/studio.sh build`.
