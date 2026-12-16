# Studio workflow (GUI only)

## Start / stop (from any fresh terminal, no venv activation needed)

```bash
cd ~/Desktop/Projects/video_logo_masking_v3_gui
scripts/studio.sh start        # API + train/video/cpu workers in the background
# open http://127.0.0.1:8765
scripts/studio.sh status       # what is running
scripts/studio.sh stop         # stops everything (running jobs are cancelled cleanly / marked interrupted)
```

`scripts/studio.sh` (no argument) runs in the foreground instead; Ctrl+C stops it all. The launcher finds the
Python env (`.venv-training`, also the main checkout's), the models/datasets (main checkout) and `ROBOFLOW_API_KEY`
(`~/.bashrc`) by itself. After pulling new frontend code: `scripts/studio.sh build`. Logs: `data/studio/logs/`.

## Step by step

1. **Get a dataset** — *Datasets*.
   * **Import**: *+ Import dataset* → local folder (Inspect → choose classes to keep), ZIP, or Roboflow
     workspace/project/version. All kept classes become `logo_watermark`.
   * **Or build one**: *✦ Generate synthetic* → set counts, seed, logo opacity/size ranges, tint modes, hard-negative
     share, background videos / logo sources → **Preview 24 samples** (check the contact sheet) → name it →
     **Build dataset**. Progress shows live; when done it is registered and its analytics are queued.
2. **Check analytics** — *Datasets* → select the dataset → *Analytics* tab → **Run analysis** (if not run yet).
   Look at: class balance and negatives per split, box position/size heatmaps, issue chips (tiny / out-of-frame /
   overlapping boxes; click for thumbnails), and **near-duplicates**: any cluster marked *cross-split* means near-identical
   images are in train and val/test. *Quality* tab = label validation; *Preview* = gallery with boxes.
3. **Train** — tick one or more datasets → **Train with selected** (or *Training*). Pick a base model (yolo11n/s/m or a
   trained logo model to fine-tune), epochs, batch, imgsz, augmentations → **Start training**. Watch losses/mAP and GPU
   live. Cancel keeps the last finished epoch; **Resume** continues from it. If the GPU is busy the job waits (see
   *GPU Queue* to reorder or change the policy). When it finishes the checkpoint is registered as a new model version.
4. **Compare / evaluate** — *Experiments*: tick 2+ runs → **Compare N selected** (curves, test metrics, config diff) →
   optionally **Measure on GPU** (false positives per background video). *Models* → select a version → **Evaluate**
   on chosen datasets (**Start evaluation**).
5. **Approve** — *Models* → select the version → check lineage/metrics, add notes/tags → **Approve for inference**.
   It becomes the default for video processing. **↶ Roll back active model** returns to the previous approved version.
6. **Process videos** — *Video Processing*: add files/folders, keep the approved model (or pick one), adjust
   detection/temporal settings, **mask style** (see below), output folder/container → **Start masking**. Per-video progress is live.
7. **Diagnostics** — *Export & History* → click the video → *Processing diagnostics*: why the target site was chosen
   (gates + scores of every candidate), stage timings, timeline (click to jump), frame scrubber with overlay
   (detections, tracks, mask box), and links to `report.json` / `diagnostics.json`.
8. **Export / history** — same page: every run with status, model + sha, settings, timing; before/after previews;
   **Download** or **Open output location**. Model files: *Models* → **Download .pt** or **Export bundle (.zip)**.

The CLI keeps working alongside (same GPU lease): `scripts/train_mvp.py`, `scripts/dataset/build_mvp_dataset.py`,
`python -m video_logo_masker.mvp ...`.

## Mask styles

Video Processing ▸ 2 · Settings ▸ **Mask type** decides how the tracked logo box is covered. Only the controls of the
chosen type are shown, and the preview under them re-renders on every change (a frame of the first selected video —
at the target box of its last export if it was processed before, otherwise at an example box top-right — or a sample
image when no video is selected; right half = zoom).

| Type | Controls | Notes |
|---|---|---|
| Solid colour (default: white, opaque) | colour picker (+ white / black shortcuts), opacity 0.05–1 | opacity < 1 blends the colour over the logo |
| Blur | strength = Gaussian σ in source pixels (2–80, default 20) | weak values (< ~8) can leave a logo readable |
| Pixelate | block size in source pixels (4–64, default 16) | blocks are aligned to the masked region |
| all | extra padding 0–40 px on every side | added on top of the tracker's box growth (Mask timing & box growth ▸ box padding) |

The settings are saved with the job (job card: `mask: …`), recorded in `report.json` (`config.mask`) and
`diagnostics.json` (`mask`), and shown in **Export & History** (Mask box: type, parameters, renderer) and in the
processing diagnostics. Defaults come from `configs/mvp_pipeline.yaml` (`mask:` section); only changed values are sent.

Same options on the CLI (process and batch):

```bash
.venv-training/bin/python -m video_logo_masker.mvp process clip.mp4 --mask-type blur --blur-strength 25
.venv-training/bin/python -m video_logo_masker.mvp batch data/input --mask-type pixelate --pixel-size 20 --mask-padding 6
.venv-training/bin/python -m video_logo_masker.mvp process clip.mp4 --mask-color '#000000' --mask-opacity 0.7
```

Speed (BelTA sample, 120 s 1080p25 VP9/Opus MKV, RTX 5070, x264 fast): see docs/studio.md ▸ Mask styles.
