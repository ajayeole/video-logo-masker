# Training from the GUI with the sample videos

These steps take you from `data/samples/train_videos` to a trained, approved model, and then to masking
`data/samples/test_videos` and checking the result. All paths are relative to the GUI worktree
`~/Desktop/Projects/video_logo_masking_v3_gui`. Here `MAIN` means `~/Desktop/Projects/video_logo_masking_v3`, the main
checkout, which holds `models/`, `datasets/`, `data/input` and `.venv-training`.

Start the Studio with `scripts/studio.sh start` and open http://127.0.0.1:8765. Stop it with `scripts/studio.sh stop`.

## What the sample folders are (and are not)

| Folder | Use it for | Never use it for |
|---|---|---|
| `data/samples/train_videos/` (see `manifest.csv`) | backgrounds for the synthetic builder, or frames you label yourself | testing or exporting |
| `data/samples/test_videos/` (see `manifest.csv`) | **Video Processing** (masking and export) and diagnostics only | datasets, backgrounds or labels |

The two sets come from different publishers and channels. They were also checked against each other, against
`MAIN/data/input` and against the background frames of `logo_watermark_v1` (see `data/samples/DEDUP.md`).
The `logo_present` column in each `manifest.csv` was set by eye from sampled frames: `y` = logo throughout,
`partial` = only part of the time, `n` = no logo.

Clips that do **not** have a logo throughout. They were kept, nothing was deleted, and you decide what to do with them:
* train, logo-free: `bg_highrise_4k`, `bg_husky`, `bg_lions_coverr`, `bg_prelinger_insect_zoo`, `kantei_apec`,
  `kremlin_clock`, `ukrinform_irpin_bridge`, `eclair_tv_schools` (ticker only). These are still useful as
  backgrounds and hard negatives.
* train, intermittent: `channel4_rebrand` (the logos are the content).
* test, logo-free: `cna_taiwan`, `itv_opening_1955`, `melchior_paedagoger`, `nasa_jsc_crew`, `nologo_baby_monkey`,
  `nologo_blue_flowers`. These are good for checking that **no** mask appears.
* test, intermittent: `min_saude_brazil`.

**Be aware:** the GUI trains on **YOLO datasets** (images plus box labels), not on raw videos. The GUI has no
"add a video as training data" button, no frame-extraction button and no labeling tool. A raw video becomes training
data in one of two ways:

* **A. As a background for synthetic data (no labeling).** The synthetic builder pastes known logos onto frames from
  background videos and writes the boxes itself. Logo-free clips (`bg_*`, `kremlin_clock`, the Prelinger/Pathe
  films) are ideal for this, and they also make the model's hard negatives more varied. A clip that has its **own**
  logo can still be used, but its logo area must be listed as an `exclude` zone. Otherwise the crops contain a real
  logo that has no label, which teaches the model to ignore logos. Registering a background video takes **one CLI
  step**, because the GUI only lists videos that already have frames in `MAIN/datasets/mvp/frames/`.
* **B. As real labeled positives.** Extract frames, draw boxes in an external tool, then **Import** the result in the
  GUI. This is the only way the model learns from the channel logos in these clips as real positives.

## 1. Register the training clips as background videos (CLI, once)

```bash
cd ~/Desktop/Projects/video_logo_masking_v3_gui
cp -a ../video_logo_masking_v3/datasets/mvp/frames ../video_logo_masking_v3/datasets/mvp/frames.bak_$(date +%F)   # backup
../video_logo_masking_v3/.venv-training/bin/python scripts/dataset/build_mvp_dataset.py \
    --config data/samples/frames_config.yaml frames
```

`data/samples/frames_config.yaml` is a copy of `configs/mvp_dataset.yaml` with absolute paths. It keeps the 8
existing videos, with the same roles, so the frames already in use are re-extracted identically, and it adds the
training clips with `role: train`. The `frames` step rewrites `frames/manifest.json` with **only** the videos listed
in that config, so always keep the old entries in it. The logo-bearing clips have an approximate `exclude` zone
around their own logo. `al_aan_tv_interview`, `todo_noticias_marambio` and `channel4_rebrand` are left out because
their logos are too large or appear all over the frame. Before you rely on them, open a few frames and check that zone. If you would rather play
safe, comment those clips out and keep only the logo-free ones. Test videos must never be added here.

Then reload the Studio page. The new videos appear in the builder's video list.

## 2. Build a synthetic dataset (GUI)

1. **Datasets** → **✦ Generate synthetic**.
2. **Counts & seed**: images per split (train/val/test) and **Seed**. **Logo appearance**: *Images with a logo*,
   *Hard-negative overlay on logo images*, *Second logo*, *Opacity*, *Logo width (fraction of frame)*,
   *Placed in a corner*, *Partly outside the frame*, *JPEG quality*, and the tint-mode weights.
3. **Sources** → **Background videos (split-disjoint)**: tick the new `train` clips plus the existing ones. Each split
   that has images needs at least one ticked video with that role, so keep e.g. `artemis`/`ep10` (val) and
   `voa_news`/`cbcsports`/`voa_africa` (test). Under **Logo sources**, tick the logo libraries you want.
4. **Preview 24 samples**: check the contact sheet. Look for boxes on every visible logo and no unlabeled real logos.
5. Enter a **Dataset name** (e.g. `logo_watermark_v2_bg`) → **Build dataset (N images)**. When it finishes, it is
   registered and analysis is queued automatically.

## 3. (Optional) Add real labeled frames from the logo clips

The GUI can't do this step itself:
```bash
mkdir -p ~/vlm_label/frames && for f in data/samples/train_videos/*.{webm,mp4}; do
  ffmpeg -nostdin -v error -i "$f" -vf fps=1/2 -q:v 2 ~/vlm_label/frames/$(basename "${f%.*}")_%04d.jpg; done
```
Label the visible channel logos as one class in Roboflow, CVAT or Label Studio, and export as **YOLO**. To keep
validation honest, put every frame from one clip into the same split. Then, in the GUI, go to **Datasets** →
**+ Import dataset** → **Local folder**, **ZIP archive** or **Roboflow** → **Browse…** → **Inspect** (choose classes;
all of them become `logo_watermark`) → **Dataset name**, **Val fraction** → **Import**.

## 4. Check the dataset

**Datasets** → click the dataset → **Analytics** tab → **Run analysis** (or **Re-run analysis**). Check the class
balance and negatives, the position and size heatmaps, the issue chips, and **near-duplicates**. Any *cross-split*
cluster means leakage. The **Validation** tab shows label problems. **Preview (ground-truth boxes)** shows the boxes.

## 5. Train

1. **Datasets** → tick one or more datasets (e.g. the new synthetic one, `logo_watermark_v1`, and your labeled one)
   → **Train with N selected**.
2. **Training**: set the **Experiment name** and the **Pretrained / base checkpoint** (yolo11s for a fresh run, or
   the current logo model to fine-tune), then epochs, batch, image size, **Optimizer**, **Image cache** and
   augmentations → **Start training**.
3. Watch the loss, mAP and GPU charts live. If a video job holds the GPU, the job shows *waiting_gpu*. Use the
   **GPU Queue** page to reorder jobs (▲/▼) or change the policy. **Cancel** keeps the last finished epoch, and
   **Resume from last epoch** continues from there. When training finishes, the checkpoint becomes a new model
   version.

## 6. Compare and evaluate

* **Experiments**: tick 2 or more runs → **Compare N selected** to see curves, the config diff and test metrics.
  **Measure on GPU** gives false positives per background video.
* **Models** → select the version → **Evaluate** → choose datasets (use the `test` / `test_real` splits) →
  **Start evaluation**.

## 7. Approve

**Models** → select the version → check its lineage and metrics, add notes and tags (**Save**) → **Approve for
inference**. **↶ Roll back active model** returns to the previous approved version.

## 8. Mask the test videos (export check)

**Video Processing** → **1 · Input videos**: use **Add folder…** and browse to
`~/Desktop/Projects/video_logo_masking_v3_gui/data/samples/test_videos`. The picker opens at `data/input`, so
navigate from your home folder, or type the path and press **Add**. In **2 · Settings**, keep the approved model,
**Mask** colour white, and choose an **Output folder** → **Start masking (N inputs)**.

## 9. Check diagnostics and exports

**Export & History** → click each video → **Processing diagnostics**: candidate gates and scores, stage timings,
the timeline (click *mask k: …* to jump), and the frame scrubber with overlays. Then **Download** or **Open output
location**. Model files are on the **Models** page (**Download .pt**, **Export bundle (.zip)**).

What to look for:
* Clips with a channel logo: the logo is fully covered for the whole time it is on screen, and audio is still present.
* `nologo_*` clips (and any clip whose manifest says `logo_present = n`): **no masks at all**. A mask on these is a
  false positive.
* Every container plays: mp4, webm, mkv and mov.
