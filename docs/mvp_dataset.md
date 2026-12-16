# MVP dataset: `logo_watermark_v1`

Single-class YOLO dataset (`0: logo_watermark`) for the generic logo/watermark detector.
Built by `scripts/dataset/build_mvp_dataset.py` from `configs/mvp_dataset.yaml`. Media is not committed. It lives in
`datasets/mvp/` (generated) and `datasets/external/raw/` (untouched downloads), and both are gitignored.

## Rebuild

```bash
.venv-training/bin/python scripts/dataset/fetch_revanks_subset.py          # 4 imgs/brand from revanks `logodix`
export ROBOFLOW_API_KEY=...                                             # never commit it
.venv-training/bin/python scripts/dataset/download_roboflow.py             # both Roboflow sets -> logo_watermark
.venv-training/bin/python scripts/dataset/build_mvp_dataset.py all         # logos, frames, synth, real, yaml
```

## Sources (versions, licenses)

| Source | Version / provenance | Used as | License note |
|---|---|---|---|
| Roboflow `hager7n1/channel-logo-detection` | v2, YOLOv8 export, archive sha256 `0742374247cf…` | Boxed TV-channel logos (6 classes to logo_watermark): train 339, val 28, test_roboflow 15 | CC BY 4.0 |
| Roboflow `raveesh-gupta/logo-dataset-3itmd` | v9, YOLOv8 export, sha256 `177c73a2aad3…`, 27,628 imgs / 352 classes | Deterministic subset: 4,000 train + 300 val sampled, then identity guard leaves 3,128 train + 247 val | Universe: Public Domain; derived from QMUL-OpenLogo (academic research only) |
| Kaggle `kkhandekar/popular-brand-logos-image-dataset` | local archive sha256 `3d456333a9da…` (copied, not moved) | 1,430 clean logos for synthetic overlays | Kaggle lists CC0; trademark owners retain rights |
| GitHub `revanks/logo-images-dataset` | commit `78778cfaf481`, `logodix` folder only (17,218 files / 625 brands), 4 per brand = 2,500 fetched | 2,403 clean logos after dedupe for synthetic overlays | Educational/research only; creators retain copyright |
| Repo reviewed frames `datasets/annotated` | EP_07, mountaintop (train, x4), artemis (val), voa (test_real) | Real video positives/negatives | Project data |

The full 556K revanks collection was **not** downloaded. A full clone was started, then stopped at about 218 MB.

## Construction

- **Logos:** alpha derived from uniform backgrounds; exact (sha256) and near (dHash ≤4) duplicates removed (101). The split is **identity-disjoint**: whole brand groups go to one split, and near-duplicates merge groups. Brands matching held-out channels (`voa, cbc, nasa, goodshort, fagr`) are forced out of train. Logos: train 3,123 / val 332 / test 378 (identity groups 1,371 / 151 / 162). No group appears in two splits (asserted).
- **Backgrounds:** 1 fps frames from repo videos, near-duplicates removed. The split is **whole-video**: train = idollive, mountaintop, ep07; val = artemis, ep10; test = voa_news, cbcsports, voa_africa. Crops avoid each video's own unlabeled logo zone.
- **Synthetic overlays:**
  - Styles: original, white, dark, gray, tint and white-with-shadow.
  - Opacity 0.3–1.0, logo width 3–20% of the frame (log-uniform, so small logos are common). Placement is 70% corners and 6% partially off-frame (entry/exit).
  - Augmentation: blur, brightness/noise, resolution degradation, JPEG quality 35–95.
  - Logos with mean pixel change under 8 are discarded (no invisible labels).
- **Hard negatives (unlabeled):** subtitles, lower-thirds, scoreboards, location/date tags, tickers, big text, plain graphics. About 28% of synthetic images have no logo, and 45% of positives also carry a negative element.
- **Roboflow identity guard:** images whose original class matches a held-out (val/test) brand token are dropped. Blocked: FOX News (36 images), and 49 classes such as adidas, nike and samsung (925 images). This keeps `test` brands unseen.

## Splits (actual counts)

| split | images | positive images | boxes | purpose |
|---|---|---|---|---|
| train | 10,695 | 8,563 | 12,076 | synthetic 7,000 + Roboflow 3,467 + real 57x4 |
| val | 1,107 | 866 | 1,080 | synthetic (unseen brands, val videos) + Roboflow val + artemis real |
| test | 800 | 569 | 648 | **identity-disjoint unseen-logo test** on held-out videos |
| test_real | 17 | 17 | 18 | real VOA frames (held-out video, unseen identity) |
| test_roboflow | 15 | 15 | 22 | channel-logo test (identities seen in train) |

Leakage check (background video role + logo identity per synthetic image): **0 violations**.

## Known limitations

- Real held-out annotated frames are few (17 VOA). Unseen-logo results are mostly measured on synthetic overlays.
- channel-logo-detection v2 includes Roboflow's 90° rotation, shear and noise augmentations in train.
- raveesh/OpenLogo images are product/scene logos, not video overlays. Their share is capped.
- Background diversity comes from only 3 train videos. A faster network would allow adding COCO or other logo-free footage.
