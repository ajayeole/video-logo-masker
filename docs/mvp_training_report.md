# MVP training report: `yolo11s_lw_v1`

- **Model:** YOLO11s (Ultralytics 8.4.223), transfer learning from COCO-pretrained `models/yolo11s.pt`, single class `logo_watermark`.
- **Data:** `datasets/mvp/logo_watermark_v1`. See [mvp_dataset.md](mvp_dataset.md).
- **Config:** [configs/mvp_train.yaml](../configs/mvp_train.yaml): imgsz 960, batch 16, AMP, cosine LR, mosaic (closed for the last 5 epochs), scale 0.5, mild flips/HSV, mixup 0.05.
- **Run:** started 2026-12-07 15:40 IST. Early stopping (patience 10) ended it at epoch 33. The best checkpoint is from epoch 23. Training took 3,060 s (about 92 s per epoch).
- **Hardware:** RTX 5070 12 GB. Peak VRAM 9.49 GB (nvidia-smi), mean GPU utilisation 93%, RAM cache 17.7 GB. torch 2.11.0+cu128, Python 3.11.18.
- **Checkpoint:** `models/logo_watermark_yolo11s_v1.pt`, sha256 `65a6c98afaa7b954…` (copy of `runs/mvp/yolo11s_lw_v1/weights/best.pt`).
- **Records:** `runs/mvp/yolo11s_lw_v1/{results.csv,resources.csv,run_record.json,eval.json}`.

## Validation (best epoch 23, val split = unseen brands on held-out val videos + Roboflow val + artemis real)

P 0.740 · R 0.674 · mAP50 0.740 · mAP50-95 0.570

## Test results (best.pt, imgsz 960)

| Set | Images | P | R | mAP50 | mAP50-95 | At conf 0.25: TP / FP / FN |
|---|---|---|---|---|---|---|
| test_unseen: identity-disjoint brands on held-out videos | 800 | 0.751 | 0.537 | 0.649 | 0.517 | 454 / 764 / 194 (R 0.70, P 0.37) |
| test_real: real VOA frames, unseen identity | 17 | 0.908 | 0.549 | 0.667 | 0.253 | 11 / 7 / 7 |
| test_roboflow: channel logos, seen identities | 15 | 0.782 | 0.545 | 0.683 | 0.443 | 13 / 10 / 9 |

P/R/mAP come from Ultralytics `val` at conf 0.001 and IoU 0.6. The operating-point counts use my own IoU ≥ 0.5 matching at conf 0.25.

## False positives on logo-free test images (231 images, any detection counts)

| Background video | conf ≥0.25 | ≥0.40 | ≥0.50 | ≥0.60 |
|---|---|---|---|---|
| cbcsports | 0/22 | 0/22 | 0/22 | 0/22 |
| voa_news | 16/78 | 9/78 | 4/78 | 2/78 |
| voa_africa | 96/131 | 67/131 | 45/131 | 26/131 |
| all excluding voa_africa | 16/100 | 9/100 | 4/100 | 2/100 |

On visual inspection, most voa_africa "false positives" are **real, unlabeled logos** in the scene: VOA logos on the studio wall and the "tech" set branding inside picture-in-picture insets. The background crops avoid only the corner channel bug, so that row mixes label noise with true errors. Genuine false positives seen include small rubble patches and a few text/graphic overlays.

## Interpretation and limits

- The model does detect logos from brands it never saw in training: recall 0.70 at conf 0.25 on 648 unseen-brand boxes. Most of that test is **synthetic overlays**. Real unseen-identity evidence so far is 17 VOA frames (recall 0.61 at 0.25).
- Box tightness on real VOA frames is weak (mAP50-95 0.25). The pipeline pads mask boxes by 8% + 4 px.
- The per-frame false-positive rate is too high to mask from single frames. The temporal verification in the pipeline (≥3 hits over ≥0.5 s, one persistent target) is meant to absorb flicker. End-to-end checks on real videos follow in P5.
- Hard-negative round done; see below.

## Hard-negative round (v2) and the checkpoint decision

- Mining (`scripts/mine_hard_negatives.py`, v1 at conf ≥0.25): 6,000 train-video crops scanned (50% with synthetic overlays), 235 hard negatives kept (3.9%). They were added to train ×3 as hardlinks, with empty labels.
- Fine-tune (`configs/mvp_train_hn.yaml`): starts from v1, AdamW lr0 5e-4, 15 epochs, imgsz 960. Took 1,474 s (~98 s/epoch). Peak VRAM 9344.0 MB (process + desktop), mean GPU utilization ~93%. Best val mAP50 0.744 at epoch 11; v1 was 0.740.
- v2 checkpoint: `models/logo_watermark_yolo11s_v2.pt` (rejected, see the decision below; the weights file was removed from `models/` on 2026-12-08). The training run `runs/mvp/yolo11s_lw_v2_hn` (best/last weights, curves, eval.json) is kept for the Experiments page. v1 is unchanged.

Same test sets, same evaluation code (`scripts/compare_checkpoints.py` → `runs/mvp/compare.json`):

| Set | v1 P / R / mAP50 / mAP50-95 | v2 P / R / mAP50 / mAP50-95 | v1 vs v2 TP/FP/FN @0.25 |
|---|---|---|---|
| test_unseen (800) | .751 / .537 / **.649** / **.517** | .654 / .548 / .625 / .508 | 454/764/194 vs 442/714/206 |
| test_real (17) | .908 / .549 / **.667** / **.253** | .674 / .722 / .584 / .228 | 11/7/7 vs 9/7/9 |
| test_roboflow (15) | .782 / .545 / .683 / **.443** | .771 / .591 / **.719** / .429 | 13/10/9 vs 13/8/9 |

| FP images by background video, v1 → v2 | ≥0.25 | ≥0.40 | ≥0.50 | ≥0.60 |
|---|---|---|---|---|
| cbcsports | 0 → 0 /22 | 0 → 0 | 0 → 0 | 0 → 0 |
| voa_news | 16 → 17 /78 | 9 → 14 | 4 → 13 | 2 → 4 |
| voa_africa | 96 → 98 /131 | 67 → 65 | 45 → 50 | 26 → 35 |

**Decision: keep v1.** v2 scores lower on the primary unseen-identity test (mAP50 −0.024) and on the real VOA frames (−0.083). It also did not lower false positives on the held-out background videos at the thresholds the pipeline uses, and is worse at ≥0.4–0.6 on voa_news. Its only gain is on the tiny Roboflow test (15 images), which is not enough to justify switching. The 235 mined negatives most likely came from the train videos' own content and do not carry over to the held-out channels. `configs/mvp_pipeline.yaml` stays on v1. False positives are left to the pipeline's temporal verification and are measured end-to-end in P5.
