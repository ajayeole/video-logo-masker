# External logo datasets and the shared catalog

The [machine-readable registry](../configs/logo_datasets.yaml) lists external sources for **internal academic research**. Registration records a possible source; it does not mean that images have been downloaded, inspected, used for a fit, or admitted to a release. The reviewed video corpus remains the only dataset used in the current four-source model fit.

| Source | Evidence available | Intended use | Provenance and use limit |
| --- | --- | --- | --- |
| [Popular Brand Logos on Kaggle](https://www.kaggle.com/datasets/kkhandekar/popular-brand-logos-image-dataset) | About 1,471 clean logo files, mostly vector artwork; no scene boxes | Tentative identity exemplars and synthetic overlay augmentation | Kaggle lists CC0 and credits an upstream logo site. Check the source artwork provenance before reuse. |
| [revanks logo images](https://github.com/revanks/logo-images-dataset) | Scraped logo images from 625 brands; no scene boxes described | Candidate identity exemplars after deduplication and image review | Repository specifies educational or research use; original creators retain image copyright. Its roughly 556,000 images need a quality and duplicate audit. |
| [Raveesh Gupta Roboflow logo dataset](https://universe.roboflow.com/raveesh-gupta/logo-dataset-3itmd) | Object detection boxes, 352 classes, about 27,000 images shown in Universe | First candidate for generic logo pretraining and cropped identity exemplars | Universe labels it Public Domain but says it derives from [QMUL-OpenLogo](https://hangsu0730.github.io/qmul-openlogo/index.html), whose original terms say academic research only. Record the exact downloaded version and preserve that restriction. Augmented siblings must remain in one source group. |
| [LogoDet-3K](https://github.com/Wangjing1551/LogoDet-3K-Dataset) | Author reports 158,652 images, 194,261 boxed objects, and 3,000 categories | Broad generic detector pretraining | The author repository does not state an explicit reuse license. Confirm permitted use and archive provenance before importing. |
| [FlickrLogos-32](https://www.uni-augsburg.de/en/fakultaet/fai/informatik/prof/mmc/research/datensatze/) | Real-world photos with annotated logos across 32 classes | Independent research benchmark | Check provider access and image terms. Many marks are physical product or scene logos, which differ from digital video overlays. |
| [OSLD](https://github.com/mubastan/osld) | About 20,000 product images with boxes and canonical brand images | Open-set research comparison | CC BY-NC 4.0; research use only. |
| [WebLogo-2M](https://weblogo2m.github.io/) | Large, noisy image-level training labels; boxed test subset | Optional weak-label experiment | Academic research only; image owners retain copyright. It is not a direct boxed YOLO training set. |

## One catalog, distinct evidence roles

Store downloaded versions under `datasets/logo-catalog/<source-id>/<version>/` with a manifest containing the source URL, download time, provider version, license text or URL, archive SHA-256, image hashes, original class names, boxes if supplied, and a stable canonical identity plus aliases. Deduplicate images and group augmented variants by their original image. Do not commit downloaded media.

Use boxed scene images to pretrain the **generic detector**. Use selected clean artwork and box crops to build an optional **identity index** that suggests names for detected regions. Identity suggestions must carry a score and provenance, and must never decide alone whether a region is masked. The reviewer-approved crops from original project videos remain a separate release-frozen reference library for verification. Unknown identities can still be valid overlay detections.

External image collections mostly show logos on products, signs, or clean backgrounds. The production question is whether a graphic is a digital overlay on a video and when it appears. Keep independent, reviewer-annotated video sources as the held-out release test. Measure the detector, identity accuracy, accepted-overlay precision/recall, and decoded mask quality separately.

## Import requirements

1. Download a fixed provider version into the catalog root and record its original archive hash and terms. Do not mix versions silently.
2. Inspect annotation format and class mapping. Clean artwork has no detection boxes; weak image-level labels cannot be treated as boxes.
3. Audit corrupt files, duplicate pixels, augmented siblings, incorrect labels, physical scene marks, and class imbalance. Retain representative source images for manual inspection.
4. Convert eligible boxed images to one-class `logo` labels for a separate external pretraining experiment. Keep provider train/validation/test provenance and use a group split to prevent augmented siblings crossing splits.
5. Fine-tune on reviewed video overlays and hard negatives, then evaluate on video sources unseen by either video fine-tuning or reference extraction. Promote only after the existing release gates and human output review pass.

**Current status:** Sources are registered and researched; no external archive has been imported or used to train a checkpoint. A dataset import and identity index require actual provider files and validation against their documented versions.
