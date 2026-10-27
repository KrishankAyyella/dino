# Dino paper experiments — summary

Thesis: **"Can the classifier be trusted at a new site, and does it know when it doesn't know?"**
Everything below was rebuilt from scratch on a CPU-only container (no GPU), with fixed seeds (42; per-experiment seeds listed in `LOG.md`).
Exact commands, runtimes and problems are in `LOG.md`; each experiment has a script (`expNN_*.py`), a `results.json` and a 300-dpi PNG in this folder.
Data, crops, features and weights are in git-ignored `data/` (the two small trained heads were committed once by mistake and untracked in the next commit; they are not in the tree).

## Results table

| # | Experiment | Key numbers (clean iNaturalist-only probe: frozen DINOv2 ViT-S/14 + MLP(256)) |
|---|---|---|
| 0 | Baseline reproduction + leak audit | Published reference 92.34 % / 0.921 → reproduced **93.87 % / 0.939** with the same recipe. Clean recipe (no leak): **92.76 % / 0.928**. IR twins of test crops in training inflate macro-F1 by ~+1.8 pt (0.925 → 0.944). |
| 1 | LILA field frames (3,325 crops, 1,340 cameras, 18 species, 14 with ≥20 crops) | **Accuracy 72.6 %** (CI 70.6–74.7), **macro-F1 0.730** (CI 0.696–0.749), vs 92.8 % / 0.928 in-domain: **−20 pt**. The old "88.5 % macro-F1" was an accuracy figure. Night −7 pt vs day (75.0 % vs 70.1 %). |
| 2 | Random vs sequence- vs location-disjoint (LILA-only head, 5 seeds) | Dense set (10 spp, 161 cameras): macro-F1 **0.900 → 0.834 → 0.829** (random / sequence / location). Sparse set (1 frame per camera): 0.872 / 0.875 / 0.853. Zero-shot (iNat-only) head ≈ 0.72 on all splits. |
| 3 | Background-only (animal masked) | iNat: **38.2 %** vs 3.1 % chance (crop 91.4 %). LILA, 14 classes (chance 7.1 %): background-only 47.7 / 40.7 / 36.6 % on random / sequence / location splits (crop 88.5 / 88.6 / 86.8 %). Box-geometry alone gives 34–36 %, so mask size explains most of the held-out-camera figure. |
| 4 | Open-set (LILA known vs 50 unknown taxa) | AUROC: **kNN 0.816**, energy 0.789, Mahalanobis 0.788, max-softmax 0.751 (0.763 after T). FPR@95TPR 0.68 / 0.83 / 0.82 / 0.85. Birds separable (kNN 0.93); unknown mammals not (0.67–0.74). ECE iNat 0.031 → 0.014; **LILA 0.151 → 0.067** (iNat T) **→ 0.031** (T re-fit on other cameras). |
| 5 | Taxonomy-aware abstention (α = 0.10) | Conformal set + LCA fallback calibrated on other cameras: human review **35 %**, accuracy of answered set **97.7 %**, 43 % species-level answers; flat softmax threshold: review **33 %**, answered accuracy **89.6 %**, 67 % species-level. Calibrating on iNat and testing on LILA: coverage **0.73 vs 0.90 target**. |
| 6 | Data scaling (3 seeds) | iNat-trained, 32 classes: in-domain macro-F1 0.55 → 0.82 → 0.89 → 0.92 at 5 / 25 / 100 / ~235 per class; on LILA only 0.42 → 0.61 → 0.69 → 0.705. LILA-trained 6-way (held-out cameras): 0.746 / 0.844 / 0.888 / 0.902 at 25 / 100 / 500 / 2,000 per class. |
| 7 | BioCLIP 2 and SpeciesNet | BioCLIP-2 features + same head vs DINOv2 (small identical subsets): 0.860 vs 0.840 in-domain, **0.716 vs 0.660** iNat→LILA, 0.833 vs 0.779 camera-disjoint; BioCLIP-2 **zero-shot 0.732 on LILA**. SpeciesNet, 587 LILA frames: 67.6 % species-correct, 8 % wrong, 12.6 % abstain upward; on the 534 frames Dino also boxes: **74.3 % vs 67.8 %**. |
| 8 | MegaDetector v5a vs MDv6 (YOLOv9-c) | Blank frames with a false-positive animal box at conf 0.2: **8.0 % vs 6.9 %**; animal-frame detection rate **91.0 % vs 79.9 %**; at 1 % blank FP v5a detects 74 % vs 52 %. MDv6 YOLO weights are AGPL-3.0 (see `LOG.md`). |

## What each experiment means for the paper

**0 — Baseline and leakage.** The reference number reproduces, and slightly exceeds, on rebuilt data, but the recipe behind it is not leak-free: `07_augment_night.py` converts every crop and `08_train_advanced.py` puts the whole folder in training, so the infrared copy of each test crop is a training image (+1.8 pt), and `lila_real` is also in training, which makes that model unusable for any LILA evaluation. The honest in-domain baseline is 92.8 % / 0.928; the paper should quote that and describe the audit as a reproducibility finding. Night simulation by itself gave no in-domain gain.

**1 — New-site accuracy.** On real camera-trap frames from other cameras and regions the probe falls from 92.8 % to 72.6 % accuracy (macro-F1 0.928 → 0.730), a 20-point gap, with the larger drops on look-alike groups (palm/large/small civets, wild boar, palm civet, marten) and a further 7 points at night. This is the paper's central domain-shift number and replaces the stale `eval.json` and the mislabelled "88.5 % macro-F1". Caveats to state: sequence-level LILA labels add noise, and WCS wild boar/leopard include non-Indian sites, so the gap mixes site shift with sub-population shift.

**2 — Split design.** Random frame splits overstate field accuracy mainly through burst (sequence) leakage: on a camera-dense set the drop is −6.6 pt macro-F1 from random to sequence-disjoint, and holding out whole cameras adds only a little more on average (with much higher variance). On my sparse sampling (≈1 frame per camera) the random split is already nearly site-disjoint, so dataset construction matters as much as the split. Models trained with a few field images from other cameras (0.83) still beat the web-trained zero-shot head (0.72) on unseen cameras. For Kaziranga, report sequence- and camera-disjoint numbers only. `08 --groups-csv` works but crashes when a class is missing from a group split, which is worth a footnote.

**3 — Background shortcut.** With the animal painted out, a head still reaches 38 % on iNaturalist (12× chance) and 37–48 % on LILA, so scene content carries species information. On LILA, camera memorisation accounts for roughly 11 points (random vs camera-disjoint); the rest is largely the size and shape of the grey hole (box geometry alone gets 34–36 %), so on unseen cameras the genuine habitat signal is only a few points. The measured +1.8-pt crop benefit in the model card should be reframed accordingly. Cropping is not a complete fix, but this test shows it is removing real shortcut signal on web photos.

**4 — Does it know when it doesn't know?** Only partly. Same-domain unknown species are hard to reject: the best detector (kNN) reaches AUROC 0.82, and at 95 % known-acceptance 68–85 % of unknown animals still get a species label; unknown mammals, including relatives of roster species, are close to indistinguishable (AUROC 0.67–0.74), while birds are easy. Using iNat photos as "known" inflates AUROC to ~0.9 because domain shift, not novelty, is being detected (reported as a confound). Confidence is also miscalibrated at a new site: ECE is 0.15 uncorrected, 0.067 with the in-domain temperature, and 0.031 only after re-fitting temperature on other field cameras. Recommendation: kNN or energy scores plus site-specific recalibration, never the in-domain temperature.

**5 — Taxonomy-aware abstention.** Conformal prediction sets with a lowest-common-ancestor fallback give higher answered-set accuracy than a flat softmax threshold at the same review rate (97.7 % vs 89.6 % at 33–35 % review), at the cost of coarser answers (43 % species-level vs 67 %); 50 labelled field images are enough to calibrate it. Its guarantee fails exactly where the thesis asks: calibrated on iNat and applied to LILA the coverage is 0.73 against a 0.90 target. The tree-mass variant is a negative result (≥10 % of field errors cross orders, so it reviews everything at α ≤ 0.10). This is the paper's constructive contribution, with the shift failure as its honest limitation.

**6 — Data scaling.** Adding web photos saturates: the iNat-trained head plateaus around 0.92 in-domain and 0.70 on field frames from roughly 100 images per class, so collecting more iNaturalist data will not close the gap. About 100 field images per class buy +13 points on the 6-species problem and 500 per class come within 1.5 points of 2,000; web photos only help when fewer than ~100 field images per class are available. Caveats: only six species have thousands of field images, so the large-n curve is a 6-way problem, and the "max" iNat point is ~235 images per class.

**7 — Other models.** BioCLIP 2 features beat DINOv2 ViT-S/14 under every protocol (largest gain at the new site, +5.6 pt) and its zero-shot prompt-only predictions (0.73 on LILA) already exceed the iNat-trained head (0.66) with no training images, but the ViT-L is 14× larger and its pre-training includes iNaturalist, and these comparisons use small subsets because of the CPU budget. SpeciesNet, run on whole frames without geofencing, gets 74 % species-level on the frames Dino can box (vs 68 %) with an upward-abstention behaviour similar in spirit to exp 5. This frames Dino honestly as a lightweight, locally trainable head rather than a state-of-the-art classifier; the contribution has to be the trust analysis (exp 1–5), not accuracy.

**8 — Detector.** MDv6 YOLOv9-c is not better for this use: slightly fewer false positives at 0.2 (6.9 % vs 8.0 %) but it misses about 11 points more animal frames and gives lower recall at every matched false-positive rate, so MDv5a stays the default. About 7–8 % of genuinely empty frames still receive an animal box with either detector, which argues for an explicit blank/abstain path. Licence: MDv6 YOLOv9/10 weights are AGPL-3.0 (Ultralytics-trained), which matters if Dino's web app is served to others; MDv5a is MIT. The licence statement comes from a web search of project documentation and is flagged in the log as not independently verified.

## Follow-up (exp09, after the brief)

Label-free pilots on cached features (`exp09_pilots.png`; details in `LOG.md`): sequence averaging is the biggest free gain (+7.7 pt on the camera-dense set); target re-standardisation + EM prior helps only when combined (+2.0 pt using other cameras' images); a site species list adds +2 to +9 pt; simulated IR and the yaml activity prior do not help. Per-frame argmax output would make **72 % of species-at-camera records false**. A non-expert audit suggests ~23 % of field "errors" are unidentifiable crops. The pipeline now drops augmentation twins of val/test images (94.1 → 92.1 %) and no longer crashes on grouped splits. Critique and plan: `ROADMAP.md`; pre-registered data request: `DATA_PROTOCOL.md`.

## Deviations from the brief (all logged)

* No GPU: everything ran on 4 CPU cores. MegaDetector ran at 640 px on iNaturalist photos (≤500 px sources) and at the native 1280 px on LILA.
* The 05 script was run on pre-made crops (identical box rule to `--detect`) so the detector ran once.
* iNaturalist supplied fewer images than 400 for several species (e.g. hog badger 106), so "as large as available" for iNat is ~235 train images per class; larger-n scaling uses LILA.
* Experiment 7 uses small identical subsets for both backbones and one SpeciesNet configuration; experiment 8 ran one MDv6 variant (YOLOv9-c) through stock Ultralytics.
* `pipeline/` changes are limited to optional flags in `02_run_megadetector.py` (`--image-size`, `--save-detections`, resume). No existing metrics file was modified.

## Still missing

* **Kaziranga / Balipara data**: no Kaziranga site IDs, station metadata or timestamps, so none of the site-disjoint results is measured on the target landscape; LILA (Indochina and WCS sites) is a proxy.
* **Real night / infrared Kaziranga images** (the −7 pt night gap is a LILA proxy); simulated IR (07) showed no benefit.
* **Species coverage**: 14 of the 32 roster classes have ≥20 field frames; gaur, jungle cat, rhesus macaque, assamese macaque have ≤18 and rhino, swamp deer, hog deer, golden jackal, sloth bear, fishing cat and others have none, so their field accuracy is unmeasured.
* Clean ground truth: LILA labels are sequence-level; an image-level re-labelled subset would remove label noise from every number here.
* Human, vehicle, livestock and empty classes are not in the closed-set head (livestock/dog/goat tier 3 was not trained); the blank-frame false-positive rate (7–8 %) is measured only for the detector.
* More seeds and larger subsets for experiment 7, other MDv6 variants (YOLOv9-e, RT-DETR) and a SpeciesNet run with a country prior.
* A GPU run would allow DINOv2 ViT-B/L, full-size BioCLIP 2 comparisons and fine-tuning, none of which were attempted.


## Update after the "do all" pass (details in LOG.md, PLAN.md STATUS table)

* **Shipped model improved**: `pipeline/models_clean_v2` — LILA accuracy 74.8 % (CI 72.9–76.9), macro-F1 0.746 (0.709–0.765), in-domain 93.4 %, ECE 0.052 — from region-matched random-order iNaturalist photos (+1.9 pt, CI +1.0..+2.9) and partial-view augmentation. Outlier exposure ("other animal" class) was rejected (−4 pt).
* **Pipeline is now field-ready**: `09_batch_predict.py` has burst averaging (+7.7 pt), species-at-camera records (427 false → 5), `unidentifiable` / higher-taxon routes (97.9 % of empty frames end without a species), label-free site adaptation and checklist prior; offline DINOv2; batched `05`; leak guard and `--groups-csv` fix in `08`; 14 tests.
* **New findings**: mask-free background control on empty frames — 59.5 % (shared cameras) vs 16.9 % (unseen cameras); Mondrian per-class conformal calibration cuts review from 38 % to 29 % at ≈ 96–98 % answered accuracy; distilling BioCLIP 2 into the small head gives +3.7 pt on held-out cameras and beats its teacher; no public source has field-style images for rhino / hog deer / swamp deer / buffalo.
* **Ready but waiting for people / data**: expert re-label package and scorer, species-phase check, pre-registered data protocol.
