---
title: "Can a Frozen-Backbone Camera-Trap Classifier Be Trusted at a New Site? Domain Shift, Evaluation Leakage and Taxonomy-Aware Abstention for Indian Mammals"
author: "Dino project (Kaziranga species identifier) — draft prepared with Claude"
date: "October 2026"
---

## Abstract

Automated species identification for camera traps is usually reported on random splits of curated photographs. We ask two practical questions about a lightweight pipeline for Kaziranga National Park, Assam — MegaDetector crops, a frozen DINOv2 ViT-S/14 backbone and a small MLP head: *can the classifier be trusted at a new site, and does it know when it does not know?* Because no Kaziranga camera-trap images with station metadata are yet available, we use 32 roster species trained from iNaturalist photographs and evaluate on 3,325 real camera-trap crops from 1,340 cameras in the LILA SWG/WCS collections. (i) Accuracy falls from 92.8% in-domain to 72.6% (macro-F1 0.928 → 0.730), and a further ~7 points at night. (ii) The published 92.3% recipe leaks: infrared-simulated copies of test crops are added to training (+1.8 macro-F1 points). (iii) On a camera-dense field set, random splits overstate macro-F1 by 6.6 points relative to sequence-disjoint splits; most of the effect is burst-frame leakage rather than camera identity. (iv) A background-only control reaches 38% on iNaturalist (chance 3%), but on unseen cameras most of its signal is explained by the size of the masked box. (v) Open-set detection is weak in the field: the best detector (kNN) reaches AUROC 0.82 against unknown taxa from the same cameras, and accepts 68% of unknown animals at 95% known-acceptance. (vi) Split-conformal prediction sets with a taxonomic fallback (species → genus → family → order → human review) give 97.7% accuracy on answered images at 35% human review, versus 89.6% at 33% for a flat softmax threshold — but their coverage guarantee fails (0.73 vs 0.90 target) when calibrated on web photographs and applied to a new site, and recovers when calibrated on as few as 50 labelled field images from other cameras. We also report data-scaling curves, BioCLIP 2 and SpeciesNet comparisons, and MegaDetector v5a versus v6 (YOLOv9-c). Our results argue that site-disjoint evaluation, site-specific recalibration and taxonomic abstention should be standard reporting for camera-trap classifiers.

## 1. Introduction

Camera-trap monitoring generates millions of images, and detection is largely solved by MegaDetector [Beery et al. 2019]; global classifiers such as SpeciesNet and taxonomy-aware foundation models such as BioCLIP are now available. What remains open is what happens *after* a model is trained: whether it generalises to unseen camera stations [Beery et al. 2018], whether it can recognise animals outside its roster, and whether its confidence means anything. These questions matter most where public benchmarks are thinnest. There is no public camera-trap benchmark for Indian protected areas, and the Kaziranga species identifier that motivates this paper was trained on web photographs only.

We treat the project as a measurement study with a deliberately simple, CPU-friendly model, and make four contributions:

1. **An honest field estimate** of a web-trained classifier on 3,325 real camera-trap crops, with cluster-bootstrap intervals by camera, per-class results, and a day/night breakdown.
2. **An evaluation-leakage audit**: of a published augmentation recipe and of three splitting protocols (random, sequence-disjoint, camera-disjoint), including a background-only control with a mask-geometry check.
3. **An open-set and calibration comparison** (max-softmax, energy, Mahalanobis, kNN) with unknown taxa drawn from the *same cameras* as the known species.
4. **Taxonomy-aware abstention** with split-conformal sets and a lowest-common-ancestor fallback, tested under the very shift that breaks exchangeability.

We additionally report data-scaling curves, comparisons with BioCLIP 2 and SpeciesNet, and a MegaDetector v5a/v6 comparison on blank frames.

## 2. Setup

**Species and training data.** 32 mammals from the Kaziranga roster (tiers 1–2 of `species.yaml`), eight orders and 15 families. Images are research-grade iNaturalist photographs (11,829 downloaded; several species have fewer than 400, e.g. hog badger 106). MegaDetector v5a detects the animal; the best box (confidence ≥ 0.2, 6% margin) is cropped, giving 10,772 crops (9% of photographs contain no detection). iNaturalist photos were processed at 640 px (sources are ≤ 500 px); LILA frames at the native 1280 px.

**Model.** Frozen DINOv2 ViT-S/14 CLS features (384-d), standardised, followed by a 256-unit MLP (L2 1e-2, early stopping) — the head selected by the project's head search. Temperature scaling is fitted on a validation split. Unless stated, the model is trained on the 70% training split (plus two augmented views per image) of the iNaturalist crops, stratified, seed 42, and is **never exposed to LILA or to infrared-simulated images**.

**Field data.** From the public LILA BC index we use the SWG and WCS Camera Traps datasets (Asian sites). The evaluation set contains up to 300 frames per species, at most three per sequence, spread over cameras: 3,325 crops, 1,340 cameras, 2,663 sequences, 18 roster species (14 with ≥ 20 crops; gaur, jungle cat and rhesus macaque have three each). Labels in these datasets are sequence-level, so a small share of "errors" is label noise; wild boar and leopard also include non-Indian sites. A second, *camera-dense* set (10 species, 161 cameras, up to 24 frames per camera; 2,598 crops) is used for split experiments, a pool of 12,985 crops of six abundant species for scaling, and 975 crops of 50 non-roster taxa (birds and mammals from the same SWG cameras) as unknowns.

**Metrics.** Accuracy and macro-F1 over classes present with at least the stated support (absent classes are not averaged in as zeros). Intervals are 95% cluster bootstraps over cameras.

## 3. Results

### 3.1 Baseline and a leak in the reference recipe

The project's reference recipe (`08_train_advanced.py` with simulated-IR copies of all crops and 1,638 real LILA frames in training) reported 92.3% accuracy / 0.921 macro-F1. Rebuilt on fresh data it gives 93.9% / 0.939. The simulated-infrared set is created from *every* crop and merged wholesale into training, so each test crop has an infrared twin in the training data. In a controlled audit (three seeds, same features) macro-F1 is 0.928 with no extra data, 0.925 with infrared twins of training crops only, and **0.944** with twins of all crops: ≈ +1.8 points of the headline number is leakage, and infrared simulation itself gave no in-domain gain. The same recipe puts LILA frames in training, so it cannot be evaluated on LILA. We use the clean recipe (92.8% / 0.928) throughout.

![Baseline reproduction and leakage audit.](../experiments/exp00_baseline.png){width=60%}

### 3.2 Accuracy at new sites

On the 3,325 LILA crops the clean probe reaches **72.6% accuracy** (95% CI 70.6–74.7) and **macro-F1 0.730** (0.696–0.749, 14 classes with ≥ 20 crops), a 20-point drop (figure below). Naively averaging all 18 present classes gives 0.617. Errors concentrate on look-alike groups: palm and large civets are absorbed by small civet (F1 0.36, precision 0.23), wild boar recall is 0.45, sambar is confused with barking deer; tiger (F1 0.95) and leopard (0.90) transfer well. Splitting by timestamp, accuracy is 75.0% by day and 70.1% at night (mean per-class difference −6.9 points), a proxy for the infrared gap since the model never saw real infrared images.

![Per-class F1 and confusion on LILA camera-trap crops.](../experiments/exp01_lila_external.png)

### 3.3 Random, sequence- and camera-disjoint splits

We trained heads on field crops under three 60/20/20 splits of the *same* frames (five seeds; figure below). On the camera-dense set, macro-F1 is 0.900 ± 0.012 (random), 0.834 ± 0.029 (sequence-disjoint) and 0.829 ± 0.067 (camera-disjoint). With random splits 65% of test frames share a sequence and 99.7% share a camera with training. Burst-frame leakage thus accounts for nearly all of the 6.6-point optimism; additionally holding out cameras lowers the mean by only 0.5 points but quadruples the variance (10 classes, 161 cameras). On our sparse sampling (≈ 1 frame per camera) random and camera-disjoint splits differ by only 2 points (0.872 vs 0.853) — dataset construction matters as much as the split. The web-trained head (no field training) scores about 0.72 on all splits, and adding iNaturalist to field training changes results by ≤ 1.4 points.

![Same crops, three ways to split (camera-dense set).](../experiments/exp02_site_disjoint_dense.png)

### 3.4 How much does the background tell?

Painting out all animal boxes and classifying the whole frame gives 38.2% on iNaturalist (chance 3.1%; crop 91.4%). On LILA (14 classes, chance 7.1%) background-only accuracy is 47.7%, 40.7% and 36.6% for random, sequence- and camera-disjoint splits (crop: 88.5/88.6/86.8%). A classifier on box geometry alone reaches 34–36%, so most of the held-out-camera signal is the size of the grey hole, not habitat; camera memorisation accounts for the remaining ≈ 11-point difference between random and camera-disjoint splits. The shortcut is real but small once whole cameras are held out; on web photos the context signal is larger (≈ 23 points above geometry).

![Background-only control.](../experiments/exp03_background_only.png)

### 3.5 Does the classifier know when it does not know?

Treating LILA frames of 50 non-roster taxa from the same cameras as unknowns (479 bird, 356 same-family mammal, 140 other-mammal crops), we compare four scores (figure below). AUROC with known = LILA roster crops: **kNN 0.816**, energy 0.789, Mahalanobis 0.788, max-softmax 0.751 (0.763 after temperature scaling); FPR@95%TPR 0.68, 0.83, 0.82 and 0.85. Birds are separated well (kNN 0.93, Mahalanobis 0.90), but unknown mammals — including relatives of roster species — are barely separable (0.67–0.74). Using iNaturalist test crops as the known set yields AUROC 0.89–0.92 because domain shift, not novelty, is detected, a confound that inflates open-set results when known and unknown come from different domains. Max-softmax detects *misclassifications* among known field frames better (AUROC 0.886).

Calibration is also site-dependent. ECE on iNaturalist is 0.031 uncorrected and 0.014 after temperature scaling; on LILA it is 0.151, 0.067 with the iNaturalist temperature, and 0.031 only when the temperature (2.12 versus 1.6) is re-fitted on other field cameras.

![Open-set detection and calibration.](../experiments/exp04_open_set.png)

### 3.6 Taxonomy-aware abstention

We build the species → genus → family → order tree (32 species, 8 orders) and let a prediction be a node, or "human review" at the root. Three policies share the same calibrated softmax: (a) *flat*: answer the top species when the max-probability exceeds a threshold chosen for 1 − α answered accuracy on a calibration set; (b) *conformal set + LCA*: split-conformal set {s : 1 − p_s ≤ q̂} (always containing the argmax), answered at the lowest common ancestor; (c) *conformal tree-mass* along the top-1 ancestor chain. Under exchangeability (b) and (c) cover the true species in the answered node with probability ≥ 1 − α.

| Scenario (α = 0.10) | Policy | Human review | Accuracy of answered | Species-level answers |
|---|---|---|---|---|
| C: calibrate on other LILA cameras | flat threshold | 33% | 89.6% | 67% |
| C | conformal set + LCA | 35% | **97.7%** | 43% |
| C | conformal tree-mass | 100% | — | 0% |
| B: calibrate on iNaturalist, test LILA | conformal set + LCA | coverage **0.73** (target 0.90) | | |

At matched review rate the conformal-LCA policy is more reliable than the flat threshold along the whole trade-off curve (right-hand panel of the abstention figure), but it gives coarser answers (genus 2%, family 11%, order 9%). Fifty labelled field images already suffice to calibrate it (coverage 0.976, review 35%). The guarantee, however, is only as good as exchangeability: calibrated on web photos and applied to LILA, coverage is 0.73 against 0.90 (0.84 against 0.95 for α = 0.05). The tree-mass variant is a negative result: more than 10% of field errors cross orders, so no non-root answer can reach 90% coverage.

![Taxonomy-aware abstention.](../experiments/exp05_taxonomy_abstention.png)

### 3.7 Data scaling

With iNaturalist training the in-domain macro-F1 rises 0.55 → 0.82 → 0.89 → 0.92 at 5, 25, 100 and ≈ 235 images per class, while the field macro-F1 climbs only 0.42 → 0.61 → 0.69 → 0.705: more web photos do not close the ≈ 21-point gap. Training on field crops of six abundant species and testing on 30% held-out cameras gives 0.746, 0.844, 0.888 and 0.902 at 25, 100, 500 and 2,000 images per class (the web-trained head scores 0.717 on the same test); web photos help only below ≈ 100 field images per class. The large-n curve is a six-way problem and the iNaturalist maximum is only ≈ 235 training images per class.

![Macro-F1 versus images per class (3 seeds).](../experiments/exp06_data_scaling.png)

### 3.8 Other models and detectors

On identical (small) subsets, BioCLIP 2 features with the same head outperform DINOv2 ViT-S/14: 0.860 vs 0.840 in-domain, **0.716 vs 0.660** iNaturalist→LILA and 0.833 vs 0.779 on held-out cameras; zero-shot BioCLIP 2 with scientific-name prompts reaches 0.732 on LILA without any training. These comparisons favour BioCLIP (its ViT-L is 14× larger and its pre-training includes iNaturalist). SpeciesNet, run on whole frames without a geographic prior, is species-correct on 67.6% of 587 LILA frames, rolls up to a coarser rank in 12.6%, and is wrong on 8.0%; on the 534 frames that MegaDetector v5a boxes it scores 74.3% versus 67.8% for our probe. For detection, MegaDetector v6 (YOLOv9-c) has slightly fewer false positives on 764 genuinely empty frames at confidence 0.2 (6.9% vs 8.0%) but detects only 79.9% of animal-labelled frames against 91.0% for v5a, and is worse at every matched false-positive rate (at 1% blank false positives: 52% vs 74%). About 7–8% of empty frames receive an animal box either way. The v6 YOLO weights are distributed under AGPL-3.0 (verified only from project documentation), which matters for a served web application.

![MegaDetector v5a vs v6 on blank and animal frames.](../experiments/exp08_megadetector.png)

## 4. Discussion and limitations

*Trust at a new site.* A web-trained, frozen-backbone classifier loses a fifth of its accuracy on real camera-trap frames; confidence is overstated; unknown mammals are not recognised as unknown; and conformal guarantees break under the same shift. Three practical measures help: (i) report sequence- and camera-disjoint results, (ii) recalibrate temperature and conformal quantiles on a few dozen labelled images from the deployment site, and (iii) answer at the taxonomic level the evidence supports. Our abstention trades species-level specificity (43% vs 67%) for reliability (97.7% vs 89.6% accuracy of what is answered).

*Limitations.* (1) No Kaziranga images or station metadata were available: LILA sites (Indochina, WCS) are a proxy, and some roster species (rhino, hog deer, sloth bear, golden jackal, fishing cat and others) have no field data. (2) LILA labels are sequence-level and noisy. (3) The leakage audit reproduces the effect on our data; the published 92.3% itself was not recomputed. (4) The BioCLIP and SpeciesNet comparisons are small, single-configuration and CPU-bound; SpeciesNet was run without geofencing. (5) Night results use timestamps on non-Kaziranga cameras, not real infrared Kaziranga data. (6) Only MegaDetector v6 YOLOv9-c was tested. (7) Everything ran on CPU, so no larger backbones or fine-tuning were attempted.

## 5. Conclusion

A lightweight frozen-backbone classifier can look excellent (92–94%) on random splits of web photos and still deliver ≈ 73% on real camera-trap frames, with weak novelty detection and miscalibrated confidence. Honest evaluation requires site- and sequence-disjoint splits; honest deployment requires recalibration at the site and the willingness to answer at the genus, family or order level, or to hand the image to a person. With a few dozen labelled field images, taxonomy-aware conformal abstention made 97.7% of its answers reliable at a 35% human-review rate in our experiments. We release all scripts, logs and result files in the `experiments/` folder of the repository.

## References (informal, to be completed before submission)

* Beery, S., Van Horn, G., Perona, P. (2018). Recognition in Terra Incognita. ECCV.
* Beery, S., Morris, D., Yang, S. (2019). Efficient pipeline for camera trap image review (MegaDetector).
* Oquab, M. et al. (2023). DINOv2: Learning robust visual features without supervision.
* Stevens, S. et al. (2024). BioCLIP: A vision foundation model for the tree of life; BioCLIP 2 (Imageomics, 2025).
* Google (2025). SpeciesNet, github.com/google/cameratrapai.
* Hendrycks, D., Gimpel, K. (2017) max-softmax; Lee, K. et al. (2018) Mahalanobis; Liu, W. et al. (2020) energy-based OOD; Sun, Y. et al. (2022) kNN OOD.
* Vovk, V. et al.; Angelopoulos, A., Bates, S. (2021). A gentle introduction to conformal prediction.
* LILA BC: Labeled Information Library of Alexandria: Biology and Conservation (lila.science), SWG and WCS Camera Traps datasets.

*These references are given from memory in shortened form; check titles, authors and years against the sources before submitting.*
