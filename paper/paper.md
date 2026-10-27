---
title: "Can a Frozen-Backbone Camera-Trap Classifier Be Trusted at a New Site? Domain Shift, Evaluation Leakage and Taxonomy-Aware Abstention for Indian Mammals"
author: "Dino project (Kaziranga species identifier) — draft prepared with Claude"
date: "October 2026"
---

## Abstract

Automated species identification for camera traps is usually reported on random splits of curated photographs. We ask two practical questions about a lightweight pipeline for Kaziranga National Park, Assam — MegaDetector crops, a frozen DINOv2 ViT-S/14 backbone and a small MLP head: *can the classifier be trusted at a new site, and does it know when it does not know?* Because no Kaziranga camera-trap images with station metadata are yet available, we use 32 roster species trained from iNaturalist photographs and evaluate on 3,325 real camera-trap crops from 1,340 cameras in the LILA SWG/WCS collections. (i) Accuracy falls from 92.8% in-domain to 72.6% (macro-F1 0.928 → 0.730), and a further ~7 points at night. (ii) The published 92.3% recipe leaks: infrared-simulated copies of test crops are added to training (+1.8 macro-F1 points). (iii) On a camera-dense field set, random splits overstate macro-F1 by 6.6 points relative to sequence-disjoint splits; most of the effect is burst-frame leakage rather than camera identity. (iv) A background-only control reaches 38% on iNaturalist (chance 3%), but on unseen cameras most of its signal is explained by the size of the masked box. (v) Open-set detection is weak in the field: the best detector (kNN) reaches AUROC 0.82 against unknown taxa from the same cameras, and accepts 68% of unknown animals at 95% known-acceptance. (vi) Split-conformal prediction sets with a taxonomic fallback (species → genus → family → order → human review) give 97.7% accuracy on answered images at 35% human review, versus 89.6% at 33% for a flat softmax threshold — but their coverage guarantee fails (0.73 vs 0.90 target) when calibrated on web photographs and applied to a new site, and recovers when calibrated on as few as 50 labelled field images from other cameras. We also report data-scaling curves, BioCLIP 2 and SpeciesNet comparisons, and MegaDetector v5a versus v6 (YOLOv9-c). A set of label-free fixes then recovers part of the gap: averaging over bursts (+7.7 points), re-standardising features together with a class-prior re-estimate from unlabelled site images (+2 points), region-matched random-order training photographs (+1.9 macro-F1) and per-class conformal calibration (35% → 29% human review at similar reliability). We also show that per-frame labels would make 72% of species-at-camera records false, and that on empty frames the scene alone predicts species at 59% on shared cameras but 17% on unseen ones. Our results argue that site-disjoint evaluation, site-specific recalibration, burst-level aggregation and taxonomic abstention should be standard reporting for camera-trap classifiers.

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

Painting out all animal boxes and classifying the whole frame gives 38.2% on iNaturalist (chance 3.1%; crop 91.4%). On LILA (14 classes, chance 7.1%) the masked-frame accuracy is 47.7%, 40.7% and 36.6% for random, sequence- and camera-disjoint splits (crop: 88.5/88.6/86.8%), but a classifier on the box geometry alone reaches 34–36%: the grey hole leaks the animal's size. A mask-free control resolves this. We took 714 genuinely *empty* frames (LILA "empty" label) from 133 cameras that photograph a single species in the camera-dense set and trained the same head to predict that species from the empty scene (10 species, chance 10%, majority 13.6%, five seeds). With random frame splits, where cameras are shared, accuracy is **59.5%**; with camera-disjoint splits it falls to **16.9%** (majority 12.6%). The scene signal is therefore almost entirely camera memorisation: on unseen cameras only ≈ 4 points above the majority baseline remain, which is the genuine habitat shortcut. On web photographs the context signal is larger (≈ 23 points above geometry).

![Background-only control with a grey mask (left, exp03) and without a mask using empty frames (right, exp03b).](../experiments/exp03_background_only.png){width=70%}

![Mask-free control: empty frames from the same cameras.](../experiments/exp03b_clean_background.png){width=45%}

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

Stronger policies (exp05b; calibration on other cameras, 40 splits, temperature re-fitted on the calibration cameras). At α = 0.10: flat threshold 32.7% review / 90.4% answered accuracy / worst-class 0.67; LAC + LCA 38.3% / 98.5% / 0.79; APS + LCA 34.8% / 97.3% / 0.80; **Mondrian (per predicted class) 29.4% / 96.2% / 0.83 with 56% species-level answers**. A decision-theoretic rule that picks, for each image, the tree node or "review" minimising expected cost w·(1 − mass) + information cost traces the best review-versus-reliability frontier with one knob (w = 4: 32.4% review, 97.3%; w = 6: 38.3%, 98.6%) but carries no coverage guarantee and must be validated on target data.

![Review workload versus reliability for the stronger abstention policies.](../experiments/exp05b_better_abstention.png)

### 3.7 Data scaling

With iNaturalist training the in-domain macro-F1 rises 0.55 → 0.82 → 0.89 → 0.92 at 5, 25, 100 and ≈ 235 images per class, while the field macro-F1 climbs only 0.42 → 0.61 → 0.69 → 0.705: more web photos do not close the ≈ 21-point gap. Training on field crops of six abundant species and testing on 30% held-out cameras gives 0.746, 0.844, 0.888 and 0.902 at 25, 100, 500 and 2,000 images per class (the web-trained head scores 0.717 on the same test); web photos help only below ≈ 100 field images per class. The large-n curve is a six-way problem and the iNaturalist maximum is only ≈ 235 training images per class.

![Macro-F1 versus images per class (3 seeds).](../experiments/exp06_data_scaling.png)

### 3.8 Other models and detectors

On identical (small) subsets, BioCLIP 2 features with the same head outperform DINOv2 ViT-S/14: 0.860 vs 0.840 in-domain, **0.716 vs 0.660** iNaturalist→LILA and 0.833 vs 0.779 on held-out cameras; zero-shot BioCLIP 2 with scientific-name prompts reaches 0.732 on LILA without any training. These comparisons favour BioCLIP (its ViT-L is 14× larger and its pre-training includes iNaturalist). SpeciesNet, run on whole frames without a geographic prior, is species-correct on 67.6% of 587 LILA frames, rolls up to a coarser rank in 12.6%, and is wrong on 8.0%; on the 534 frames that MegaDetector v5a boxes it scores 74.3% versus 67.8% for our probe. For detection, MegaDetector v6 (YOLOv9-c) has slightly fewer false positives on 764 genuinely empty frames at confidence 0.2 (6.9% vs 8.0%) but detects only 79.9% of animal-labelled frames against 91.0% for v5a, and is worse at every matched false-positive rate (at 1% blank false positives: 52% vs 74%). About 7–8% of empty frames receive an animal box either way. The v6 YOLO weights are distributed under AGPL-3.0 (verified only from project documentation), which matters for a served web application.

![MegaDetector v5a vs v6 on blank and animal frames.](../experiments/exp08_megadetector.png)

### 3.9 What helps at a new site without field labels

We tested cheap interventions on cached features (exp09; Fig. below) and one data intervention (exp10).

* **Burst averaging.** Averaging log-probabilities over the frames of a sequence raised accuracy on the camera-dense set from 64.7% to 72.4% (macro-F1 0.731 → 0.793).
* **Target adaptation works only as a pair.** Re-standardising features on unlabelled field crops alone lowered accuracy (72.6 → 68.0%), as did a Saerens–Latinne–Decaestecker EM class-prior re-estimate alone (→ 69.4%); together, with statistics taken from *other* cameras only, accuracy rose from 72.6 to 74.6% and macro-F1 from 0.720 to 0.745. Stacked with burst averaging on the dense set: 76.7%; adding a (perfect) park species list: 80.6%.
* **Species-at-camera records.** Counting the argmax of every frame as a record gave 427 false and 170 true species-at-camera records on 161 cameras (72% false). Burst averaging, confidence ≥ 0.9 and ≥ 2 sequences left 5 false and 90 true (94 true records missed): the trade-off, not top-1 accuracy, is what an ecologist needs to choose.
* **Training data.** Replacing vote-sorted, global iNaturalist photographs by region-restricted (11 Asian countries), random-order ones, size-matched and *added* to the original set, improved LILA macro-F1 by +0.019 (95% camera-cluster CI +0.010 to +0.029) with no in-domain loss; adding partial-view and degradation augmentation gave a further accuracy gain (shipped model: 74.8% accuracy, macro-F1 0.746, ECE 0.052).
* **Distilling a foundation model.** BioCLIP 2 zero-shot labels (precision 73% above 0.5 confidence) for the unlabelled crops of half the cameras, added to the small head's training data, raised accuracy on the other cameras from 62.6% to 66.4% (self-training with the head's own labels: 64.7%; the zero-shot teacher itself: 64.3%), i.e. the laptop-speed student exceeds its 14× larger teacher without field labels (camera-dense set, 20 camera splits).
* **What did not help.** Simulated infrared on real night frames (+0.6 points), a day/night activity prior from the species list (+0.1; four of 14 hand-assigned activity tags contradict LILA timestamps), a self-training round (+0.7), entropy- or diversity-based selection of images to label (random sampling was better up to ≈ 200 labels), and outlier exposure with an "other animal" class (−4.0 points closed-set accuracy; unknown-species AUROC 0.80, no better than kNN 0.82).
* **What the errors are.** In a non-expert audit of 48 misclassified field crops, 11 were unidentifiable (empty-looking, eye-shine, over-exposed), 6 partial close-ups, 12 fine-grained near-relatives, 12 clear model errors and 6 had doubtful labels; accuracy is lowest for both the smallest and the largest detector boxes (close-ups).

![Label-free fixes, ecological false records, active learning, box size and error audit (exp09).](../experiments/exp09_pilots.png)

## 4. Discussion and limitations

*Trust at a new site.* A web-trained, frozen-backbone classifier loses a fifth of its accuracy on real camera-trap frames; confidence is overstated; unknown mammals are not recognised as unknown; and conformal guarantees break under the same shift. Three practical measures help: (i) report sequence- and camera-disjoint results, (ii) recalibrate temperature and conformal quantiles on a few dozen labelled images from the deployment site, and (iii) answer at the taxonomic level the evidence supports. Our abstention trades species-level specificity (43% vs 67%) for reliability (97.7% vs 89.6% accuracy of what is answered).

*Limitations.* (1) No Kaziranga images or station metadata were available: LILA sites (Indochina, WCS) are a proxy, and some roster species (rhino, hog deer, sloth bear, golden jackal, fishing cat and others) have no field data. (2) LILA labels are sequence-level and noisy. (3) The leakage audit reproduces the effect on our data; the published 92.3% itself was not recomputed. (4) The BioCLIP and SpeciesNet comparisons are small, single-configuration and CPU-bound; SpeciesNet was run without geofencing. (5) Night results use timestamps on non-Kaziranga cameras, not real infrared Kaziranga data. (6) Only MegaDetector v6 YOLOv9-c was tested. (7) The error audit is by a non-expert and covers 48 crops; an expert re-label of ≈ 300 crops (package prepared) is pending. (8) Public sources contain no field-style images for rhino, hog deer, swamp deer, wild water buffalo, sloth bear, hog badger or pangolin (iNaturalist camera-trap-tagged photos: 393 images for 22 other species; GBIF machine observations: none), so those species cannot be evaluated without partner data. (9) Everything ran on CPU, so no larger backbones or fine-tuning were attempted.

## 5. Conclusion

A lightweight frozen-backbone classifier can look excellent (92–94%) on random splits of web photos and still deliver ≈ 73% on real camera-trap frames, with weak novelty detection and miscalibrated confidence. Honest evaluation requires site- and sequence-disjoint splits and an audit of augmentation pipelines for test leakage; honest deployment requires burst-level aggregation, recalibration at the site, a species-record rule that counts evidence per camera rather than per frame, and the willingness to answer at the genus, family or order level, or to hand the image to a person. Label-free measures — burst averaging, target re-standardisation with a class-prior re-estimate, region-matched training photographs, per-class conformal calibration — recover a few points each; with a few dozen labelled field images, taxonomy-aware conformal abstention made 96–98% of its answers reliable at 29–35% human review in our experiments. What no public source can replace is field data for the park's flagship species. We release all scripts, logs and result files (`experiments/`), the unit-tested field-deployment options (`pipeline/09_batch_predict.py`, `pipeline/policy.py`), a pre-registered evaluation plan (`experiments/DATA_PROTOCOL.md`) and an expert re-labelling package builder.

## References

* Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4). doi:10.1561/2200000101 (arXiv:2107.07511).
* Beery, S., Van Horn, G., & Perona, P. (2018). Recognition in Terra Incognita. *ECCV 2018*. arXiv:1807.04975.
* Beery, S., Morris, D., & Yang, S. (2019). Efficient pipeline for camera trap image review. *KDD 2019 Workshop on Data Mining and AI for Conservation*. arXiv:1907.06772 (MegaDetector).
* Gadot, T., Istrate, Ș., Kim, H., Morris, D., Beery, S., Birch, T., & Ahumada, J. (2024). To crop or not to crop: Comparing whole-image and cropped classification on a large dataset of camera trap images. *IET Computer Vision*, 18(8), 1193–1208. doi:10.1049/cvi2.12318 (basis of Google SpeciesNet; code: github.com/google/cameratrapai).
* Gu, J., Stevens, S., et al. (2025). BioCLIP 2: Emergent properties from scaling hierarchical contrastive learning. *NeurIPS 2025*. arXiv:2505.23883.
* Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, PMLR 70:1321–1330. arXiv:1706.04599.
* Hendrycks, D., & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR 2017*. arXiv:1610.02136.
* Koh, P. W., Sagawa, S., et al. (2021). WILDS: A benchmark of in-the-wild distribution shifts. *ICML 2021*, PMLR 139:5637–5664. arXiv:2012.07421.
* Lee, K., Lee, K., Lee, H., & Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *NeurIPS 2018*, 7167–7177.
* Liu, W., Wang, X., Owens, J. D., & Li, Y. (2020). Energy-based out-of-distribution detection. *NeurIPS 2020*. arXiv:2010.03759.
* Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. *Transactions on Machine Learning Research*. arXiv:2304.07193.
* Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation*, 14(1), 21–41. doi:10.1162/089976602753284446.
* Stevens, S., et al. (2024). BioCLIP: A vision foundation model for the tree of life. *CVPR 2024*, 19412–19424. arXiv:2311.18803.
* Sun, Y., Ming, Y., Zhu, X., & Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. *ICML 2022*, PMLR 162:20827–20840. arXiv:2204.06507.
* Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
* LILA BC — Labeled Information Library of Alexandria: Biology and Conservation, lila.science (SWG Camera Traps, WCS Camera Traps datasets).

Closely related work found in a quick search (read the full papers before positioning against them):
* Predictive inference in multi-environment scenarios (2024), arXiv:2403.16336 — conformal prediction with each camera trap as an environment.
* Hierarchical re-classification: combining animal classification models with vision transformers (2025), arXiv:2510.14594 — taxonomic refinement of SpeciesNet's coarse roll-ups.
* Lessons and open questions from a unified study of camera-trap species recognition over time (2026), arXiv:2603.20509 — temporal shift at fixed sites.
* Essential tools but overlooked bias: artificial intelligence and citizen science classification affect camera trap data (2025); Elliott et al. (2023), *Wildlife Research* 50(7), doi:10.1071/WR22022 — effects of classifier error on occupancy estimates; AI vs expert multi-species occupancy models (Google Research).
