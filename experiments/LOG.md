# Experiment log

Machine: fresh Linux cloud container, **no GPU** (`nvidia-smi` not found), 4 vCPU
(Intel Xeon @ 2.1 GHz), 15 GB RAM, 252 GB volume of which ~31 GB was free at start
(per-session write allowance; ~28 GB after installing the venv).
Everything runs on CPU. Raw data, crops, caches and weights live in `data/`
(git-ignored). All experiments use fixed seeds (stated per run).

Environment notes (not repo changes):
* venv at `.venv` (python 3.13, torch 2.14.1+cpu, torchvision 0.29.1, sklearn 1.9.1,
  megadetector 10.0.28).
* `torch.hub.load("facebookresearch/dinov2")` fails here (the egress proxy returns 400 for
  github.com web URLs). Worked around by `git clone`-ing the DINOv2 repo (commit
  `7764ea0f`) into `~/.cache/torch/hub/facebookresearch_dinov2_main` and patching the
  venv copy of `torch/hub.py` so the default-branch probe falls back to `main` instead of
  raising. Weights come from `dl.fbaipublicfiles.com`, unchanged. No repo file touched.
* MegaDetector v5a on CPU needs ~4.7 s/image at its native 1280 px; ~1.1 s at 640 px
  (single thread). `pipeline/02_run_megadetector.py` got two backward-compatible
  additions: `--image-size` and resume (skip crops that already exist).

---
## Data rebuild (all commands run from repo root unless noted; outputs in git-ignored `data/`)

| step | command | runtime | notes |
|---|---|---|---|
| 01 iNaturalist | `python 01_download_inaturalist.py --config ../data/sp_part{0,1,2}.yaml --out ../data/inat_part{0,1,2} --per-class 400 --tier 1,2` (3 parallel shards of the 32 tier-1/2 species) | ~35 min | 11,829 images. Several classes are short: hog_badger 106, large_indian_civet 166, fishing_cat 199, barking_deer 274, binturong 284. Shards merged into `data/inat_raw`. |
| 02 MegaDetector | `python 02_run_megadetector.py --in ../data/inat_w{0..3} --out ../data/crops --image-size 640 --save-detections ...` (4 single-thread workers) | ~2.7 h incl. a container restart (resumed; resume support was added) | 10,772 crops, 1,057 frames with no animal box >=0.2 (9%). **Deviation**: 640 px instead of MDv5's native 1280 (iNat photos are <=500 px; 4x faster on CPU). 02 got three backward-compatible flags: `--image-size`, resume, `--save-detections`. |
| 06 LILA | `python 06_download_lila.py --per-class 120` | ~25 min (1 GB index + 1.6k images) | 18 of the 32 roster species exist in LILA (+ domestic cattle/goat, not in the model). Only used to reproduce the reference recipe; `lila_real` = first N index rows per species, no location metadata. Deleted the 21 GB extracted index afterwards (disk); candidate rows were saved to `data/lila_candidates.csv`. |
| 07 night | `python 07_augment_night.py --in ../data/crops --out ../data/crops_night` | 5 min | |
| LILA eval set | `python experiments/00_build_lila_eval.py --out data/lila_eval` | 2 min | 3,655 frames, 18 species, SWG + WCS Camera Traps only, <=3 frames/sequence, spread over cameras, location+sequence kept in `meta.csv`. |
| LILA unknowns | `python experiments/00b_build_lila_unknown.py` | 1 min | 1,333 frames of 50 non-roster taxa (SWG), for exp04 |
| LILA crops | `02_run_megadetector.py --in ../data/lila_eval_w{0..3} --out ../data/lila_eval/crops` (native 1280 px) | see exp01 | |

Problems solved: github.com blocked for torch.hub (see top); `pkill -f` killed my own shell once; container restarted
during MegaDetector (resume worked); disk allowance (31 GB) forced deleting the extracted 21 GB LILA index.

## Baseline reproduction (before anything else, as required)

Reference: `pipeline/models_advanced/metrics_dinov2_vits14.json` = 92.34 % accuracy, 0.9214 macro-F1 (32 classes, MLP(256), n_test 1684).

```
cd pipeline && python 08_train_advanced.py --data ../data/crops --extra-data ../data/crops_night ../data/lila_real \
   --aug-views 2 --tta --head all --out ../experiments/baseline/reference_config      # ~2 h 40 min (CPU, contended)
cd pipeline && python 08_train_advanced.py --data ../data/crops --aug-views 2 --tta --head mlp \
   --out ../experiments/baseline/clean_mlp                                              # 7 min (features cached)
```
Result: reference recipe -> **93.87 % / 0.9386** (n_test 1616, MLP(256) selected again, T=1.5, ECE 0.026->0.011), i.e.
within +1.5 pt of the published figure => the pipeline reproduces (not lower; data re-download changed the sample).
Clean recipe (no extra data) -> **92.76 % / 0.9276**.

### exp00 -- leakage audit of the reference recipe
`python experiments/exp00_baseline.py` (~45 min, contended; 3 seeds per variant)
* 07 converts every crop and 08 puts the whole folder in training => the infrared twin of every test crop is a training image.
* clean 0.9277 | +night twins of TRAIN crops only 0.9255 | +night twins of ALL crops (reference recipe) **0.9437** | +lila_real 0.9432.
* So ~+1.8 pt of the reference number is test-twin leakage, and night augmentation per se gives no in-domain gain.
* `lila_real` is also in that recipe's training set => that model must never be scored on LILA; **all later experiments use `experiments/baseline/clean_mlp`**.
Summary: (1) reference reproduced at 93.9 % (+1.5 pt); (2) the recipe leaks ~1.8 pt via IR twins of test crops;
(3) honest in-domain baseline is 92.8 % acc / 0.928 macro-F1.

---
## exp01 -- real accuracy on LILA camera-trap frames (SWG + WCS Camera Traps)
Commands: `02_run_megadetector.py --in ../data/lila_eval_w{0..3} --out ../data/lila_eval/crops --save-detections ...` (MDv5a, native 1280 px,
4 workers, ~4 h wall because it shared the CPU with the 08 feature extraction; 3,325 crops, 330 blanks=9%)
then `python experiments/exp01_lila_external.py` (runs the unmodified `pipeline/05_eval_on_dataset.py --model experiments/baseline/clean_mlp/probe_dinov2_vits14.joblib --data data/lila_eval/crops --min-support 20`, ~75 min contended).
Note: crops made once by 02 (same box rule as 05 --detect) and 05 pointed at them; `pipeline/models/eval_external/eval.json` ignored (stale).
Problems: none; 05's numbers matched my cached-feature recomputation (assertion in script).
**Result (clean iNat-only probe, 3,325 crops, 1,340 cameras, 18 species, 14 with >=20 crops):**
* accuracy **72.6 %** (95 % CI by camera 70.6-74.7) vs 92.8 % in-domain (-20.2 pt)
* macro-F1 (>=20 crops) **0.730** (CI 0.696-0.749) vs 0.928 in-domain (-0.198); naive macro-F1 over all 18 present classes 0.617
* the old "88.5 % macro-F1" was an accuracy figure; worst classes: small_indian_civet F1 0.36 (P 0.23: absorbs palm/large civets and leopard cats),
  wild_boar R 0.45, asian_palm_civet R 0.50; best: tiger 0.95, leopard 0.90. Caveats: labels are sequence-level (noise), WCS wild_boar/leopard include non-Indian sites; gaur/jungle_cat/rhesus have 3 crops each.
Figure/JSON: `experiments/exp01_lila_external.png`, `experiments/exp01_lila_external/results.json` (+05 stdout).

---
## exp02 (sparse set) -- random vs sequence-disjoint vs location-disjoint
`python experiments/exp02_site_disjoint.py` (~12 min incl. three `08_train_advanced.py --groups-csv` runs; 5 seeds x 3 splits x 3 heads)
Data: LILA eval crops, 14 classes (>=20 crops, >=5 cameras), 3,298 crops. Problem found: `00_build_lila_eval.py` deliberately takes
~1 frame per camera, so the random split is *already almost site-disjoint* (only 71 % of test frames share a camera with train, 24 % a sequence)
=> this set under-states the leakage a real archive has. Added `00e_fetch_dense.py` (many frames per camera) -> run below as `--set dense`.
Result (sparse set, macro-F1 mean of 5 seeds): LILA-only head random 0.872 | sequence-disjoint 0.875 | location-disjoint 0.853;
iNat-only head 0.727 / 0.713 / 0.725 (no LILA training => split-independent, as it must be);
08 `--groups-csv` cross-check (1 seed): random 0.877, sequence-grouped 0.869, location 0.835.

## exp04 -- open-set: does it know when it doesn't know?
`python experiments/exp04_open_set.py` (~5 min). Known = 3,325 LILA crops; unknown = 975 crops of 50 non-roster SWG taxa (479 birds,
356 mammals of roster families e.g. other muntjacs/macaques/porcupines, 140 other mammals), same cameras/domain; probe = clean iNat-only MLP(256).
Detector crops of unknowns made with `02_run_megadetector.py` (1280 px). Problems: none.
**Results (S1: LILA known vs LILA unknown):** AUROC kNN(k=10) **0.816** > energy 0.789 ~ Mahalanobis 0.788 > MSP 0.751 (0.763 after T);
FPR@95TPR: kNN 0.68, Mahalanobis 0.82, energy 0.83, MSP 0.85 -- i.e. 68-85 % of unknown animals are accepted when 95 % of knowns are.
Birds are separable (kNN 0.93, Mahalanobis 0.90); unknown *mammals* are not (all methods 0.67-0.74), including same-family relatives.
Confounded variant (iNat test as known): AUROC 0.89-0.92 (domain shift is being detected, not novelty) -> overstated.
Misclassification detection among LILA knowns: MSP(T) AUROC 0.886. Calibration (ECE, 15 bins): iNat test 0.031 -> 0.014 with T=1.6;
LILA 0.151 -> 0.067 with the iNat T, -> 0.031 only if T (=2.12) is re-fit on other LILA cameras.

---
## exp05 -- taxonomy-aware abstention (species -> genus -> family -> order -> human review)
`python experiments/build_taxonomy.py` (iNat taxa API, 32 species: 8 orders, 15 families) then `python experiments/exp05_taxonomy_abstention.py` (~2 min).
Problems: first version scored "coverage" without counting root (human review) as covering, which made the conformal rows look 30 pt
under target; fixed (a review always contains the truth; `answered_accuracy` separately scores real answers only).
Policies on the same T-scaled softmax: flat threshold (t from calibration set for answered-acc >= 1-alpha); conformal LAC set + LCA node;
conformal tree-mass (lowest node on top-1's chain above a calibrated mass).
**Results, alpha = 0.10:**
* A in-domain (cal=iNat val, test=iNat test): model is already 92.4 % accurate, so all policies answer ~100 % of images; at alpha=0.05 flat reviews 3.9 %, LAC+LCA 3.1 %.
* B shifted (cal=iNat val -> LILA test, no recalibration): conformal coverage **collapses to 0.73 (target 0.90)**; at alpha=0.05, 0.84 (target 0.95): exchangeability is broken by site shift, the guarantee is void.
* C site-aware (cal on other LILA cameras, 40 camera splits): LAC+LCA coverage 0.985 (conservative), human review **35 %**, accuracy of answered set **97.7 %**,
  species-level answers 43 % (+2 % genus, 11 % family, 9 % order); flat threshold: review **33 %**, answered accuracy **89.6 %**, 67 % species-level.
  Along the full trade-off curve LAC+LCA gives higher accuracy than the flat threshold at equal review rate (e.g. review ~35 %: 97.7 % vs ~93 %), at the price of coarser answers.
  The tree-mass variant sends 100 % to review at alpha<=0.10 (>10 % of field errors cross taxonomic orders, so the top-1 chain can never reach 90 % coverage) -> reported as a negative result.
* 50 labelled field images are already enough to calibrate LAC+LCA (coverage 0.976, review 35 %).

---
## exp03 -- background-only baseline
`python experiments/exp03_background_only.py` (~1 h 10 min: 10.7k iNat frames + 3.3k LILA frames through DINOv2 with the animal boxes painted grey; shared CPU)
Mask = every MegaDetector animal box (+6 % margin) filled with ImageNet-mean grey, whole masked frame -> same frozen DINOv2 + MLP(256).
Control: gradient-boosted classifier on box geometry only (the grey hole itself leaks size/shape). Problems: none; LILA part uses the
sparse eval set because the raw frames of the dense set are not kept.
**Results:** iNat (32 classes, chance 3.1 %, majority 3.7 %): crop 91.4 % | background-only **38.2 %** (CI 35.9-40.6; 12x chance) | box geometry only 15.5 %.
LILA (14 classes, chance 7.1 %, majority 8.9 %, 5 seeds): crop 88.5/88.6/86.8 % (random/sequence/location split) |
background-only **47.7 / 40.7 / 36.6 %** | geometry-only 35.8 / 34.1 / 33.7 %.
=> background alone reaches 4-5x chance; ~12 pt of the LILA random-split background signal disappears when whole cameras are held out
(camera memorisation), but even then it stays ~36 % -- though ~34 pt of that is explainable by the *size/shape of the masked box* alone, so the
residual true background/habitat signal on held-out cameras is only ~3 pt (iNat photos: ~23 pt above geometry).

---
## exp02 (dense set) -- the leakage-sensitive version
`python experiments/00e_fetch_dense.py --workers 4` (stream download -> MDv5a @640 -> crop; 3,206 frames, 2,598 crops, 10 species, 161 cameras, up to 24 frames per camera; ~45 min)
`python experiments/exp02_site_disjoint.py --set dense` (~1 h contended).
**Macro-F1, LILA-only head, 5 seeds:** random split **0.900 +- 0.012** | sequence-disjoint **0.834 +- 0.029** | location-disjoint **0.829 +- 0.067**
(accuracy 0.90 / 0.83 / 0.83). Leakage diagnostics: with the random split 65 % of test frames share a sequence and 99.7 % share a camera with training.
iNat-only head (no field data in training, split-independent): 0.72 / 0.71 / 0.72 -- i.e. a model trained on 70 % of cameras' frames beats the zero-shot web-trained one by ~11 pt even on unseen cameras.
Adding iNat to the LILA-train part gives +0.6 / 0.0 / +1.4 pt (within noise).
=> the headline drop is burst (sequence) leakage, -6.6 pt; holding out whole cameras adds only -0.5 pt more on average but with 5x the variance (only 10 classes / 161 cameras).
Sparse set (1 frame per camera): 0.872 / 0.875 / 0.853.
Problem: `08_train_advanced.py --groups-csv` crashes (sklearn `classification_report` size mismatch) whenever the group split leaves a class out of the test set
(location run on the dense set, 9 of 10 classes in test; random + sequence runs completed: 0.913 / 0.845 macro-F1). 08 uses un-stratified GroupShuffleSplit; not changed (pipeline untouched) -- my script uses StratifiedGroupKFold instead.

---
## exp08 -- MegaDetector V5a vs V6 (blanks and false positives)
Commands: `python experiments/00d_fetch_empties.py` (764 LILA SWG/WCS frames labelled `empty`, spread over cameras; re-streamed the 1 GB LILA index from the zip),
`experiments/exp08a_detect.py --model v5a` (main venv, 1280 px) and `--model v6c` (`.venv_sn`, Ultralytics 8.4 + `MDV6-yolov9-c.pt` from Zenodo record 15398270, imgsz 1280, conf 0.05, default NMS)
on the same 1,351 frames (764 blank + 587 animal-labelled, 40 per roster species), each ~2 h wall (2 procs, heavily contended CPU), then `python experiments/exp08b_compare.py`.
Only YOLOv9-c was run (YOLOv9-e / RT-DETR weights downloaded but not run: CPU budget). Problem: Ultralytics-side threshold/NMS defaults may differ from Pytorch-Wildlife's wrapper, so V6 numbers are "stock Ultralytics".
**Results (conf 0.2, the pipeline threshold):** blank false-positive rate v5a **8.0 %** vs v6c **6.9 %**; person/vehicle boxes on blanks 0.1 % vs 1.2 %;
animal-labelled frames with a detection (recall proxy, sequence labels) **91.0 % vs 79.9 %**. At matched 1 % blank FP: v5a detects 74 % of animal frames, v6c 52 %; at 5 % FP: 89 % vs 78 %.
=> in this Indochina camera-trap sample v6c yields slightly fewer false positives at the same threshold but loses ~11 pt of detections; across thresholds v5a dominates.
End-to-end species accuracy of the clean probe on each detector's crops: v5a 61.7 % of all animal frames (67.8 % of detected) vs v6c 58.4 % (73.1 % of detected) -- fewer, easier frames.
Practical takeaway: ~7-8 % of truly empty frames get an animal box either way, so a blank class/abstention is needed downstream; MDv5a remains the better default here.
**Licence check (do before any hosted / redistributed use):** web search of the Pytorch-Wildlife / MegaDetector docs found no single explicit statement for the v6 weights, but: MDv6 YOLOv9/v10 variants are trained with Ultralytics and the
Pytorch-Wildlife project states Ultralytics-based models are **AGPL-3.0** (MIT for the framework itself; MIT/Apache variants - YOLO-MIT and RT-DETR - were added in Pytorch-Wildlife 1.2.4). AGPL-3.0 obliges source disclosure for network-served derivatives (e.g. the Dino web app). MDv5a weights: MIT (MegaDetector repo).
Sources: microsoft.github.io/Biodiversity/license, github.com/microsoft/CameraTraps releases, arXiv 2405.12930. Not legal advice; verify the model card of the exact checkpoint.
Note: `ultralytics` (AGPL-3.0) was installed only in the separate `.venv_sn`, not in the project venv or requirements.

---
## exp06 -- data-scaling curve (macro-F1 vs images per class, 3 seeds)
Data for curve B: `python experiments/00c_fetch_pool.py --per-class 3000 --workers 3` (stream download -> MDv5a @640 px -> crop; 16,170 frames queued, **12,985 crops**
of 6 abundant species (palm civet, barking deer, large civet, sambar, wild boar, yellow-throated marten), 1,678 cameras; ~9 h wall, contended; one worker died once and was resumed;
yellow_throated_marten / large_indian_civet have fewer crops than the cap because many frames are blank or the species is rare in LILA).
Then `python experiments/exp06_data_scaling.py` (~1 h, mostly feature extraction of the pool).
Curve A (iNat-trained, 32 classes, mean of 3 seeds): n/class 5 / 10 / 25 / 50 / 100 / 200 / max(=235 mean)
  in-domain macro-F1 0.553 / 0.660 / 0.821 / 0.854 / 0.891 / 0.911 / **0.917**;  LILA field macro-F1 0.419 / 0.528 / 0.613 / 0.659 / 0.692 / 0.703 / **0.705**.
Curve B (LILA field crops, 6 species, 30 % of cameras held out, same test for all; the 2,000/max points coincide: only ~770-2,140 training crops per class exist after the camera split):
  field-only head 25 / 100 / 250 / 500 / 1000 / 2000 per class: 0.746 / 0.844 / 0.872 / 0.888 / 0.897 / 0.902 (max 0.904); + all iNat crops of those species: 0.819 / 0.850 / 0.869 / 0.878 / 0.896 / 0.902.
  iNat-only head on the same 6-way test: 0.717.
Summary: (1) iNat-trained models plateau at ~0.92 in-domain and ~0.70 on field frames from ~100 images/class: more web photos do not close the ~21 pt gap;
(2) ~100 field images/class beats the zero-shot web head by +13 pt (6-way), 500/class gets within 1.5 pt of the 2,000/class level; (3) web photos help the field head only when <100 field images/class are available.
Caveat: B is a 6-way problem (easier than 32-way) and uses 640-px detection, unlike exp01's 1280-px crops.

---
## exp07a -- BioCLIP 2 vs DINOv2 ViT-S/14 on identical crops and splits
`python experiments/exp07_bioclip2.py` (open_clip + `imageomics/bioclip-2` from the HF hub, ViT-L/14, CPU). ~5 h wall (about 6 CPU-seconds per image, contended).
**Deviation forced by CPU**: both backbones use the same *small* subsets -- iNat train <=30 crops/class (960), 400 random iNat test crops, LILA <=50 crops/class (727 crops, 14 classes with >=20) -- so absolute numbers are lower than exp00-exp05.
Problems: first two attempts with larger subsets (2,720 / 1,360 iNat crops) were stopped because they would have needed >7 CPU-hours; `pkill -f` killed my shell once.
Results (macro-F1): P1 iNat test DINOv2 0.840 vs BioCLIP-2 features **0.860**; P2 iNat->LILA 0.660 vs **0.716**; P3 LILA-only head, camera-disjoint (5 seeds) 0.779 vs **0.833**;
P4 BioCLIP-2 zero-shot, no training, scientific-name prompts: iNat test 0.742 (taxonomic-string prompt 0.742), **LILA 0.732** -- i.e. zero-shot BioCLIP 2 on field frames beats the iNat-trained DINOv2 head (0.660) with zero training images.
Caveats: BioCLIP 2 pre-training includes iNaturalist (TreeOfLife-200M) so P1/P2 favour it; ViT-L (304 M params) is ~14x larger than ViT-S; single seed for P1/P2, small test sets (400 / 727).

---
## exp01b (extra) -- day vs night on LILA frames
`python experiments/exp01b_day_night.py` (<1 min). Timestamps split the 3,302 timestamped evaluation crops into day (06-18 h, n=1,615) and night (n=1,687; mostly IR/flash frames).
Clean iNat-only probe: day accuracy **75.0 %** (CI 72.2-77.6) vs night **70.1 %** (67.2-72.9); macro-F1 (>=10 crops) 0.753 vs 0.685; same-class mean per-class accuracy night - day = **-6.9 pt**
(wild_boar 0.17 at night, yellow-throated marten 0.47). A proxy only: SWG/WCS sensors and species mix differ from Kaziranga, and the model never saw real IR in training.

---
## exp07b -- SpeciesNet (Google, v4.0.1a) vs the Dino probe
Commands: `.venv_sn/bin/python -m speciesnet.scripts.run_model --model <kagglehub google/speciesnet/pyTorch/v4.0.1a/1> --filepaths_txt data/exp07b/images.txt --predictions_json data/exp07b/speciesnet.json --nogeofence --bypass_prompts`
(787 images: the 587 exp08 LILA animal frames + 200 random iNat crops; weights downloaded unauthenticated via kagglehub; 1 h 22 min, 2 threads, contended) then `python experiments/exp07b_speciesnet.py` (<1 min).
Problems: this SpeciesNet build writes no image-level `prediction`; the answer is taken from the highest-confidence detection's `processed_classification` (the classifier+geofence-less ensemble rollup).
Synonym table is small and manual. SpeciesNet runs its own detector on whole frames; Dino gets MDv5a crops.
**Results (LILA frames, n=587):** SpeciesNet species-level answers 67.6 % correct (genus 3 %, family 7 %, order 2 % correct but coarse; 12.6 % 'mammal/animal/blank'; **8.0 % wrong**);
species-correct share among its species-level answers 91 %. On the 534 frames that MDv5a boxed: SpeciesNet **74.3 %** species-correct (87.3 % correct at some rank) vs Dino probe **67.8 %** (no coarse fallback).
Per-class SpeciesNet weak spots: asiatic black bear 23 %, binturong 40 %, macaques 0-33 % (tiny n). iNat crops (n=200, all 32 roster species): species-correct only 20.5 %, 37 % wrong
(e.g. sloth bear -> american black bear, golden jackal -> coyote), because the roster is Indian and SpeciesNet's global label space/priors differ -- not comparable to a 32-way closed-set head on its own classes.
Take-away: a 2,500-class global model with built-in taxonomic roll-up beats the iNat-only 32-way head on SE-Asian field frames by ~6 pt at species level and abstains upward 12 % of the time with 8 % errors -- the behaviour exp05 builds on top of Dino.

---
## exp09 -- label-free pilots on cached features (no new data, CPU minutes)
`python experiments/exp09_pilots.py` (~6 min), `python experiments/exp09b_followups.py` (~2 min), `python experiments/exp09c_figure.py`; label audit by eye (48 crops).
* **Sequence averaging** (mean log-prob over a sequence's frames), camera-dense set: frame accuracy 64.7 % -> **72.4 %** (macro-F1 0.731 -> 0.793). Free, the largest single gain.
* **Target re-standardisation alone** hurts accuracy (eval 72.6 -> 68.0 %; dense 64.7 -> 53.8 %); **EM prior alone** hurts (72.6 -> 69.4 %). **Together** they help: eval 74.4 % / F1 0.753; with statistics + prior estimated on *other* cameras only: 72.6 -> **74.6 %**, F1 0.720 -> 0.745. Dense stack (seq + re-std + EM): **76.7 %**; + oracle species list **80.6 %**.
* **Site species list (oracle)**: eval +2.0 pt, dense +9.3 pt (64.7 -> 74.1 %); a list with 6 wrong extra species keeps about half the gain on dense (69.9 %).
* **Activity prior** from species.yaml `phase`: +0.1 pt. Diagnostic: the yaml phases disagree with LILA timestamps (leopard 'day' but 63 % night frames; asiatic black bear 'night' 32 %; hog badger 'night' 43 %).
* **Simulated IR (07) on real night frames**: night accuracy 67.3 -> 67.9 % (+0.6, 2 seeds) -- not useful.
* **Crop size**: inverted U -- smallest quintile (<340 px side) 67.4 %, largest (>1,058 px, close-ups) 68.6 %, middle 75-76 %. iNat crops have a median side of 190 px vs 590 px on LILA: resolution is not the gap; partial close-ups are.
* **Ecological false records** (dense set, 161 cameras, 184 true camera-species pairs): argmax on every frame creates **427 false species-at-camera records vs 170 true (72 % of records false)**; conf >= 0.9: 52 false / 152 true; sequence avg + conf >= 0.9: 26 / 128; + require >= 2 sequences: **5 false / 90 true** (but misses 94).
* **Active learning** (6-species pool, held-out cameras, logistic head, 3 seeds): random > k-center > entropy at 48-192 labels (e.g. 96 labels: 0.792 / 0.766 / 0.720); uncertainty sampling suffers a cold start.
* **Self-training** on confident (>= 0.9) pseudo-labels from other cameras: +0.7 pt (pseudo-label precision 0.96). **DINOv2 + BioCLIP 2 concat**: 0.861 vs 0.860 BioCLIP alone (subset).
* **Label audit** (48 random errors, non-expert): 11 not identifiable from the crop (empty / eye-shine / over-exposed), 6 partial close-ups, 12 fine-grained near-relatives, 12 clear model errors, 6 doubtful labels => roughly a quarter of the 27 % error rate is not the model's fault.

## Pipeline fixes (from findings, backward compatible)
`pipeline/08_train_advanced.py`:
1. **Leak guard**: `--extra-data` rows whose class + source stem (with 07's `night_` prefix stripped) match a val/test image of `--data` are dropped. Check run `08 --data crops --extra-data crops_night --aug-views 2 --tta --head mlp`: dropped 3,232 copies; test accuracy **94.12 % -> 92.08 %** (macro-F1 0.941 -> 0.919), confirming the exp00 audit inside the pipeline.
2. **--groups-csv crash**: `classification_report` / `confusion_matrix` now get `labels=range(len(classes))`. The camera-disjoint run on the dense set that crashed now completes: 79.8 % / macro-F1 0.776 (9 of 10 classes in test).

---
## PLAN.md Phase 1 (done): make the shipped system honest and usable
Code: `pipeline/policy.py` (sequence grouping/averaging, EM prior, species-list prior, higher-taxon answers, identifiability rules, species records), `pipeline/backbone.py` + `pipeline/vendor/dinov2` (offline DINOv2, 1.5 MB of Apache-2.0 code; weights still cached from dl.fbaipublicfiles.com),
`09_batch_predict.py` rewritten in two passes with `--sequence-gap/--adapt-unlabelled/--species-list/--node-gate/--records`, `05_eval_on_dataset.py` batched (`--batch-size`), `04`/web app use the vendored backbone, web app prefers `pipeline/models_clean`,
`08` stores `train_prior` in bundles, `MODEL_CARD.md` rewritten with measured numbers, `pipeline/requirements.lock`, `tests/` (14 tests: 11 unit + 3 end-to-end smoke on synthetic images, run offline).
Validation against the plan's acceptance criteria:
* 1.1 clean model: `pipeline/models_clean` is the clean_mlp bundle (+train_prior); the metrics are exp01's 72.6 % / 0.730 (not re-run: identical weights).
* 1.2 burst aggregation (the tool's own `policy.aggregate_sequences`, dense set): frame accuracy 64.7 % -> **72.4 %** (target >= 72 %). 
* 1.3 species-record policy: naive 427 false / 170 true -> strict (seq-avg, conf 0.9, >= 2 sequences) **5 false / 90 true** (reproduces exp09 P8 exactly). `experiments/exp09_pilots/validation_tool_policy.json`.
* 1.4 blank route (764 LILA empties through MDv5a + the tool's routing): 703 no animal box + 17 unidentifiable + 16 review + 12 unknown = **748/764 = 97.9 %** end without a species answer (target >= 90 %); 16 (2.1 %) still get ok/higher_taxon (naive: 8 % got an animal box).
  On 587 animal frames, the 'ok' answers are **80.9 % accurate** on 75 % of boxed crops (all boxed crops: ~70 %); the 13 crops flagged unidentifiable had 7.7 % baseline accuracy (precise but low recall: it catches only a small part of the errors -> thresholds to be tuned with the expert labels of PLAN 3.1). `validation_blank_route.json`.
* 1.5 model card: every number points to an exp JSON. 1.6: batched 05, offline backbone, pinned versions, smoke tests (tests pass, 14/14).

---
## PLAN.md Phase 2 / 3 (partial, in progress)
**2.2 field-like iNat images for species LILA lacks -- NEGATIVE result.** `python experiments/00f_fetch_inat_cameratrap.py` (iNaturalist text search "camera trap" / "trail camera" / "trail cam", all regions, quality research+needs_id):
only **393 images for 22 species** exist (leopard 60, wild boar 60, golden jackal 60 [mostly not trap frames], porcupine 22, binturong 21, ...), and **none** for rhino, hog deer, swamp deer, wild water buffalo, sloth bear, hog badger, pangolin, small mongoose, capped/assamese langur. GBIF `MACHINE_OBSERVATION` still images: none for any of those species (tiger 305, sambar 64, wild boar 26k outside India).
=> No public substitute exists for flagship-species field data; Balipara's images are the only route. (393 images kept as a small independent field-like check set, see exp10.)

**2.7 / exp03b clean background control** (`python experiments/00h_fetch_camera_empties.py`, `python experiments/exp03b_clean_background.py`; 714 EMPTY frames from 133 single-species dense-set cameras, no mask, 10 species, 5 seeds):
background-only accuracy **59.5 %** on random frames (cameras shared; chance 10 %, majority 13.6 %) but **16.9 %** camera-disjoint (majority 12.6 %).
=> the scene signal is almost entirely camera memorisation; on unseen cameras it is ~4 pt above the majority baseline. This settles the exp03 ambiguity: the real habitat shortcut on new cameras is small, and exp03's 36.6 % was mostly the mask geometry.

**2.8 / exp05b better abstention** (`python experiments/exp05b_better_abstention.py`, ~2 min; calibration on other LILA cameras, 40 camera splits, temperature re-fitted on the calibration cameras, alpha 0.10):
flat threshold review 32.7 % / answered accuracy 90.4 % / worst class 0.67; LAC+LCA 38.3 % / 98.5 % / 0.79; APS+LCA 34.8 % / 97.3 % / 0.80; **Mondrian per predicted class 29.4 % / 96.2 % / 0.83 (56 % species-level answers)**; Mondrian day/night = LAC. A cost-sensitive rule (no conformal guarantee; expected cost w*(1-mass)+info, review cost 1) traces the best frontier:
w=3: 27.7 % review / 95.9 %; w=4: 32.4 % / 97.3 %; w=6: 38.3 % / 98.6 % (worst class 0.86). Conclusion: calibrate per predicted class (fewer reviews at equal reliability, best worst-class result); the cost rule is a convenient single knob for Balipara but must be validated for coverage on Kaziranga.

**3.1 expert re-label package** built: `python experiments/make_relabel_package.py --n 300` -> `data/relabel_package/` (235 crops, one per camera where possible, + 50 repeated images, offline `index.html`, `labels_template.csv`, `KEY_do_not_share.csv`) and `data/relabel_package_for_expert.zip` (40 MB, key excluded; not in git because it contains LILA images).
Scoring code ready and self-tested on simulated labels: `python experiments/exp11_expert_eval.py --labels expert_labels.csv` -> true field accuracy vs expert species (cluster CI), LILA label-noise rate, kappa on repeats, identifiability AUROC of rule flags / confidence / kNN, decomposition of errors.

---
## Phase 2 ablations (exp10) and the new shipped model
Data: `python experiments/00f_fetch_inat_cameratrap.py` (393 camera-trap-tagged iNat images, 22 species), `01_download_inaturalist.py --place-ids <India, Nepal, Bhutan, Bangladesh, Myanmar, Thailand, Laos, Vietnam, Cambodia, Malaysia, Sri Lanka> --order-by random --exclude-obs-file ...` (10,942 images; pangolin only 2 in-region, hog badger 106), `00g_fetch_other_animals.py` (2,515 images of 45 non-roster Asian mammals), all cropped with `02_run_megadetector.py --image-size 640` (9,821 / 2,241 / 363 crops; ~5 h wall because everything shared 4 CPU cores).
`python experiments/exp10_ablations.py` (3 seeds, same frozen DINOv2-S + MLP(256); camera-cluster paired bootstrap vs base; G2 rule from PLAN.md). Problem: the container restarted mid-run; cached features let it resume.
| variant | LILA macro-F1 | diff vs base (95 % CI) | LILA acc | iNat test acc | camera-trap-tagged acc | MSP unknown AUROC | G2 |
|---|---|---|---|---|---|---|---|
| base (clean recipe) | 0.718 | - | 70.9 | 92.3 | 75.0 | 0.749 | - |
| asia-only (size matched) | 0.730 | +0.011 (-0.002..+0.022) | 72.7 | 85.8 | 69.9 | 0.768 | no (in-domain test is the old vote-sorted photos) |
| **base + asia** | **0.738** | **+0.019 (+0.010..+0.029)** | 73.5 | 92.5 | 75.7 | 0.764 | **keep** |
| base + partial-view | 0.726 | +0.007 (-0.002..+0.015) | 72.3 | 93.0 | 75.7 | 0.761 | marginal (accuracy gain significant: +1.4 pt, F1 not) |
| **base + asia + partial** | **0.736** | **+0.017 (+0.004..+0.026)** | 73.5 | 93.0 | 76.4 | 0.781 | **keep (shipped)** |
| base + OE ('other animal' class) | 0.705 | -0.009 (-0.021..+0.007) | 66.9 | 89.3 | 70.9 | 0.758 ('other' prob 0.795) | **reject** |
| all (+OE) | 0.731 | +0.011 (0.000..+0.021) | 70.8 | 90.7 | 75.2 | 0.774 ('other' 0.801) | no |
Findings: (1) Asia-only, random-order training data helps field transfer by ~2 pt (small but significant) without hurting in-domain accuracy; (2) partial-view augmentation helps accuracy a little; (3) **outlier exposure fails** on this head: unknown-mammal AUROC via the 'other' probability 0.795-0.801 < kNN 0.816 and it costs 4 pt closed-set accuracy and puts 6-11 % of known animals into 'other' (target in PLAN 2.3 was AUROC >= 0.80 with <= 1 pt loss) -> not adopted; (4) the 393 camera-trap-tagged iNat photos are easier than LILA (75 % vs 71 %).
**Shipped: `pipeline/models_clean_v2`** (`python experiments/build_models_clean_v2.py`): LILA accuracy **74.8 %** (CI 72.9-76.9), macro-F1 **0.746** (0.709-0.765), iNat test 93.4 % / 0.933, ECE on LILA 0.052 (T=2.2 from iNat val; was 0.067); the web app prefers it over models_clean. tests: 14 pass.

---
## exp12 -- 2.9 label-free distillation of BioCLIP 2 into the small head
`python experiments/exp12_distill_bioclip.py` (BioCLIP 2 features of the 2,598 camera-dense crops: ~18 min uncontended on 4 cores; 20 random camera splits x 3 head seeds ~15 min).
Protocol: BioCLIP 2 (zero-shot, taxonomic prompts, restricted to the 32 roster species) pseudo-labels the crops of half the cameras (confidence >= 0.5, ~1,035 crops, precision 72.7 %), the student (clean-recipe iNat rows + those crops) is scored on the OTHER half cameras against true labels. No field labels used.
Accuracy on held-out cameras (mean of 20 splits; sd across splits ~2 pt): small head (iNat only) **62.6 %** | + self-training (own labels >= 0.9, precision 82 %) 64.7 % (+2.0) | **+ distillation 66.4 % (+3.7; paired splits, 20/20 not guaranteed independent)** | BioCLIP 2 zero-shot teacher 64.3 %.
=> the distilled laptop-speed student beats both its teacher and self-training, and recovers more than half of the BioCLIP-2-versus-DINOv2 gap (exp07) without any GPU or field labels. Caveats: camera-dense set only (10 species), splits share images so the +3.7 standard error is optimistic, teacher precision 73 % means label noise is the limit; needs confirmation on Kaziranga data.

---
## "Do all" completion pass: items that were only "ready"
**2.4 learned error/identifiability estimator** (`python experiments/exp13_error_estimator.py`; gradient boosting on crop quality, detector confidence/box area, max-softmax, entropy, margin, kNN similarity, Mahalanobis; target = probe error on 3,325 LILA crops as a proxy because expert labels do not exist yet; 5-fold camera-disjoint CV): AUROC for predicting a wrong label **0.916** (CI 0.905-0.926) vs max-softmax alone **0.909**, kNN 0.840, rule-based flags **0.536** (near chance). Selective answering: at 70 % answered accuracy 92.6 % vs 91.7 % (MSP).
=> the learned estimator adds < 1 pt AUROC over confidence; the hand-written 'unidentifiable' rules do not predict errors (their thresholds are only valid as a screen for blatantly broken crops). Saved as `pipeline/models_clean_v2/error_estimator.joblib` (git-ignored); re-train on expert 'not identifiable' labels when available.
**5.2 sequence model (CPU-sized)** (`python experiments/exp14_sequence_model.py`; real LILA sequences of the dense set, 3 x 5 camera-disjoint folds): on frames of multi-frame test sequences: iNat probe frame level 66.5 %, mean log-prob 77.1 %, **confidence-weighted (1 learned parameter) 79.7 % (+2.5, se 0.5)**, learned attention 82.1 % (+4.9), set transformer 89.4 % (+12.2) -- BUT the control 'field-trained frame head + mean aggregation' (same field labels) scores **89.5 %**: the transformer's gain is from learning on field labels, not from learned aggregation (diff -0.2 +- 1.0 pt). Lesson: always compare a learned aggregator with a field-trained frame head under identical folds.

---
## 5.1 fine-tuning, CPU-sized, actually run (`finetune_gpu.py` + `exp15_finetune_eval.py`)
`python experiments/finetune_gpu.py --inat-dir data/crops_merged --epochs 2 --unfreeze-blocks 2 --batch-size 32 --out data/finetune_cpu` (28.8 min on 4 CPU cores; train 16.6k crops = old iNat train rows + Asia-only crops, old val/test photos excluded; validation macro-F1 0.911 after 2 epochs), then `python experiments/exp15_finetune_eval.py`.
Result vs frozen backbone (models_clean_v2): LILA accuracy **71.7 %** (CI 69.6-73.7) vs **74.8 %**; macro-F1 0.727 vs 0.746; iNat test 91.6 % vs 93.4 %; dense frame / burst-avg 65.0 / 74.1 % vs 68.1 / 75.9 %.
=> a short fine-tune of the last two blocks on web photos is *worse* than the frozen-backbone head on both in-domain and field data (consistent with fine-tuning eroding robustness of foundation features when only web data are available). Caveats: 2 epochs, single seed, last 2 blocks only, no field data in training, random (not station-disjoint) validation because no field stations exist yet. The informative version (fine-tune WITH labelled field stations + station-disjoint early stopping) needs the Balipara data and is what `GPU_KIT.md` runs.
