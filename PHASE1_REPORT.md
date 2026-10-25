# Phase 1 Report — Kaziranga Mammal Recognition (Daytime)

*Project "Dino" · in collaboration with the Balipara Foundation · July 2026*

## Objective

Build a working, honest, non-overfitting **daytime** mammal classifier for
Kaziranga National Park **before** the NGO's camera-trap dataset is available —
using openly licensed, properly labeled data as a stand-in — architected so
real trap data drops straight in later. Keep the original three species
(tiger, rhino, elephant) and expand.

## The data problem, and how we're solving it now

We don't yet have Balipara's camera-trap images. Rather than scrape Google
(messy labels, near-duplicates that secretly leak across train/test — the real
reason the old model hit a misleading 98%), Phase 1 uses **iNaturalist
research-grade observations**: every image is confirmed to species by multiple
people, has a stable ID (so we can deduplicate), and has clear licensing.

- **Primary source (now):** iNaturalist API — research-grade photos per species.
  Also available in bulk via GBIF's Darwin Core Archive.
- **Real-condition supplement (recommended next):** **LILA BC** camera-trap
  datasets — especially **SWG Camera Traps (Vietnam & Lao)**, which contains
  real trap images of species that overlap Kaziranga (sambar, muntjac, wild
  boar, macaques, leopard cat, civets…). This bridges the web→trap domain gap
  before Balipara data arrives.
- **Target source (later):** Balipara Foundation camera-trap archives.

We are explicit that web images have a **domain gap** vs. real camera traps
(daytime RGB, clean framing, no blanks, no night IR). We narrow it three ways:
MegaDetector cropping, heavy augmentation, and — above all — frozen
foundation-model features that don't latch onto backgrounds.

## Species selected (Phase 1 = daytime)

Kept the original **tiger, rhino, elephant**, expanded to ~14 daytime,
camera-trap-detectable, well-sampled species:

leopard · wild water buffalo · gaur · sambar · swamp deer (barasingha) ·
hog deer · wild boar · Indian muntjac (barking deer) · rhesus macaque ·
sloth bear · golden jackal.

Nocturnal meso-mammals (fishing cat, jungle cat, leopard cat, civets,
porcupine, mongoose…) are staged for **Phase 2 (night)**, which needs infrared
grayscale handling. Non-animal classes (**empty / human / vehicle**) get added
automatically once we run MegaDetector on real trap frames. Full roster with
scientific names: `pipeline/species.yaml`.

## Method

Two-stage, deliberately laptop-friendly and overfit-resistant:

1. **(Optional now) MegaDetector** — detect + crop the animal, drop blanks.
   Essential once real trap data arrives; a good habit even on web images.
2. **Frozen DINOv2 backbone → linear probe.** DINOv2 (a self-supervised vision
   foundation model — the "Dino" the project is named for) is used **frozen**:
   one forward pass per image → a 384-d feature vector, cached to disk. A small
   **L2-regularized logistic regression** is trained on those features.

Why this is the right call for our situation:

- **Runs on a MacBook Air M1.** No backprop through the ViT → no GPU needed;
  feature extraction is a one-time ~10-min inference pass, classifier training
  is seconds.
- **Can't overfit like the old full fine-tune.** A linear model on frozen
  features has little capacity to memorize — directly fixing the
  "underfit → overfit" problem from the EfficientNet-B2 attempt.
- **Comparable & honest.** We evaluate with **macro-F1 and per-class recall**
  (not accuracy, which lies under class imbalance) and dedupe images by ID so
  nothing leaks across the split.
- **EfficientNet-B0 retained as a baseline** so we can report
  "DINOv2 features vs EffNet-B0 features under the same probe."

## Deliverables built this phase (in `pipeline/`)

| File | Purpose |
|---|---|
| `species.yaml` | Editable species roster (day/night tagged) |
| `01_download_inaturalist.py` | Pull labeled, deduped images per species |
| `02_run_megadetector.py` | Crop animals / filter blanks (real-data ready) |
| `03_train_dino_probe.py` | Frozen DINOv2 features → linear probe → full eval |
| `04_predict.py` | Inference with an "uncertain → human review" gate |
| `05_eval_on_dataset.py` | Evaluate a trained model on any *external* labeled set (LILA / Balipara) and report the domain gap |
| `demo_app.py` | **NGO demo** — full detect → crop → classify pipeline with blank-frame and uncertainty handling |
| `report_metrics.py` | Turns `metrics_*.json` → Markdown results / backbone comparison |
| `run_all.sh` | One-shot download → (crop) → train → report |
| `README.md` | Exact run order for M1 and Colab |
| `requirements.txt` | M1/Colab-correct dependencies |

The trained model is also wired into the existing Streamlit demo
(`src/app_web.py` → `src/predict.py`), which now loads the DINOv2 `probe_*.joblib`
and shows top-k predictions — so there's a working drag-and-drop demo, not just
a script.

## How to run

See `pipeline/README.md`, or just `bash run_all.sh`. In short: `01` (download) →
`03` (train) gives a working model today on the M1; add `02` (MegaDetector) when
you want cropping or real trap data.

## Status & results  ✅ trained and working

Phase 1 is **built, run, and evaluated**. ~5,459 research-grade images were
downloaded across 14 daytime species (400/class; barking deer 259), features
were extracted with a frozen **DINOv2 ViT-S/14** on the M1, and an
L2-regularized linear probe was trained and tested on a held-out **819 images**.

| Metric | Value |
|---|---|
| Backbone | DINOv2 ViT-S/14 (frozen) + logistic-regression probe |
| Classes | 14 (daytime) |
| Images / test set | ~5,459 / 819 |
| **Test accuracy** | **93.4 %** |
| **Test macro-F1** | **0.933** |
| Best regularization | C = 0.5 |

### Per-class F1 (weakest → strongest)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| wild_boar | 0.879 | 0.850 | 0.864 | 60 |
| sambar | 0.909 | 0.833 | 0.870 | 60 |
| barking_deer | 0.809 | 0.974 | 0.884 | 39 |
| swamp_deer | 0.898 | 0.883 | 0.891 | 60 |
| hog_deer | 0.917 | 0.917 | 0.917 | 60 |
| sloth_bear | 0.919 | 0.950 | 0.934 | 60 |
| wild_water_buffalo | 0.982 | 0.900 | 0.939 | 60 |
| golden_jackal | 0.934 | 0.950 | 0.942 | 60 |
| rhino | 0.909 | 1.000 | 0.952 | 60 |
| gaur | 0.951 | 0.967 | 0.959 | 60 |
| leopard | 1.000 | 0.950 | 0.974 | 60 |
| elephant | 0.983 | 0.967 | 0.975 | 60 |
| tiger | 0.983 | 0.967 | 0.975 | 60 |
| rhesus_macaque | 0.983 | 0.983 | 0.983 | 60 |

Confusion matrix: `pipeline/models/confusion_dinov2_vits14.png`.

### Backbone comparison — DINOv2 vs the old CNN

Both backbones were run through the **identical** pipeline (same images, same
split, same probe, same seed), so this is a fair head-to-head:

| Backbone | Accuracy | **Macro-F1** | best_C |
|---|---|---|---|
| **DINOv2 ViT-S/14 (frozen)** | **0.9341** | **0.9328** | 0.5 |
| EfficientNet-B0 (frozen, old baseline) | 0.8950 | 0.8942 | 0.05 |

**DINOv2 features beat EfficientNet-B0 by +3.9 macro-F1 points** on the same
data — concrete justification for the switch to a self-supervised foundation
model, and a clean result for the masters write-up. Full tables:
`pipeline/models/RESULTS.md`.

### Detection stage — MegaDetector cropping (the deployment path)

MegaDetector was run over all 5,459 images, producing **5,387 animal crops**
(72 frames had no confident animal — correct blank rejection). Retraining the
same DINOv2 probe on crops:

| Training input | Accuracy | **Macro-F1** |
|---|---|---|
| Full images (`inat_raw`) | 0.9341 | 0.9328 |
| **MegaDetector crops** | **0.9506** | **0.9507** |

**+1.8 macro-F1 points**, and — importantly — the gains land precisely on the
classes that were weakest:

| Class | Full-image F1 | Crop F1 | Δ |
|---|---|---|---|
| barking_deer | 0.884 | 0.946 | **+0.062** |
| sloth_bear | 0.934 | 0.991 | **+0.057** |
| sambar | 0.870 | 0.914 | **+0.044** |
| swamp_deer | 0.891 | 0.924 | **+0.034** |
| golden_jackal | 0.942 | 0.974 | +0.032 |
| wild_boar | 0.864 | 0.894 | **+0.030** |
| leopard | 0.974 | 0.991 | +0.017 |

This is the hypothesis confirmed: **the confusable brown ungulates improved most
once the background was removed**, because the classifier could no longer lean
on habitat context and had to use the animal itself. That is exactly the
robustness property needed for real camera-trap frames.

**Best model: `pipeline/models_crops/probe_dinov2_vits14.joblib` (0.9507).**
Note it must be fed *crops* at inference too — see the demo app below.

### What the errors tell us (this is the important part)

The mistakes are **ecologically sensible**, which is strong evidence the model
learned real animal features rather than dataset noise:

- The hardest classes are the **brown ungulates** — sambar, hog deer, swamp
  deer, barking deer, wild boar — which genuinely resemble each other and get
  confused *with each other* (e.g. sambar → swamp deer / hog deer; swamp deer →
  hog deer). A human faces the same confusions on a quick glance.
- **Visually distinct megafauna are near-perfect**: tiger, elephant, rhino,
  leopard, rhesus macaque all ≥ 0.97 F1.
- **wild water buffalo → rhino** (3 cases): both large, dark, bulky bodies.
- **barking deer** has high recall (0.97) but lower precision (0.81) — it's a
  slight "attractor" that other ungulates get misassigned to; note it also had
  the fewest images (259 vs 400), so more data should help.

Contrast with the old system: **93.4 % macro-F1 across 14 species is far more
meaningful than the earlier 98 % on 3 easy, visually-unmistakable classes** —
and this time the split is deduplicated by photo ID, so the number is honest.

### How complete is the project now?

Roughly **35–40 % of a deployable Kaziranga system** (up from ~10–15 %). We now
have a real multi-species model, a clean reproducible pipeline, honest metrics,
and a working demo. Still ahead: real camera-trap imagery, the detection stage
run in anger, location-disjoint evaluation, night/IR, and the rare long-tail
species.

## Next steps

1. **Baseline comparison:** run `03_train_dino_probe.py --backbone effnet_b0`,
   then `report_metrics.py` — RESULTS.md will show DINOv2 vs EffNet-B0 side by
   side (a clean result for the masters write-up).
2. **First real-trap test:** add LILA **SWG Camera Traps (Vietnam/Lao)** for the
   overlapping species (sambar, muntjac, wild boar, macaque, leopard cat) to
   measure the web→trap domain gap.
3. **Detection stage:** run `02_run_megadetector.py` and retrain on crops;
   expect the brown-ungulate confusions to drop once backgrounds are removed.
4. **Balipara data:** request their images (labeled or not); switch to a
   **location-disjoint split**; add **empty / human / vehicle** classes.
5. **Phase 2 (night):** enable the nocturnal species in `species.yaml`, add
   infrared/grayscale handling, and move from linear probe to **LoRA / partial
   fine-tuning** of DINOv2 on Colab or the university GPU.

## Sources

- iNaturalist API / developers — https://www.inaturalist.org/pages/developers
- GBIF (iNaturalist research-grade export) — https://www.gbif.org/dataset/50c9509d-22c7-4a22-a47d-8c48425ef4a7
- LILA BC datasets (incl. SWG Vietnam/Lao) — https://lila.science/datasets/
- MegaDetector — https://github.com/microsoft/megadetector
- DINOv2 (Meta) — https://github.com/facebookresearch/dinov2
- List of mammals of Kaziranga NP — https://en.wikipedia.org/wiki/List_of_mammals_of_Kaziranga_National_Park
