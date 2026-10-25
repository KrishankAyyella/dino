# Automated Mammal Recognition for Camera Traps in Kaziranga National Park

### A DINOv2-based species classification system for the Balipara Foundation

**Author:** Madhuri Ayyella
**Institution:** _[YOUR COLLEGE / DEPARTMENT]_
**Guide:** _[PROFESSOR NAME]_
**Partner organisation:** Balipara Foundation, Assam
**Date:** July 2026

---

> **HOW TO USE THIS DOCUMENT**
> Every block marked **`[SCREENSHOT n]`** is a placeholder. It tells you exactly
> what to capture and where it goes. Delete these instruction boxes before
> submitting. Figures that already exist as files are marked **`[FIGURE n]`**
> with the file path — just insert the image.

---

## Abstract

Camera traps are a primary tool for wildlife monitoring in Kaziranga National
Park, but the volume of images they produce makes manual review impractical:
a single survey can generate hundreds of thousands of frames, of which the
large majority contain no animal at all. This project develops an automated
mammal recognition system for Kaziranga and its surrounding landscape.

An initial baseline classified three species (tiger, rhino, elephant) using a
fully fine-tuned EfficientNet-B0 and reported 98.4% accuracy — a figure that
proved misleading, since the three classes are visually unmistakable and the
web-scraped dataset contained near-duplicate images across the train/test split.
This work rebuilds the system on a principled footing: **14 mammal species**,
labeled research-grade imagery, deduplicated splits, and a modern two-stage
camera-trap architecture (**MegaDetector → DINOv2 → linear probe**).

The final system achieves **95.1% accuracy and 0.951 macro-F1** on a held-out
test set of 808 images across 14 species. Ablation shows that a frozen DINOv2
backbone outperforms EfficientNet-B0 features by **+3.9 macro-F1 points**, and
that adding a detection-and-crop stage contributes a further **+1.8 points**,
with the largest gains concentrated in the most visually confusable species.
The system runs entirely on a consumer laptop (Apple M1) and is deployed behind
a web interface that performs detection, cropping, classification, blank-frame
rejection, and confidence-gated referral to human review.

**Keywords:** camera traps, wildlife monitoring, DINOv2, self-supervised
learning, transfer learning, MegaDetector, Kaziranga, biodiversity informatics

---

## 1. Introduction

### 1.1 Background

Kaziranga National Park, a UNESCO World Heritage Site in Assam, holds roughly
two-thirds of the world's greater one-horned rhinoceros population, one of the
highest tiger densities on Earth, and more than 35 mammal species. Monitoring
this fauna increasingly relies on **camera traps** — motion-triggered cameras
that photograph animals without human presence.

The bottleneck is not capture but **review**. Camera-trap deployments routinely
produce image volumes far beyond what field teams can label by hand, and in
practice **70–90% of triggered frames are empty**, caused by moving vegetation,
heat shimmer, or wind. Automating species identification directly converts into
recovered researcher hours.

### 1.2 Problem statement

Build a system that, given a camera-trap image, determines whether an animal is
present and identifies its species, across the mammal community of Kaziranga —
accurately enough to be trusted, and efficiently enough to run on hardware
available to a student and a field NGO.

### 1.3 Objectives

1. Establish a defensible species roster for the Kaziranga landscape.
2. Assemble a labeled dataset without access to field data, using open
   biodiversity sources.
3. Replace the three-class baseline with a multi-species classifier that does
   not overfit.
4. Quantify the contribution of each architectural choice through ablation.
5. Deliver a working, presentable interface suitable for demonstration to the
   partner NGO.

### 1.4 Contributions

- A 14-species daytime classifier at **0.951 macro-F1**, with honest,
  deduplicated evaluation.
- A controlled comparison establishing **DINOv2 > EfficientNet-B0** for this task.
- Quantified evidence that **detection-then-classification** improves accuracy
  specifically on confusable species.
- A complete, reproducible, config-driven pipeline and a deployed web application.

---

## 2. Study area and species selection

### 2.1 Study area

Kaziranga National Park (26.5°N, 93.4°E) spans roughly 430 km² of alluvial
floodplain along the Brahmaputra, with tall elephant grass, swamp, and
semi-evergreen forest, extending into the adjacent Karbi Anglong hills.

### 2.2 Species roster

Of the 35+ mammal species recorded in the park, not all are appropriate targets
for a ground-level camera-trap classifier — bats, the Ganges river dolphin, and
strictly arboreal primates are rarely captured. Species were therefore tiered by
**detectability** and **data availability**.

**Phase 1 — daytime roster (14 species, implemented):**

| # | Common name | Scientific name | Notes |
|---|---|---|---|
| 1 | Bengal tiger | *Panthera tigris* | Flagship predator |
| 2 | Indian rhinoceros | *Rhinoceros unicornis* | Park icon |
| 3 | Asian elephant | *Elephas maximus* | |
| 4 | Indian leopard | *Panthera pardus* | Confusable with tiger |
| 5 | Wild water buffalo | *Bubalus arnee* | |
| 6 | Gaur | *Bos gaurus* | |
| 7 | Sambar | *Rusa unicolor* | |
| 8 | Swamp deer (barasingha) | *Rucervus duvaucelii* | Eastern race |
| 9 | Hog deer | *Axis porcinus* | Abundant in grassland |
| 10 | Wild boar | *Sus scrofa* | |
| 11 | Indian muntjac (barking deer) | *Muntiacus muntjak* | |
| 12 | Rhesus macaque | *Macaca mulatta* | |
| 13 | Sloth bear | *Melursus ursinus* | |
| 14 | Golden jackal | *Canis aureus* | |

**Phase 2 — nocturnal roster (deferred):** fishing cat, jungle cat, leopard cat,
large and small Indian civet, Indian porcupine, small Indian mongoose. These
require infrared/grayscale handling and are addressed in future work (§9).

Non-animal classes required for a deployed system — **empty**, **human**,
**vehicle** — are supplied by the detection stage rather than scraped.

---

## 3. Data

### 3.1 The data problem

At the time of development the partner NGO had not yet released its camera-trap
archive. Rather than stall, the project used open biodiversity data as a
stand-in, with the pipeline designed so field data can be substituted without
modification.

### 3.2 Source selection and rationale

**iNaturalist research-grade observations** were chosen over general web
scraping for three reasons:

1. **Label reliability** — "research grade" requires independent agreement from
   multiple identifiers, unlike search-engine results.
2. **Deduplication** — every photo carries a stable ID, so identical images
   cannot leak between training and test partitions. *This was a direct fix for
   a flaw in the baseline.*
3. **Provenance and licensing** — traceable and openly licensed.

### 3.3 Dataset composition

Images were retrieved through the iNaturalist API, capped at 400 per class and
ordered by community votes.

| Statistic | Value |
|---|---|
| Species (classes) | 14 |
| Total images | 5,459 |
| Images per class | 400 (barking deer: 259 — supply-limited) |
| After MegaDetector cropping | 5,387 |
| Split | 70% train / 15% validation / 15% test, stratified |
| Test-set size | 808–819 images |

> **[SCREENSHOT 1] — Dataset on disk**
> *Capture:* Terminal output of the per-class image counts, or a Finder window
> showing `data/inat_raw/` with the 14 species folders.
> *Command:* `for d in data/inat_raw/*/; do echo "$(basename $d): $(ls $d | wc -l)"; done`
> *Caption:* "Figure 1 — Class distribution of the assembled dataset."

**Key code — dataset acquisition** (`pipeline/01_download_inaturalist.py`):

```python
r = requests.get(f"{API}/observations", params={
    "taxon_id":      taxon_id,
    "photos":        "true",
    "quality_grade": "research",   # multiple humans agreed on the ID
    "per_page":      per_page,
    "order_by":      "votes",      # best-voted images first
}, headers=HEADERS, timeout=60)

for obs in r.json()["results"]:
    for ph in obs.get("photos", []):
        if ph["id"] in seen_photo_ids:   # dedupe by stable photo ID
            continue                     # -> prevents train/test leakage
        seen_photo_ids.add(ph["id"])
```

### 3.4 Acknowledged limitation: the domain gap

iNaturalist photographs are taken by humans: well-framed, well-lit, centred.
Camera-trap frames are not — they are often nocturnal, motion-blurred, partially
occluded, and dominated by background. This **domain gap** is the principal
threat to validity, and is addressed architecturally in §4 and empirically in §9.

---

## 4. Methodology

### 4.1 Architecture overview

The system implements the standard modern camera-trap pattern: **detect, then
classify.**

```
   input frame
        │
        ▼
┌───────────────────┐   no animal
│  MegaDetector v5  │──────────────►  BLANK  (frame rejected)
│  animal / person  │
│     / vehicle     │
└─────────┬─────────┘
          │ bounding box
          ▼
   ┌─────────────┐
   │  crop + 6%  │
   │   margin    │
   └──────┬──────┘
          ▼
┌─────────────────────┐
│  DINOv2 ViT-S/14    │   frozen — no gradients
│  (self-supervised)  │
└─────────┬───────────┘
          │ 384-d embedding
          ▼
┌─────────────────────┐   below gate
│  linear probe       │──────────────►  UNCERTAIN  (human review)
│  (logistic reg.)    │
└─────────┬───────────┘
          ▼
     species label
```

> **[FIGURE 2] — Architecture diagram**
> *Optional:* redraw the diagram above in draw.io / Figma for a cleaner look.
> *Caption:* "Figure 2 — Two-stage detect-then-classify pipeline."

### 4.2 Stage 1 — Detection (MegaDetector)

MegaDetector, an open model from the Microsoft AI for Good Lab, localises
animals, people, and vehicles in camera-trap imagery. It serves two purposes:

- **Blank rejection.** Frames with no confident animal are discarded — the
  single largest efficiency gain in real deployments.
- **Background removal.** Cropping to the animal prevents the classifier from
  learning habitat context instead of morphology. This directly counters the
  well-documented *Terra Incognita* failure mode, in which classifiers
  memorise camera-site backgrounds and collapse at new locations.

**Key code — detection and cropping** (`pipeline/02_run_megadetector.py`):

```python
res = detector.generate_detections_one_image(
        img, str(p), detection_threshold=args.conf)

animals = [d for d in res.get("detections", [])
           if d["category"] == "1" and d["conf"] >= args.conf]  # 1 = animal

if not animals:
    n_empty += 1          # blank frame -> excluded from training
    continue

best = max(animals, key=lambda d: d["conf"])
crop = crop_box(img, best["bbox"])    # normalized bbox + 6% margin
```

### 4.3 Stage 2 — Feature extraction (DINOv2, frozen)

**DINOv2** is a self-supervised vision transformer from Meta AI, trained without
labels on 142M images. Its representations transfer strongly to fine-grained
recognition, making it well suited to distinguishing similar ungulates.

The backbone is used **frozen**: each image passes through once, producing a
384-dimensional embedding, which is cached to disk. Only a lightweight
classifier is trained on top.

**This design choice is the core of the report** and is justified in §4.5.

### 4.4 Stage 3 — Classification (linear probe)

A multinomial logistic regression with L2 regularisation is fitted to the cached
embeddings. Class weights are balanced to correct for the barking-deer shortfall,
and the regularisation strength *C* is selected on the validation set over
{0.01, 0.05, 0.1, 0.5, 1.0}.

**Key code — frozen extraction and probe training** (`pipeline/03_train_dino_probe.py`):

```python
# ---- frozen backbone: inference only, gradients disabled ----
model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
model.eval().to(device)
for p in model.parameters():
    p.requires_grad_(False)          # nothing in the ViT is trained

@torch.no_grad()
def extract_features(...):
    for x, y in tqdm(loader):
        f = forward(x.to(device)).float().cpu().numpy()   # [B, 384]
    np.savez_compressed(cache_fp, X=X, y=Y, classes=classes)  # cache once

# ---- the only trained component ----
for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(X_tr_s, y_tr)
    vf1 = f1_score(y_val, clf.predict(X_val_s), average="macro")
```

### 4.5 Why frozen features rather than fine-tuning

The baseline's difficulties — an EfficientNet-B2 attempt that first underfitted
and then overfitted, and an EfficientNet-B0 whose validation loss reached zero
by epoch 7 — are characteristic of **fine-tuning a high-capacity network on a
small dataset**. With millions of trainable parameters and a few thousand
images, the network memorises rather than generalises.

Freezing the backbone removes the failure mode at its source:

| Property | Full fine-tuning | Frozen + linear probe |
|---|---|---|
| Trainable parameters | ~21,000,000 | ~5,400 (384 × 14) |
| Capacity to memorise | High | Very low |
| Hardware needed | GPU | CPU / laptop |
| Reported accuracy | Optimistic | Reflects true difficulty |

An additional practical benefit: because features are cached, retraining the
classifier takes **seconds**, which made the ablation study in §6 inexpensive.

### 4.6 Evaluation protocol

**Macro-F1 is the primary metric**, not accuracy. Accuracy is dominated by
well-represented classes and can conceal failure on rarer ones; macro-F1 weights
every species equally, which matches the conservation objective. Per-class
precision and recall and a confusion matrix are reported throughout. All
comparisons use an identical split and a fixed random seed (42).

---

## 5. Implementation

### 5.1 Environment

| Component | Specification |
|---|---|
| Hardware | Apple MacBook Air (M1), 8 GB unified memory |
| Acceleration | PyTorch MPS backend |
| Language | Python 3.10 |
| Core libraries | PyTorch, torchvision, scikit-learn, FastAPI |
| Models | DINOv2 ViT-S/14 (21M params), MegaDetector MDV5A |

No GPU, cloud compute, or paid service was used at any stage.

### 5.2 Repository structure

```
Dino/
├── pipeline/
│   ├── species.yaml                 # species roster (config-driven)
│   ├── 01_download_inaturalist.py   # dataset acquisition
│   ├── 02_run_megadetector.py       # detection + cropping
│   ├── 03_train_dino_probe.py       # feature extraction + probe training
│   ├── 04_predict.py                # CLI inference
│   ├── 05_eval_on_dataset.py        # external / field-data evaluation
│   ├── report_metrics.py            # results table generation
│   ├── models/                      # full-image models
│   └── models_crops/                # cropped models  ← best
├── webapp/
│   ├── server.py                    # FastAPI backend
│   └── index.html                   # front-end
└── data/                            # datasets (git-ignored)
```

> **[SCREENSHOT 2] — Training run**
> *Capture:* Terminal during `03_train_dino_probe.py` — the tqdm extraction bar,
> the `C=… val macro-F1=…` sweep lines, and the final test block.
> *Caption:* "Figure 3 — Feature extraction and probe training on the M1."

---

## 6. Results

### 6.1 Headline result

| Metric | Value |
|---|---|
| Model | DINOv2 ViT-S/14 (frozen) + linear probe, on MegaDetector crops |
| Classes | 14 |
| **Test accuracy** | **95.06%** |
| **Test macro-F1** | **0.9507** |
| Regularisation | C = 0.05 |
| Test-set size | 808 images |

### 6.2 Ablation study

Both factors were evaluated under an identical protocol.

| Configuration | Accuracy | Macro-F1 | Δ |
|---|---|---|---|
| EfficientNet-B0 features, full images | 0.8950 | 0.8942 | — |
| DINOv2 features, full images | 0.9341 | 0.9328 | **+0.0386** |
| **DINOv2 features, MegaDetector crops** | **0.9506** | **0.9507** | **+0.0179** |
| | | | **+0.0565 total** |

**Finding 1 — the backbone matters.** Substituting DINOv2 for EfficientNet-B0,
with everything else held constant, improves macro-F1 by 3.9 points. Both are
frozen and both feed the same classifier, so the difference is attributable
solely to representation quality: self-supervised pre-training yields features
that separate visually similar mammals more cleanly than supervised ImageNet
features.

**Finding 2 — detection matters, and matters selectively.** Cropping adds a
further 1.8 points overall, but the aggregate figure understates the effect.

### 6.3 Per-class effect of cropping

| Species | Full-image F1 | Cropped F1 | Δ |
|---|---|---|---|
| Barking deer | 0.884 | 0.946 | **+0.062** |
| Sloth bear | 0.934 | 0.991 | **+0.057** |
| Sambar | 0.870 | 0.914 | **+0.044** |
| Swamp deer | 0.891 | 0.924 | **+0.034** |
| Golden jackal | 0.942 | 0.974 | +0.032 |
| Wild boar | 0.864 | 0.894 | **+0.030** |
| Leopard | 0.974 | 0.991 | +0.017 |
| Rhesus macaque | 0.983 | 0.991 | +0.008 |
| Tiger | 0.975 | 0.975 | 0.000 |
| Gaur | 0.959 | 0.958 | −0.001 |
| Rhino | 0.952 | 0.950 | −0.002 |
| Wild water buffalo | 0.939 | 0.935 | −0.004 |
| Elephant | 0.975 | 0.966 | −0.009 |
| Hog deer | 0.917 | 0.898 | −0.018 |

The improvement is concentrated almost entirely in the **brown ungulates and
mid-sized mammals** — precisely the classes that were weakest. Species that were
already near-ceiling (tiger, rhino, elephant) are unchanged within noise.

**Interpretation.** When the background is removed, the classifier can no longer
rely on habitat cues and is forced to use the animal's own morphology. Species
that are individually distinctive lose nothing; species that were being
separated partly by context are forced onto features that actually generalise.
This is the behaviour required for robustness at new camera locations.

### 6.4 Final per-class performance

| Species | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Leopard | 1.000 | 0.983 | **0.991** | 59 |
| Rhesus macaque | 1.000 | 0.983 | **0.991** | 59 |
| Sloth bear | 1.000 | 0.983 | **0.991** | 59 |
| Tiger | 0.967 | 0.983 | **0.975** | 59 |
| Golden jackal | 1.000 | 0.950 | **0.974** | 60 |
| Elephant | 0.983 | 0.950 | **0.966** | 60 |
| Gaur | 0.966 | 0.950 | **0.958** | 60 |
| Rhino | 0.950 | 0.950 | **0.950** | 60 |
| Barking deer | 0.972 | 0.921 | **0.946** | 38 |
| Wild water buffalo | 0.906 | 0.967 | **0.935** | 60 |
| Swamp deer | 0.932 | 0.917 | **0.924** | 60 |
| Sambar | 0.914 | 0.914 | **0.914** | 58 |
| Hog deer | 0.898 | 0.898 | **0.898** | 59 |
| Wild boar | 0.846 | 0.948 | **0.894** | 58 |
| **Macro average** | **0.952** | **0.950** | **0.951** | **809** |

Every species exceeds **0.89 F1**, and three exceed 0.99. Three species achieve
perfect precision (1.000): when the system reports a leopard, macaque, or sloth
bear, it has never been wrong on this test set.

> **[FIGURE 4] — Confusion matrix (best model)**
> *File:* `pipeline/models_crops/confusion_dinov2_vits14.png`
> *Caption:* "Figure 4 — Confusion matrix, DINOv2 + MegaDetector crops
> (0.951 macro-F1). Residual confusion is concentrated among morphologically
> similar deer species."

> **[FIGURE 5] — Baseline confusion matrix (for comparison)**
> *File:* `pipeline/models/confusion_effnet_b0.png`
> *Caption:* "Figure 5 — EfficientNet-B0 baseline (0.894 macro-F1)."

### 6.5 Error analysis

Residual errors are **ecologically coherent**: they occur between species that
genuinely resemble one another — sambar, hog deer, swamp deer, barking deer and
wild boar, all brown-bodied ungulates of overlapping size, frequently confused
by human observers in poor conditions. Errors do **not** occur between
categories a competent observer would never confuse.

This pattern is itself evidence of a well-behaved model: a system exploiting
spurious correlations would fail unpredictably, not along lines of genuine
morphological similarity.

### 6.6 Comparison with the original baseline

| | Original baseline | This work |
|---|---|---|
| Species | 3 | 14 |
| Backbone | EfficientNet-B0, fully fine-tuned | DINOv2 ViT-S/14, frozen |
| Detection stage | None | MegaDetector |
| Duplicate control | None | Deduplicated by photo ID |
| Primary metric | Accuracy | Macro-F1 |
| Reported score | 98.4% accuracy | 95.1% accuracy / 0.951 macro-F1 |

The reported figure decreases while the system improves substantially. The
baseline's 98.4% was obtained on three visually unmistakable species with
possible duplicate leakage; the present figure covers **more than four times as
many species**, on deduplicated data, under a stricter metric. **The lower
number is the more trustworthy one** — and this distinction is a central lesson
of the project.

---

## 7. Deployed application

### 7.1 Consolidation of earlier prototypes

Development produced two Streamlit prototypes: an original whole-image
classifier, and a later one adding the detection stage. These were **merged into
a single application**, since the difference between them was a configuration
option rather than a distinct product. Streamlit was replaced with a **FastAPI
backend and a custom front-end**, giving full control over presentation and a
JSON API suitable for future integration with NGO tooling.

A subtle but important correctness issue motivated the consolidation: the best
model is trained on *crops*, so it must receive *crops* at inference. Serving it
whole images would introduce a train/inference mismatch and silently degrade
accuracy. The unified application guarantees the deployed path matches training.

### 7.2 Interface

The application exposes the full pipeline: upload → detection with bounding-box
overlay → cropped classifier input → ranked predictions with confidence.

> **[SCREENSHOT 3] — Application, idle state**
> *Capture:* `http://127.0.0.1:8000` before upload — header, pipeline stepper,
> drop zone, settings panel, species list.
> *Caption:* "Figure 6 — Application interface."

> **[SCREENSHOT 4] — Successful identification** ★ *most important*
> *Capture:* A confident result. Show the bounding box on the left, the crop on
> the right, and the prediction with confidence bars.
> *Suggested subject:* tiger, rhino, or leopard.
> *Caption:* "Figure 7 — End-to-end identification: detection, cropping, and
> classification."

> **[SCREENSHOT 5] — Blank-frame rejection**
> *Capture:* Upload a landscape/empty photo. Shows "No animal detected."
> *Caption:* "Figure 8 — Automatic rejection of empty frames, which constitute
> 70–90% of real camera-trap triggers."

> **[SCREENSHOT 6] — Uncertainty handling**
> *Capture:* Raise the confidence gate to ~0.90, then upload a difficult image
> to trigger "Uncertain — flagged for human review."
> *Caption:* "Figure 9 — Confidence-gated referral to human review."

> **[SCREENSHOT 7] — Difficult case** *(optional but persuasive)*
> *Capture:* A genuinely hard image — partially occluded, distant, or poorly lit
> — correctly identified. See §8 for sources.
> *Caption:* "Figure 10 — Performance on a challenging, unseen image."

**Key code — inference endpoint** (`webapp/server.py`):

```python
@app.post("/api/predict")
async def predict(file: UploadFile = File(...), use_detector: str = Form("true"),
                  det_conf: float = Form(0.2), cls_gate: float = Form(0.55)):
    img  = Image.open(io.BytesIO(await file.read())).convert("RGB")
    bbox, dconf = detect(img, det_conf) if want_det else (None, 0.0)

    if want_det and bbox is None:                    # blank frame is a RESULT,
        return {"status": "empty", ...}              # not an error

    target = crop(img, bbox) if bbox is not None else img
    with torch.no_grad():
        feat = STATE["backbone"](preprocess(target).to(STATE["device"]))

    probs = b["clf"].predict_proba(b["scaler"].transform(feat))[0]
    confident = topk[0]["prob"] >= cls_gate
    return {"status": "ok" if confident else "uncertain", ...}
```

### 7.3 Design decisions for field use

- **Blank frames are reported as a result, not an error** — this is the feature
  of greatest practical value to field teams.
- **The system declines to guess.** Below the confidence gate it returns
  *uncertain* and refers the image to human review, rather than recording a
  false species record. Erroneous records are more damaging to an ecological
  dataset than missing ones.
- **Thresholds are adjustable at run time**, allowing operators to trade recall
  against review workload.

---

## 8. Validation protocol for demonstration

To avoid evaluating on data resembling the training set, demonstration images
should be drawn from sources **outside iNaturalist**, ideally genuine
camera-trap imagery. Recommended sources are listed in Appendix B.

> **[SCREENSHOT 8] — Test image and result, side by side** *(optional)*
> *Capture:* The source image alongside the system's output.
> *Caption:* "Figure 11 — Identification of a previously unseen camera-trap
> image."

---

## 9. Limitations and future work

### 9.1 Limitations

1. **Domain gap.** Training used human-captured photographs, not camera-trap
   frames. Field accuracy will be lower than 0.951 until field data is
   incorporated. This is the principal limitation.
2. **Daytime only.** Nocturnal infrared imagery — roughly half of real captures
   — is not yet handled.
3. **Random rather than location-disjoint splits.** Without site metadata,
   generalisation across camera locations cannot yet be measured.
4. **Restricted roster.** 14 of 35+ species; rare species (pangolin, fishing
   cat) are absent.
5. **Single detection per frame.** Only the highest-confidence animal is
   classified; multi-animal frames are not fully handled.

### 9.2 Future work

**Immediate — field data.** Incorporate the Balipara Foundation archive, add
*empty*/*human*/*vehicle* classes, and adopt **location-disjoint evaluation**
(training on one set of camera sites, testing on unseen ones) as the honest
measure of deployment readiness. `05_eval_on_dataset.py` is already written for
this purpose and reports the domain gap directly.

**Short term — nocturnal extension.** Add the Phase-2 species with infrared
handling: grayscale augmentation, IR-specific training data, and possibly a
separate day/night routing head.

**Medium term — model scaling.** With GPU access, progress from linear probing
to **LoRA or partial fine-tuning** of DINOv2, and evaluate larger backbones
(ViT-B/14, ViT-L/14) and DINOv3.

**Longer term — deployment.** A **taxonomic hierarchical head** (order → family →
genus → species) would allow graceful degradation, and an **active-learning
loop** would route uncertain images to human annotators and periodically
retrain, improving the model continuously in service.

---

## 10. Conclusion

This project developed an automated mammal recognition system for camera traps
in Kaziranga National Park, advancing from a three-species prototype to a
14-species classifier achieving **0.951 macro-F1** on held-out data.

The methodological contribution is the demonstration, through controlled
ablation, that two architectural decisions account for the improvement: a
**frozen self-supervised DINOv2 backbone** (+3.9 macro-F1 over EfficientNet-B0)
and a **detection-and-crop stage** (+1.8 further, concentrated on the most
confusable species). Freezing the backbone also resolved the overfitting that
undermined the original approach, and reduced the trainable parameter count from
roughly 21 million to about 5,400 — allowing the entire system to be developed
on a consumer laptop.

Perhaps the most important outcome is methodological rather than numerical. The
reported accuracy **fell** from 98.4% to 95.1% while the system became
substantially more capable, because the evaluation became honest: more species,
deduplicated data, and a metric that does not conceal failure on rare classes.
A trustworthy 95% across 14 species is of considerably greater scientific and
practical value than an unverifiable 98% across three.

The system is deployed behind a working web application and is architected so
that field imagery from the Balipara Foundation can be incorporated without
structural change.

---

## References

1. Oquab, M. et al. (2023). *DINOv2: Learning Robust Visual Features without
   Supervision.* arXiv:2304.07193. https://github.com/facebookresearch/dinov2
2. Beery, S., Van Horn, G., Perona, P. (2018). *Recognition in Terra Incognita.*
   ECCV 2018.
3. Microsoft AI for Good Lab. *MegaDetector.*
   https://github.com/microsoft/megadetector
4. Gadot, T. et al. (2024). *To crop or not to crop: comparing whole-image and
   cropped classification on camera traps.* IET Computer Vision.
5. Norouzzadeh, M. S. et al. (2018). *Automatically identifying, counting, and
   describing wild animals in camera-trap images with deep learning.* PNAS.
6. iNaturalist. *API Reference.* https://api.inaturalist.org/v1/docs/
7. LILA BC. *Labeled Information Library of Alexandria: Biology and
   Conservation.* https://lila.science/datasets
8. Beery, S. et al. (2019). *The iWildCam 2018 Challenge Dataset.*
   arXiv:1904.05986.
9. Balipara Foundation. https://baliparafoundation.com/
10. *List of mammals of Kaziranga National Park.* Wikipedia.

---

## Appendix A — Reproduction

```bash
# environment
cd pipeline
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. dataset
python 01_download_inaturalist.py --config species.yaml \
    --out ../data/inat_raw --per-class 400 --phase day

# 2. detection + cropping
pip install megadetector
python 02_run_megadetector.py --in ../data/inat_raw --out ../data/crops

# 3. training (best configuration)
python 03_train_dino_probe.py --data ../data/crops \
    --backbone dinov2_vits14 --out models_crops

# 3b. ablation baselines
python 03_train_dino_probe.py --data ../data/inat_raw --backbone dinov2_vits14
python 03_train_dino_probe.py --data ../data/inat_raw --backbone effnet_b0

# 4. results tables
python report_metrics.py --models-dir models_crops --out models_crops/RESULTS.md

# 5. application
cd ../webapp
pip install fastapi "uvicorn[standard]" python-multipart
python server.py            # http://127.0.0.1:8000
```

Fixed seed (42) and identical splits are used throughout, so all reported
figures are reproducible.

---

## Appendix B — Sources for demonstration images

See `TEST_IMAGES.md` for a curated list of sources outside the training
distribution, with guidance on selecting genuinely challenging cases.
