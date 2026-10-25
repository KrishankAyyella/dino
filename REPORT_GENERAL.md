# Automated Species Identification for Camera-Trap Imagery

### A machine-learning system for 14 mammals of the Kaziranga landscape

> Blocks marked **`[SCREENSHOT n]`** / **`[FIGURE n]`** mark where images go and
> what to insert. Delete these boxes before sharing.

---

## 1. Summary

Camera-trap programmes are constrained less by data collection than by review
effort. This system takes a frame, determines whether an animal is present, and
identifies the species — covering **14 diurnal mammals** of the Kaziranga
landscape at **95.1% accuracy (0.951 macro-F1)** on held-out imagery, running on
a standard laptop with no GPU or cloud service.

This report explains the machine-learning design, the results, and what the
system cannot yet do.

---

## 2. Architecture: detection, then classification

The pipeline is deliberately split in two rather than passing whole frames to a
single classifier.

```
 frame ──► [1] MegaDetector ──► no animal ──► rejected as blank
                │ bounding box
                ▼  crop to animal
           [2] DINOv2 (frozen) ──► 384-dim feature vector
                ▼
           linear classifier ──► below threshold ──► flagged for review
                ▼  species + confidence
```

**Stage 1** uses **MegaDetector** (Microsoft AI for Good Lab), an open
pre-trained detector for camera-trap imagery requiring no training on our part.
It rejects blank frames, and — less obviously but more importantly — crops to
the animal.

> **Why cropping matters: the *Terra Incognita* problem**
>
> Classifiers trained on whole frames frequently learn the **background** rather
> than the animal. If rhino images are predominantly wet grassland, the network
> can score well by recognising wet grassland — a shortcut invisible during
> testing that collapses at new camera stations. This is the central finding of
> Beery et al. (2018) and a main reason camera-trap models fail to transfer
> between sites.
>
> Cropping removes the background from the classifier's input, forcing it onto
> morphology. Section 4.2 shows this effect measured in our own results.

```python
res = detector.generate_detections_one_image(img, path, detection_threshold=0.2)
animals = [d for d in res["detections"]
           if d["category"] == "1" and d["conf"] >= 0.2]      # 1 = animal
if not animals:
    continue                                   # blank frame — excluded
best = max(animals, key=lambda d: d["conf"])
crop = crop_box(img, best["bbox"])             # crop with 6% margin
```

---

## 3. The classifier: a frozen foundation model

This is the design decision most requiring explanation, as it departs from the
conventional approach.

**Why not fine-tuning.** The standard method takes a network pre-trained on
ImageNet and continues training all its parameters on new labelled data. An
earlier version of this project did exactly that with EfficientNet, with
unstable results: the model first underfitted, then overfitted, validation loss
reaching effectively zero within seven cycles. That is the expected outcome when
a network with ~21 million adjustable parameters meets a few thousand images —
ample capacity to **memorise** rather than generalise, making reported accuracy
high and meaningless.

**Self-supervised foundation models.** The alternative uses **DINOv2** (Meta AI,
2023), trained on 142 million images with **no labels at all**. Rather than
learning "this is a deer," it learned to produce consistent internal
descriptions of images — that two crops of the same object should describe
similarly. The resulting representation is general-purpose, transfers to tasks
it was never trained for, and performs particularly well on **fine-grained
discrimination**: separating subtly different categories, which is precisely the
sambar / hog deer / swamp deer problem. In practice it converts an image into a
**384-dimensional feature vector**; similar-looking animals produce nearby
vectors.

**Linear probing.** Rather than fine-tune DINOv2, we **freeze** it — its
parameters are never updated. Each image passes through once, and the resulting
vector is cached. A **multinomial logistic regression** is then trained to map
those vectors to 14 species labels.

| | Fine-tuning | Frozen backbone + linear probe |
|---|---|---|
| Trainable parameters | ~21,000,000 | ~5,400 (384 × 14) |
| Capacity to memorise | high | very low |
| Hardware | GPU required | laptop CPU sufficient |
| Retraining | hours | seconds (features cached) |

A regularised linear model with ~5,400 parameters has almost no ability to
memorise 5,000 images. **Overfitting is removed structurally rather than
patched**, so the reported score reflects genuine task difficulty.

```python
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)          # frozen — nothing here is updated

features = model(images)             # one pass -> 384-dim vector, cached

clf = LogisticRegression(C=0.05, class_weight="balanced")   # only trained part
clf.fit(features_train, labels_train)
```

`class_weight="balanced"` prevents under-represented species being sacrificed
for overall accuracy.

**Training data.** Field imagery was not yet available, so training used
**iNaturalist research-grade observations** — records where multiple independent
identifiers agreed on the species — giving verified labels that general web
scraping does not. 5,459 images across 14 species (400 each; barking deer 259),
5,387 after cropping, split 70/15/15, deduplicated by persistent photo ID to
prevent the same image appearing in both training and test sets.

> **The domain gap — principal caveat.** iNaturalist images are human-composed:
> centred, in focus, well lit. Camera-trap frames are frequently nocturnal,
> motion-blurred, oblique and partially occluded. This mismatch between training
> and deployment distributions means **field accuracy will be lower than
> reported below**. Cropping was included specifically to narrow it, but the
> honest position is that the system has not yet been tested on true camera-trap
> imagery.

> **[SCREENSHOT 1] — Dataset composition**
> *Capture:* terminal output of per-class image counts, or the folder listing.
> *Caption:* "Figure 1 — Class distribution across 14 species."

---

## 4. Results

| Metric | Value |
|---|---|
| Configuration | DINOv2 ViT-S/14 (frozen) + linear probe, detector crops |
| Test accuracy | **95.06%** |
| **Test macro-F1** | **0.9507** |
| Test set | ~810 images, 14 species |

> **Reading macro-F1.** Accuracy is a poor primary metric under class imbalance:
> a system always predicting the commonest species could score well while never
> identifying a rare one. **Macro-F1** computes F1 per species, then averages
> with **equal weight** — a rare species counts as much as a common one, which
> is the appropriate framing for conservation. Here accuracy and macro-F1 are
> effectively identical (0.951 vs 0.951), indicating uniform performance across
> all 14 species.

**Per-species F1**, best to worst: leopard, rhesus macaque, sloth bear (0.991
each) · tiger 0.975 · golden jackal 0.974 · elephant 0.966 · gaur 0.958 ·
rhinoceros 0.950 · barking deer 0.946 · wild water buffalo 0.935 · swamp deer
0.924 · sambar 0.914 · hog deer 0.898 · wild boar 0.894. Macro average
**precision 0.952, recall 0.950**. Leopard, macaque and sloth bear achieve
perfect precision — never falsely reported.

> **[FIGURE 2] — Confusion matrix**
> *File:* `pipeline/models_crops/confusion_dinov2_vits14.png`
> *Caption:* "Figure 2 — Rows are true species, columns predictions; the
> diagonal represents correct identifications."

### 4.1 Ablation: testing both design decisions

Built three ways under identical split, seed and protocol.

| Configuration | Accuracy | Macro-F1 | Δ |
|---|---|---|---|
| EfficientNet-B0 features, whole frames | 0.8950 | 0.8942 | — |
| DINOv2 features, whole frames | 0.9341 | 0.9328 | **+0.039** |
| **DINOv2 features, detector crops** | **0.9506** | **0.9507** | **+0.018** |

**The representation matters (+0.039).** Both backbones are frozen and feed the
same classifier, so the gain is attributable solely to feature quality:
self-supervised features separate these species substantially better than
supervised ImageNet features.

**Cropping matters, selectively (+0.018).** The aggregate is modest; its
distribution is the informative part.

| Species | Whole frame | Cropped | Δ |
|---|---|---|---|
| Barking deer | 0.884 | 0.946 | **+0.062** |
| Sloth bear | 0.934 | 0.991 | **+0.057** |
| Sambar | 0.870 | 0.914 | **+0.044** |
| Wild boar | 0.864 | 0.894 | **+0.030** |
| Tiger / rhino / elephant | ~0.97 | ~0.97 | ≈ 0.000 |

Gains concentrate almost entirely in the brown-bodied ungulates — the weakest
classes — while species already near ceiling are unchanged. **Interpretation:**
morphologically distinctive species lose nothing when background is removed
because they were not relying on it; species previously separated partly by
habitat context are forced onto morphology, and improve. This is direct evidence
that cropping mitigates the background shortcut, and it is the property required
for generalisation to unseen stations.

### 4.2 Error structure

Residual confusion is concentrated among **sambar, hog deer, swamp deer, barking
deer and wild boar** — brown, medium-bodied ungulates of overlapping build,
routinely confused by experienced observers at distance or in poor light. This
matters diagnostically: a model exploiting spurious correlations fails
unpredictably, whereas this one fails along axes of genuine morphological
similarity, indicating it has learned animal features rather than artefacts.

---

## 5. The application

The pipeline is deployed behind a web interface exposing each stage: detection
with bounding-box overlay, the cropped classifier input, and ranked predictions
with confidence. Thresholds are adjustable at runtime.

> **[SCREENSHOT 2] — Successful identification** ★ *key figure*
> *Capture:* bounding box, crop, and species prediction with confidence bars.
> *Caption:* "Figure 3 — End-to-end identification: detection, crop,
> classification."

> **[SCREENSHOT 3] — Blank-frame rejection**
> *Capture:* upload a frame containing no animal.
> *Caption:* "Figure 4 — Automatic rejection of an empty frame."

> **[SCREENSHOT 4] — Confidence gating**
> *Capture:* raise the gate to ~0.90, upload a difficult frame to trigger
> "Uncertain — flagged for review."
> *Caption:* "Figure 5 — Low-confidence detections referred to human review."

Two decisions were made specifically for field use. **Blank frames are a
first-class output**, not an error — reporting absence is among the system's
most valuable functions. And **the system may abstain**: below an adjustable
confidence threshold it returns *uncertain* rather than committing to a species.

That second decision is deliberate. In ecological datasets a **false record is
more damaging than a missing one** — an absent record is a gap, whereas an
erroneous species record propagates into occupancy estimates, distribution maps
and downstream analyses. Calibrated abstention is more useful than uniform
confidence.

```python
confident = top_prediction["prob"] >= confidence_gate
return {"status": "ok" if confident else "uncertain", ...}
```

---

## 6. Limitations and next steps

**Limitations.** Not yet validated on camera-trap imagery — field accuracy will
be lower than 95.1% by an unmeasured margin, the principal limitation. Daytime
only; nocturnal infrared (roughly half of typical captures) is unsupported.
Splits are random rather than **site-disjoint**, so cross-location
generalisation is unquantified. Covers 14 of 35+ species, omitting rare taxa
such as pangolin and fishing cat. Classifies one animal per frame; no individual
recognition.

**Next steps.** Incorporating **genuine field imagery** is the highest-value
action available — even unlabelled frames help — enabling honest evaluation and
retraining on the deployment distribution; the evaluation script is already
written and reports the domain gap directly. **Site-disjoint evaluation**
(training on one set of stations, testing on entirely different ones) is the
rigorous generalisation test and the only figure that reliably predicts field
performance. Thereafter: infrared handling and nocturnal species, roughly
doubling coverage; scaling from linear probing to LoRA or partial fine-tuning
given GPU access; and an **active-learning loop** routing uncertain frames to
reviewers and periodically retraining.

---

## 7. Conclusion

The system identifies 14 Kaziranga mammals at **0.951 macro-F1**, rejects blank
frames, and abstains rather than guessing when uncertain — on consumer hardware.
Two design decisions were tested and shown to contribute: a frozen
self-supervised backbone (+0.039) and a detection-and-crop stage (+0.018,
concentrated on the most confusable species). Freezing additionally eliminated
the overfitting that undermined earlier attempts, reducing trainable parameters
from ~21 million to ~5,400.

An earlier three-species version reported 98.4% accuracy. This system reports a
**lower** figure while being substantially more capable — four times as many
species, deduplicated data, and a metric that does not conceal failure on
uncommon classes. **The lower number is the more trustworthy one.**

It has not yet encountered a genuine Kaziranga camera-trap frame, and will find
such frames harder. It is built so they can be incorporated without
architectural change — at which point it becomes an operational tool rather than
a demonstration.

---

**Tools:** MegaDetector MDV5A (detection) · DINOv2 ViT-S/14 (frozen features) ·
scikit-learn (linear probe) · PyTorch (Apple MPS) · iNaturalist API (training
imagery) · LILA BC (future validation data).

**References:** Oquab et al. (2023), *DINOv2: Learning Robust Visual Features
without Supervision* · Beery, Van Horn & Perona (2018), *Recognition in Terra
Incognita*, ECCV · github.com/microsoft/megadetector · lila.science/datasets
