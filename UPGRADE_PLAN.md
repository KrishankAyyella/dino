# Dino → Kaziranga Mammal Recognition System — Upgrade Plan

*Camera-trap image classification for Kaziranga National Park & surrounds, in partnership with the Balipara Foundation. Prepared July 2026.*

---

## 0. TL;DR — Where are we, and how complete is this?

**Current state:** a working 3-class classifier (tiger, rhino, elephant) built on **EfficientNet-B0**, trained on ~1,224 web-scraped images, reporting **98.4% test accuracy**.

**Honest verdict: this is a solid *baseline / proof-of-concept*, roughly 10–15% of the way to a deployable Kaziranga system.** The 98% is misleading — not because you did anything wrong, but because the task as currently framed is *trivially easy* (three animals that look nothing like each other, on clean internet photos). The engineering habits you've built — clean train/val/test splits, class weighting, early stopping, confusion matrices, metric logging, a web app — are genuinely good and **fully reusable**. What's missing is not "a bigger model." It's three architectural things the real problem demands: **(1) a detection stage, (2) real camera-trap data, and (3) many more species handled robustly.**

**The single most important idea in this document:** modern camera-trap AI is **two stages — detect, then classify** — and you're currently only doing the second half on data that doesn't look like camera traps. Fixing that is a bigger leap than any model swap.

Also worth naming up front: the project is called **"Dino," but it currently runs EfficientNet-B0, not DINOv2.** The `dinov2/` folder is Meta's cloned repo (unused by the live model) and `Archive/` holds abandoned DINO experiments. Part of this plan is making the name true.

---

## 1. Honest audit of the current system

| Aspect | Current state | Problem for a real system |
|---|---|---|
| **Task** | 3 classes: tiger, rhino, elephant | Real park has ~35+ mammals; these 3 are the *easiest possible* trio (impossible to confuse) |
| **Data** | ~1,224 web-scraped images (icrawler) | Web photos ≠ camera-trap images. Fatal **domain gap** (see §3) |
| **Model** | EfficientNet-B0, full fine-tune, AdamW, cosine LR, class-weighted CE | Fine as a baseline; not the bottleneck |
| **Pipeline** | Whole-frame classification | No detection → can't handle empty frames, multiple/partial/tiny animals |
| **Empty frames** | No "blank" class | Real traps are **70–90% empty** (false triggers from wind, heat). System has no way to say "nothing here" |
| **Night images** | Not handled | ~half of captures are **grayscale infrared (IR)** at night — different look entirely |
| **Splits** | Random split | Likely **leakage** from near-duplicate scraped images; and random ≠ location-aware (see §5) |
| **"Unknown"** | None — always forces one of 3 labels | A leopard walks by → forced to be tiger/rhino/elephant |
| **Metric** | Accuracy | Accuracy **lies** under class imbalance; need macro-F1, per-class recall |
| **Result** | Val hits 100% at epoch 7, loss ≈ 0 | A red flag that the task is too easy / data too clean, not a triumph |

**What's already good and should be kept:** the split→train→evaluate scaffolding, class-weight computation, early stopping, metric CSV logging, curve/confusion-matrix plotting, and the web app (`app_web.py`) — that becomes your human review UI later.

**Two code-level bugs to note for the M1:** `requirements-mac.txt` points at CUDA wheels (`cu117`, `pypi.nvidia.com`) that won't work on Apple Silicon, and `train_effnet.py` hardcodes `torch.cuda.amp`. On the M1 you want the **`mps`** device. Minor, but they'll bite you.

---

## 2. Target species — the Kaziranga mammal roster

Kaziranga holds **35+ mammal species** (15 IUCN-threatened). Not all are camera-trap-detectable (bats, the Ganges river dolphin, and mostly-arboreal primates rarely show on ground-level traps). Here's the practical roster, tiered by **detectability + how much training data you can realistically get.**

**Tier 1 — Flagship & common large mammals (start here, ~10–12 classes).** Easy to detect, plenty of data, high conservation value:
Indian one-horned rhino · Asian elephant · Bengal tiger · Indian leopard · wild water buffalo · gaur · sambar · swamp deer (barasingha) · hog deer · wild boar · Indian muntjac (barking deer) · sloth bear.

**Tier 2 — Meso-mammals (expand to ~20–28 classes).** Smaller, nocturnal, harder, less data, but bread-and-butter for camera traps:
fishing cat · jungle cat · leopard cat · golden jackal · Bengal fox · large Indian civet · small Indian civet · small Indian mongoose · Indian gray mongoose · hog badger · Chinese ferret badger · Indian porcupine · smooth-coated/Eurasian otter · binturong · Asiatic black bear · Indian/Chinese pangolin (rare) · Indian hare / hispid hare.

**Tier 3 — Hard / rarely on ground traps (aspirational).** Mostly arboreal or aquatic — better with specialized placements: capped langur · rhesus macaque · Assamese macaque · western hoolock gibbon · Bengal slow loris · flying squirrel. (Exclude for now: bats, Ganges dolphin.)

**Non-animal classes you MUST add (this is what makes it real):**
**empty/blank** · **human** · **vehicle** · **livestock/domestic** (cattle, dog). MegaDetector gives you person/vehicle/animal for free (§4).

> **Recommended scope path:** launch with **~12–15 well-sampled classes + empty/human/vehicle**, then grow into Tier 2 as data accumulates. Chasing all 35 at once with thin data per class is how you get the long-tail failure in §5.

---

## 3. The core insight: why 98% won't survive contact with real data

Everything that makes real camera-trap classification hard is absent from your current setup:

- **Empty frames dominate** (70–90%). If the model never learned "nothing here," it hallucinates animals on every windblown-grass trigger.
- **Night IR images** are grayscale, low-contrast, noisy, with a bright animal against a black background — a different visual world from daytime web photos.
- **Motion blur, partial animals, extreme scale** — a rhino's ear filling the frame, or a mongoose 20 m away as 15 pixels.
- **"Terra Incognita" (Beery et al., 2018):** models trained on some camera locations **collapse at new locations** because they secretly memorize *backgrounds*, not animals. Random splits hide this; deployment exposes it. This is *the* classic camera-trap ML failure and directly relevant to expanding across Kaziranga's zones.
- **Long-tailed species distribution:** you'll get thousands of deer and rhino, and a handful of pangolin and fishing cat — exactly the rare, high-value species ecologists care most about.

Your web images have none of these properties, so a model trained on them **looks brilliant in testing and falls apart in the field.** Closing this gap is upgrade #1.

---

## 4. The modern camera-trap stack (what "advanced" actually means)

The field has standardized on a **two-stage pipeline.** Adopt it — don't rebuild it from scratch.

### Stage 1 — Detector: **MegaDetector v6** (Microsoft AI for Good)
An off-the-shelf, no-training-required model that finds **animal / person / vehicle** in any camera-trap image and draws boxes. It:
- **Filters empty frames** (solves the 70–90% blank problem instantly).
- **Crops the animal** so the classifier sees the animal, not the background → directly attacks the Terra Incognita problem.
- Handles multiple animals, partial animals, and scale.
- v6 compact variants match the old v5 at ~2% of the parameters and run on modest hardware (your M1 is fine for inference).

**This is your highest-leverage single change.** Classifying MegaDetector crops instead of whole frames is the difference between a toy and a real system.

### Stage 2 — Classifier (on the crops). Three complementary options:

- **SpeciesNet (Google, 2025)** — a ~2,000-species global classifier *designed* to consume MegaDetector output, with geographic filtering (restrict to Indian/Assamese species). Run it **zero-shot on your existing images this week** for an instant multi-species baseline. Recent work found that **fine-tuning SpeciesNet beats training a local model from scratch** — so it's also your best fine-tuning starting point.
- **DINOv2 / DINOv3 ViT backbone + a fine-tuned head** — *this is the "Dino" your project was named for.* Self-supervised ViT features are excellent for **few-shot and long-tail** work via frozen-feature linear-probe or LoRA fine-tuning. DINOv3 (2025) is available with ViT-S→7B and ConvNeXt variants; start small. This is where your **masters research novelty** naturally lives.
- **BioCLIP** — a biology foundation model trained on 450K+ species with a **taxonomy-aware** representation. Great for zero-shot on rare species and for **hierarchical labels** (order → family → genus → species), which degrade gracefully when the model is unsure.

### Stage 3 — Human-in-the-loop review + active learning
Tools ecologists actually use: **Timelapse**, **Wildlife Insights** (cloud, AI-assisted), **AddaxAI/EcoAssist** (wraps MegaDetector + classifiers in a GUI). Your existing web app evolves into this review layer.

> **Recommended architecture:** **MegaDetector v6 → (SpeciesNet zero-shot now) → fine-tuned DINOv2/v3 classifier on Kaziranga crops → confidence-gated human review.** Deployable immediately, with a clear research runway for your masters on the DINOv2 stage.

---

## 5. Data strategy (the real bottleneck — not the model)

**#1 priority: get real camera-trap images from Balipara / Kaziranga.** Balipara already runs motion-activated trap grids (e.g., Jorhat floodplain forests). Ask for their archives — **even unlabeled images are valuable** (self-supervised pretraining, pseudo-labeling). Web scraping cannot substitute for this; the domain gap is fatal.

**Supplement with public real-trap data — [LILA BC](https://lila.science):** iWildCam, the Snapshot series (Serengeti/Safari), ENA24, Channel Islands, etc. Even where species differ, these teach the model **"camera-trap-ness"**: night IR, blur, scale, empty frames. Use for pretraining and robustness.

**Fix the splits — this is critical:** split **by camera location and by time**, never randomly. Train on some sites, validate/test on *held-out sites* (and held-out seasons). This is the only honest measure of whether the model generalizes across the park rather than memorizing backgrounds.

**Handle the long tail deliberately:**
- Class-balanced or square-root sampling; two-branch (instance + balanced) training ("bag of tricks" for long-tail camera traps).
- Focal loss and/or logit adjustment; oversample + heavily augment rare species.
- Keep rare species in even at low support — they're the point.

**Handle night/IR explicitly:** include real IR grayscale in training; add random-grayscale augmentation so the model isn't colour-dependent; consider NIR colourization only if it measurably helps.

**Labeling workflow:** MegaDetector pre-filters blanks → humans label the rest fast in Timelapse/Wildlife Insights/AddaxAI → labeled set grows → periodic retrain. This is a **flywheel**, not a one-shot dataset.

---

## 6. Training methodology (fixing your EfficientNet-B2 over/underfitting pain)

Your B2 experience — *underfit, then overfit, never worked* — was a **recipe problem, not a model problem.** The fixes:

- **Staged transfer learning:** (1) freeze backbone, train only the head to convergence; (2) unfreeze with **discriminative / layer-wise learning rates** (tiny LR for early layers) and a short warmup; (3) cosine decay. This alone prevents most of the instability you hit.
- **Stronger regularization for the overfitting half:** RandAugment/TrivialAugment, **mixup + cutmix**, label smoothing, dropout, weight decay, and — most importantly — **more real data**. Small clean datasets overfit no matter the model.
- **Right-sized model for the data you have:** with limited data, a **frozen DINOv2 backbone + linear probe** is *far* harder to overfit than a fully fine-tuned CNN, and runs comfortably on Colab/Kaggle (even feature-extraction on the M1). Scale to LoRA, then full fine-tune, as data and compute grow.
- **Open-set / "unknown" handling:** temperature-scale the logits, set a **confidence threshold**, and route low-confidence or out-of-distribution crops to human review instead of forcing a label. Non-negotiable for deployment.
- **Hierarchical head (taxonomy):** predict order→family→genus→species. When unsure of species, the model can still be right at genus/family — graceful degradation, and a clean masters-thesis angle.

**Progressive model ladder mapped to your compute:**
1. **M1 (now):** MegaDetector inference + extract DINOv2 features → **kNN / linear probe**. No heavy training; strong baseline; nearly impossible to overfit.
2. **Colab/Kaggle GPU:** **LoRA / partial fine-tune** DINOv2 ViT-B on MegaDetector crops; checkpoint around session limits.
3. **Uni/cloud GPU (later):** full fine-tune, larger backbone, hierarchical head, long-tail methods, cross-location evaluation.

---

## 7. Evaluation (do it right, for both deployment and the thesis)

- Report **per-class precision/recall/F1 and macro-F1**, not just accuracy (accuracy is dominated by common species).
- **Confusion matrix** to see real error structure (e.g., civet vs. mongoose, the two macaques).
- **Spatial generalization test:** evaluate on **held-out camera locations/seasons** — the number that actually predicts field performance.
- **Ecologist-facing metrics:** empty-frame filter rate, % human-review workload reduced, cost per verified detection.
- **Calibration** (reliability diagram) so confidence thresholds mean something.
- **Baselines to beat:** SpeciesNet zero-shot, and your current EfficientNet-B0. Show the lift.

---

## 8. Deployment & MLOps

- **Inference pipeline:** SD-card/folder ingest → MegaDetector → classifier → CSV / Wildlife Insights export + review UI (your web app, hardened). Batchable, runs on the M1 for inference.
- **Reproducibility:** experiment tracking (**Weights & Biases** or MLflow), dataset versioning (**DVC**), config management (**Hydra/OmegaConf** — you already depend on omegaconf), a model registry.
- **Active-learning loop:** deploy → uncertain images to humans → relabel → retrain on a schedule. This is *how the system becomes robust over time*, and it's the story that impresses both the NGO and a thesis committee.
- **Stretch — edge/real-time:** on-camera or field-station inference and **conflict alerts** (tiger/elephant near villages) — a direct fit with Balipara's human–wildlife-conflict work.

---

## 9. Phased roadmap (mapped to your compute growth)

**Phase 0 — Reframe & adopt the stack (now, M1 + Kaggle/Colab).**
Install and run **MegaDetector v6** on your 1,224 images — *watch the crops vs. whole-frame difference.* Run **SpeciesNet zero-shot** for an instant multi-species baseline. Restructure the repo; set up W&B; make DINOv2 the actual backbone. Add empty/human/vehicle via MegaDetector. Switch training to `mps`.

**Phase 1 — Real data + real baseline (Colab/Kaggle GPU).**
Get Balipara trap images + LILA supplements. Build a **12–15-class DINOv2 linear-probe classifier on MegaDetector crops**. **Location-disjoint splits.** Proper macro-F1 evaluation. This already decisively beats the current toy.

**Phase 2 — Breadth + robustness (Colab Pro / early uni GPU).**
Expand toward ~20–28 classes. **LoRA/partial fine-tune** DINOv2/v3. Long-tail methods, night/IR robustness, **open-set "unknown" routing**, calibration.

**Phase 3 — Deployable + thesis-grade (uni/cloud GPU).**
Full fine-tune, **hierarchical taxonomic head**, cross-location generalization study, active-learning loop, hardened deployment pipeline + review app. This is the masters-paper-worthy version.

**Phase 4 — Stretch.**
Edge deployment, real-time conflict alerts, multi-region expansion beyond Kaziranga.

---

## 10. Do this week (concrete first steps)

1. `pip install megadetector` → run it on `data/raw/assam_animals/` → look at the crops. This one action makes the whole plan click.
2. Install & run **SpeciesNet** zero-shot (geo-filtered to India) → instant multi-species baseline to measure against.
3. Email Balipara: request **real camera-trap images** (labeled or not) and any species/location metadata.
4. Fix the M1 setup: `mps` device in `train_effnet.py`; drop the CUDA wheels from `requirements-mac.txt`.
5. Make DINOv2 real: feature-extract + linear-probe your current 3 classes as a warm-up before scaling species.

---

## Key references

- MegaDetector v6 — Microsoft AI for Good — https://github.com/microsoft/megadetector
- SpeciesNet / cameratrapai — Google — https://github.com/google/cameratrapai
- "Fine-tuning SpeciesNet outperforms local models" — Science of the Total Environment (2026) — https://www.sciencedirect.com/science/article/pii/S0048969726005905
- BioCLIP: A Vision Foundation Model for the Tree of Life (CVPR 2024) — https://imageomics.github.io/bioclip/
- DINOv3 (Meta, 2025) — https://ai.meta.com/research/dinov3/
- Recognition in Terra Incognita (Beery et al., ECCV 2018) — https://openaccess.thecvf.com/content_ECCV_2018/papers/Beery_Recognition_in_Terra_ECCV_2018_paper.pdf
- Bag of tricks for long-tail visual recognition of animal species in camera traps — Ecological Informatics — https://www.sciencedirect.com/science/article/abs/pii/S1574954123000894
- LILA BC — public camera-trap datasets — https://lila.science
- "Everything I know about ML and camera traps" (Dan Morris) — https://agentmorris.github.io/camera-trap-ml-survey/
- List of mammals of Kaziranga National Park — https://en.wikipedia.org/wiki/List_of_mammals_of_Kaziranga_National_Park
- Balipara Foundation — https://baliparafoundation.com/
