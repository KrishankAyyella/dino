# Dino — critical evaluation and roadmap (what to do before, and when, the data and GPUs arrive)

Written after experiments 0–9. Every claim below points at a result file in `experiments/`; the label-free pilots behind
several recommendations are in `exp09_pilots/` (figure `exp09_pilots.png`). Nothing here needs new data unless marked **[DATA]**,
or a GPU unless marked **[GPU]**.

---

## Part 1 — Evaluation on every ground

### 1.1 Scientific validity: what the current numbers do and do not show

| Issue | Evidence | Severity | What it means |
|---|---|---|---|
| **The field set is not Kaziranga** | LILA SWG/WCS = Indochina + WCS global sites; 18/32 roster species, 14 with ≥20 crops | High | "72.6 % at a new site" is a *proxy*. Rhino, swamp deer, hog deer, wild water buffalo, golden jackal, sloth bear, fishing cat, porcupine, both mongooses, otter, capped langur, pangolin, hare have **no field number at all** — and these include the park's flagship species. |
| **A quarter of "errors" are not the model's** | exp09 label audit: 11/48 errors are unidentifiable crops (empty, eye-shine, over-exposed), 6/48 have doubtful labels | High | The true model error on identifiable, correctly labelled crops is plausibly ~17–21 %, not 27 %. Single non-expert audit → must be redone by an expert before publication. |
| **Train/test crops made differently** | iNat crops from MegaDetector at 640 px, LILA at 1280 px | Low–medium | Unmeasured confound; a 20-image check would settle it. |
| **Class sets change between experiments** | 32 (iNat), 18/14 (LILA eval), 10 (dense), 6 (pool), 15 families | Medium | Numbers across experiments are not directly comparable; the paper should say so in every table. |
| **"Site" shift is within LILA** | exp05 calibrates on other LILA cameras of the same datasets | Medium | Real cross-region shift (Indochina → Assam) is larger; conformal recovery with 50 images is an optimistic estimate. |
| **Open-set unknowns come from one dataset (SWG)** | known set mixes SWG + WCS | Low–medium | Some of the AUROC could still be dataset identity; re-run with unknowns from both. |
| **Background test has a geometry confound** | box-geometry-only model reaches 34–36 % on LILA | Medium | Needs a cleaner control (§3, idea B4). |
| **BioCLIP/SpeciesNet comparisons are small and tilted** | 400 test / 727 field crops; BioCLIP pre-trained on iNat; SpeciesNet whole-frame vs Dino crops | Medium | Treat exp07 as indicative only. |
| **species.yaml metadata is partly wrong** | exp09 P4: leopard tagged 'day' but 63 % of LILA frames are at night; asiatic black bear 'night' but 32 %; hog badger 'night' 43 % | Low (for now) | Any prior built from the config would be wrong; it also signals the roster needs an ecologist's review. |
| **Training photos are the "best" photos** | `01_download_inaturalist.py` sorts by `votes`, no geographic filter | Medium | Biases training toward attractive, frontal, full-body shots of animals from anywhere in the range (African leopards, European wild boar). This is a direct, fixable cause of the domain gap (§2, A3). |

### 1.2 Statistical rigour
* Good: cluster bootstrap by camera (exp01, exp04), multiple seeds (exp00, exp02, exp03, exp06), held-out cameras.
* Missing: CIs in exp05–09 tables; one classifier seed in exp01/04/05; no correction for the many comparisons in exp09;
  effective sample size is cameras (≈160–1,340), not frames — say so.
* **No pre-registration.** Before the Balipara data arrives is the one moment you can pre-register the evaluation (see `DATA_PROTOCOL.md`). That is cheap and rare in this field, and reviewers notice it.

### 1.3 Novelty: honest positioning (from a quick literature check — redo properly)
* Already studied: site shift ("Recognition in Terra Incognita", 2018; iWildCam/WILDS); classifier errors biasing occupancy models (Wildlife Research 2023; a 2025 study finding that *precision* drives occupancy bias; a Google Research study finding that SpeciesNet workflows give occupancy models similar to expert ones); conformal prediction with each camera as an environment ("Predictive Inference in Multi-environment Scenarios", 2024); hierarchical re-classification on top of SpeciesNet (2025); temporal shift at fixed sites (2026).
* Not found in that check, and therefore the plausible contributions:
  1. **One study that connects the trust tools (calibration, open-set, conformal + taxonomy) to the ecological output** (false species-at-camera records), with label budgets of ≤50 images per site.
  2. **A leakage taxonomy for camera-trap ML** with measured sizes: augmentation-twin leak (+2.0 pt in the pipeline), burst leak (−6.6 pt), camera leak (small but high-variance), background/mask-geometry leak, pre-training contamination (BioCLIP ⊃ iNat).
  3. **"Unidentifiable" as a first-class output**: 23 % of errors are crops nobody could label.
  4. **The first public Indian (Assam) camera-trap evaluation** **[DATA]** — highest long-term impact.
* What is *not* novel and should not be claimed: frozen-feature probes, MegaDetector cropping, max-softmax/energy/Mahalanobis/kNN, temperature scaling, LAC conformal sets.

### 1.4 Engineering and reproducibility
* Fixed in this round (`pipeline/08_train_advanced.py`): leak guard for `--extra-data` twins (drops 3,232 copies; accuracy 94.1 → 92.1 %) and the `--groups-csv` crash.
* Still open:
  * `pipeline/models_advanced/probe_*.joblib` (used by the web app) is the **leaky reference model and trained on LILA** — retrain with the clean recipe before anyone uses it.
  * `MODEL_CARD.md` still quotes 95.06 % / 14 classes and "not validated on field imagery" — it now has a field number.
  * `05_eval_on_dataset.py` classifies one image at a time (~75 min for 3.3k crops on CPU) — batch it.
  * `06_download_lila.py` takes the first N index rows (few cameras, no metadata) — replace with `experiments/00_build_lila_eval.py` logic.
  * `torch.hub` needs GitHub at runtime — vendor the DINOv2 code/weights for offline field laptops.
  * No pinned versions, no tests, no CI.
* Reproducible artefacts exist for everything in `experiments/` (scripts, JSON, logs, seeds).

### 1.5 Usefulness to Balipara (the deployment ground)
* **The most important practical finding is exp09 P8**: run per frame with an argmax, the current system would produce **427 false species-at-camera records against 170 true ones (72 % false)** on a 161-camera sample. An ecologist using that output for a species inventory would be misled at almost every camera.
  Sequence averaging + confidence ≥ 0.9 + "≥2 sequences" cuts it to **5 false / 90 true** — but misses half the true records. That trade-off, not top-1 accuracy, is what the NGO needs to see and choose.
* Blank frames: 7–8 % of genuinely empty frames still get an animal box (exp08) → a blank/unidentifiable route is mandatory.
* Workload: conformal + taxonomy sends ~35 % of images to human review at 97.7 % answered accuracy (exp05) — a concrete, defensible operating point.

### 1.6 Ethics, licensing and safety
* Location privacy: rhino/tiger/pangolin station coordinates must be coarsened in any release; logs and JSON should never carry GPS.
* Licences: iNat images are mixed CC licences (several NC); LILA datasets have their own terms; MegaDetector v6 YOLO weights are AGPL-3.0 (exp08) — a served web app built on them inherits obligations; MDv5a is MIT.
* Human images: MegaDetector person boxes should be blurred/discarded before any sharing.
* Automation bias: the system must default to abstention, not to a confident wrong name (MODEL_CARD already says this — now there are numbers).

---

## Part 2 — What can be done NOW (no new data, no GPU)

Ordered by value ÷ effort. Measured gains are from `exp09_pilots/`.

**A. Fix and harden the pipeline (days)**
1. **Sequence/burst aggregation in `09_batch_predict.py` and the web app.** +7.7 pt accuracy, +6.2 pt macro-F1 on the dense set; free. Group by camera + time gap (EXIF) when no sequence ID exists.
2. **Record-level output policy.** Emit species-at-camera records only above a threshold and after ≥ N sequences, and expose the knob. Report false and missed records, not just accuracy.
3. **Region- and quality-aware training data.** Re-download iNat with (a) a South/Southeast Asia place filter, (b) random rather than vote-sorted ordering, (c) a held-out pool of iNat observations whose description or fields mention "camera trap". (c) also gives a **pseudo-field test set for species LILA lacks**, such as rhino, hog deer and swamp deer — the only route to any field-like number for them before Balipara data arrives.
4. **Retrain the shipped model with the clean recipe**, update `MODEL_CARD.md` with the field numbers, batch `05`, vendor DINOv2, pin requirements, and add a few smoke tests.
5. **Fix `species.yaml` activity phases** with an ecologist, or estimate them from data and drop the hand labels.

**B. Cheap research pilots that need only CPU**
1. **Label-free site adaptation**: target re-standardisation + EM prior from *unlabelled* site images. Measured +2.0 pt accuracy and +2.5 pt macro-F1 using only other cameras' images; the two tricks hurt individually and help together, a nice negative-plus-positive result. Make it a pipeline option (`--adapt-unlabelled site_folder`).
2. **Site species lists as a prior.** An oracle list gives +2 pt (eval) and +9 pt (dense); a list with 6 wrong species keeps about half of that. Balipara can supply the park checklist on day one; make it a soft prior, not a hard mask.
3. **Outlier exposure for open-set**: download iNat photos of ~40 non-roster South-Asian mammals (other deer, cats, civets, primates, rodents) and train an "other mammal" class or an OE loss. This attacks the weakest number in the project (unknown-mammal AUROC 0.67–0.74). About 1 CPU-hour.
4. **Cleaner background control**: use real empty frames from the *same* LILA cameras as "background only" (no mask, so no geometry leak). Needs a few hundred extra downloads.
5. **Partial-view and degradation augmentation**: random sub-crops (tail, legs, head), motion blur, low light, JPEG. Partial close-ups are ~13 % of errors and full-body iNat photos never show them. Feature extraction for one augmented view of 10k crops is ~30 CPU-minutes.
6. **"Identifiability" estimator**: predict whether a crop is identifiable at all (MegaDetector confidence, box size, brightness, blur, kNN distance) and route those crops to "unidentifiable/blank" instead of a species. 23 % of errors are of this type.
7. **Cold-start labelling protocol**: random beat entropy and k-center sampling up to ~200 labels (exp09 P9). Recommend stratified-random labelling of the first 50–100 site images, then uncertainty sampling.
8. **Expert re-label of ~300 LILA crops** (a person, not compute): image-level labels with an "unidentifiable" option give a noise-free field accuracy and a real label-noise rate. This is the single most valuable cheap human task.
9. **Hierarchical conformal upgrades**: Mondrian (per-class or per day/night) calibration, APS/RAPS scores, and a cost-sensitive objective in which a wrong species costs more than a genus answer, which costs more than review. Evaluate it by false species records, not only coverage.
10. **Teacher → student**: BioCLIP 2 beat DINOv2-S by +5.6 pt at the new site (exp07). Distil BioCLIP 2 predictions on unlabelled crops into the small head to keep laptop speed with part of the gain; this needs BioCLIP features once, which is slow but feasible on CPU for a few thousand crops.

**C. Writing and positioning (now)**
* Turn exp00–09 into a 4-page workshop paper (CV4Animals-type venue; check the current call and dates) built on "trust at a new site", the leakage taxonomy and the ecological false-record metric. The draft in `paper/` needs exp09 folded in and a real related-work section.
* A short public note (e.g. WILDLABS) on "your random split is lying: burst leakage −6.6 pt, augmentation-twin leakage +2 pt" is fast, useful to practitioners, and citable.
* Preregister the Balipara evaluation (`DATA_PROTOCOL.md`) on OSF or as a dated commit before seeing the data.

---

## Part 3 — When the data arrives [DATA]

1. Run the pre-registered evaluation exactly as written: station-disjoint and season-disjoint splits, image-level labels, the unidentifiable class.
2. Day 1, before any training: the zero-shot numbers (current clean probe, BioCLIP 2 zero-shot, SpeciesNet with India geofence) on Kaziranga — this is the paper's headline "web → Assam" result.
3. Site adaptation ladder: label-free (B1 + B2 + sequence aggregation) → 50 labels per station (conformal calibration) → 500 labels per class (exp06 says that is near the plateau).
4. Background study with real Kaziranga empties (same-station empties as the background control).
5. **Copy-paste synthesis**: cut out iNat animals (with a segmentation model) and paste them into real Kaziranga empty frames at realistic scales, positions and IR styles, giving site-specific training data for species with few field images. Under-applied in camera-trap work and a natural fit once empties exist.
6. Night: real IR frames — test whether the night gap (−7 pt on LILA) is larger in Kaziranga; simulated IR did not help (exp09 P6).
7. Ecological validation: occupancy and species richness per station from (a) expert labels, (b) the raw model, (c) the abstaining model — the paper's strongest figure.

## Part 4 — When compute arrives [GPU]

1. Fine-tune (LoRA or last blocks) DINOv2-B/L and BioCLIP 2 with **station-disjoint validation** for early stopping.
2. Sequence models: a small temporal transformer over burst crops (aggregation already gives +7.7 pt; learnt aggregation should give more).
3. Larger-scale BioCLIP 2 / SpeciesNet comparisons on the full sets, and MDv6 YOLOv9-e / RT-DETR (MIT/Apache variants).
4. Diffusion-based augmentation (inpainting animals into Kaziranga scenes) as a stronger version of A-5.
5. Domain-generalisation baselines (e.g. feature alignment across stations) against the label-free tricks.

Free or low-cost compute to try while waiting (check current terms): Kaggle notebooks and Google Colab (free GPU quotas); Microsoft AI for Good and Google.org programs; cloud research-credit programs (Google Cloud, AWS); NVIDIA academic programs; and a university HPC account via a collaborator. Everything in exp00–09 ran on 4 CPU cores, and the frozen-feature design means most of Parts 2–3 does too.

---

## Part 5 — Suggested order for the next 4 weeks

| Week | Do | Output |
|---|---|---|
| 1 | A1, A2, A4 (sequence aggregation, record policy, clean shipped model, model card); B8 started (find an expert) | A deployable, honest v1 for Balipara |
| 2 | A3 (region-filtered iNat + iNat camera-trap pseudo-field set), B3 (outlier exposure), B6 (identifiability) | Numbers for flagship species; better open-set |
| 3 | B1/B2 as pipeline options, B9 (cost-sensitive hierarchical conformal), B4 (clean background control) | Methods section of the paper |
| 4 | Paper rewrite with exp09; pre-registration and data protocol signed off with Balipara; WILDLABS note | Submission-ready draft; pre-registration |

### Sources for the literature check (quick search, not a review)
* [Essential tools but overlooked bias: AI and citizen science classification affect camera trap data](https://ariasmontano.uhu.es/entities/publication/64a1ffb6-2698-43f8-a7fe-a1c024176908/full)
* [Wildlife Research 2023, Elliott et al.](https://www.publish.csiro.au/wr/WR22022)
* [AI vs expert identification gives similar multi-species occupancy models (Google Research)](https://research.google/pubs/identification-of-camera-trap-images-by-artificial-intelligence-and-human-experts-produces-similar-multi-species-occupancy-modelsf-camera-trap-images-by-experts-and-artificial-intelligence-yield-similar-multi-species-occupancy-models/)
* [Predictive Inference in Multi-environment Scenarios (2024)](https://arxiv.org/pdf/2403.16336)
* [Hierarchical Re-Classification: Combining Animal Classification Models with Vision Transformers (2025)](https://arxiv.org/pdf/2510.14594)
* [Lessons and Open Questions from a Unified Study of Camera-Trap Species Recognition Over Time (2026)](https://www.alphaxiv.org/abs/2603.20509)
* [WILDS benchmark](https://arxiv.org/pdf/2012.07421)
