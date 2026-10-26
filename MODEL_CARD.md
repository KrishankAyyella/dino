# Model Card — Kaziranga Mammal Identification

Model cards are standard practice for documenting what a model does, where it
works, and — most importantly — where it should not be trusted. This one is
written to be read by ecologists, not only by engineers.

---

## Overview

| | |
|---|---|
| **Task** | Species identification in camera-trap imagery |
| **Region** | Kaziranga National Park and surrounding landscape, Assam, India |
| **Classes** | 32 (tiers 1–2 of `species.yaml`) |
| **Architecture** | MegaDetector MDV5A → frozen DINOv2 ViT-S/14 → calibrated MLP(256) probe (`pipeline/models_clean`) |
| **Trainable parameters** | ~100 k (backbone frozen) |
| **Hardware** | Runs on a consumer laptop (Apple M1); no GPU required |
| **Partner** | Balipara Foundation |
| **Status** | Research prototype — validated on *proxy* field imagery (LILA, Indochina/WCS), **not yet on Kaziranga** |

## Performance

All numbers are from `experiments/` (scripts, JSON, figures, exact commands in `experiments/LOG.md`). Model = `pipeline/models_clean`:
trained on iNaturalist crops only — no infrared copies, no field frames.

| Setting | Accuracy | Macro-F1 | Source |
|---|---|---|---|
| iNaturalist test split (in-domain, 32 classes, n = 1,616) | 92.8 % | 0.928 | exp00 |
| **Real camera-trap crops, new cameras** (LILA SWG/WCS, 3,325 crops, 1,340 cameras, 18 species; macro over the 14 with ≥ 20 crops) | **72.6 %** (95 % CI 70.6–74.7) | **0.730** (CI 0.696–0.749) | exp01 |
| …same, daytime / night frames | 75.0 % / 70.1 % | 0.753 / 0.685 | exp01b |
| Expected calibration error: iNat / LILA (temperature from iNat) / LILA (temperature re-fitted on other cameras) | 0.014 / 0.067 / 0.031 | | exp04 |

**Do not quote the earlier 95.06 % / 0.9507 (14 classes, random split of web photos) or the later 92.3 % reference**: the 92.3 % recipe
placed infrared copies of test crops in training (≈ +1.8 pt) and added field frames to training (exp00). Random frame splits also overstate
field accuracy by ≈ 6.6 pt through burst-frame leakage (exp02).

Known weak spots on field frames (exp01): palm / large / small civets and leopard cat are confused (small civet F1 0.36),
wild boar recall 0.45; tiger (F1 0.95) and leopard (0.90) transfer well. About a quarter of field "errors" are crops no classifier could label
(empty-looking, over-exposed, partial views) or have doubtful labels (non-expert audit of 48 errors, exp09).

Per-frame labels are unreliable as *species records*: on a camera-dense sample, naive per-frame argmax created 427 false species-at-camera
records against 170 true ones. Use `09_batch_predict.py --sequence-gap 60 --records …` (burst averaging, ≥ 0.9 confidence, ≥ 2 sequences:
5 false / 90 true) (exp09).

## Intended use

**Appropriate.** Pre-filtering large camera-trap archives; reducing manual
review workload; flagging images for expert confirmation; supporting species
inventories where a human verifies uncertain cases.

**Not appropriate.** Population estimates or occupancy modelling without human
verification; legal or enforcement decisions; individual animal identification;
any use where a false species record carries consequence; deployment outside the
Kaziranga species assemblage without re-evaluation.

## Limitations

1. **Not validated on Kaziranga imagery.** Training used human-composed iNaturalist photographs.
   On proxy field frames from other regions accuracy is **72.6 %** (exp01) — about 20 points below in-domain. Species with no
   field data at all (rhino, swamp deer, hog deer, wild water buffalo, golden jackal, sloth bear, fishing cat, porcupine, both mongooses,
   otter, capped langur, pangolin, hare) have *no* measured field accuracy.
2. **Daytime only.** Nocturnal infrared imagery, roughly half of typical
   captures, is unsupported. Simulated IR augmentation exists but is not a
   substitute for real night data.
3. **Site shift is measured only on proxy data.** Camera- and sequence-disjoint evaluation is implemented (`--groups-csv`; the
   leak guard in `08_train_advanced.py` now also drops augmentation twins of val/test images) and awaits Kaziranga station metadata.
4. **Partial species coverage.** 14 of 35+ Kaziranga mammals. Rare taxa
   (pangolin, fishing cat, hispid hare) are absent or data-poor — and these are
   often of highest conservation concern.
5. **One animal per frame** is classified by default in the demo; the batch tool
   handles multiple detections.
6. **No individual recognition.** Species only.
7. **Livestock confusion risk.** Domestic cattle and buffalo resemble gaur and
   wild water buffalo; Tier-3 classes mitigate but do not eliminate this.

## Ethical and practical considerations

- **Human images.** MegaDetector detects people. Frames containing humans should
  be handled under the partner organisation's privacy policy; the batch tool
  labels them `human` without classifying further.
- **Poaching risk.** Location data for threatened species — particularly rhino,
  tiger and pangolin — is sensitive. Model outputs carrying station coordinates
  should not be published openly.
- **Automation bias.** The confidence gate, open-set detector, `unidentifiable` route and higher-taxon answers exist so the
  system can decline or answer coarsely. Overriding these to force a species label defeats their purpose. Unknown mammals are
  *not* reliably recognised as unknown (AUROC 0.82 best case, exp04): human review remains necessary.
- **False records.** In ecological datasets an erroneous record is more damaging
  than a missing one, because it propagates into downstream analysis. The system
  is deliberately built to abstain rather than guess.

## Training data

| | |
|---|---|
| Source | iNaturalist research-grade observations (multiple independent identifiers agreed) |
| Volume | 11,829 images; 10,772 crops after detection |
| Per class | ≤ 400 (hog badger 106, large civet 166, fishing cat 199, barking deer 274, binturong 284) |
| Deduplication | By persistent iNaturalist photo ID, preventing train/test leakage |
| Licensing | Openly licensed; provenance retained in `download_manifest.json` |

**Known bias:** human-photographer bias. Images favour attractive individuals,
good light, clear framing, and frontal or side poses. Camera traps produce the
opposite. This is the primary source of expected field degradation.

## Maintenance

- Retrain when new field data arrives, and re-evaluate with site-disjoint splits.
- Re-check calibration after every retrain; **temperature does not transfer** across sites (ECE 0.067 → 0.031 only after re-fitting on a few
  dozen labelled site images, exp04/exp05).
- Re-fit the open-set detector whenever the class roster changes.
- Version model bundles alongside their `metrics_*.json`.

## Citation

If this work is used or extended, please credit the Balipara Foundation
partnership and the underlying open models: MegaDetector (Microsoft AI for Good
Lab) and DINOv2 (Meta AI).
