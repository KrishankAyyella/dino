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
| **Classes** | 14 (core roster); 31 available in `species.yaml` |
| **Architecture** | MegaDetector MDV5A → frozen DINOv2 ViT-S/14 → calibrated linear probe |
| **Trainable parameters** | ~5,400 (backbone frozen) |
| **Hardware** | Runs on a consumer laptop (Apple M1); no GPU required |
| **Partner** | Balipara Foundation |
| **Status** | Research prototype — **not yet validated on field imagery** |

## Performance

Held-out test set, ~810 images, stratified random split.

| Metric | Value |
|---|---|
| Accuracy | 95.06% |
| **Macro-F1** | **0.9507** |
| Expected calibration error | 0.020 (after temperature scaling) |
| Per-species F1 range | 0.894 – 0.991 |

Ablation, identical protocol throughout:

| Configuration | Macro-F1 |
|---|---|
| EfficientNet-B0 features, whole frames | 0.894 |
| DINOv2 features, whole frames | 0.933 |
| DINOv2 features, detector crops | **0.951** |

## Intended use

**Appropriate.** Pre-filtering large camera-trap archives; reducing manual
review workload; flagging images for expert confirmation; supporting species
inventories where a human verifies uncertain cases.

**Not appropriate.** Population estimates or occupancy modelling without human
verification; legal or enforcement decisions; individual animal identification;
any use where a false species record carries consequence; deployment outside the
Kaziranga species assemblage without re-evaluation.

## Limitations

1. **Not validated on real camera-trap imagery.** Training used
   human-composed iNaturalist photographs. **Field accuracy will be lower than
   0.951.** The magnitude is currently unmeasured — this is the most important
   open item.
2. **Daytime only.** Nocturnal infrared imagery, roughly half of typical
   captures, is unsupported. Simulated IR augmentation exists but is not a
   substitute for real night data.
3. **Random, not site-disjoint, splits.** Cross-station generalisation is
   unquantified. Support for location-disjoint evaluation is implemented
   (`--groups-csv`) and awaiting data with station metadata.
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
- **Automation bias.** The confidence gate and open-set detector exist so the
  system can decline. Overriding these to force a label defeats their purpose.
- **False records.** In ecological datasets an erroneous record is more damaging
  than a missing one, because it propagates into downstream analysis. The system
  is deliberately built to abstain rather than guess.

## Training data

| | |
|---|---|
| Source | iNaturalist research-grade observations (multiple independent identifiers agreed) |
| Volume | ~5,459 images; 5,387 after detection and cropping |
| Per class | 400 (barking deer: 259) |
| Deduplication | By persistent iNaturalist photo ID, preventing train/test leakage |
| Licensing | Openly licensed; provenance retained in `download_manifest.json` |

**Known bias:** human-photographer bias. Images favour attractive individuals,
good light, clear framing, and frontal or side poses. Camera traps produce the
opposite. This is the primary source of expected field degradation.

## Maintenance

- Retrain when new field data arrives, and re-evaluate with site-disjoint splits.
- Re-check calibration after every retrain; temperature does not transfer.
- Re-fit the open-set detector whenever the class roster changes.
- Version model bundles alongside their `metrics_*.json`.

## Citation

If this work is used or extended, please credit the Balipara Foundation
partnership and the underlying open models: MegaDetector (Microsoft AI for Good
Lab) and DINOv2 (Meta AI).
