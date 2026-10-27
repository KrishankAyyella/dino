# Data request and pre-registered evaluation plan — Balipara / Kaziranga camera traps

Status: **FROZEN — see `PREREGISTRATION.md` (commit hash + checksums; the git tag could not be pushed)** (analysis plan, outcomes, split rule and code `phase4_run.py` at the tagged commit). Any later change must be a new tag plus a documented deviation. (Also upload the tag's tarball to OSF if a public timestamp is wanted.)
Every choice below is motivated by a measured failure in `experiments/` (cited in brackets).

## 1. What to ask Balipara for

### 1.1 Per image (minimum)
| Field | Why |
|---|---|
| station / camera ID | camera-disjoint evaluation [exp02, exp03] |
| deployment ID and dates (start/end) | season-disjoint test, effort for occupancy |
| timestamp (with timezone) | day/night analysis [exp01b], sequence reconstruction |
| sequence / burst ID, or trigger settings so it can be rebuilt | burst leakage is −6.6 pt [exp02]; sequence averaging is +7.7 pt [exp09] |
| IR/flash flag or camera model | real night performance [exp01b, exp09 P6] |
| **all frames, including empty ones** | blank false positives [exp08]; background control [exp03, ROADMAP B4]; copy-paste synthesis |
| coarse location (grid cell / habitat class), **never exact GPS in shared copies** | poaching risk for rhino, tiger, pangolin |

### 1.2 Per station
Habitat (grassland / woodland / wetland edge / buffer village), camera height and angle, distance to water, deployment dates, park checklist of species expected.

### 1.3 Labels
* **Image-level** species labels, not sequence-level (LILA's sequence labels caused part of the 27 % error [exp09 label audit]).
* Allowed answers: species · genus/family when unsure · **"unidentifiable"** · empty · human · vehicle · livestock (cattle/buffalo/goat/dog) · other wildlife (free text).
* Multiple animals: one label per animal box if possible; otherwise "multiple species" flag.
* **Double annotation of a random 10 %** by two people → inter-annotator agreement (Cohen's κ), so the model can be compared to the human ceiling.
* Annotators never see model predictions (no anchoring).

### 1.4 Volume that would answer the questions
* ≥ 30 stations (camera-disjoint test needs whole stations; exp02 showed high variance with fewer cameras).
* ≥ 2 seasons if possible (temporal shift).
* Whatever the per-species counts are, report them; ~100 labelled images per species is where the field curve bends [exp06].

## 2. Pre-registered evaluation

### 2.1 Splits (fixed before looking)
* **Test = all images from a random 30 % of stations** (seeded, stratified by habitat), plus, if available, the **last season** at all stations. Never touched for model or threshold selection.
* Calibration / adaptation pool = the remaining stations; budgets of 0, 10, 50, 100 and 500 labels per station-set, drawn **stratified-random** (random beat active learning at small budgets [exp09 P9]).

### 2.2 Systems compared
1. Current clean probe (iNat-only, `experiments/baseline/clean_mlp`), no adaptation.
2. (1) + label-free adaptation: sequence averaging, target re-standardisation + EM prior from unlabelled pool images, park checklist prior [exp09].
3. (2) + site calibration (temperature + conformal) with k labels.
4. Head re-trained on k labelled field images (+ iNat).
5. BioCLIP 2 zero-shot and features; SpeciesNet with India geofence (reference systems).

### 2.3 Primary outcomes (decided now)
* **P1 — Field accuracy and macro-F1** on identifiable test images, image level, with 95 % cluster-bootstrap CIs by station.
* **P2 — False species-at-station records** and missed records, per output policy [exp09 P8].
* **P3 — Conformal coverage and human-review rate** at α = 0.10 with taxonomic fallback [exp05].

### 2.4 Secondary outcomes
Per-species F1 (species with ≥ 20 test images), day vs night, open-set AUROC/FPR@95 for "other wildlife", ECE before/after site calibration, blank false-positive rate of MegaDetector, occupancy/richness estimates per station versus expert labels.

### 2.5 Analysis rules
* Macro averages only over classes present with ≥ 20 test images; list the others.
* Unidentifiable images: excluded from P1 and reported separately; the system's "unidentifiable/blank" outputs are scored as abstentions.
* No threshold, temperature or hyper-parameter may be tuned on the test stations.
* Any deviation from this plan is reported as a deviation, with the reason.

### 2.6 Executable form of this plan
`experiments/phase4_run.py` implements §2.1–2.5 (frozen station split with sha256, systems S1–S4, outcomes P1–P3). It was dry-run validated on a LILA stand-in
(`experiments/phase4_dryrun/`, 161 cameras, 48 test cameras: zero-shot 68.1 %, label-free 72.7 %, retrain on 500 labels 83.2 %). `finetune_gpu.py` never loads test stations.
Request letter draft: `BALIPARA_DATA_REQUEST.md`. GPU instructions: `GPU_KIT.md`.

## 3. Data handling
* Raw data stay on Balipara-controlled storage; working copies have GPS removed and coarsened (≥ 5 km grid).
* Human images: faces blurred or images discarded before leaving Balipara; only counts are kept.
* Licence and authorship agreement for any public release (benchmark paper) agreed in advance.
* A public benchmark release, if agreed, would withhold the exact locations of threatened species.
