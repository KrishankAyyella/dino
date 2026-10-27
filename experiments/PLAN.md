# Dino — detailed work plan: what to do, what not to do, and how each item is completed and validated

Companion to `ROADMAP.md` (reasoning) and `DATA_PROTOCOL.md` (pre-registered evaluation).
Owners: **C** = coding (can be done by Claude in this repo), **U** = you, **E** = an expert annotator / ecologist, **B** = Balipara.
Every task has a *Done when* (acceptance criterion) and a *Validate by* (how we prove it), so nothing is "finished" on opinion.

---

## STATUS (updated after the "do all" pass) — what is done, what waits for a person / data / GPU

| ID | Status | Result / evidence |
|---|---|---|
| 1.1 clean shipped model | **done** | `pipeline/models_clean_v2` (74.8 % / 0.746 on LILA); web app default; old leaky model untouched |
| 1.2 burst aggregation | **done + validated** | `09 --sequence-gap`; 64.7 → 72.4 % on the dense set (`exp09_pilots/validation_tool_policy.json`) |
| 1.3 species-record policy | **done + validated** | 427 false / 170 true → 5 / 90 (`--records`) |
| 1.4 blank / unidentifiable route | **done + validated** | 97.9 % of 764 empties end without a species answer (`validation_blank_route.json`); rule thresholds await expert labels |
| 1.5 model card | **done** | every number linked to a results file |
| 1.6 engineering debts | **done** | batched 05, vendored DINOv2, pinned versions, 14 tests |
| 2.1 region-aware iNat data | **done, accepted** | base+asia: +1.9 pt LILA macro-F1 (CI +1.0..+2.9), no in-domain loss (exp10) |
| 2.2 field-like iNat for missing species | **done — negative** | 393 images / 22 species; none for rhino, hog deer, swamp deer, buffalo, sloth bear...; GBIF none -> partner data required |
| 2.3 outlier exposure / 'other animal' | **done — rejected** | -4 pt closed-set accuracy, unknown AUROC 0.80 (< kNN 0.82) (exp10) |
| 2.4 identifiability estimator | **done (proxy-trained)** | learned estimator AUROC 0.916 vs 0.909 max-softmax (exp13); rule flags ≈ chance (0.54); true identifiability validation still needs expert labels (3.1) |
| 2.5 partial-view augmentation | **done, accepted with base+asia** | +1.4 pt accuracy alone, in-domain +0.7 pt (exp10) |
| 2.6 label-free adaptation options | **done + validated** | `--adapt-unlabelled`, `--species-list`; +2.0 pt (exp09b) |
| 2.7 clean background control | **done** | 59.5 % random vs 16.9 % camera-disjoint (exp03b) |
| 2.8 better abstention | **done** | Mondrian 29.4 % review / 96.2 % (exp05b) |
| 2.9 BioCLIP distillation | **done** | 62.6 → 66.4 % held-out-camera accuracy, beats the teacher (exp12) |
| 3.1 expert re-label | **package + scorer ready; the labelling itself needs a human expert** | `data/relabel_package_for_expert.zip` (285 images incl. 50 repeats), `exp11_expert_eval.py` self-tested |
| 3.2 species metadata | **proposal drafted; sign-off needs an ecologist** | `species_phase_check.md`, `species_phase_proposed.yaml` (not applied) |
| 3.3 pre-registration | **frozen: commit hash + sha256 in `PREREGISTRATION.md`** (tag push refused by host) | `DATA_PROTOCOL.md` + `phase4_run.py` |
| 3.4 data agreement / 3.5 compute | **drafts ready; sending/signing/obtaining needs you** | `BALIPARA_DATA_REQUEST.md` (letter, terms, checklist), `GPU_KIT.md` (accounts + exact commands) |
| Phase 4 (Kaziranga data) | **code done and dry-run validated; the real run needs the data** | `phase4_run.py` on LILA stand-in: S1 68.1 %, S2 72.7 %, S4(500 labels) 83.2 % (`experiments/phase4_dryrun/`) |
| Phase 5 (GPU) | **5.1 run at CPU scale (negative: fine-tuning on web photos 71.7 % vs frozen 74.8 %, exp15); larger backbones / field-data fine-tuning / full SpeciesNet need GPU + Balipara data** | `finetune_gpu.py` (CPU smoke OK, test stations never loaded), sequence model on CPU (exp14: learned aggregation gain is mostly field-label learning), `GPU_KIT.md` |
| 6.1 / 6.2 paper v2, references | **done** | `paper/paper.md` (+ docx/html), 16 references verified |
| 6.3 / 6.4 posts and Kaziranga paper | **later** | |

---

## 0. Ground rules for every task (apply always)

1. **Never tune on the test set.** Thresholds, temperatures, heads and hyper-parameters are chosen on validation or calibration data only.
2. **Split by camera and by sequence** whenever field data are involved. Random frame splits are reported only as a "leaky upper bound".
3. **Report uncertainty:** ≥ 3 seeds for anything trained, and 95 % cluster-bootstrap CIs by camera/station for field numbers.
4. **Run the leakage checklist** before trusting any number above expectations:
   - (a) augmented or derived copies of test images in training;
   - (b) frames of one burst on both sides of the split;
   - (c) cameras on both sides;
   - (d) evaluation images inside a pre-trained model's training data (e.g. BioCLIP ⊃ iNaturalist);
   - (e) the same photo ID twice.
5. **One change at a time.** Every new feature gets an ablation row (with / without) against the clean baseline (`experiments/baseline/clean_mlp`, 92.8 % / 0.928 in-domain, 72.6 % / 0.730 on LILA).
6. **Log it.** Each run gets an entry in `experiments/LOG.md` (command, runtime, problems, 3-line result), plus a script, a results JSON and a 300-dpi figure.
7. **No silent overwrites.** Never overwrite existing metrics files; write new output folders.
8. **Data stays out of git.** Only scripts, JSON, small PNGs and markdown are committed. No images, weights, `.joblib` files or GPS.

---

## Phase 1 — Make the current system honest and usable (Week 1)

| ID | Task | Owner | Why (evidence) | Deliverable | Done when | Validate by |
|---|---|---|---|---|---|---|
| 1.1 | Retire the leaky shipped model; ship the clean one | C | The `models_advanced` probe was trained with test twins + LILA frames (exp00) | New `models_advanced/probe_*.joblib` from the clean recipe + new metrics JSON (old one archived, not overwritten) | Web app and `09_batch_predict.py` load the clean model | Re-run `05_eval_on_dataset.py` on LILA crops: accuracy 72.6 ± 1 %, macro-F1 0.73 ± 0.01 |
| 1.2 | Burst/sequence aggregation in `09_batch_predict.py` and the web app | C | +7.7 pt accuracy on the dense set (exp09 P5) | `--sequence-gap SECONDS` option; groups by camera + EXIF time when no sequence ID exists | Output CSV has a per-sequence label and confidence | On the camera-dense LILA set, frame accuracy ≥ 72 % (vs 64.7 % without); unit test with a fake 3-frame burst |
| 1.3 | Species-record policy | C | 72 % of naive camera-species records are false (exp09 P8) | `--min-conf` and `--min-sequences` options + a per-camera species-list CSV with counts | Tool outputs per-camera species lists, not only per-frame labels | Reproduce exp09 P8 numbers (427/170 naive → 5/90 strict) from the tool itself |
| 1.4 | Blank / unidentifiable route | C | 7–8 % of empty frames get an animal box (exp08); 23 % of errors are unidentifiable (exp09 audit) | Outputs: species · higher taxon · "unidentifiable" · "review" | No frame is forced to a species when below the thresholds | On the 764 LILA empties: ≥ 90 % end as blank/unidentifiable/review |
| 1.5 | Update `MODEL_CARD.md` | C/U | Card says 95.06 %, 14 classes, "not validated on field imagery" | Card with 92.8 % in-domain, 72.6 % field (CI), night −7 pt, leakage note, licence note | Every number in the card has a pointer to a results JSON | U reads it with Balipara's eyes: no unsupported claim |
| 1.6 | Small engineering debts | C | Slow eval, GitHub dependency, no pins | Batched `05`; vendored DINOv2 code and weights; `requirements.txt` pinned; 5 smoke tests | `pytest` passes offline in a fresh venv | Fresh-clone run of the smoke tests with network disabled |

**Do not, in Phase 1:** add new model architectures; change the training data; remove the confidence gate or open-set flag to "look more accurate".

---

## Phase 2 — Research improvements that need no new field data (Weeks 2–4)

| ID | Task | Owner | Why | Deliverable | Done when | Validate by |
|---|---|---|---|---|---|---|
| 2.1 | Region- and quality-aware iNaturalist download | C | Training photos are vote-sorted and global (African leopards, European boar) | `01_download_inaturalist.py --place-ids … --order random`; manifest kept | ≥ 300 crops/class where iNat has them, South/SE-Asia only | Ablation on LILA: new data vs old, same head, 3 seeds; keep only if macro-F1 CI does not overlap downward |
| 2.2 | iNat "camera-trap-like" pseudo-field set | C | No field number for rhino, swamp deer, hog deer, buffalo, etc. | Held-out set of iNat observations tagged or described as camera trap, by species | ≥ 20 images for ≥ 8 currently unmeasured species, de-duplicated against training by photo ID | Manual spot-check of 50 images (U): they really are camera-trap frames; no overlap with training IDs |
| 2.3 | "Other animal" class / outlier exposure | C | Unknown-mammal AUROC 0.67–0.74 (exp04) | ~40 non-roster South-Asian mammals from iNat, ~50 photos each; OE or extra class | Retrained head + exp04 re-run | Unknown-mammal AUROC ≥ 0.80 on the *same* LILA unknowns; known-species accuracy drops ≤ 1 pt |
| 2.4 | Identifiability estimator | C | 23 % of errors are unidentifiable crops | Small model on detector confidence, box size, brightness, blur, kNN distance | Feature in the batch tool | On an expert-labelled set (3.1): AUROC ≥ 0.8 for identifiable vs not |
| 2.5 | Partial-view and degradation augmentation | C | Partial close-ups ≈ 13 % of errors; inverted-U accuracy vs box size (exp09 P7) | Extra augmented feature views (sub-crops, blur, low light, JPEG) | Ablation done | LILA macro-F1 improves with non-overlapping CI (3 seeds); in-domain drop ≤ 1 pt |
| 2.6 | Label-free site adaptation as options | C | Re-standardisation + EM from unlabelled site images: +2.0 pt (exp09); each alone hurts | `--adapt-unlabelled DIR` (both together, never one alone); `--species-list FILE` as a soft prior | Options in `09` and `05` | Reproduce +2.0 ± 0.5 pt on held-out LILA cameras; species list +2 pt (eval) / +9 pt (dense) |
| 2.7 | Cleaner background control | C | Mask geometry explains most of the "background" signal (exp03) | Empty frames from the same LILA cameras as background-only inputs | exp03b results JSON + figure | Background-only accuracy on held-out cameras reported with CI, with no mask |
| 2.8 | Better abstention | C | Conformal + LCA beats the flat threshold, but the guarantee breaks under shift (exp05) | Mondrian (day/night, class) conformal, APS/RAPS, and a cost-sensitive objective (wrong species > genus answer > review) | exp05b results | Scored by false species records (exp09 P8 metric) as well as coverage; coverage ≥ target on calibrated cameras |
| 2.9 | Distil BioCLIP 2 into the small head | C | BioCLIP 2 +5.6 pt at new site (exp07) but ~14× slower | Student head trained on BioCLIP soft labels of unlabelled crops | Ablation on LILA | Keeps laptop speed; recovers ≥ half of the BioCLIP gain on LILA, CI-checked |

**Do not, in Phase 2:**
- Add infrared simulation to the shipped recipe; it gave +0.6 pt on real night frames (exp09 P6).
- Use the `species.yaml` day/night tags as a prior before they are corrected; they gave no gain and are partly wrong.
- Use uncertainty-based active learning for the first ~200 labels; random sampling won (exp09 P9).
- Apply target re-standardisation or the EM prior alone; each hurt by 3–5 pt.
- Spend time on detector swaps; MDv5a beat MDv6 YOLOv9-c (exp08).

---

## Phase 3 — Human tasks to run in parallel (start Week 1)

| ID | Task | Owner | Deliverable | Done when | Validate by |
|---|---|---|---|---|---|
| 3.1 | Expert re-label of ~300 LILA crops | E (+U to organise) | Image-level labels with "unidentifiable" and "label wrong" options; 50 double-labelled | All 300 labelled; κ computed on the 50 | κ ≥ 0.7; the result replaces the non-expert audit in the paper |
| 3.2 | Fix the species metadata | E | Corrected `species.yaml` (activity, livestock look-alikes, checklist status in Kaziranga) | Ecologist sign-off | Cross-check activity against LILA timestamps for overlapping species |
| 3.3 | Pre-register the evaluation | U | `DATA_PROTOCOL.md` frozen (dated git tag and/or OSF) | Tag pushed before any Kaziranga image is opened | Tag date precedes data receipt |
| 3.4 | Data request and agreement with Balipara | U + B | Signed data and authorship agreement; field list from `DATA_PROTOCOL.md` §1 | Balipara confirms which fields exist | Checklist of fields marked available / not available |
| 3.5 | Compute access | U | One of: university HPC, Kaggle/Colab GPU, research credits | Account working | A 10-minute GPU smoke run of the pipeline |

---

## Phase 4 — When the Balipara data arrives

| ID | Task | Done when | Validate by |
|---|---|---|---|
| 4.1 | Data audit before any modelling: counts per species/station/season, sequence reconstruction, empties, GPS removal, human-image handling | Audit report committed (no images) | Every image has a station + timestamp, or is listed as excluded with a reason |
| 4.2 | Freeze the pre-registered splits (30 % of stations, plus last season if available) | Split files hashed and committed | Hash unchanged until the final evaluation |
| 4.3 | Zero-shot headline: clean probe, BioCLIP 2 zero-shot, SpeciesNet (India geofence) on Kaziranga test stations | Results JSON + figure | Station-cluster CIs; outcomes P1–P3 of `DATA_PROTOCOL.md` |
| 4.4 | Adaptation ladder: label-free → 10/50/100/500 labels → retrain | One curve per method | 3 seeds per budget; test stations untouched |
| 4.5 | Night/IR, background control (same-station empties), blank false-positive rate | Results JSONs | Same rules |
| 4.6 | Copy-paste synthesis for rare species (iNat cut-outs onto Kaziranga empties) | Ablation for species with < 50 field images | Rare-species F1 on test stations, CI does not overlap downward |
| 4.7 | Ecological validation: species-per-station and occupancy (expert vs raw model vs abstaining model) | Figure + table | Agreement with expert-based estimates; false records per station |

**Do not, in Phase 4:**
- Look at test-station images while developing.
- Re-split after seeing results.
- Report random-split numbers as the headline.
- Publish exact locations of threatened species.

---

## Phase 5 — When GPUs arrive

| ID | Task | Done when | Validate by |
|---|---|---|---|
| 5.1 | Fine-tune DINOv2-B/L or BioCLIP 2 (LoRA / last blocks) with **station-disjoint validation** for early stopping | Beats the frozen head on test stations | 3 seeds, CI; leakage checklist (BioCLIP ⊃ iNat) |
| 5.2 | Sequence model (small temporal transformer over burst crops) | Beats mean-log-prob burst averaging | Same splits as 4.3 |
| 5.3 | Full-size BioCLIP 2 / SpeciesNet / MDv6 (MIT / Apache variants) comparisons | Full sets, not subsets | Same splits; licence of every model recorded |
| 5.4 | Optional: diffusion inpainting augmentation | Only if 4.6 shows synthesis helps | Same as 4.6 |

**Do not, in Phase 5:** fine-tune with a random-split validation set; compare a fine-tuned large model to the frozen small head without also reporting cost (speed on a laptop).

---

## Phase 6 — Paper and dissemination

| ID | Task | Done when | Validate by |
|---|---|---|---|
| 6.1 | Workshop paper v2: fold in exp09 + expert audit + related work (built from a real literature search) | Draft complete; every number traceable to a JSON | A co-reader (advisor/peer) re-derives 5 random numbers from the JSONs |
| 6.2 | References checked against sources (the current list is from memory) | All entries verified | Each reference has a DOI or URL |
| 6.3 | Short practitioner note: "random splits lie: burst leakage −6.6 pt, augmentation twins +2 pt" | Posted | — |
| 6.4 | Kaziranga results paper (after Phase 4), optionally with a benchmark release | Submitted | Pre-registration cited; deviations listed |

**Do not, in Phase 6:**
- Claim novelty for components that already exist: frozen probes, MegaDetector cropping, MSP / energy / Mahalanobis / kNN, LAC conformal sets, or classifier error biasing occupancy (published 2023–2025).
- Report the 92–94 % in-domain number without the field number next to it.

---

## Decision gates

| Gate | Question | Go | No-go action |
|---|---|---|---|
| G1 (end Week 1) | Does the tool reproduce exp09 gains (burst +7 pt, false records drop)? | Hand v1 to Balipara for review | Debug before any new research |
| G2 (end Week 4) | Did 2.1–2.6 add a significant LILA gain? | Keep in the recipe | Drop the feature; record it as a negative result |
| G3 (data day) | Do the data have station IDs and timestamps? | Run the protocol as written | Fall back to the deployment-ID split; log as a deviation |
| G4 (after 4.3) | Is the Kaziranga zero-shot gap like LILA's (~20 pt) or worse? | Prioritise the adaptation ladder | If worse, prioritise synthesis and labelling budget |

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Balipara data lack station IDs | Ask early (3.4); fall back to deployment-level or temporal splits |
| Too few images of flagship species (rhino, swamp deer) | iNat camera-trap pseudo-field set (2.2) and copy-paste synthesis (4.6) |
| The expert is unavailable | Two independent non-expert annotators + κ, clearly labelled as non-expert |
| Compute never arrives | The frozen-feature design already runs on CPU; Phases 1–4 need no GPU |
| Licence problems (AGPL detector, NC images) | MDv5a (MIT) stays; record image licences in the manifest; exclude NC images from any commercial use |

## Timeline at a glance

| Week | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|
| 1 | 1.1–1.6 | — | 3.1 start, 3.3, 3.4, 3.5 |
| 2 | buffer | 2.1, 2.2, 2.3 | 3.1 continues, 3.2 |
| 3 | — | 2.4, 2.5, 2.6, 2.7 | 3.1 done |
| 4 | — | 2.8, 2.9; G2 | Paper v2 (6.1–6.2) |
| Data day → +4 weeks | Phase 4 | | |
| GPU day → +3 weeks | Phase 5 | | |
