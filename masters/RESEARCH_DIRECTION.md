# Research Direction — positioning this project for masters applications

*Working notes. Not for submission — this is the raw material you draw from.*

---

## 1. The single most important fact for your applications

Sara Beery (MIT EECS / CSAIL) describes her research as building computer
vision for biodiversity monitoring, tackling:

> "strong spatiotemporal correlations that lead to **domain shift**, imperfect
> data quality, **fine-grained categories**, and **long-tailed distributions**."

Read that list again against what your project actually ran into:

| Her stated research problems | What you hit, with evidence |
|---|---|
| Domain shift | Web photos → camera-trap frames; you built `05_eval_on_dataset.py` specifically to measure it |
| Imperfect data quality | Deduplication by photo ID; `10_clean_dataset.py` for mislabel detection |
| Fine-grained categories | Sambar / hog deer / swamp deer / barking deer confusion — your entire error structure |
| Long-tailed distributions | 400 images for tiger, 259 for barking deer, near-zero for pangolin |

**You did not choose these problems because they were fashionable. You hit all
four by trying to make something work in Assam.** That is a far stronger
position than a student who read about domain shift in a paper — and it is
exactly the sentence your SOP should make an admissions committee feel.

This is the thesis of your entire application: *field-driven research questions*.

---

## 2. Where the field is, and where the gaps are

The camera-trap ML stack has largely converged:

- **Detection is solved enough.** MegaDetector is the default; nobody needs a
  new animal detector.
- **Global classifiers exist.** SpeciesNet (Google, 2025) covers ~2,000
  species; BioCLIP covers 450K+ taxa with taxonomy-aware representations.
- **Foundation-model features beat task-specific CNNs.** You demonstrated this
  yourself: DINOv2 +3.9 macro-F1 over EfficientNet-B0 under identical conditions.

So "train a classifier on camera-trap images" is **not** a research
contribution in 2026. The open problems are all about what happens *after*
you have a model:

**Gap 1 — Generalisation across sites.** Beery et al.'s *Recognition in Terra
Incognita* (2018) is nearly a decade old and the problem is not solved. Models
still degrade at new camera stations. Your cropping ablation is a small,
concrete data point in exactly this area.

**Gap 2 — The long tail is where conservation value lives.** Models are
excellent at abundant species and poor at rare ones — and rare species are the
ones ecologists actually need. Pangolin, fishing cat, hispid hare: precisely the
classes your dataset is thinnest on.

**Gap 3 — Open-set recognition is largely ignored.** Almost every deployed
system assumes a closed species list. Real forests contain animals outside any
roster. You implemented a Mahalanobis-distance detector for this; it is
under-researched relative to its practical importance.

**Gap 4 — Calibration and trust.** Ecologists need to know when to believe the
model. Very little camera-trap work reports calibration error. You do.

**Gap 5 — The Global South data gap.** Nearly all public camera-trap datasets
are North American, African, or Southeast Asian. **There is no major public
Indian camera-trap benchmark.** This is a genuine hole in the field, and you
are standing in it with an NGO partnership.

---

## 3. Five thesis directions, ranked

### A. Cross-site generalisation for tropical camera traps ★ strongest fit
**Question:** why do camera-trap classifiers fail at unseen stations, and what
representation choices fix it?
**Approach:** location-disjoint evaluation across Kaziranga stations; compare
whole-frame vs. cropped input, supervised vs. self-supervised features,
background-invariance objectives.
**Why you:** you already measured a piece of this (+0.062 F1 on barking deer
from cropping alone) and `08_train_advanced.py --groups-csv` already implements
site-disjoint splitting.
**Fit:** Beery (MIT), Perona (Caltech), Berger-Wolf (OSU).

### B. Few-shot and long-tailed recognition for rare species ★ highest conservation value
**Question:** can a species be recognised reliably from 20 images instead of 400?
**Approach:** prototype-based heads, metric learning, taxonomy-guided priors,
synthetic augmentation. Evaluate specifically on rare classes rather than macro
averages.
**Why you:** your pangolin/binturong classes are naturally data-starved, and
you already implemented a prototype head that degrades gracefully.
**Fit:** Imageomics Institute; anyone doing few-shot fine-grained recognition.

### C. Open-set recognition for biodiversity monitoring ★ most novel
**Question:** how should a monitoring system behave when it meets a species it
was never trained on?
**Approach:** compare softmax thresholding, Mahalanobis distance, energy-based
scores and kNN-density on real camera-trap data; measure the ecological cost of
false species records.
**Why you:** already implemented and tested; genuinely under-studied.
**Fit:** strong in ML-methods labs; distinctive because the motivation is real.

### D. Taxonomy-aware hierarchical classification — *deliberately unbuilt*
**Question:** should a model that cannot identify the species still commit to
the genus or family?
**Approach:** hierarchical output head over order → family → genus → species,
with confidence-dependent abstention at the right taxonomic level. An ecologist
can use "some deer species" — a wrong species name is worse than useless.
**Note:** I intentionally did **not** implement this. It is the cleanest
self-contained novel contribution left in your project, and it should be *your*
work, in your thesis or your first paper.
**Fit:** BioCLIP-adjacent work; Imageomics.

### E. An Indian camera-trap benchmark ★ highest long-term impact, lowest ML novelty
**Question:** what does a public, well-documented Kaziranga benchmark unlock?
**Approach:** with Balipara, curate and release a labelled dataset with site and
time metadata, plus baselines.
**Why it matters:** datasets get cited for a decade. This is how you become a
known name in a subfield at 23.
**Caveat:** dataset papers are less valued by pure-ML committees, more valued by
ecology/interdisciplinary ones. Consider it a companion to A–D, not a
replacement.

**My recommendation:** lead with **A**, mention **C** as a secondary interest,
and hold **D** as "what I want to do next." That reads as focused rather than
scattered.

---

## 4. Target labs and programmes

### Tier 1 — direct topical match

| Person / group | Where | Why |
|---|---|---|
| **Sara Beery** | MIT EECS / CSAIL | The closest match in the world to your project. Founding director of CV4Ecology. |
| **Tanya Berger-Wolf** | Ohio State | Directs the NSF **Imageomics Institute** and the AI & Biodiversity Change (ABC) Global Center. |
| **Pietro Perona** | Caltech | Co-created CV4Ecology; foundational camera-trap CV work. |
| **Imageomics Institute** | OSU + partners | Whole institute for AI-on-organismal-imagery; multiple affiliated faculty. |
| **Cascadia Wildlife Lab** | Oregon State + USDA FS | Camera-trap and bioacoustic AI, explicitly applied. |

### Tier 2 — strong ML with environmental application
Edinburgh (MSc AI — one year, strong ML, good for Indian applicants) ·
ETH Zurich (Environmental Sciences / ML; excellent, free-ish tuition) ·
Wageningen (top-ranked environmental, quantitative ecology) ·
UBC / Alberta (Canadian ML strength + conservation) ·
Oxford / Cambridge (WildCRU at Oxford is conservation-focused).

### Tier 3 — India-based, worth listing
IISc (CSA / CES — the Centre for Ecological Sciences does camera-trap work) ·
IITs with vision groups · WII (Wildlife Institute of India) collaborations ·
Ashoka / Krea for interdisciplinary environmental studies.

**Practical note:** for the US, a strong masters application to a lab like
Beery's is realistic; direct PhD admission from an Indian bachelors is possible
but competitive. A funded MS → PhD path, or a research-assistant year, is a very
common and effective route.

---

## 5. Publication targets

Getting anything published before applying is a large advantage. Realistic
targets, roughly in order of accessibility:

| Venue | Format | Why it fits |
|---|---|---|
| **CV4Animals @ CVPR** | 4-page workshop paper | Explicitly for this work; 2,500-researcher community; outstanding papers invited to an IJCV special issue. Next edition: CVPR 2026. |
| **CV4Ecology / CV4Science workshops** | short paper / poster | Same community, lower bar |
| **Ecological Informatics** | journal | Publishes applied camera-trap ML (the "bag of tricks" long-tail paper is here) |
| **Remote Sensing in Ecology & Conservation** | journal | Applied, ecology-facing |
| **Methods in Ecology & Evolution** | journal | High prestige in ecology; loves tool papers |
| **WILDLABS** | community post | Not peer-reviewed, but genuinely read by practitioners — and fast |

**Most realistic first paper:** a CV4Animals workshop submission on your
cropping-and-generalisation ablation, once you have the Balipara data and a
site-disjoint result. 4 pages, real deployment context, honest negative results
about domain gap — that is a publishable workshop paper.

---

## 6. What to do in the next six months

**Now → dataset arrives**
- Run the LILA domain-gap evaluation. **This single number is your most
  application-relevant result**: "95.1% on curated photographs, X% on real
  camera-trap frames."
- Expand to 31 species; run the data audit; publish the repo cleanly on GitHub
  with a proper README (admissions committees do look).

**When Balipara data arrives**
- Site-disjoint evaluation immediately. Report the drop honestly.
- Add empty/human/vehicle; retrain; deploy the batch tool for their actual use.
- This is the moment your project becomes a *deployment*, not a *project*.

**Then**
- Implement the hierarchical taxonomic head (direction D) — your novel bit.
- Write the 4-page CV4Animals submission.
- Email 2–3 target professors with a short, specific message and a link to the
  repo. Not "I admire your work" — instead: "I reproduced the Terra Incognita
  effect on Indian camera-trap data; here is the number; I would like to work
  on this."

---

## 7. The honest framing that makes you distinctive

Most applicants to these labs are either strong ML students with no field
context, or ecologists who can use a pretrained model. You are neither.

You have:
1. A **real NGO partner** and a real park.
2. A **deployment**, not a notebook.
3. **Measured ablations** rather than assertions.
4. A demonstrated willingness to **report a lower number because it is truer**
   — you went from a claimed 98.4% to a defensible 95.1%.
5. Geography the field is missing: **Indian camera-trap data**.

Point 4 is the one that will make a good supervisor pay attention. Anyone can
report a high number. Very few undergraduates voluntarily explain why their
earlier, higher number was wrong.
