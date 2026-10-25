# SOP Material — raw ingredients, not a finished statement

**How to use this.** Do not copy these paragraphs. Admissions readers spot
polished-but-borrowed prose instantly, and a statement in someone else's voice
undoes the credibility this project earns you. Take the *facts*, the *arc*, and
the *arguments* — then write it as you talk.

Everything below is true and verifiable from your repo.

---

## 1. The single strongest thing you have

**Your accuracy went down, and that is the story.**

Your first system reported **98.4%** on three species. Your current one reports
**95.1%** on fourteen. The second number is far better work, and being able to
explain *why* demonstrates something most applicants cannot demonstrate:
that you understand the difference between a number and a result.

The earlier 98.4% was inflated by three things you later identified and fixed:

1. Only three species, chosen for being visually unmistakable (tiger, rhino,
   elephant — no two could plausibly be confused).
2. Near-duplicate images leaking between training and test sets, because
   scraped photos were not deduplicated.
3. Accuracy as the metric, which hides failure on under-represented classes.

**Why this belongs near the top of your SOP:** it shows self-correction without
supervision. Nobody made you find those flaws. Supervisors are choosing someone
they will trust to report results honestly for the next five years.

> **Draft sentence** (rewrite in your voice):
> "The most useful thing I learned from this project was why my first result was
> wrong. It reported 98.4% accuracy; the system that replaced it reports 95.1%,
> and I trust the second number far more."

---

## 2. Your research questions found you

This is the second-strongest point, and the one that maps you onto specific labs.

You did not select topics from a syllabus. Each problem arrived because
something in Assam did not work:

| What happened | The field's name for it |
|---|---|
| Model trained on web photos; real trap frames look nothing alike | **domain shift** |
| Confusion concentrated on sambar / hog deer / swamp deer / barking deer | **fine-grained classification** |
| 400 images for tiger, 259 for barking deer, almost none for pangolin | **long-tailed distribution** |
| Cropping the animal improved exactly the confusable classes and left tiger unchanged | **background shortcut learning / Terra Incognita** |
| A pangolin would be confidently labelled a wild boar | **open-set recognition** |
| "0.55 confidence" meant nothing without correction | **calibration** |

Sara Beery describes her research as addressing "domain shift, imperfect data
quality, fine-grained categories, and long-tailed distributions." **You met all
four before you knew they had names.** If you are applying anywhere near that
work, say so plainly — it is the most efficient sentence in your entire
application.

> **Draft sentence:**
> "I did not choose domain shift as a research interest. I ran into it because a
> model that scored 95% in testing had never seen a real camera-trap frame."

---

## 3. Concrete specifics to cite (all verifiable)

Use numbers, not adjectives. These are yours:

**Scale and setup**
- 14 species (expandable to 31), ~5,400 images, ~810 held-out test images
- Runs entirely on a MacBook Air M1 — no GPU, no cloud, no paid services
- Trainable parameters reduced from ~21,000,000 to ~5,400 by freezing the backbone

**Controlled ablations** (identical split, seed and protocol)
- EfficientNet-B0 features → **0.894** macro-F1
- DINOv2 features → **0.933** (+0.039 from representation alone)
- DINOv2 + detector crops → **0.951** (+0.018)

**The finding you should lead with**
Cropping's benefit was not uniform. It landed almost entirely on the classes
that were struggling:

| Species | Whole frame | Cropped | Δ |
|---|---|---|---|
| Barking deer | 0.884 | 0.946 | **+0.062** |
| Sloth bear | 0.934 | 0.991 | **+0.057** |
| Sambar | 0.870 | 0.914 | **+0.044** |
| Tiger | 0.975 | 0.975 | 0.000 |
| Rhinoceros | 0.952 | 0.950 | −0.002 |

**Why this is a real finding, not a number dump:** species that are
individually distinctive lose nothing when the background is removed, because
they were never relying on it. Species previously separated partly by *habitat
context* were forced onto morphology — and improved. That is direct evidence of
background shortcut learning, measured rather than asserted.

**Engineering judgement**
- Calibration reduced expected calibration error from 0.028 to 0.020, without
  changing a single prediction
- Open-set detector: flagged 100% of out-of-distribution inputs at a 2.3%
  false-positive rate on known species
- Errors are ecologically coherent — the model confuses the brown ungulates,
  exactly as a human observer does in poor light

---

## 4. The argument that shows you think like a practitioner

Use this. It separates you from applicants who only optimise metrics.

> A false record is more damaging than a missing one. An absent record is a
> gap; an erroneous species record propagates into occupancy estimates,
> distribution maps and downstream analyses for years. So the system is allowed
> to abstain.

And the technical point underneath it, which shows you understand *why* this is
hard:

> A confidence score cannot detect an unfamiliar species, because softmax is
> normalised over the classes the model already knows. An animal outside the
> roster can still produce a confident-looking score. Detecting that requires
> measuring distance in feature space, not reading the output layer.

That second paragraph is the most technically sophisticated thing you can say
briefly, and it is genuinely your implementation.

---

## 5. Structural arc for the statement

A shape that works, roughly 900–1,100 words:

**Opening (~100 words).** Concrete and specific. Not "since childhood I have
loved wildlife." Something like: the moment you realised the model was reading
grass instead of rhinos. Land in a real place — Kaziranga, camera traps,
Balipara.

**The project and the correction (~300 words).** What you built; the 98.4% →
95.1% story; the three flaws you found and fixed. This is your credibility.

**The research questions (~250 words).** How the practical failures mapped onto
open problems — domain shift, long tail, open set. Show you read the literature
*after* meeting the problem: Beery et al. 2018 on Terra Incognita, the
foundation-model shift, why detection-then-classification is standard.

**What you want to work on (~200 words).** Be specific and bounded. Lead with
cross-site generalisation; mention taxonomy-aware hierarchical classification
as the thing you deliberately left unbuilt because you want to do it properly.
Naming something you chose *not* to rush is a strong signal.

**Fit (~150 words).** Name the lab, the person, the specific paper or dataset,
and what you would contribute — including the Indian data nobody else has.

**Close (~100 words).** Short. What you want to be doing in five years, stated
plainly.

---

## 6. Things to avoid

- **"Passion for wildlife since childhood."** Every conservation applicant
  writes this. Your camera-trap ablation is worth more than any childhood story.
- **Overclaiming deployment.** You have a working system that has never seen a
  real Kaziranga frame. Say exactly that — it is more impressive than
  overstatement, and any supervisor will spot the gap immediately.
- **Listing technologies.** "PyTorch, DINOv2, MegaDetector, FastAPI" tells them
  nothing. What you *concluded* using them does.
- **Apologising for the M1.** Running on a laptop is a constraint you turned
  into a design decision. Frame it as engineering judgement, which it was.
- **Vague future plans.** "I want to use AI for conservation" is weak. "I want
  to work on why camera-trap classifiers fail at unseen stations" is strong.

---

## 7. Answers to the questions you will actually be asked

**"Why is your accuracy lower than published work?"**
Because it is measured differently. 14 species instead of 3, deduplicated data,
and macro-F1 rather than accuracy so that failure on rare species cannot hide.
Published camera-trap numbers vary enormously with class count and split
protocol; mine are on a location-random split of curated photographs, and I
expect them to drop on real field data — which is exactly the experiment I want
to run next.

**"What would you do differently?"**
Start with the detection stage. I spent early effort tuning a classifier that
was partly reading backgrounds. Cropping first would have been worth more than
any hyperparameter I changed.

**"What is the weakest part of this work?"**
It has never been evaluated on real camera-trap imagery from the target site.
Everything I report is on human-composed photographs, and I expect a meaningful
drop. I built the evaluation script for that before I had the data, because the
number matters more than the current one.

**"Why DINOv2 rather than fine-tuning?"**
Two reasons. Empirically it beat EfficientNet-B0 features by 3.9 macro-F1
points under identical conditions. Structurally, freezing the backbone reduced
trainable parameters from ~21M to ~5,400, which removed the overfitting that
made my earlier attempts unstable — and it meant the whole thing ran on a
laptop.

---

## 8. One-paragraph version (for emails to professors)

Adapt, do not send verbatim:

> I am an undergraduate working with the Balipara Foundation on automated
> species identification for camera traps in Kaziranga National Park, Assam. I
> built a 14-species classifier using frozen DINOv2 features behind MegaDetector
> (0.951 macro-F1), and ran ablations showing that cropping to the detected
> animal improves precisely the visually confusable ungulates (+0.062 F1 on
> barking deer) while leaving distinctive species unchanged — a direct,
> measured instance of the background-shortcut problem described in Recognition
> in Terra Incognita. I am now measuring the domain gap between curated
> photographs and real camera-trap frames, and I would like to work on why these
> models fail at unseen camera stations. There is very little public Indian
> camera-trap data, and I have a partnership that could change that. Repository:
> [link].

Six sentences. A specific finding, a named connection to the literature, a
concrete next question, and something only you can offer. That is enough.

---

## 9. Before you send anything

- [ ] Repo public, clean README, no data folders committed
- [ ] LILA domain-gap number obtained (this is the sentence that makes the email)
- [ ] Screenshots of the working system in the README
- [ ] A one-page PDF summary of results
- [ ] Balipara contact willing to confirm the collaboration
- [ ] Every number in your SOP traceable to a file in the repo
