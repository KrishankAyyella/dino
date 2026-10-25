# What to test the system on

Your model now knows **32 species**. Testing it well means picking images that
prove it works rather than images that flatter it.

---

## The rule

Your model trained on **iNaturalist** photos and **LILA** camera-trap frames.
So for a clean demo:

- ❌ **Don't test on iNaturalist** — that's the training distribution.
- ❌ **Don't test on LILA** — that went into training too (`--extra-data`).
- ✅ **Do test on Wikimedia Commons**, news/NGO camera-trap photos, or your own
  photos. Different source, defensible answer if anyone asks.

---

## 1. The five-image demo sequence

Run these in order — it builds an argument rather than just showing outputs.

| # | Upload | What it proves |
|---|---|---|
| 1 | Clear **tiger** or **rhino** | Baseline. Both score >0.97 F1. Establishes confidence. |
| 2 | A **small/off-centre animal** in a wide frame | Detection earns its place — box appears, crop zooms, correct ID. |
| 3 | **Sambar vs hog deer vs barking deer** | Fine-grained discrimination on genuinely confusable species. |
| 4 | **Empty landscape**, no animal | Blank-frame rejection — the feature the NGO cares about most. |
| 5 | **A species NOT in your 32** (see below) | "Unknown species" — the open-set detector. |

Images 4 and 5 are what separate this from a class project.

---

## 2. Testing the "unknown species" feature

This is your most impressive capability and needs the right input. Upload an
animal your model was **never trained on** — it should say *Outside known set*
rather than confidently guessing.

Good choices (all plausible in Indian forests, none in your 32):

| Species | Commons category |
|---|---|
| Indian peafowl / any bird | https://commons.wikimedia.org/wiki/Category:Pavo_cristatus |
| Nilgai | https://commons.wikimedia.org/wiki/Category:Boselaphus_tragocamelus |
| Chital (spotted deer) | https://commons.wikimedia.org/wiki/Category:Axis_axis |
| Blackbuck | https://commons.wikimedia.org/wiki/Category:Antilope_cervicapra |
| Indian wolf | https://commons.wikimedia.org/wiki/Category:Canis_lupus_pallipes |
| Monitor lizard | https://commons.wikimedia.org/wiki/Category:Varanus_bengalensis |

> **Note:** chital is a *hard* unknown — it's a deer among deer, so the detector
> may not flag it. Nilgai, a bird, or a lizard will demonstrate the feature more
> reliably. Try chital second; if it's caught, that's genuinely impressive.

If nothing gets flagged, raise the threshold: retrain with
`--openset-percentile 95` (more sensitive) instead of 99.

---

## 3. Commons categories for your 32 species

Pick the *awkward* photos in each category — rear views, half-occluded, distant,
poor light. Those are the ones worth showing.

**Tier 1**
tiger `Panthera_tigris_tigris` · rhino `Rhinoceros_unicornis` ·
elephant `Elephas_maximus` · leopard `Panthera_pardus_fusca` ·
wild water buffalo `Bubalus_arnee` · gaur `Bos_gaurus` · sambar `Rusa_unicolor` ·
swamp deer `Rucervus_duvaucelii` · hog deer `Axis_porcinus` ·
wild boar `Sus_scrofa` · barking deer `Muntiacus_muntjak` ·
rhesus macaque `Macaca_mulatta` · sloth bear `Melursus_ursinus` ·
golden jackal `Canis_aureus`

**Tier 2**
fishing cat `Prionailurus_viverrinus` · jungle cat `Felis_chaus` ·
leopard cat `Prionailurus_bengalensis` · large Indian civet `Viverra_zibetha` ·
small Indian civet `Viverricula_indica` · palm civet `Paradoxurus_hermaphroditus` ·
porcupine `Hystrix_indica` · small Indian mongoose `Urva_auropunctata` ·
grey mongoose `Urva_edwardsii` · hog badger `Arctonyx_collaris` ·
otter `Lutrogale_perspicillata` · capped langur `Trachypithecus_pileatus` ·
Assamese macaque `Macaca_assamensis` · Asiatic black bear `Ursus_thibetanus` ·
Indian hare `Lepus_nigricollis` · yellow-throated marten `Martes_flavigula` ·
binturong `Arctictis_binturong` · Chinese pangolin `Manis_pentadactyla`

URL pattern: `https://commons.wikimedia.org/wiki/Category:<name>`

---

## 4. Where the model is weakest — test these honestly

From your results, the classes most likely to fail:

| Class | F1 | Why it struggles |
|---|---|---|
| binturong | 0.836 | Only 241 images; arboreal, unusual poses |
| small Indian mongoose | 0.838 | Confused with grey mongoose |
| Indian porcupine | 0.845 | Precision 0.745 — it over-predicts porcupine |
| fishing cat | 0.857 | Only 179 images; looks like jungle cat |
| grey mongoose | 0.862 | Mutual confusion with small Indian mongoose |

Try one of these in front of a technical audience and explain *why* it's hard.
Knowing your model's weaknesses reads better than pretending it has none.

---

## 5. Batch demo (strong for the NGO)

More convincing than single uploads: drop ~50 mixed images (some empty, some
animals) in a folder and run:

```bash
python 09_batch_predict.py \
  --model models_advanced/probe_dinov2_vits14.joblib \
  --in ./demo_frames --out demo_results.csv --sort-into ./sorted
```

It prints how many empty frames were removed and sorts images into per-species
folders. Showing a field team "your 50 images are now sorted, and 30 of them
never needed looking at" lands harder than any accuracy figure.

---

## 6. Two things to say during the demo

> "These are Wikimedia Commons images — deliberately not iNaturalist or LILA,
> which is what the model trained on. I wanted it to fail if it was going to."

> "It scores 92% on curated photographs and 88.5% on real camera-trap frames.
> That 3.4-point gap is small, and I measured it before claiming anything about
> field performance."

That second line is now true and specific. It is the strongest sentence you have.
