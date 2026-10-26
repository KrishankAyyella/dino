"""
exp07b_speciesnet.py -- Experiment 7b: Google SpeciesNet predictions vs the Dino probe on the same images
==========================================================================================================
Step 1 (separate venv .venv_sn, CPU):
  python -m speciesnet.scripts.run_model --model <kagglehub google/speciesnet/pyTorch/v4.0.1a/1> \
      --filepaths_txt data/exp07b/images.txt --predictions_json data/exp07b/speciesnet.json --nogeofence --bypass_prompts
  (--nogeofence: no country prior, matching our location-free classifier.)  Images = the 587 LILA animal-labelled frames of
  exp08 (full frames; SpeciesNet runs its own detector + classifier) and 200 random iNat test crops.
Step 2 (this script, main venv): score SpeciesNet's final taxonomic prediction at species / genus / family / order level against
  the truth, next to the Dino probe (clean_mlp, MDv5a crops) on the same frames, and the Dino probe's own tree answer.
  SpeciesNet rolls its answer up to a coarser rank when unsure ("bear family"), which is its form of taxonomy-aware abstention.
Outputs: experiments/exp07b_speciesnet/results.json, experiments/exp07b_speciesnet.png
"""
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp07b_speciesnet"
out.mkdir(exist_ok=True)
tax = load_taxonomy()
classes = sorted(tax)
ALIAS = {"cetartiodactyla": "artiodactyla"}      # SpeciesNet merges whales into the order name
SYN = {"rucervus duvaucelii": {"cervus duvaucelii", "rucervus duvaucelii"},
       "urva auropunctata": {"urva auropunctata", "herpestes auropunctatus"},
       "urva edwardsii": {"urva edwardsii", "herpestes edwardsii"},
       "lutrogale perspicillata": {"lutrogale perspicillata"},
       "arctonyx collaris": {"arctonyx collaris"}}
preds = {p["filepath"]: p for p in json.load(open(DATA / "exp07b/speciesnet.json"))["predictions"]}


def parse(label):
    """uuid;class;order;family;genus;species;common -> dict of ranks"""
    f = (label or "").split(";")
    f += [""] * (7 - len(f))
    return {"class": f[1], "order": ALIAS.get(f[2], f[2]), "family": f[3], "genus": f[4],
            "species": f"{f[4]} {f[5]}".strip() if f[5] else "", "common": f[6]}


def truth_ranks(c):
    t = tax[c]
    return {"order": t["order"].lower(), "family": t["family"].lower(), "genus": t["genus"].lower(),
            "species": t["scientific"].lower()}


def level_scores(pred_label, c):
    """deepest rank at which the (possibly coarse) prediction is correct; also 'wrong' if it contradicts."""
    p = parse(pred_label)
    t = truth_ranks(c)
    sp_ok = p["species"] and (p["species"] == t["species"] or p["species"] in SYN.get(t["species"], set()))
    gen_ok = p["genus"] and p["genus"] == t["genus"]
    fam_ok = p["family"] and p["family"] == t["family"]
    ord_ok = p["order"] and p["order"] == t["order"]
    if sp_ok or (p["genus"] == "" and False):
        return "species"
    if gen_ok and not p["species"]:
        return "genus"                      # correct but coarser (genus-level answer)
    if fam_ok and not p["genus"]:
        return "family"
    if ord_ok and not p["family"]:
        return "order"
    if p["order"] == "" and p["class"] in ("", "mammalia"):
        return "class_or_above"             # 'mammal' / 'animal' / 'blank' etc.
    return "wrong"


rows = []
for fp_, p in preds.items():
    if "/lila_eval/raw/" in fp_:
        dom, c = "lila", Path(fp_).parent.name
    else:
        dom, c = "inat", Path(fp_).parent.name
    # this SpeciesNet version stores the ensemble result per detection ("processed_classification", already rolled up
    # to a coarser rank when unsure); an image's answer = the highest-confidence detection (conf >= 0.1) that has one
    dd = sorted([d for d in p.get("detections", []) if d.get("conf", 0) >= 0.1 and "processed_classification" in d],
                key=lambda d: -d["conf"])
    lab = dd[0]["processed_classification"]["class"] if dd else None
    sc = dd[0]["processed_classification"]["score"] if dd else None
    rows.append({"file": fp_, "domain": dom, "class": c, "pred": lab, "score": sc,
                 "level": level_scores(lab, c)})
res = {"n": {d: sum(r["domain"] == d for r in rows) for d in ("lila", "inat")}, "speciesnet": {}}
for d in ("lila", "inat"):
    rr = [r for r in rows if r["domain"] == d]
    cnt = {k: sum(r["level"] == k for r in rr) / len(rr) for k in
           ("species", "genus", "family", "order", "class_or_above", "wrong")}
    res["speciesnet"][d] = {"share_by_answer_level": cnt,
                            "species_level_accuracy": cnt["species"],
                            "correct_at_any_level": 1 - cnt["wrong"] - cnt["class_or_above"],
                            "species_acc_among_species_level_answers":
                                cnt["species"] / max(1e-9, cnt["species"] + sum(
                                    r["level"] == "wrong" and parse(r["pred"])["species"] != ""
                                    for r in rr) / len(rr)),
                            "n": len(rr)}
    # per-class species-level accuracy for lila
    if d == "lila":
        res["speciesnet"][d]["per_class_species_acc"] = {
            c: float(np.mean([r["level"] == "species" for r in rr if r["class"] == c]))
            for c in sorted({r["class"] for r in rr})}

# ---- Dino probe on the same frames (MDv5a crops from exp08) ---------------------------------
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
LV = ["species", "genus", "family", "order"]
dino = {}
crop_dir = DATA / "exp08/crops/v5a"
lil = [r for r in rows if r["domain"] == "lila"]
fl = {Path(f).name: f for f in glob.glob(str(crop_dir / "*/*.jpg"))}
files = [fl[Path(r["file"]).name] for r in lil if Path(r["file"]).name in fl]
keep = [r for r in lil if Path(r["file"]).name in fl]
X = extract_features(files, "exp08_v5a", BACKBONE, "eval")
P = B.logits(X).argmax(1)
yt = np.array([classes.index(r["class"]) for r in keep])
dino["lila_frames_with_mdv5a_crop"] = len(keep)
dino["lila_species_accuracy_on_detected"] = float((P == yt).mean())
dino["lila_species_accuracy_of_all_frames"] = float((P == yt).sum() / len(lil))
# SpeciesNet on exactly the same detected frames
sn_same = [r for r in keep]
dino["speciesnet_species_accuracy_same_frames"] = float(np.mean([r["level"] == "species" for r in sn_same]))
dino["speciesnet_correct_any_level_same_frames"] = float(np.mean([r["level"] in ("species", "genus", "family", "order")
                                                                  for r in sn_same]))
res["dino_clean_probe"] = dino
res["notes"] = ["SpeciesNet knows ~2,500 labels incl. all/most roster species; Dino knows 32. SpeciesNet gets whole frames and "
                "its own detector; Dino gets MDv5a crops. Geofence disabled for both.",
                "Truth labels are LILA sequence-level labels (noisy). Synonym handling for SpeciesNet names is a small manual table."]
jdump({"rows": rows[:5], **res}, out / "results.json")

plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
order = ["species", "genus", "family", "order", "class_or_above", "wrong"]
cols = [PAL["blue"], PAL["aqua"], PAL["yellow"], PAL["orange"], PAL["ink2"], PAL["red"]]
for i, d in enumerate(("lila", "inat")):
    left = 0
    for k, c in zip(order, cols):
        v = res["speciesnet"][d]["share_by_answer_level"][k]
        ax[0].barh(i, v, left=left, color=c, label=k.replace("_", " ") if i == 0 else None)
        if v > 0.04:
            ax[0].text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += v
ax[0].set_yticks([0, 1], [f"LILA frames (n={res['n']['lila']})", f"iNat crops (n={res['n']['inat']})"])
ax[0].set_xlim(0, 1)
ax[0].set_title("SpeciesNet: level of its (rolled-up) answer vs truth")
ax[0].legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
lab = ["SpeciesNet\n(whole frame)", "Dino probe\n(MDv5a crop)"]
a = [dino["speciesnet_species_accuracy_same_frames"], dino["lila_species_accuracy_on_detected"]]
ax[1].bar(range(2), a, color=[PAL["violet"], PAL["blue"]])
for i, v in enumerate(a):
    ax[1].text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
ax[1].set_xticks(range(2), lab)
ax[1].set_ylim(0, 1)
ax[1].set_title("Species-level correct, LILA frames with a MDv5a crop")
fig.tight_layout()
savefig(fig, "exp07b_speciesnet.png")
print(json.dumps(res, indent=1)[:3000])
