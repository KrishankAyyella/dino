"""
exp07_bioclip2.py -- Experiment 7a: BioCLIP 2 features / zero-shot on the same splits
=====================================================================================
BioCLIP 2 (imageomics/bioclip-2, ViT-L/14, open_clip) image features for the SAME crops, then
the SAME head (StandardScaler + MLP(256)) and the SAME protocols as the DINOv2 ViT-S/14 baseline:

  P1  iNaturalist test split (70/15/15, seed 42)                 in-domain
  P2  iNat-trained -> LILA field frames (classes with >=20 crops)   new-site transfer
  P3  LILA-only head, location-disjoint 60/20/20 (5 seeds)         exp02 folds
  P4  zero-shot BioCLIP 2 (no training): text prompts built from the species.yaml binomial / the
      full taxonomic string, on iNat test and LILA

Two caveats are stated in results.json: BioCLIP 2 was trained on iNaturalist-derived data (TreeOfLife-200M),
so P1/P2 training images may be in its pre-training set (favours BioCLIP); and its ViT-L is ~14x the
size of ViT-S/14.  SpeciesNet is in exp07b_speciesnet.py.
Outputs: experiments/exp07_bioclip2/results.json, experiments/exp07_bioclip2.png
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp07_bioclip2"
out.mkdir(exist_ok=True)
import open_clip
import torch
from torch.utils.data import DataLoader

torch.set_num_threads(4)
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
model.eval()


def bioclip_feats(files, tag, batch=32):
    fp = FEATS / f"bioclip2__{tag}.npz"
    h = hashlib.md5("|".join(files).encode()).hexdigest()[:10]
    if fp.exists():
        d = np.load(fp)
        if str(d["h"]) == h:
            return d["X"]
    from PIL import Image
    ds = ImgDSb(files)
    dl = DataLoader(ds, batch_size=batch, num_workers=3)
    X = np.zeros((len(files), 768), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k, (x, idx) in enumerate(dl):
            X[idx.numpy()] = model.encode_image(x).float().numpy()
            if k % 20 == 0:
                print(tag, k * batch, "/", len(files), f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(fp, X=X, h=h)
    return X


class ImgDSb:
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        return preprocess(Image.open(self.files[i]).convert("RGB")), i


# ---- data ------------------------------------------------------------------------
cls_c, files_c, yc = list_images(DATA / "crops")
classes = cls_c
Xd_inat, ybase, _ = load08("../data/crops", "base")
assert (ybase == yc).all()
itr, ival, ite = inat_split(yc)
K = lila_set("eval")
Xd_lila = K["X"]
yK = np.array([classes.index(n) for n in K["name"]])
# CPU budget: BioCLIP 2 ViT-L is ~14x DINOv2-S. Use ALL iNat test crops but only <=30 train crops per class and 400 random test crops for BOTH
# backbones (identical subset), i.e. a smaller training set than exp00's 70 % split.
rng_ = np.random.default_rng(SEED)
itr = np.concatenate([rng_.choice(itr[yc[itr] == c], size=min(30, int((yc[itr] == c).sum())), replace=False)
                      for c in range(len(classes))])
ite = np.sort(rng_.choice(ite, size=400, replace=False))     # random 400 of the 1,616 test crops
used = np.sort(np.r_[itr, ite])
Xb_full = np.zeros((len(files_c), 768), np.float32)
Xb_full[used] = bioclip_feats([files_c[i] for i in used], "inat_subset30")
Xb_inat = Xb_full
# LILA: <=50 crops per class (seeded), same subset for both backbones
sub = np.sort(np.concatenate([rng_.choice(np.where(K["name"] == c)[0],
                                          size=min(50, int((K["name"] == c).sum())), replace=False)
                              for c in np.unique(K["name"])]))
K = {"files": [K["files"][i] for i in sub], "name": K["name"][sub], "meta": K["meta"].iloc[sub].reset_index(drop=True),
     "X": K["X"][sub]}
Xd_lila = K["X"]
yK = np.array([classes.index(n) for n in K["name"]])
Xb_lila = bioclip_feats(K["files"], "lila_eval_sub50")

res = {"caveats": ["BioCLIP 2 pre-training (TreeOfLife-200M) includes iNaturalist data: P1/P2 may be favourable.",
                   "ViT-L/14 (304M params, 768-d) vs ViT-S/14 (22M, 384-d).",
                   "iNat training subset capped at 30 crops/class, 400 test crops for both backbones (CPU budget); test split = full 08 test split."],
       "model": "imageomics/bioclip-2 (open_clip)"}
feat = {"dinov2_vits14": (Xd_inat, Xd_lila), "bioclip2": (Xb_inat, Xb_lila)}
for name, (Xi, Xl) in feat.items():
    r = {}
    h = MLPHead().fit(Xi[itr], yc[itr], len(classes))
    p = h.logits(Xi[ite]).argmax(1)
    r["P1_inat_test"] = {"acc": float((p == yc[ite]).mean()), "macro_f1": macro_f1(yc[ite], p)}
    p = h.logits(Xl).argmax(1)
    r["P2_inat_to_lila"] = {"acc": float((p == yK).mean()), "macro_f1_support>=20": macro_f1(yK, p, 20)}
    meta = K["meta"]
    cnt = meta.groupby("class").agg(n=("file", "size"), locs=("location", "nunique"))
    keep = sorted(cnt[(cnt.n >= 20) & (cnt.locs >= 5)].index)
    sel = meta["class"].isin(keep).values
    m2 = meta[sel].reset_index(drop=True)
    y2 = yK[sel]
    runs = []
    for s in range(5):
        tr, va, te = make_folds("location", y2, m2["sequence"].values, m2["location"].values, s)
        hh = MLPHead(seed=s).fit(Xl[sel][tr], y2[tr], len(classes))
        pp = hh.logits(Xl[sel][te]).argmax(1)
        runs.append((float((pp == y2[te]).mean()), macro_f1(y2[te], pp, 5)))
    runs = np.array(runs)
    r["P3_lila_location_disjoint"] = {"acc_mean": float(runs[:, 0].mean()), "acc_sd": float(runs[:, 0].std(ddof=1)),
                                      "macro_f1_mean": float(runs[:, 1].mean()),
                                      "macro_f1_sd": float(runs[:, 1].std(ddof=1))}
    res[name] = r
    print(name, json.dumps(r), flush=True)

# ---- zero-shot ----------------------------------------------------------------------
tax = load_taxonomy()


def zs_text(c, mode):
    t = tax[c]
    sci = t["scientific"]
    if mode == "binomial":
        return f"a photo of {sci}."
    return f"a photo of Animalia Chordata Mammalia {t['order']} {t['family']} {t['genus']} {sci.split()[1]}."


zs = {}
with torch.no_grad():
    for mode in ("binomial", "taxonomic"):
        T = model.encode_text(tok([zs_text(c, mode) for c in classes]))
        T = T / T.norm(dim=-1, keepdim=True)
        for nm, Xi_, y_ in (("inat_test", Xb_inat[ite], yc[ite]), ("lila", Xb_lila, yK)):
            F = torch.from_numpy(Xi_)
            F = F / F.norm(dim=-1, keepdim=True)
            p = (F @ T.T).argmax(1).numpy()
            zs[f"{mode}.{nm}"] = {"acc": float((p == y_).mean()),
                                  "macro_f1": macro_f1(y_, p, 20 if nm == "lila" else 1)}
res["P4_zero_shot_bioclip2"] = zs
print(json.dumps(zs, indent=1))
jdump(res, out / "results.json")

# ---- figure -----------------------------------------------------------------------
plt = plt_style()
fig, ax = plt.subplots(figsize=(8.5, 4.2))
labs = ["P1 iNat test", "P2 iNat→LILA", "P3 LILA loc-disjoint", "P4 zero-shot iNat", "P4 zero-shot LILA"]
vals = {
    "DINOv2 ViT-S/14 + MLP": [res["dinov2_vits14"]["P1_inat_test"]["macro_f1"],
                              res["dinov2_vits14"]["P2_inat_to_lila"]["macro_f1_support>=20"],
                              res["dinov2_vits14"]["P3_lila_location_disjoint"]["macro_f1_mean"], np.nan, np.nan],
    "BioCLIP 2 features + MLP": [res["bioclip2"]["P1_inat_test"]["macro_f1"],
                                 res["bioclip2"]["P2_inat_to_lila"]["macro_f1_support>=20"],
                                 res["bioclip2"]["P3_lila_location_disjoint"]["macro_f1_mean"], np.nan, np.nan],
    "BioCLIP 2 zero-shot": [np.nan, np.nan, np.nan, zs["taxonomic.inat_test"]["macro_f1"],
                            zs["taxonomic.lila"]["macro_f1"]]}
for j, (k, c) in enumerate(zip(vals, (PAL["blue"], PAL["violet"], PAL["aqua"]))):
    xs = np.arange(5) + (j - 1) * 0.27
    ax.bar(xs, vals[k], 0.25, color=c, label=k)
    for x_, v in zip(xs, vals[k]):
        if not np.isnan(v):
            ax.text(x_, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
ax.set_xticks(range(5), labs, fontsize=8)
ax.set_ylabel("macro-F1")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, loc="lower left")
ax.set_title("DINOv2 ViT-S/14 vs BioCLIP 2 on identical crops and splits")
fig.tight_layout()
savefig(fig, "exp07_bioclip2.png")
