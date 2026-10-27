"""
exp12_distill_bioclip.py -- PLAN 2.9: label-free distillation of BioCLIP 2 into the small DINOv2 head, on unlabelled site crops
================================================================================================================================
Teacher = BioCLIP 2 zero-shot (taxonomic-string prompts, restricted to the 32 roster species, softmax with tau). Unlabelled "site" images = the
camera-dense LILA crops (2,598, 161 cameras). Protocol (20 random camera splits, 3 head seeds each): the teacher labels the crops of HALF the
cameras (no field labels used), the student is trained on iNat train rows (hard labels, clean recipe) + those crops with teacher
pseudo-labels (confidence >= 0.5), and scored on the OTHER half cameras against the true LILA labels.
Compared: student base (no site data) | + self-training (own confident pseudo-labels, exp09 P11 style) | + distillation | teacher alone
(zero-shot) | BioCLIP 2 features + head trained on iNat. 'Cost' = student is 22 M params / laptop speed, teacher 304 M.
Outputs: experiments/exp12/results.json, experiments/exp12_distill_bioclip.png
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa
import open_clip
import torch
from torch.utils.data import DataLoader

seed_all()
out = EXP / "exp12"
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
model.eval()


class DS:
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        return preprocess(Image.open(self.files[i]).convert("RGB")), i


def bio_feats(files, tag, batch=32):
    FEATS.mkdir(parents=True, exist_ok=True)
    fp = FEATS / f"bioclip2__{tag}.npz"
    h = hashlib.md5("|".join(files).encode()).hexdigest()[:10]
    if fp.exists():
        d = np.load(fp)
        if str(d["h"]) == h:
            return d["X"]
    X = np.zeros((len(files), 768), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k, (x, idx) in enumerate(DataLoader(DS(files), batch_size=batch, num_workers=3)):
            X[idx.numpy()] = model.encode_image(x).float().numpy()
            if k % 10 == 0:
                print(tag, k * batch, "/", len(files), f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(fp, X=X, h=h)
    return X


tax = load_taxonomy()
classes = sorted(tax)
C = len(classes)
D = lila_set("dense")
yD = np.array([classes.index(n) for n in D["name"]])
cam = D["meta"]["location"].values
Xb_dense = bio_feats(D["files"], "lila_dense_full")
with torch.no_grad():
    t = [f"a photo of Animalia Chordata Mammalia {tax[c]['order']} {tax[c]['family']} {tax[c]['genus']} {tax[c]['scientific'].split()[1]}." for c in classes]
    Tx = model.encode_text(tok(t))
    Tx = (Tx / Tx.norm(dim=-1, keepdim=True)).numpy()
F = Xb_dense / np.linalg.norm(Xb_dense, axis=1, keepdims=True)
logit_scale = float(model.logit_scale.exp())
teacher_logits = F @ Tx.T * logit_scale
P_t = softmax(teacher_logits)

cls_o, files_o, yo = list_images(DATA / "crops")
Xo = load08("../data/crops", "base")[0]
aug = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
itr, ival, ite = inat_split(yo)
Xtr = np.concatenate([Xo[itr]] + [a[itr] for a in aug])
ytr = np.tile(yo[itr], 3)
Xd = D["X"]
rng = np.random.default_rng(SEED)
ul = np.unique(cam)
res = {"teacher_zero_shot_acc_all_dense": float((P_t.argmax(1) == yD).mean()), "n": int(len(yD)), "runs": []}
rows = []
base_heads = {}
for rep in range(20):
    a = np.isin(cam, rng.permutation(ul)[: len(ul) // 2])
    tr_site, te_site = np.where(a)[0], np.where(~a)[0]
    row = {"rep": rep, "n_site": int(len(tr_site)), "n_test": int(len(te_site)),
           "teacher_acc": float((P_t[te_site].argmax(1) == yD[te_site]).mean())}
    for s in range(3):
        if s not in base_heads:
            base_heads[s] = MLPHead(seed=s).fit(Xtr, ytr, C)
        hb = base_heads[s]
        pb = hb.logits(Xd[te_site]).argmax(1)
        row.setdefault("student_base", []).append(float((pb == yD[te_site]).mean()))
        # self-training: own confident pseudo-labels
        Pb = softmax(hb.logits(Xd[tr_site]))
        m = Pb.max(1) >= 0.9
        hs = MLPHead(seed=s).fit(np.r_[Xtr, Xd[tr_site][m]], np.r_[ytr, Pb.argmax(1)[m]], C)
        row.setdefault("self_training", []).append(float((hs.logits(Xd[te_site]).argmax(1) == yD[te_site]).mean()))
        row.setdefault("self_training_pl_precision", []).append(float((Pb.argmax(1)[m] == yD[tr_site][m]).mean()))
        # distillation: teacher confident pseudo-labels
        mt = P_t[tr_site].max(1) >= 0.5
        hd = MLPHead(seed=s).fit(np.r_[Xtr, Xd[tr_site][mt]], np.r_[ytr, P_t[tr_site].argmax(1)[mt]], C)
        row.setdefault("distilled", []).append(float((hd.logits(Xd[te_site]).argmax(1) == yD[te_site]).mean()))
        row.setdefault("distill_pl_precision", []).append(float((P_t[tr_site].argmax(1)[mt] == yD[tr_site][mt]).mean()))
        row.setdefault("distill_pl_n", []).append(int(mt.sum()))
    rows.append({k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in row.items()})
    print(rep, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
res["runs"] = rows
res["summary"] = {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))}
                  for k in ("teacher_acc", "student_base", "self_training", "distilled", "self_training_pl_precision", "distill_pl_precision", "distill_pl_n")}
# BioCLIP features + head trained on iNat (needs BioCLIP features of iNat crops: use the exp07 subset of 30/class)
fb = FEATS / "bioclip2__inat_subset30.npz"
jdump(res, out / "results.json")
plt = plt_style()
fig, ax = plt.subplots(figsize=(7.5, 4.3))
names = ["student_base", "self_training", "distilled", "teacher_acc"]
labs = ["small head\n(iNat only)", "+ self-training\n(own labels)", "+ distillation\n(BioCLIP 2 labels)", "BioCLIP 2\nzero-shot teacher"]
mu = [res["summary"][k]["mean"] for k in names]
sd = [res["summary"][k]["sd"] for k in names]
ax.bar(range(4), mu, yerr=sd, color=[PAL["ink2"], PAL["blue"], PAL["violet"], PAL["aqua"]], error_kw={"lw": 1, "capsize": 3})
for i, v in enumerate(mu):
    ax.text(i, v + 0.012, f"{v:.1%}", ha="center", fontsize=9)
ax.set_xticks(range(4), labs, fontsize=8)
ax.set_ylim(0.5, 0.85)
ax.set_ylabel("accuracy on held-out cameras (camera-dense set)")
ax.set_title("Label-free adaptation: distilling BioCLIP 2 into the small head")
fig.tight_layout()
savefig(fig, "exp12_distill_bioclip.png")
print(json.dumps(res["summary"], indent=1))
