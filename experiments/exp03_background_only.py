"""
exp03_background_only.py -- Experiment 3: how much species signal is in the background?
========================================================================================
We paint over every MegaDetector animal box (+6% margin, same margin as the crops) with
the ImageNet mean colour and give the *whole masked frame* to the same frozen DINOv2
ViT-S/14 + MLP(256) head. If accuracy is well above chance, the head can read habitat /
camera-station cues instead of the animal -- the "Terra Incognita" shortcut.

Settings
  iNaturalist (32 classes, the baseline 70/15/15 split):  crop head vs background-only head
  LILA field frames (random vs location-disjoint 60/20/20, 5 seeds): same two heads.
      Random split: background identifies the *camera*, and species are not spread evenly over
      cameras, so the shortcut pays. Location-disjoint: the shortcut should vanish.
Control for mask geometry: a gradient-boosted model on the detector boxes alone
(width, height, area, aspect, position, image aspect, #boxes), because the grey hole itself
can leak size/shape of the species even with no background used.
Chance = uniform (1/K) and majority-class rate on the same test set.
Outputs: experiments/exp03_background_only/results.json, experiments/exp03_background_only.png
"""
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp03_background_only"
out.mkdir(exist_ok=True)
MEAN = (124, 116, 104)
CONF, MARGIN = 0.2, 0.06


def read_dets(pattern):
    d = {}
    for fp in glob.glob(pattern):
        for line in open(fp):
            j = json.loads(line)
            d[j["file"]] = j
    return d


def boxes_of(j):
    return [x["bbox"] for x in j["detections"] if x["category"] == "1" and x["conf"] >= CONF]


def make_pre(root, dets):
    def pre(path, img):
        rel = str(Path(path).relative_to(root))
        W, H = img.size
        dr = ImageDraw.Draw(img)
        for x, y, w, h in boxes_of(dets[rel]):
            dr.rectangle([max(0, (x - MARGIN) * W), max(0, (y - MARGIN) * H),
                          min(W, (x + w + MARGIN) * W), min(H, (y + h + MARGIN) * H)], fill=MEAN)
        return img
    return pre


def geom(j):
    bs = boxes_of(j)
    W, H = j["size"]
    x, y, w, h = max(bs, key=lambda b: b[2] * b[3])
    return [w, h, w * h, (w * W) / (h * H), x + w / 2, y + h / 2, W / H, len(bs),
            sum(b[2] * b[3] for b in bs)]


def gboost(Xtr, ytr, Xte, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=seed)
    return m.fit(Xtr, ytr).predict(Xte)


def chance(ytr, yte):
    vals, c = np.unique(ytr, return_counts=True)
    maj = vals[c.argmax()]
    return {"uniform_acc": 1 / len(vals), "majority_acc": float((yte == maj).mean())}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - r) / d), float((c + r) / d)]


res = {"mask": f"animal boxes (conf>={CONF}, +{MARGIN:.0%} margin) filled with ImageNet-mean grey"}

# ======================= iNaturalist ======================================
dets = read_dets(str(DATA / "detections/inat_w*.jsonl"))
cls_c, files_c, yc = list_images(DATA / "crops")           # crops = frames with an animal box
raw_root = DATA / "inat_raw"
raw = [str(raw_root / c / (Path(f).stem + ".jpg")) for f, c in
       zip(files_c, [cls_c[i] for i in yc])]
# rename raw to the real extension if not .jpg (iNat saves .jpg)
Xcrop, ybase, classes = load08("../data/crops", "base")
assert len(Xcrop) == len(files_c) and (ybase == yc).all()
Xbg = extract_features(raw, "inat_bgmask", BACKBONE, "eval", pre=make_pre(raw_root, dets))
itr, ival, ite = inat_split(yc)
G = np.array([geom(dets[str(Path(r).relative_to(raw_root))]) for r in raw])


def head_acc(Xa, tr, te, seed=SEED):
    h = MLPHead(seed=seed).fit(Xa[tr], yc[tr], len(classes))
    p = h.logits(Xa[te]).argmax(1)
    return p


ino = {}
for name, Xa in (("crop", Xcrop), ("background_only", Xbg)):
    p = head_acc(Xa, itr, ite)
    ino[name] = {"acc": float((p == yc[ite]).mean()), "macro_f1": macro_f1(yc[ite], p),
                 "acc_ci95": wilson(int((p == yc[ite]).sum()), len(ite))}
pg = gboost(G[itr], yc[itr], G[ite])
ino["box_geometry_only"] = {"acc": float((pg == yc[ite]).mean()), "macro_f1": macro_f1(yc[ite], pg)}
ino["chance"] = chance(yc[itr], yc[ite])
ino["n_test"] = int(len(ite))
ino["n_classes"] = len(classes)
res["inat"] = ino
print("iNat", json.dumps(ino, indent=1), flush=True)

# ======================= LILA ============================================
L = lila_set("eval")
meta = L["meta"]
cnt = meta.groupby("class").agg(n=("file", "size"), locs=("location", "nunique"))
keep_cls = sorted(cnt[(cnt.n >= 20) & (cnt.locs >= 5)].index)
sel = meta["class"].isin(keep_cls).values
meta = meta[sel].reset_index(drop=True)
files = [f for f, s in zip(L["files"], sel) if s]
Xc = L["X"][sel]
lraw = [str(DATA / "lila_eval/raw" / Path(f).parent.name / Path(f).name) for f in files]
ldets = read_dets(str(DATA / "detections/lila_eval_w*.jsonl"))
lroot = DATA / "lila_eval/raw"
Xb = extract_features(lraw, "lila_bgmask", BACKBONE, "eval", pre=make_pre(lroot, ldets),
                      workers=3)
y = np.array([classes.index(c) for c in meta["class"]])
seq, loc = meta["sequence"].values, meta["location"].values
GL = np.array([geom(ldets[str(Path(r).relative_to(lroot))]) for r in lraw])
lres = {"classes": keep_cls, "n": int(len(y)), "runs": []}
for kind in ("random", "sequence", "location"):
    for seed in range(5):
        tr, va, te = make_folds(kind, y, seq, loc, seed)
        row = {"split": kind, "seed": seed, "n_test": int(len(te)), **chance(y[tr], y[te])}
        for name, Xa in (("crop", Xc), ("background_only", Xb)):
            h = MLPHead(seed=seed).fit(Xa[tr], y[tr], len(classes))
            p = h.logits(Xa[te]).argmax(1)
            row[name] = {"acc": float((p == y[te]).mean()), "macro_f1": macro_f1(y[te], p, 5)}
        pg = gboost(GL[tr], y[tr], GL[te], seed)
        row["box_geometry_only"] = {"acc": float((pg == y[te]).mean()),
                                    "macro_f1": macro_f1(y[te], pg, 5)}
        lres["runs"].append(row)
    print("LILA", kind, flush=True)
summ = {}
for kind in ("random", "sequence", "location"):
    rr = [r for r in lres["runs"] if r["split"] == kind]
    summ[kind] = {"majority_acc": float(np.mean([r["majority_acc"] for r in rr])),
                  "uniform_acc": rr[0]["uniform_acc"]}
    for h in ("crop", "background_only", "box_geometry_only"):
        for m in ("acc", "macro_f1"):
            v = np.array([r[h][m] for r in rr])
            summ[kind][f"{h}.{m}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
lres["summary"] = summ
res["lila"] = lres
jdump(res, out / "results.json")

# ======================= figure ==========================================
plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
names = [("crop", "animal crop", PAL["blue"]), ("background_only", "background only", PAL["orange"]),
         ("box_geometry_only", "box geometry only", PAL["aqua"])]
for j, (k, lab, col) in enumerate(names):
    v = ino[k]["acc"]
    ax[0].bar(j, v, color=col)
    ax[0].text(j, v + 0.012, f"{v:.1%}", ha="center", fontsize=8)
ax[0].axhline(ino["chance"]["uniform_acc"], color=PAL["ink2"], ls="--", lw=1)
ax[0].text(2.45, ino["chance"]["uniform_acc"] + 0.012, f"chance {ino['chance']['uniform_acc']:.1%}",
           ha="right", fontsize=7.5, color=PAL["ink2"])
ax[0].set_xticks(range(3), [n[1] for n in names], fontsize=8)
ax[0].set_ylim(0, 1.0)
ax[0].set_ylabel("test accuracy")
ax[0].set_title(f"iNaturalist ({ino['n_classes']} classes)")
kinds = ["random", "sequence", "location"]
for j, (k, lab, col) in enumerate(names):
    mu = [summ[s][f"{k}.acc"]["mean"] for s in kinds]
    sd = [summ[s][f"{k}.acc"]["sd"] for s in kinds]
    xs = np.arange(3) + (j - 1) * 0.26
    ax[1].bar(xs, mu, 0.24, yerr=sd, color=col, label=lab, error_kw={"lw": 1, "capsize": 2})
    for x_, v in zip(xs, mu):
        ax[1].text(x_, v + 0.015, f"{v:.0%}", ha="center", fontsize=7)
mj = [summ[s]["majority_acc"] for s in kinds]
ax[1].plot(np.arange(3), mj, "k--", lw=1, marker="_", ms=14, label="majority class")
ax[1].set_xticks(range(3), ["random", "sequence-disjoint", "location-disjoint"])
ax[1].set_ylim(0, 1.0)
ax[1].set_title(f"LILA field frames ({len(keep_cls)} classes, 5 seeds)")
ax[1].legend(fontsize=7.5, loc="upper right")
fig.tight_layout()
savefig(fig, "exp03_background_only.png")
