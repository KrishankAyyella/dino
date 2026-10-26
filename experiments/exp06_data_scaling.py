"""
exp06_data_scaling.py -- Experiment 6: how many images per class does it take?
==============================================================================
Macro-F1 versus training images per class, 3 seeds (seed controls the per-class subsample AND the
MLP initialisation), frozen DINOv2 ViT-S/14 features + MLP(256), all heads trained on cached features.

Curve A  iNaturalist crops, 32 classes. n/class in {5,10,25,50,100,200,max}; max = whatever the
         train split holds (<= ~280; iNaturalist cannot go higher with this download).
         Evaluated in-domain (iNat test split) AND on the LILA field frames (14 classes with >=20 crops).
Curve B  LILA field crops (pool of 6 abundant species, see 00c_fetch_pool.py), camera-disjoint test
         (30% of cameras held out, fixed). n/class in {25,100,250,500,1000,2000,max}.
         B-pooled additionally adds the full iNaturalist train crops of the same 6 species.
Curve B is a 6-way problem (easier than 32-way): compare the shape, not the absolute level.
Outputs: experiments/exp06_data_scaling/results.json, experiments/exp06_data_scaling.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp06_data_scaling"
out.mkdir(exist_ok=True)
SEEDS = (0, 1, 2)


def subsample(y, n, rng, allowed=None):
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        idx.append(rng.choice(pool, size=min(n, len(pool)), replace=False))
    return np.concatenate(idx)


# ============================ curve A ===========================================
Xb, yb, classes = load08("../data/crops", "base")
itr, ival, ite = inat_split(yb)
K = lila_set("eval")
yK = np.array([classes.index(n) for n in K["name"]])
SIZES_A = [5, 10, 25, 50, 100, 200, "max"]
A = []
for n in SIZES_A:
    for s in SEEDS:
        rng = np.random.default_rng(s)
        sel = itr[subsample(yb[itr], 10 ** 6 if n == "max" else n, rng)]
        h = MLPHead(seed=s).fit(Xb[sel], yb[sel], len(classes))
        pi = h.logits(Xb[ite]).argmax(1)
        pk = h.logits(K["X"]).argmax(1)
        A.append({"n_per_class": n, "n_train": int(len(sel)), "seed": s,
                  "inat_acc": float((pi == yb[ite]).mean()), "inat_macro_f1": macro_f1(yb[ite], pi),
                  "lila_acc": float((pk == yK).mean()),
                  "lila_macro_f1": macro_f1(yK, pk, 20)})
    print("A", n, flush=True)

# ============================ curve B ===========================================
pool_dir = DATA / "lila_pool"
Bres, pool_info = [], {}
if (pool_dir / "crops").exists():
    cp, fp_, yp0 = list_images(pool_dir / "crops")
    meta = pd.read_csv(pool_dir / "meta.csv").set_index("id")
    ids = [Path(f).stem for f in fp_]
    m = meta.loc[ids].reset_index()
    Xp = extract_features(fp_, "lila_pool", BACKBONE, "eval")
    yp = np.array([classes.index(cp[i]) for i in yp0])
    loc = m["location"].values
    rngc = np.random.default_rng(SEED)
    ulocs = np.unique(loc)
    test_locs = set(rngc.choice(ulocs, size=int(0.3 * len(ulocs)), replace=False))
    te_mask = np.array([l in test_locs for l in loc])
    tr_all, te_p = np.where(~te_mask)[0], np.where(te_mask)[0]
    pool_info = {"classes": cp, "n_crops": int(len(yp)), "n_cameras": int(len(ulocs)),
                 "n_test_cameras": len(test_locs), "n_test": int(len(te_p)),
                 "available_train_per_class": {c: int((yp[tr_all] == classes.index(c)).sum()) for c in cp}}
    ints = np.isin(yb[itr], [classes.index(c) for c in cp])
    Xi6, yi6 = Xb[itr][ints], yb[itr][ints]
    SIZES_B = [25, 100, 250, 500, 1000, 2000, "max"]
    for n in SIZES_B:
        for s in SEEDS:
            rng = np.random.default_rng(s)
            sel = tr_all[subsample(yp[tr_all], 10 ** 6 if n == "max" else n, rng)]
            row = {"n_per_class": n, "n_train": int(len(sel)), "seed": s}
            h = MLPHead(seed=s).fit(Xp[sel], yp[sel], len(classes))
            p = h.logits(Xp[te_p]).argmax(1)
            row["lila_only"] = {"acc": float((p == yp[te_p]).mean()), "macro_f1": macro_f1(yp[te_p], p)}
            h = MLPHead(seed=s).fit(np.concatenate([Xp[sel], Xi6]), np.r_[yp[sel], yi6], len(classes))
            p = h.logits(Xp[te_p]).argmax(1)
            row["lila_plus_inat"] = {"acc": float((p == yp[te_p]).mean()),
                                     "macro_f1": macro_f1(yp[te_p], p)}
            Bres.append(row)
        print("B", n, flush=True)
    # iNat-only reference on the same camera-disjoint pool test
    h = MLPHead(seed=0).fit(Xi6, yi6, len(classes))
    p = h.logits(Xp[te_p]).argmax(1)
    pool_info["inat_only_reference"] = {"acc": float((p == yp[te_p]).mean()),
                                        "macro_f1": macro_f1(yp[te_p], p)}
res = {"seeds": list(SEEDS), "A_inat": A, "B_lila_pool": Bres, "pool": pool_info}
jdump(res, out / "results.json")


# ============================ figure ============================================
def curve(rows, key, sub=None):
    ns = []
    for r in rows:
        if r["n_per_class"] not in ns:
            ns.append(r["n_per_class"])
    mu, sd = [], []
    for n in ns:
        rr = [r for r in rows if r["n_per_class"] == n]
        v = [(r[sub][key] if sub else r[key]) for r in rr]
        mu.append(np.mean(v))
        sd.append(np.std(v, ddof=1))
    return ns, np.array(mu), np.array(sd)


plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))


def xval(rows, ns, ncls_fn):
    out_ = []
    for n in ns:
        rr = [r for r in rows if r["n_per_class"] == n]
        out_.append(np.mean([r["n_train"] for r in rr]) / ncls_fn)
    return np.array(out_)


ns, mu, sd = curve(A, "inat_macro_f1")
x = xval(A, ns, len(classes))
ax[0].errorbar(x, mu, sd, color=PAL["blue"], marker="o", ms=4, capsize=2, label="iNaturalist test (in-domain)")
ns2, mu2, sd2 = curve(A, "lila_macro_f1")
ax[0].errorbar(x, mu2, sd2, color=PAL["orange"], marker="o", ms=4, capsize=2, label="LILA field frames")
ax[0].set_xscale("log")
ax[0].set_xlabel("training images per class (mean; 'max' = all available)")
ax[0].set_ylabel("macro-F1")
ax[0].set_ylim(0, 1)
ax[0].set_title("A: iNaturalist-trained, 32 classes")
ax[0].legend(fontsize=8, loc="lower right")
if Bres:
    nsb, mub, sdb = curve(Bres, "macro_f1", "lila_only")
    xb_ = xval(Bres, nsb, len(pool_info["classes"]))
    ax[1].errorbar(xb_, mub, sdb, color=PAL["orange"], marker="o", ms=4, capsize=2, label="LILA frames only")
    _, mup, sdp = curve(Bres, "macro_f1", "lila_plus_inat")
    ax[1].errorbar(xb_, mup, sdp, color=PAL["violet"], marker="s", ms=4, capsize=2, label="LILA + all iNat of the 6 species")
    ax[1].axhline(pool_info["inat_only_reference"]["macro_f1"], color=PAL["blue"], ls="--", lw=1,
                  label="iNat only (zero field images)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("training field images per class")
    ax[1].set_ylim(0, 1)
    ax[1].set_title(f"B: LILA pool, {len(pool_info['classes'])} species, held-out cameras")
    ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "exp06_data_scaling.png")
print(json.dumps({"A": [(r["n_per_class"], round(r["lila_macro_f1"], 3)) for r in A[::3]]}))
