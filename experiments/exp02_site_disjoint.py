"""
exp02_site_disjoint.py -- Experiment 2: random vs sequence-disjoint vs location-disjoint
=========================================================================================
Question: how much of a camera-trap classifier's apparent accuracy is the split?
Data: the LILA crops (data/lila_eval, with location + sequence metadata), classes with
>= 20 crops and >= 5 cameras. Three ways to cut the SAME frames into 60/20/20
train/val/test (5 seeds each, stratified by class where possible):

  random      frames shuffled           -> burst frames and cameras straddle the cut
  sequence    whole sequences together  -> no burst leakage, cameras still shared
  location    whole cameras together    -> test cameras never seen in training

Heads (MLP(256) on frozen DINOv2 ViT-S/14 features, temperature on val):
  lila-only   trained on the LILA train part only
  inat+lila   iNaturalist train crops (+2 aug views) plus the LILA train part
  inat-only   no LILA in training at all (the test part is the same for every row)

Also runs the unmodified pipeline/08_train_advanced.py with --groups-csv (the repo's own
mechanism) for random vs location vs sequence, one seed, as a cross-check.
Outputs: experiments/exp02_site_disjoint/{results.json,08_*}, experiments/exp02_site_disjoint.png
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--set", default="eval", choices=["eval", "dense"],
                help="eval = 1-3 frames per camera (00_build_lila_eval); dense = many frames per camera (00e)")
ARGS = ap.parse_args()
TAG = "" if ARGS.set == "eval" else "_dense"
seed_all()
out = EXP / f"exp02_site_disjoint{TAG}"
out.mkdir(exist_ok=True)
MIN_IMG, MIN_LOC, MIN_TEST = 20, 5, 5

L = lila_set(ARGS.set)
meta = L["meta"]
cnt = meta.groupby("class").agg(n=("file", "size"), locs=("location", "nunique"))
keep_cls = sorted(cnt[(cnt.n >= MIN_IMG) & (cnt.locs >= MIN_LOC)].index)
sel = meta["class"].isin(keep_cls).values
meta, X = meta[sel].reset_index(drop=True), L["X"][sel]
files = [f for f, s in zip(L["files"], sel) if s]
Xn, _, classes = load08("../data/crops", "base")
y = np.array([classes.index(c) for c in meta["class"]])
loc, seq = meta["location"].values, meta["sequence"].values
print(f"{len(y)} crops, {len(keep_cls)} classes, {len(set(loc))} cameras, {len(set(seq))} sequences")

# iNat training pool (clean: train split only; base + 2 augmented views)
yi = load08("../data/crops", "base")[1]
itr, ival, ite = inat_split(yi)
Xi = np.concatenate([load08("../data/crops", t)[0][itr] for t in ("base", "aug0", "aug1")])
yi_tr = np.tile(yi[itr], 3)


def folds(kind, seed):
    return make_folds(kind, y, seq, loc, seed)


def fit_eval(Xtr, ytr, Xva, yva, Xte, yte, seed):
    h = MLPHead(seed=seed).fit(Xtr, ytr, len(classes))
    p = h.logits(Xte).argmax(1)
    return float((p == yte).mean()), macro_f1(yte, p, MIN_TEST)


res = {"classes": keep_cls, "n_images": int(len(y)), "n_cameras": int(len(set(loc))),
       "n_sequences": int(len(set(seq))), "seeds": list(range(5)), "runs": []}
for kind in ("random", "sequence", "location"):
    for seed in range(5):
        tr, va, te = folds(kind, seed)
        # leakage diagnostics: how many test frames share a sequence / camera with train?
        sh_seq = float(np.isin(seq[te], seq[tr]).mean())
        sh_loc = float(np.isin(loc[te], loc[tr]).mean())
        row = {"split": kind, "seed": seed, "n_train": len(tr), "n_test": len(te),
               "test_frames_sharing_sequence_with_train": sh_seq,
               "test_frames_sharing_camera_with_train": sh_loc}
        a, f = fit_eval(X[tr], y[tr], X[va], y[va], X[te], y[te], seed)
        row["lila_only"] = {"acc": a, "macro_f1": f}
        a, f = fit_eval(np.concatenate([Xi, X[tr]]), np.concatenate([yi_tr, y[tr]]),
                        None, None, X[te], y[te], seed)
        row["inat_plus_lila"] = {"acc": a, "macro_f1": f}
        h0 = MLPHead(seed=seed).fit(Xi, yi_tr, len(classes))
        p0 = h0.logits(X[te]).argmax(1)
        row["inat_only"] = {"acc": float((p0 == y[te]).mean()),
                            "macro_f1": macro_f1(y[te], p0, MIN_TEST)}
        res["runs"].append(row)
        print(kind, seed, {k: row[k] for k in ("lila_only", "inat_plus_lila", "inat_only")}, flush=True)

summ = {}
for kind in ("random", "sequence", "location"):
    rr = [r for r in res["runs"] if r["split"] == kind]
    summ[kind] = {}
    for head in ("lila_only", "inat_plus_lila", "inat_only"):
        for m in ("acc", "macro_f1"):
            v = np.array([r[head][m] for r in rr])
            summ[kind][f"{head}.{m}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1))}
    for k in ("test_frames_sharing_sequence_with_train", "test_frames_sharing_camera_with_train"):
        summ[kind][k] = float(np.mean([r[k] for r in rr]))
res["summary"] = summ

# ---- the repo's own mechanism: 08_train_advanced.py --groups-csv ------------
view = DATA / f"lila_{ARGS.set}/crops_site"
for c in keep_cls:
    d = view / c
    d.mkdir(parents=True, exist_ok=True)
    for f in meta.loc[meta["class"] == c, "file"]:
        s = DATA / f"lila_{ARGS.set}/crops" / c / f
        if not (d / f).exists():
            (d / f).symlink_to(s)
for name, col in (("location", "location"), ("sequence", "sequence")):
    pd.DataFrame({"image": meta["file"], "group": meta[col]}).to_csv(
        DATA / f"lila_{ARGS.set}/groups_{name}.csv", index=False)
res["script_08"] = {}
for name in ("random", "sequence", "location"):
    o = out / f"08_{name}"
    cmd = [sys.executable, "08_train_advanced.py", "--data", str(view), "--head", "mlp",
           "--tta", "--seed", "42", "--out", str(o), "--cache", str(DATA / f"feature_cache_site_{ARGS.set}")]
    if name != "random":
        cmd += ["--groups-csv", str(DATA / f"lila_{ARGS.set}/groups_{name}.csv")]
    r = subprocess.run(cmd, cwd=ROOT / "pipeline", capture_output=True, text=True)
    (out / f"08_{name}.stdout.txt").write_text(r.stdout + r.stderr[-3000:])
    if r.returncode:
        print("08 failed:", r.stderr[-1500:])
        continue
    m = json.loads((o / "metrics_dinov2_vits14.json").read_text())
    res["script_08"][name] = {"split": m["split"], "test_accuracy": m["test_accuracy"],
                              "test_macro_f1": m["test_macro_f1"], "n_test": m["n_test"]}
    print("08", name, res["script_08"][name])
jdump(res, out / "results.json")

# ---- figure ----------------------------------------------------------------
plt = plt_style()
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
kinds = ["random", "sequence", "location"]
heads = [("lila_only", "LILA-only head", PAL["orange"]),
         ("inat_plus_lila", "iNat + LILA-train", PAL["violet"]),
         ("inat_only", "iNat only (no LILA)", PAL["blue"])]
for ax, m, ttl in zip(axs, ("acc", "macro_f1"), ("Accuracy", "Macro-F1")):
    for j, (h, lab, col) in enumerate(heads):
        mu = [summ[k][f"{h}.{m}"]["mean"] for k in kinds]
        sd = [summ[k][f"{h}.{m}"]["sd"] for k in kinds]
        xs = np.arange(3) + (j - 1) * 0.26
        ax.bar(xs, mu, 0.24, yerr=sd, color=col, label=lab, error_kw={"lw": 1, "capsize": 2})
        for x_, v in zip(xs, mu):
            ax.text(x_, v + 0.015, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(3), ["random\n(frames)", "sequence-\ndisjoint", "location-\ndisjoint"])
    ax.set_title(ttl)
    ax.set_ylim(0, 1.05)
axs[0].legend(loc="lower left", fontsize=8)
fig.suptitle(f"Same {len(y)} LILA crops, three ways to split (5 seeds, mean ± sd)", fontsize=10)
fig.tight_layout()
savefig(fig, f"exp02_site_disjoint{TAG}.png")
print(json.dumps(summ, indent=1)[:3000])
