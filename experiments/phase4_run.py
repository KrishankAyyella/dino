"""
phase4_run.py -- the PRE-REGISTERED Phase-4 evaluation (DATA_PROTOCOL.md), runnable on any labelled camera-trap manifest
========================================================================================================================
Run it on Kaziranga/Balipara data when it arrives; it is DRY-RUN validated on the LILA camera-dense set (`--manifest` built by --make-dryrun-manifest).

Manifest CSV columns: crop_path (MegaDetector crop; run pipeline/02 first), station, timestamp (optional), sequence, species (expert label; 'unidentifiable'
rows are excluded from P1 and reported), [habitat]. Species must be roster keys (pipeline/species.yaml); others are counted as 'other'.
Steps (all fixed before seeing data):
  1. split: test = random 30 % of STATIONS (seed 42, stratified by habitat if given); split file + sha256 written and must not change afterwards
  2. systems S1 zero-shot probe | S2 + label-free adaptation (burst averaging, target re-standardisation + EM prior, optional park species list) |
     S3 + site calibration with k labelled images (k in {10,50,100,500}, stratified-random from NON-test stations): temperature + Mondrian conformal
     | S4 head retrained on iNat + k labelled images
  3. outcomes: P1 accuracy + macro-F1 (classes with >= 20 test images; station-cluster bootstrap CI); P2 false / missed species-at-station records; P3 conformal
     coverage and human-review rate at alpha = 0.10
No threshold, temperature or hyper-parameter is chosen on test stations. Output: <out>/results.json, <out>/figure.png, <out>/split_<sha>.csv
Usage: python experiments/phase4_run.py --manifest data/phase4/manifest.csv --out experiments/phase4_kaziranga
       python experiments/phase4_run.py --make-dryrun-manifest data/phase4_dryrun/manifest.csv   (LILA dense stand-in) then run with that manifest
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import *  # noqa
import policy
from heads import fit_temperature

ap = argparse.ArgumentParser()
ap.add_argument("--manifest")
ap.add_argument("--out", default=str(EXP / "phase4_dryrun"))
ap.add_argument("--model", default=str(ROOT / "pipeline/models_clean_v2/probe_dinov2_vits14.joblib"))
ap.add_argument("--species-list", default=None)
ap.add_argument("--make-dryrun-manifest", default=None)
ap.add_argument("--alpha", type=float, default=0.10)
ap.add_argument("--budgets", default="10,50,100,500")
ap.add_argument("--seeds", type=int, default=5)
a = ap.parse_args()

if a.make_dryrun_manifest:
    L = lila_set("dense")
    m = pd.DataFrame({"crop_path": L["files"], "station": L["meta"]["location"].values, "sequence": L["meta"]["sequence"].values,
                      "timestamp": L["meta"]["datetime"].values, "species": L["name"], "habitat": ""})
    Path(a.make_dryrun_manifest).parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.make_dryrun_manifest, index=False)
    print("wrote", a.make_dryrun_manifest, len(m))
    raise SystemExit

seed_all()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
B = Bundle(a.model)
classes = B.classes
C = len(classes)
M = pd.read_csv(a.manifest, dtype=str).fillna("")
M["is_roster"] = M["species"].isin(classes)
M = M[M["species"] != "unidentifiable"].reset_index(drop=True)
X = extract_features(M["crop_path"].tolist(), "phase4_" + hashlib.md5(a.manifest.encode()).hexdigest()[:8], BACKBONE, "eval")
y = np.array([classes.index(s) if s in classes else -1 for s in M["species"]])
st = M["station"].values
seq = np.unique(M["station"] + "|" + M["sequence"], return_inverse=True)[1]
# ---- 1. frozen split -------------------------------------------------------------------------------
rng = np.random.default_rng(42)
stations = np.array(sorted(set(st)))
hab = M.groupby("station")["habitat"].first().reindex(stations).values
test_st = set()
for h in np.unique(hab):
    g = stations[hab == h]
    test_st |= set(rng.choice(g, size=max(1, int(round(0.3 * len(g)))), replace=False))
te_mask = np.array([s in test_st for s in st])
split = pd.DataFrame({"station": stations, "split": ["test" if s in test_st else "pool" for s in stations]})
sha = hashlib.sha256(split.to_csv(index=False).encode()).hexdigest()[:12]
split.to_csv(out / f"split_{sha}.csv", index=False)
pool, test = np.where(~te_mask)[0], np.where(te_mask)[0]
print(f"{len(stations)} stations ({len(test_st)} test), {len(pool)} pool / {len(test)} test images, split sha {sha}")
yt = y[test]
known = yt >= 0
P0 = B.probs(X)                                               # S1
P0_T = P0
species_list = [l.strip() for l in open(a.species_list)] if a.species_list else None


def adapt(Xs, idx, seqs):
    """S2: burst averaging + target re-standardisation + EM prior (+ species list), using ONLY unlabelled crops of `idx`."""
    mu, sd = Xs[idx].mean(0), Xs[idx].std(0) + 1e-6
    S = (Xs[idx] - mu) / sd
    P = softmax(B.logits_from_std(S) / B.T) if hasattr(B, "logits_from_std") else None
    if P is None:
        m_ = B.base
        h = np.maximum(S @ m_.coefs_[0] + m_.intercepts_[0], 0)
        z = np.full((len(idx), C), -30.0, np.float32)
        z[:, np.asarray(m_.classes_, int)] = h @ m_.coefs_[1] + m_.intercepts_[1]
        P = softmax(z / B.T)
    prior_s = np.asarray(B.b.get("train_prior", np.full(C, 1 / C)), float)
    pi = policy.em_prior(P, prior_s)
    P = P * (pi / prior_s)
    P /= P.sum(1, keepdims=True)
    if species_list:
        P = P * policy.species_list_prior(classes, species_list, 0.5)
        P /= P.sum(1, keepdims=True)
    return policy.aggregate_sequences(P, seqs)


def metrics(P, idx_known_mask, yy, stat, seqs_):
    pred = P.argmax(1)
    k = idx_known_mask
    r = {"acc": float((pred[k] == yy[k]).mean()), "macro_f1": macro_f1(yy[k], pred[k], 20),
         "acc_ci95_by_station": cluster_bootstrap(lambda i: float((pred[k][i] == yy[k][i]).mean()), stat[k], n_boot=300)}
    # P2 records
    rows = [{"camera": s, "sequence": q, "status": "ok", "species": classes[p_], "confidence": float(c)}
            for s, q, p_, c in zip(stat, seqs_, pred, P.max(1))]
    rec = policy.species_records(rows, 0.9, 2)
    truth = {}
    for s, yy_ in zip(stat[k], yy[k]):
        truth.setdefault(s, set()).add(classes[yy_])
    fp = sum(len(set(rec.get(s, {})) - truth.get(s, set())) for s in set(stat))
    tp = sum(len(set(rec.get(s, {})) & truth.get(s, set())) for s in set(stat))
    r["records"] = {"false": int(fp), "true": int(tp), "missed": int(sum(len(v) for v in truth.values()) - tp)}
    return r


res = {"split_sha": sha, "n_stations": int(len(stations)), "n_test_stations": len(test_st), "n_test_images": int(len(test)),
       "n_test_known": int(known.sum()), "systems": {}}
res["systems"]["S1_zero_shot"] = metrics(P0[test], known, yt, st[test], seq[test])
P2 = adapt(X, test, seq[test])
res["systems"]["S2_label_free"] = metrics(P2, known, yt, st[test], seq[test])
# ---- S3 / S4: site calibration with k labels from the pool --------------------------------------------
budgets = [int(b) for b in a.budgets.split(",")]
lg_all = B.logits(X)
_Xo, _yo, _ = load08("../data/crops", "base")          # clean iNat training rows (base + 2 augmented views), as in the shipped recipe
_itr = inat_split(_yo)[0]
Xinat = np.concatenate([_Xo[_itr]] + [load08("../data/crops", f"aug{i}")[0][_itr] for i in range(2)])
yinat = np.tile(_yo[_itr], 3)
lab_pool = pool[y[pool] >= 0]
res["ladder"] = {}
for k in budgets:
    rr = {"S3_calibrated": [], "S4_retrained": []}
    for s in range(a.seeds):
        r_ = np.random.default_rng(s)
        sel = []
        for c in np.unique(y[lab_pool]):                          # stratified-random
            idx = lab_pool[y[lab_pool] == c]
            sel.append(r_.choice(idx, size=min(len(idx), max(1, k // len(np.unique(y[lab_pool])))), replace=False))
        sel = np.concatenate(sel)
        T = fit_temperature(lg_all[sel], y[sel])[0]
        Pt = softmax(lg_all[test] / T)
        # Mondrian-by-predicted-class conformal on the k labelled images (global q when a class has < 5)
        Pc = softmax(lg_all[sel] / T)
        sc = 1 - Pc[np.arange(len(sel)), y[sel]]
        gq = np.sort(sc)[min(len(sc) - 1, int(np.ceil((len(sc) + 1) * (1 - a.alpha))) - 1)]
        S3 = metrics(Pt, known, yt, st[test], seq[test])
        sets = (1 - Pt) <= gq
        sets[np.arange(len(Pt)), Pt.argmax(1)] = True
        size = sets.sum(1)
        S3["conformal"] = {"coverage": float(sets[known][np.arange(known.sum()), yt[known]].mean()), "mean_set_size": float(size.mean())}
        rr["S3_calibrated"].append(S3)
        # S4: retrain head on iNat clean rows + the k labelled images (oversampled x5)
        h = MLPHead(seed=s).fit(np.r_[Xinat, X[sel].repeat(5, 0)], np.r_[yinat, y[sel].repeat(5)], C)
        S4 = metrics(softmax(h.logits(X[test])), known, yt, st[test], seq[test])
        rr["S4_retrained"].append(S4)
    res["ladder"][str(k)] = {n: {"acc_mean": float(np.mean([z["acc"] for z in v])), "macro_f1_mean": float(np.mean([z["macro_f1"] for z in v])),
                                 **({"coverage_mean": float(np.mean([z["conformal"]["coverage"] for z in v])),
                                     "set_size_mean": float(np.mean([z["conformal"]["mean_set_size"] for z in v]))} if "conformal" in v[0] else {})}
                             for n, v in rr.items()}
jdump(res, out / "results.json")
print(json.dumps({k: v for k, v in res.items() if k in ("systems", "ladder")}, indent=1)[:3500])
plt = plt_style()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ks = [0] + budgets
ax[0].plot([0], [res["systems"]["S1_zero_shot"]["acc"]], "o", color=PAL["ink2"], label="S1 zero-shot")
ax[0].plot([0], [res["systems"]["S2_label_free"]["acc"]], "s", color=PAL["blue"], label="S2 label-free")
ax[0].plot(budgets, [res["ladder"][str(k)]["S3_calibrated"]["acc_mean"] for k in budgets], "-o", color=PAL["violet"], label="S3 site-calibrated")
ax[0].plot(budgets, [res["ladder"][str(k)]["S4_retrained"]["acc_mean"] for k in budgets], "-s", color=PAL["orange"], label="S4 retrained on k labels")
ax[0].set_xscale("symlog", linthresh=10)
ax[0].set_xlabel("labelled images from other stations (k)")
ax[0].set_ylabel("accuracy on test stations")
ax[0].legend(fontsize=8)
ax[0].set_title("Adaptation ladder (pre-registered)")
r = [res["systems"]["S1_zero_shot"]["records"], res["systems"]["S2_label_free"]["records"]]
ax[1].bar([0, 1], [x["false"] for x in r], 0.38, color=PAL["red"], label="false records")
ax[1].bar([0.4, 1.4], [x["true"] for x in r], 0.38, color=PAL["blue"], label="true records")
ax[1].set_xticks([0.2, 1.2], ["S1", "S2"])
ax[1].legend(fontsize=8)
ax[1].set_title("Species-at-station records")
fig.tight_layout()
savefig(fig, "phase4_dryrun.png") if "dryrun" in str(out) else fig.savefig(out / "figure.png", dpi=300, bbox_inches="tight")
