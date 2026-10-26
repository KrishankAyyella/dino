"""
exp09_pilots.py -- cheap pilots on cached features: what can be improved BEFORE new data / GPUs arrive?
======================================================================================================
Every pilot uses only features already on disk (no new images, CPU minutes). Model = the clean iNat-only
probe (experiments/baseline/clean_mlp) unless stated. Field data = LILA eval set (3,325 crops) or the camera-dense
set (2,598 crops, many frames per camera/sequence). All "test-time" tricks below use NO field labels unless
explicitly marked ORACLE.

  P1 target re-standardisation   re-fit the feature StandardScaler on UNLABELLED field crops (AdaBN-style, for a
                                 frozen backbone); variant fitted on other cameras only
  P2 label-shift EM              Saerens et al. (2002) EM re-estimation of the class prior on unlabelled field crops
  P3 site species list           restrict outputs to the species known to occur (ORACLE list = species present
                                 in LILA) -> upper bound on the value of a park checklist
  P4 activity prior              day/night prior from species.yaml 'phase' x frame timestamp
  P5 sequence aggregation        average log-probabilities over the frames of a camera-trap sequence
  P6 simulated IR for real night train with IR twins of TRAIN crops (07) and test on LILA night frames
  P7 crop resolution             accuracy vs detector-box size in pixels
  P8 ecological false records    false species-at-camera records per policy (dense set)
  P9 active learning             which field images to label first (pool, held-out cameras)
  P10 feature ensemble           DINOv2-S + BioCLIP 2 features concatenated (exp07 subsets)
  P11 pseudo-label self-training one round on unlabelled field crops
Outputs: experiments/exp09_pilots/results.json, experiments/exp09_pilots.png
"""
import glob
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

seed_all()
out = EXP / "exp09_pilots"
out.mkdir(exist_ok=True)
RES = {}
B = Bundle(EXP / "baseline/clean_mlp/probe_dinov2_vits14.joblib")
classes = B.classes
C = len(classes)
m_ = B.base
phase = {s["key"]: s["phase"] for s in yaml.safe_load((ROOT / "pipeline/species.yaml").read_text())["species"]}

Xb, yb, _ = load08("../data/crops", "base")
itr, ival, ite = inat_split(yb)
Xa = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
Xtr = np.concatenate([Xb[itr]] + [a[itr] for a in Xa])
ytr = np.tile(yb[itr], 3)
E = lila_set("eval")
yE = np.array([classes.index(n) for n in E["name"]])
locE = E["meta"]["location"].values
D = lila_set("dense")
yD = np.array([classes.index(n) for n in D["name"]])


def logits_std(S):
    h = np.maximum(S @ m_.coefs_[0] + m_.intercepts_[0], 0)
    z = h @ m_.coefs_[1] + m_.intercepts_[1]
    full = np.full((len(S), C), -30.0, np.float32)
    full[:, np.asarray(m_.classes_, int)] = z
    return full


def score(y, p, ms=20):
    return {"acc": float((p == y).mean()), "macro_f1": macro_f1(y, p, ms)}


def run(name, fn):
    t = time.time()
    try:
        RES[name] = fn()
        RES[name]["_sec"] = round(time.time() - t, 1)
        print(name, json.dumps(RES[name])[:400], flush=True)
    except Exception as e:
        RES[name] = {"error": f"{type(e).__name__}: {e}"}
        traceback.print_exc()
    jdump(RES, out / "results.json")


# ---------------- P1 -----------------------------------------------------------------------
def p1():
    r = {}
    for nm, X, y in (("eval", E["X"], yE), ("dense", D["X"], yD)):
        base = logits_std(B.std(X)).argmax(1)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        tgt = logits_std((X - mu) / sd).argmax(1)
        r[nm] = {"baseline": score(y, base), "restandardised_on_target": score(y, tgt)}
    # realistic: statistics from one half of the cameras, evaluate the other half (and swap)
    rng = np.random.default_rng(SEED)
    ul = np.unique(locE)
    accs = []
    for rep in range(10):
        a = np.isin(locE, rng.permutation(ul)[: len(ul) // 2])
        for f, t_ in ((a, ~a), (~a, a)):
            mu, sd = E["X"][f].mean(0), E["X"][f].std(0) + 1e-6
            p0 = logits_std(B.std(E["X"][t_])).argmax(1)
            p1_ = logits_std((E["X"][t_] - mu) / sd).argmax(1)
            accs.append(((p0 == yE[t_]).mean(), (p1_ == yE[t_]).mean(),
                         macro_f1(yE[t_], p0, 10), macro_f1(yE[t_], p1_, 10)))
    a = np.array(accs)
    r["eval_stats_from_other_cameras"] = {"acc_baseline": float(a[:, 0].mean()), "acc_restd": float(a[:, 1].mean()),
                                          "f1_baseline": float(a[:, 2].mean()), "f1_restd": float(a[:, 3].mean())}
    # in-domain sanity: must not hurt iNat test when re-standardised on iNat test itself
    Xt = Xb[ite]
    r["inat_test"] = {"baseline": score(yb[ite], logits_std(B.std(Xt)).argmax(1), 1),
                      "restandardised_on_itself": score(yb[ite], logits_std((Xt - Xt.mean(0)) / (Xt.std(0) + 1e-6)).argmax(1), 1)}
    return r


# ---------------- P2 -----------------------------------------------------------------------
def em_prior(P, prior_s, iters=100):
    pi = prior_s.copy()
    for _ in range(iters):
        Q = P * (pi / prior_s)
        Q /= Q.sum(1, keepdims=True)
        pi_new = Q.mean(0)
        if np.abs(pi_new - pi).max() < 1e-6:
            break
        pi = pi_new
    return Q, pi


def p2():
    prior_s = np.bincount(ytr, minlength=C) / len(ytr)
    r = {}
    for nm, X, y in (("eval", E["X"], yE), ("dense", D["X"], yD)):
        for std_name, S in (("source_scaler", B.std(X)), ("target_scaler", (X - X.mean(0)) / (X.std(0) + 1e-6))):
            P = softmax(logits_std(S) / B.T)
            Q, pi = em_prior(P, prior_s)
            true_pi = np.bincount(y, minlength=C) / len(y)
            r[f"{nm}.{std_name}"] = {"before": score(y, P.argmax(1)), "after_EM": score(y, Q.argmax(1)),
                                     "prior_L1_error_before": float(np.abs(prior_s - true_pi).sum()),
                                     "prior_L1_error_after": float(np.abs(pi - true_pi).sum()),
                                     "mass_on_absent_classes_after": float(pi[true_pi == 0].sum())}
    return r


# ---------------- P3 -----------------------------------------------------------------------
def p3():
    r = {}
    for nm, X, y in (("eval", E["X"], yE), ("dense", D["X"], yD)):
        L = logits_std(B.std(X))
        present = np.unique(y)
        Lm = np.full_like(L, -1e9)
        Lm[:, present] = L[:, present]
        r[nm] = {"n_species_in_list": int(len(present)), "baseline": score(y, L.argmax(1)),
                 "ORACLE_site_list": score(y, Lm.argmax(1))}
        # noisy list: oracle list + 6 random extra (absent) species, 5 draws
        rng = np.random.default_rng(SEED)
        absent = np.setdiff1d(np.arange(C), present)
        vv = []
        for _ in range(5):
            keep = np.r_[present, rng.choice(absent, size=min(6, len(absent)), replace=False)]
            Lk = np.full_like(L, -1e9)
            Lk[:, keep] = L[:, keep]
            vv.append(score(y, Lk.argmax(1))["acc"])
        r[nm]["list_plus_6_wrong_species_acc"] = float(np.mean(vv))
    return r


# ---------------- P4 -----------------------------------------------------------------------
def p4():
    dt = pd.to_datetime(E["meta"]["datetime"], errors="coerce", format="mixed")
    h = dt.dt.hour.values
    ok = ~np.isnan(h.astype(float))
    night = ((h < 6) | (h >= 18))
    P = softmax(logits_std(B.std(E["X"])) / B.T)
    r = {"n": int(ok.sum())}
    for strength in (0.6, 0.7, 0.8):
        pn = np.array([strength if phase[c] == "night" else 1 - strength for c in classes])
        like = np.where(night[:, None], pn[None, :], 1 - pn[None, :])
        Q = P * like
        r[f"prior_strength_{strength}"] = score(yE[ok], Q[ok].argmax(1))
    r["baseline"] = score(yE[ok], P[ok].argmax(1))
    # how right is species.yaml? share of night frames per LILA species (diagnostic, uses labels)
    r["observed_night_share_by_species(diagnostic)"] = {
        classes[c]: float(night[ok & (yE == c)].mean()) for c in np.unique(yE) if (ok & (yE == c)).sum() >= 20}
    r["yaml_phase"] = {k: phase[k] for k in r["observed_night_share_by_species(diagnostic)"]}
    return r


# ---------------- P5 -----------------------------------------------------------------------
def p5():
    seq = D["meta"]["sequence"].values
    LP = np.log(softmax(logits_std(B.std(D["X"])) / B.T) + 1e-12)
    pf = LP.argmax(1)
    df = pd.DataFrame(LP)
    df["s"] = seq
    agg = df.groupby("s").mean()
    ps = agg.loc[seq].values.argmax(1)
    sizes = pd.Series(seq).map(pd.Series(seq).value_counts()).values
    r = {"n_frames": int(len(seq)), "n_sequences": int(len(set(seq))),
         "median_frames_per_sequence": float(np.median(pd.Series(seq).value_counts())),
         "frame_level": score(yD, pf), "sequence_mean_logprob": score(yD, ps),
         "frames_in_multi_frame_sequences": int((sizes > 1).sum()),
         "multi_frame_only": {"frame": score(yD[sizes > 1], pf[sizes > 1]),
                              "sequence": score(yD[sizes > 1], ps[sizes > 1])}}
    return r


# ---------------- P6 -----------------------------------------------------------------------
def p6():
    Xn = load08("../data/crops_night", "extra_crops_night")[0]
    dt = pd.to_datetime(E["meta"]["datetime"], errors="coerce", format="mixed")
    h = dt.dt.hour.values
    ok = ~np.isnan(h.astype(float))
    night = ok & ((h < 6) | (h >= 18))
    day = ok & ~night
    r = {}
    for nm, (X_, y_) in {"clean": (Xtr, ytr),
                         "clean+IR_twins_of_train": (np.r_[Xtr, Xn[itr]], np.r_[ytr, yb[itr]])}.items():
        rr = []
        for s in range(2):
            hd = MLPHead(seed=s).fit(X_, y_, C)
            p = hd.logits(E["X"]).argmax(1)
            rr.append([(p[day] == yE[day]).mean(), (p[night] == yE[night]).mean(), (p == yE).mean()])
        rr = np.array(rr).mean(0)
        r[nm] = {"lila_day_acc": float(rr[0]), "lila_night_acc": float(rr[1]), "lila_all_acc": float(rr[2])}
    return r


# ---------------- P7 -----------------------------------------------------------------------
def p7():
    det = {}
    for f in glob.glob(str(DATA / "detections/lila_eval_w*.jsonl")):
        for l in open(f):
            j = json.loads(l)
            det[j["file"].split("/")[-1]] = j
    px = []
    for fn in E["meta"]["file"]:
        j = det[fn]
        an = [d for d in j["detections"] if d["category"] == "1" and d["conf"] >= 0.2]
        b = max(an, key=lambda d: d["conf"])["bbox"]
        W, H = j["size"]
        px.append(np.sqrt(b[2] * W * b[3] * H))
    px = np.array(px)
    p = logits_std(B.std(E["X"])).argmax(1)
    qs = np.quantile(px, [0, .2, .4, .6, .8, 1])
    r = {"box_side_px_quantiles": qs.tolist(), "bins": []}
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (px >= lo) & (px <= hi)
        r["bins"].append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "acc": float((p[m] == yE[m]).mean())})
    idet = {}
    for f in glob.glob(str(DATA / "detections/inat_w*.jsonl")):
        for l in open(f):
            j = json.loads(l)
            an = [d for d in j["detections"] if d["category"] == "1" and d["conf"] >= 0.2]
            if an:
                b = max(an, key=lambda d: d["conf"])["bbox"]
                idet[j["file"]] = np.sqrt(b[2] * j["size"][0] * b[3] * j["size"][1])
    r["inat_box_side_px_median"] = float(np.median(list(idet.values())))
    r["lila_box_side_px_median"] = float(np.median(px))
    r["_px"] = None
    np.save(out / "lila_box_px.npy", px)
    return r


# ---------------- P8 -----------------------------------------------------------------------
def p8():
    meta = D["meta"]
    cam, seq = meta["location"].values, meta["sequence"].values
    P = softmax(logits_std(B.std(D["X"])) / B.T)
    LP = np.log(P + 1e-12)
    df = pd.DataFrame(LP)
    df["s"] = seq
    Ps = np.exp(df.groupby("s").mean().loc[seq].values)
    Ps /= Ps.sum(1, keepdims=True)
    truth = {c: set(yD[cam == c]) for c in np.unique(cam)}
    n_true = sum(len(v) for v in truth.values())

    def records(pred, keep, min_seq=1):
        recs = {}
        for c in np.unique(cam):
            m = (cam == c) & keep
            for s in np.unique(pred[m]):
                nseq = len(set(seq[m & (pred == s)]))
                if nseq >= min_seq:
                    recs.setdefault(c, set()).add(s)
        fp = sum(len(recs.get(c, set()) - truth[c]) for c in truth)
        tp = sum(len(recs.get(c, set()) & truth[c]) for c in truth)
        return {"false_records": int(fp), "true_records": int(tp), "missed_records": int(n_true - tp),
                "false_record_share": float(fp / max(1, fp + tp)), "frames_used": float(keep.mean())}

    allk = np.ones(len(yD), bool)
    r = {"n_cameras": int(len(truth)), "n_true_camera_species": int(n_true)}
    r["argmax_every_frame"] = records(P.argmax(1), allk)
    r["threshold_0.9"] = records(P.argmax(1), P.max(1) >= 0.9)
    r["sequence_avg"] = records(Ps.argmax(1), allk)
    r["sequence_avg+threshold_0.9"] = records(Ps.argmax(1), Ps.max(1) >= 0.9)
    r["sequence_avg+>=2_sequences"] = records(Ps.argmax(1), allk, min_seq=2)
    r["sequence_avg+thr0.9+>=2_sequences"] = records(Ps.argmax(1), Ps.max(1) >= 0.9, min_seq=2)
    return r


# ---------------- P9 -----------------------------------------------------------------------
def p9():
    cp, fp_, yp0 = list_images(DATA / "lila_pool/crops")
    meta = pd.read_csv(DATA / "lila_pool/meta.csv").set_index("id")
    loc = meta.loc[[Path(f).stem for f in fp_], "location"].values
    Xp = extract_features(fp_, "lila_pool", BACKBONE, "eval")
    yp = np.array(yp0)
    rng = np.random.default_rng(SEED)
    ul = np.unique(loc)
    te_l = set(rng.choice(ul, size=int(0.3 * len(ul)), replace=False))
    te = np.array([l in te_l for l in loc])
    pool, test = np.where(~te)[0], np.where(te)[0]
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xp[pool])
    Sp, St = sc.transform(Xp), sc.transform(Xp[test])
    K = len(cp)

    def fit(idx):
        return LogisticRegression(C=0.1, max_iter=2000).fit(Sp[idx], yp[idx])

    budgets = [12, 24, 48, 96, 192, 384]
    res = {}
    for strat in ("random", "entropy", "kcenter"):
        curves = []
        for s in range(3):
            r_ = np.random.default_rng(s)
            lab = np.concatenate([r_.choice(pool[yp[pool] == k], 2, replace=False) for k in range(K)])
            cur = []
            for bdg in budgets:
                while len(lab) < bdg:
                    need = min(bdg - len(lab), max(6, len(lab) // 2))
                    cand = np.setdiff1d(pool, lab)
                    if strat == "random":
                        add = r_.choice(cand, need, replace=False)
                    elif strat == "entropy":
                        pr = fit(lab).predict_proba(Sp[cand])
                        ent = -(pr * np.log(pr + 1e-12)).sum(1)
                        add = cand[np.argsort(-ent)[:need]]
                    else:          # greedy k-center on a random 3,000-candidate subsample
                        sub = r_.choice(cand, min(3000, len(cand)), replace=False)
                        Zs, Zl = Sp[sub], Sp[lab]
                        dmin = ((Zs ** 2).sum(1)[:, None] + (Zl ** 2).sum(1)[None, :] - 2 * Zs @ Zl.T).min(1)
                        add = []
                        for _ in range(need):
                            j = int(np.argmax(dmin))
                            add.append(sub[j])
                            dmin = np.minimum(dmin, ((Zs - Zs[j]) ** 2).sum(1))
                        add = np.array(add)
                    lab = np.r_[lab, add]
                p = fit(lab).predict(St)
                cur.append(macro_f1(yp[test], p))
            curves.append(cur)
        c = np.array(curves)
        res[strat] = {"budget_total_labels": budgets, "macro_f1_mean": c.mean(0).tolist(), "macro_f1_sd": c.std(0).tolist()}
    res["n_classes"] = K
    return res


# ---------------- P10 -----------------------------------------------------------------------
def p10():
    import importlib.util
    cls_c, files_c, yc = list_images(DATA / "crops")
    rng_ = np.random.default_rng(SEED)
    itr2 = np.concatenate([rng_.choice(itr[yc[itr] == c], size=min(30, int((yc[itr] == c).sum())), replace=False)
                           for c in range(C)])
    ite2 = np.sort(rng_.choice(ite, size=400, replace=False))
    used = np.sort(np.r_[itr2, ite2])
    fb = np.load(FEATS / "bioclip2__inat_subset30.npz")
    Xbi = np.zeros((len(files_c), 768), np.float32)
    Xbi[used] = fb["X"]
    r = {}
    for nm, F in (("dinov2", Xb), ("bioclip2", Xbi), ("concat", np.c_[Xb / np.linalg.norm(Xb, axis=1, keepdims=True),
                                                                    Xbi / (np.linalg.norm(Xbi, axis=1, keepdims=True) + 1e-9)])):
        h = MLPHead().fit(F[itr2], yc[itr2], C)
        p = h.logits(F[ite2]).argmax(1)
        r[nm] = {"inat_test_subset": score(yc[ite2], p, 1)}
    return r


# ---------------- P11 -----------------------------------------------------------------------
def p11():
    X = E["X"]
    S = (X - X.mean(0)) / (X.std(0) + 1e-6)              # P1 target statistics
    P = softmax(logits_std(S) / B.T)
    r = {"start": score(yE, P.argmax(1))}
    rng = np.random.default_rng(SEED)
    ul = np.unique(locE)
    out_ = []
    for rep in range(3):
        a = np.isin(locE, rng.permutation(ul)[: len(ul) // 2])   # pseudo-label half the cameras, test the rest
        for thr in (0.9,):
            sel = a & (P.max(1) >= thr)
            # re-train on iNat train + pseudo-labelled field crops, in TARGET-standardised space
            mu_s, sd_s = Xtr.mean(0), Xtr.std(0) + 1e-6
            Ztr = (Xtr - mu_s) / sd_s
            h = MLPHead(seed=rep).fit(np.r_[Ztr, S[sel]], np.r_[ytr, P.argmax(1)[sel]], C)
            p_new = h.logits(S[~a]).argmax(1)
            out_.append(((P.argmax(1)[~a] == yE[~a]).mean(), (p_new == yE[~a]).mean(), sel.sum(),
                         (P.argmax(1)[sel] == yE[sel]).mean()))
    o = np.array(out_)
    r["held_out_cameras"] = {"acc_before": float(o[:, 0].mean()), "acc_after_self_training": float(o[:, 1].mean()),
                             "n_pseudo_labels": float(o[:, 2].mean()), "pseudo_label_precision": float(o[:, 3].mean())}
    return r


for name, fn in (("P1_target_restandardisation", p1), ("P2_label_shift_EM", p2), ("P3_site_species_list", p3),
                 ("P4_activity_prior", p4), ("P5_sequence_aggregation", p5), ("P7_crop_resolution", p7),
                 ("P8_ecological_false_records", p8), ("P10_feature_ensemble", p10), ("P11_self_training", p11),
                 ("P6_simulated_IR_on_real_night", p6), ("P9_active_learning", p9)):
    run(name, fn)
print("DONE")
