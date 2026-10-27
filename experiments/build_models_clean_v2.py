"""
build_models_clean_v2.py -- ship the accepted Phase-2 changes (exp10): base + Asia-only random-order iNat crops + partial-view views
=================================================================================================================================
Head = StandardScaler + MLP(256) (same as the clean baseline), temperature fitted on the old iNat validation split, Mahalanobis open-set
detector refit on the training rows. Written in the 08 bundle format so 09_batch_predict.py / the web app / 05 load it unchanged.
Outputs: pipeline/models_clean_v2/{probe_dinov2_vits14.joblib (git-ignored), metrics_dinov2_vits14.json, README.md}
"""
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from common import *  # noqa
from heads import CalibratedHead, OpenSetDetector, expected_calibration_error, fit_temperature

seed_all()
cls_o, files_o, yo = list_images(DATA / "crops")
classes = cls_o
C = len(classes)
Xo = load08("../data/crops", "base")[0]
aug = [load08("../data/crops", f"aug{i}")[0] for i in range(2)]
par = [extract_features(files_o, f"inat_old_partial{v}", BACKBONE, "partial", seed=100 + v) for v in (0, 1)]
itr, ival, ite = inat_split(yo)
stems_held = {Path(files_o[i]).stem for i in np.r_[ival, ite]}
cnt_old = np.bincount(yo[itr], minlength=C)
cl, fl, y0 = list_images(DATA / "crops_asia")
Xa = extract_features(fl, "inat_asia", BACKBONE, "eval")
Aa = [extract_features(fl, f"inat_asia_aug{v}", BACKBONE, "aug", seed=200 + v) for v in range(2)]
ya = np.array([classes.index(cl[i]) for i in y0])
keep = np.array([Path(f).stem not in stems_held for f in fl])
rng = np.random.default_rng(SEED)           # same draw as exp10 (variant 'asia' is built first there; seed reused deliberately)
sel = np.concatenate([rng.choice(np.where((ya == c) & keep)[0], size=min(int(((ya == c) & keep).sum()), int(cnt_old[c])), replace=False)
                      for c in range(C)])
X = np.concatenate([Xo[itr]] + [a[itr] for a in aug] + [Xa[sel]] + [a[sel] for a in Aa] + [p[itr] for p in par])
y = np.concatenate([np.tile(yo[itr], 3), np.tile(ya[sel], 3), np.tile(yo[itr], 2)])
print("train rows", len(y))
h = MLPHead(seed=SEED).fit(X, y, C)
Sval = h.scaler.transform(Xo[ival])
lg_val = h.logits(Xo[ival])
T = fit_temperature(lg_val, yo[ival])[0]
Str = h.scaler.transform(X)
osd = OpenSetDetector(percentile=99).fit(Str, y)
bundle = {"backbone": BACKBONE, "scaler": h.scaler, "clf": CalibratedHead(base=h.mlp, temperature=T).fit(Str, y), "classes": classes,
          "temperature": T, "openset": osd, "tta": False, "head": "mlp(256)",
          "train_prior": np.bincount(y, minlength=C) / len(y),
          "recipe": "base + asia(random-order, matched) + 2 partial-view views; exp10 'base+asia+partial'"}
out = ROOT / "pipeline/models_clean_v2"
out.mkdir(exist_ok=True)
joblib.dump(bundle, out / "probe_dinov2_vits14.joblib")
# evaluation with the shipped bundle
B = Bundle(out / "probe_dinov2_vits14.joblib")
E = lila_set("eval")
yE = np.array([classes.index(n) for n in E["name"]])
loc = E["meta"]["location"].values
p = B.probs(E["X"], T=1.0).argmax(1)
P = B.probs(E["X"])
yt = yo[ite]
pt = B.probs(Xo[ite]).argmax(1)
res = {"recipe": bundle["recipe"], "n_train_rows": int(len(y)), "temperature": T,
       "inat_test": {"accuracy": float((pt == yt).mean()), "macro_f1": macro_f1(yt, pt)},
       "lila": {"accuracy": float((p == yE).mean()),
                "accuracy_ci95_by_camera": cluster_bootstrap(lambda i: float((p[i] == yE[i]).mean()), loc, n_boot=300),
                "macro_f1_support>=20": macro_f1(yE, p, 20),
                "macro_f1_ci95_by_camera": cluster_bootstrap(lambda i: macro_f1(yE[i], p[i], 20), loc, n_boot=300),
                "ece_T_from_inat_val": expected_calibration_error(P, yE)},
       "baseline_clean_v1_for_reference": {"lila_accuracy": 0.7257, "lila_macro_f1": 0.7296, "inat_test_accuracy": 0.9276}}
jdump(res, out / "metrics_dinov2_vits14.json")
(out / "README.md").write_text("# models_clean_v2\n\nTrained by `python experiments/build_models_clean_v2.py` (needs the cached features from experiments/exp10). Recipe: iNat crops + "
                               "Asia-only random-order iNat crops + partial-view views (experiments/exp10: +1.7 pt LILA macro-F1, CI +0.4..+2.6, in-domain +0.7 pt). "
                               "Metrics in metrics_dinov2_vits14.json. Weights are git-ignored (*.joblib).\n")
print(json.dumps(res, indent=1))
