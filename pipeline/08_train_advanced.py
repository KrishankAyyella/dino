"""
08_train_advanced.py — the full-strength training pipeline
==========================================================
Everything 03_train_dino_probe.py does, plus the improvements that matter for
real deployment. 03 is kept as the simple baseline (useful for the report);
this is the model you actually ship.

What this adds
--------------
1. MULTI-SOURCE DATA      combine daytime crops + simulated-IR night frames
                          (07) + real LILA camera-trap images (06).
2. FEATURE AUGMENTATION   extract features from several augmented views of each
                          training image. A linear probe sees more variation
                          without any risk of memorising, because the backbone
                          stays frozen.
3. TEST-TIME AUGMENTATION average features over the image and its mirror at
                          evaluation time — a small, free accuracy gain.
4. HEAD COMPARISON        linear / prototype / kNN / MLP, scored on validation
                          and chosen honestly.
5. CALIBRATION            temperature scaling, so the confidence gate in the
                          web app means what it says.
6. OPEN-SET DETECTION     Mahalanobis distance flags animals that belong to no
                          known class (pangolin, birds, unfamiliar species)
                          instead of forcing a confident wrong label.
7. HONEST REPORTING       macro-F1, per-class metrics, confusion matrix, and
                          expected calibration error before/after.

Usage
-----
    # basic (equivalent scope to 03, but with TTA + calibration + open-set)
    python 08_train_advanced.py --data ../data/crops

    # the full thing: day crops + simulated night + real trap images
    python 08_train_advanced.py --data ../data/crops \
        --extra-data ../data/crops_night ../data/lila_real \
        --aug-views 2 --tta --head all

Output goes to --out (default models_advanced/), and the saved bundle is
drop-in compatible with webapp/server.py and 09_batch_predict.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from heads import (CalibratedHead, OpenSetDetector, PrototypeClassifier,
                   expected_calibration_error, fit_temperature)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ----------------------------------------------------------------------
# backbone
# ----------------------------------------------------------------------
def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_backbone(name, device):
    if name.startswith("dinov2"):
        model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
        dim = {"dinov2_vits14": 384, "dinov2_vitb14": 768,
               "dinov2_vitl14": 1024}[name]
    elif name == "effnet_b0":
        from torchvision import models as tvm
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        model = nn.Sequential(net.features, net.avgpool, nn.Flatten())
        dim = 1280
    else:
        raise ValueError(name)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dim


def tf_eval(size=224, flip=False):
    ops = [transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size)]
    if flip:
        ops.append(transforms.RandomHorizontalFlip(p=1.0))
    return transforms.Compose(ops + [
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def tf_train_aug(size=224):
    """Augmentation for extra training views. Deliberately moderate — we want
    realistic camera-trap variation, not distortion."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.RandomGrayscale(p=0.15),      # colour-independence (night)
        transforms.RandomApply(
            [transforms.GaussianBlur(5, sigma=(0.1, 1.6))], p=0.25),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


@torch.no_grad()
def extract(model, data_dirs, transform, device, batch_size, cache_dir,
            backbone, tag, classes=None):
    """Feature-extract every image under data_dirs. Cached per (dirs, tag)."""
    key = hashlib.md5(
        ("|".join(map(str, data_dirs)) + backbone + tag).encode()).hexdigest()[:12]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"adv_{backbone}_{tag}_{key}.npz"
    if fp.exists():
        d = np.load(fp, allow_pickle=True)
        return d["X"], d["y"], list(d["classes"])

    feats, labels, all_classes = [], [], classes
    for dd in data_dirs:
        # Drop empty class folders first — ImageFolder raises on them, which
        # would abort a long run over one stray directory.
        empty = [d.name for d in sorted(Path(dd).iterdir())
                 if d.is_dir() and not any(
                     p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp",
                                          ".bmp", ".tif", ".tiff"}
                     for p in d.rglob("*"))]
        if empty:
            print(f"  ! {Path(dd).name}: skipping empty folder(s): "
                  f"{', '.join(empty)}")
        ds = datasets.ImageFolder(
            dd, transform=transform,
            is_valid_file=lambda p: Path(p).suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"},
            allow_empty=True)
        if all_classes is None:
            all_classes = ds.classes
        # Map this folder's class order onto the canonical order.
        remap = {i: all_classes.index(c) for i, c in enumerate(ds.classes)
                 if c in all_classes}
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=2)
        for x, y in tqdm(loader, desc=f"{tag:10s} {Path(dd).name:16s}"):
            f = model(x.to(device)).float().cpu().numpy()
            keep = [i for i, yy in enumerate(y.tolist()) if yy in remap]
            if not keep:
                continue
            feats.append(f[keep])
            labels.append(np.array([remap[y[i].item()] for i in keep]))

    X = np.concatenate(feats) if feats else np.empty((0, 0))
    Y = np.concatenate(labels) if labels else np.empty((0,), dtype=int)
    np.savez_compressed(fp, X=X, y=Y, classes=np.array(all_classes))
    return X, Y, all_classes


IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _samples(root, classes):
    """(class, source stem) pairs in exactly the order extract() returns rows."""
    ds = datasets.ImageFolder(root, is_valid_file=lambda p: Path(p).suffix.lower()
                              in IMG_SUFFIXES, allow_empty=True)
    # derived copies keep the stem with a known prefix (07 writes night_<stem>.jpg)
    def key(p):
        stem = Path(p).stem
        return stem[len("night_"):] if stem.startswith("night_") else stem
    return [(ds.classes[t], key(p)) for p, t in ds.samples if ds.classes[t] in classes]


def _not_heldout_twin(extra_dir, primary_dir, classes, heldout_idx):
    """Boolean mask over extra_dir rows: False where the row has the same
    class and source stem as a held-out (val/test) image of the primary dataset."""
    prim = _samples(primary_dir, classes)
    held = {prim[i] for i in heldout_idx}
    return np.array([r not in held for r in _samples(extra_dir, classes)], dtype=bool)


# ----------------------------------------------------------------------
# heads
# ----------------------------------------------------------------------
def candidate_heads(which):
    out = {}
    if which in ("linear", "all"):
        for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
            out[f"linear(C={C})"] = LogisticRegression(
                C=C, max_iter=4000, class_weight="balanced")
    if which in ("prototype", "all"):
        for t in [0.02, 0.05, 0.1]:
            out[f"prototype(T={t})"] = PrototypeClassifier(temperature=t)
    if which in ("knn", "all"):
        from sklearn.neighbors import KNeighborsClassifier
        for k in [5, 15]:
            out[f"knn(k={k})"] = KNeighborsClassifier(
                n_neighbors=k, weights="distance", metric="cosine")
    if which in ("mlp", "all"):
        from sklearn.neural_network import MLPClassifier
        out["mlp(256)"] = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2,
                                        max_iter=600, early_stopping=True,
                                        random_state=42)
    if not out:
        raise ValueError(f"unknown head type: {which}")
    return out


def logits_of(clf, X):
    if hasattr(clf, "decision_function"):
        d = clf.decision_function(X)
        return np.column_stack([-d, d]) if d.ndim == 1 else d
    return np.log(np.clip(clf.predict_proba(X), 1e-12, None))


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/crops")
    ap.add_argument("--extra-data", nargs="*", default=[],
                    help="additional dirs merged into TRAINING only "
                         "(e.g. simulated night, real LILA frames)")
    ap.add_argument("--backbone", default="dinov2_vits14",
                    choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14",
                             "effnet_b0"])
    ap.add_argument("--head", default="all",
                    choices=["linear", "prototype", "knn", "mlp", "all"])
    ap.add_argument("--aug-views", type=int, default=0,
                    help="extra augmented feature views per training image")
    ap.add_argument("--tta", action="store_true",
                    help="average features with horizontal flip at eval time")
    ap.add_argument("--openset-percentile", type=float, default=99.0)
    ap.add_argument("--groups-csv", default=None,
                    help="CSV with columns image,group (e.g. camera station). "
                         "Enables LOCATION-DISJOINT splitting: train and test "
                         "share no station. This is the honest test of field "
                         "generalisation — use it the moment real data with "
                         "site metadata arrives.")
    ap.add_argument("--out", default="models_advanced")
    ap.add_argument("--cache", default="../data/feature_cache")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    device = pick_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  backbone={args.backbone}")

    model, dim = build_backbone(args.backbone, device)

    # ---- base features from the primary dataset ----------------------
    X, y, classes = extract(model, [args.data], tf_eval(), device,
                            args.batch_size, args.cache, args.backbone, "base")
    print(f"\nprimary: {X.shape[0]} images, {len(classes)} classes")

    # Split FIRST, so augmented views and extra data can never leak into test.
    idx = np.arange(len(y))
    if args.groups_csv:
        # LOCATION-DISJOINT: no camera station appears in more than one split.
        import csv as _csv
        from sklearn.model_selection import GroupShuffleSplit
        gmap = {}
        with open(args.groups_csv) as fh:
            for row in _csv.DictReader(fh):
                gmap[Path(row["image"]).name] = row["group"]
        ds_files = [Path(p).name for p, _ in
                    datasets.ImageFolder(args.data).samples]
        groups = np.array([gmap.get(f, "unknown") for f in ds_files])
        n_unknown = int((groups == "unknown").sum())
        if n_unknown:
            print(f"  ! {n_unknown} images had no group entry -> 'unknown'")
        print(f"LOCATION-DISJOINT split over {len(set(groups))} groups")
        gss = GroupShuffleSplit(n_splits=1, test_size=0.30,
                                random_state=args.seed)
        itr, itmp = next(gss.split(idx, y, groups))
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5,
                                 random_state=args.seed)
        rel_val, rel_te = next(gss2.split(itmp, y[itmp], groups[itmp]))
        ival, ite = itmp[rel_val], itmp[rel_te]
    else:
        itr, itmp = train_test_split(idx, test_size=0.30, stratify=y,
                                     random_state=args.seed)
        ival, ite = train_test_split(itmp, test_size=0.5, stratify=y[itmp],
                                     random_state=args.seed)
    Xtr, ytr = X[itr], y[itr]
    Xval, yval = X[ival], y[ival]
    Xte, yte = X[ite], y[ite]

    # ---- augmented views (training only) -----------------------------
    for v in range(args.aug_views):
        torch.manual_seed(args.seed + v)
        Xa, ya, _ = extract(model, [args.data], tf_train_aug(), device,
                            args.batch_size, args.cache, args.backbone,
                            f"aug{v}", classes)
        Xtr = np.concatenate([Xtr, Xa[itr]])
        ytr = np.concatenate([ytr, ya[itr]])
    if args.aug_views:
        print(f"+ {args.aug_views} augmented view(s) -> train={len(ytr)}")

    # ---- extra datasets (training only) ------------------------------
    for extra in args.extra_data:
        if not Path(extra).exists():
            print(f"  ! skipping missing --extra-data {extra}")
            continue
        Xe, ye, _ = extract(model, [extra], tf_eval(), device, args.batch_size,
                            args.cache, args.backbone,
                            f"extra_{Path(extra).name}", classes)
        if len(ye):
            # Leak guard: a derived copy of a val/test image (e.g. the IR twin made by
            # 07_augment_night.py, which keeps class and the source stem) must never be trained on.
            keep = _not_heldout_twin(extra, args.data, classes, np.r_[ival, ite])
            if (~keep).any():
                print(f"  ! {Path(extra).name}: dropped {int((~keep).sum())} copies of "
                      f"val/test images (same class/source image) to prevent leakage")
            Xe, ye = Xe[keep], ye[keep]
            Xtr = np.concatenate([Xtr, Xe])
            ytr = np.concatenate([ytr, ye])
            print(f"+ {len(ye)} images from {Path(extra).name} -> train={len(ytr)}")

    # ---- test-time augmentation --------------------------------------
    if args.tta:
        Xf, yf, _ = extract(model, [args.data], tf_eval(flip=True), device,
                            args.batch_size, args.cache, args.backbone,
                            "flip", classes)
        Xval = (Xval + Xf[ival]) / 2.0
        Xte = (Xte + Xf[ite]) / 2.0
        print("TTA: averaged with horizontal flip")

    scaler = StandardScaler().fit(Xtr)
    Str, Sval, Ste = (scaler.transform(a) for a in (Xtr, Xval, Xte))

    # ---- head selection on validation --------------------------------
    print(f"\nsearching heads ({args.head}) on {len(yval)} val images")
    results = {}
    for name, clf in candidate_heads(args.head).items():
        try:
            clf.fit(Str, ytr)
            f1 = f1_score(yval, clf.predict(Sval), average="macro")
        except Exception as e:
            print(f"  {name:22s} failed: {type(e).__name__}")
            continue
        results[name] = (f1, clf)
        print(f"  {name:22s} val macro-F1 = {f1:.4f}")
    if not results:
        raise SystemExit("no head trained successfully")
    best_name = max(results, key=lambda k: results[k][0])
    best_clf = results[best_name][1]
    print(f"-> selected: {best_name}")

    # ---- calibration --------------------------------------------------
    lo_val = logits_of(best_clf, Sval)
    T, _ = fit_temperature(lo_val, yval)
    calibrated = CalibratedHead(base=best_clf, temperature=T).fit(Str, ytr)

    def _sm(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    lo_te = logits_of(best_clf, Ste)
    ece_before = expected_calibration_error(_sm(lo_te), yte)
    ece_after = expected_calibration_error(_sm(lo_te / T), yte)
    print(f"\ncalibration: T={T:.2f}   ECE {ece_before:.4f} -> {ece_after:.4f}")

    # ---- open-set detector --------------------------------------------
    osd = OpenSetDetector(percentile=args.openset_percentile).fit(Str, ytr)
    te_flagged = float(osd.is_outlier(Ste).mean())
    print(f"open-set: threshold={osd.threshold_:.2f}, "
          f"{te_flagged:.1%} of test flagged as unfamiliar "
          f"(low is good — these are known species)")

    # ---- final evaluation ---------------------------------------------
    probs = calibrated.predict_proba(Ste)
    ypred = probs.argmax(1)
    acc = float((ypred == yte).mean())
    macro = float(f1_score(yte, ypred, average="macro"))
    print(f"\n=== TEST ===  accuracy={acc:.4f}   macro-F1={macro:.4f}")
    print(classification_report(yte, ypred, labels=range(len(classes)),
                                target_names=classes, digits=3,
                                zero_division=0))

    cm = confusion_matrix(yte, ypred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(max(9, len(classes) * .6),
                                    max(8, len(classes) * .55)))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=ax, xticks_rotation=90, cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(out / f"confusion_{args.backbone}.png", dpi=150)
    plt.close()

    # Reliability diagram — visual evidence that calibration worked.
    conf = probs.max(1)
    correct = (ypred == yte).astype(float)
    bins = np.linspace(0, 1, 11)
    xs, ys = [], []
    for lo_, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo_) & (conf <= hi)
        if m.sum():
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    plt.plot(xs, ys, "o-", label="model")
    plt.xlabel("confidence")
    plt.ylabel("accuracy")
    plt.title(f"Reliability (ECE={ece_after:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "reliability.png", dpi=150)
    plt.close()

    # ---- save ----------------------------------------------------------
    joblib.dump({"backbone": args.backbone, "scaler": scaler,
                 "clf": calibrated, "classes": classes,
                 "temperature": T, "openset": osd, "tta": args.tta,
                 "train_prior": (np.bincount(ytr, minlength=len(classes)) / len(ytr)),
                 "head": best_name},
                out / f"probe_{args.backbone}.joblib")

    (out / f"metrics_{args.backbone}.json").write_text(json.dumps({
        "backbone": args.backbone, "head": best_name, "temperature": T,
        "test_accuracy": acc, "test_macro_f1": macro,
        "ece_before": ece_before, "ece_after": ece_after,
        "openset_threshold": osd.threshold_,
        "openset_test_flag_rate": te_flagged,
        "n_classes": len(classes), "classes": classes,
        "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "tta": args.tta, "aug_views": args.aug_views,
        "extra_data": args.extra_data,
        "split": "location-disjoint" if args.groups_csv else "stratified-random",
        "head_search": {k: v[0] for k, v in results.items()},
        "report": classification_report(yte, ypred, labels=range(len(classes)),
                                        target_names=classes,
                                        output_dict=True, zero_division=0),
    }, indent=2))

    print(f"\nsaved -> {out.resolve()}")
    print("  probe_*.joblib   (calibrated + open-set, ready for the web app)")
    print("  confusion_*.png, reliability.png, metrics_*.json")


if __name__ == "__main__":
    main()
