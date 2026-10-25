"""
03_train_dino_probe.py
----------------------
The heart of the system, and the anti-overfitting answer.

Pipeline:
  1. Load images (class = subfolder name) from --data.
  2. FROZEN backbone -> one forward pass per image -> feature vector.
       * dinov2_vits14 (default): 384-d, ~21M params, runs on M1 (MPS/CPU).
       * dinov2_vitb14: 768-d, bigger/slower, better (use on Colab GPU).
       * effnet_b0: 1280-d, the OLD baseline, for a fair comparison.
     Features are CACHED to disk, so you only pay the forward pass once.
  3. Train a small L2-regularized Logistic Regression on the features.
     A linear model on frozen features can barely overfit -> this is exactly
     what fixes the "underfit then overfit" pain from full fine-tuning.
  4. Evaluate honestly: macro-F1 (not just accuracy), per-class precision/
     recall, and a confusion matrix. Save the model bundle.

Why this beats the old approach:
  * Old: fine-tune ALL weights of EfficientNet on ~1200 web images -> overfits,
    memorizes backgrounds, 98% that won't transfer.
  * New: frozen foundation-model features + tiny linear head -> robust,
    reproducible, and it tells you the TRUE difficulty of the task.

Usage (Mac M1):
    python 03_train_dino_probe.py --data ../data/inat_raw --backbone dinov2_vits14
Compare against the old baseline:
    python 03_train_dino_probe.py --data ../data/inat_raw --backbone effnet_b0
Once you have MegaDetector crops:
    python 03_train_dino_probe.py --data ../data/crops --backbone dinov2_vits14
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"          # Apple Silicon
    if torch.cuda.is_available():
        return "cuda"         # Colab / Kaggle / uni GPU
    return "cpu"


def build_backbone(name, device):
    """Return (model, feature_dim). Model maps a batch of images -> [B, D]."""
    if name.startswith("dinov2"):
        model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
        dim = {"dinov2_vits14": 384, "dinov2_vitb14": 768,
               "dinov2_vitl14": 1024}[name]

        def forward(x):
            return model(x)          # DINOv2 returns the [CLS] embedding [B, D]

    elif name == "effnet_b0":
        from torchvision import models
        net = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT)
        model = nn.Sequential(net.features, net.avgpool, nn.Flatten())
        dim = 1280

        def forward(x):
            return model(x)
    else:
        raise ValueError(f"unknown backbone {name}")

    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, forward, dim


def eval_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def cache_key(files, backbone):
    h = hashlib.md5()
    h.update(backbone.encode())
    for f in files:
        h.update(str(f).encode())
    return h.hexdigest()[:12]


@torch.no_grad()
def extract_features(data_dir, backbone, device, batch_size, cache_dir):
    ds = datasets.ImageFolder(data_dir, transform=eval_transform())
    classes = ds.classes
    files = [s[0] for s in ds.samples]

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_fp = cache_dir / f"feats_{backbone}_{cache_key(files, backbone)}.npz"
    if cache_fp.exists():
        print(f"Loading cached features: {cache_fp.name}")
        d = np.load(cache_fp, allow_pickle=True)
        return d["X"], d["y"], list(d["classes"])

    model, forward, dim = build_backbone(backbone, device)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    feats, labels = [], []
    print(f"Extracting {backbone} features on {device} "
          f"({len(ds)} images, dim={dim}) ...")
    for x, y in tqdm(loader):
        x = x.to(device)
        f = forward(x).float().cpu().numpy()
        feats.append(f)
        labels.append(y.numpy())
    X = np.concatenate(feats)
    Y = np.concatenate(labels)
    np.savez_compressed(cache_fp, X=X, y=Y, classes=np.array(classes))
    print(f"Cached features -> {cache_fp}")
    return X, Y, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/inat_raw")
    ap.add_argument("--backbone", default="dinov2_vits14",
                    choices=["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14",
                             "effnet_b0"])
    ap.add_argument("--out", default="models")
    ap.add_argument("--cache", default="../data/feature_cache")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--test-size", type=float, default=0.15)
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = pick_device()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, classes = extract_features(args.data, args.backbone, device,
                                     args.batch_size, args.cache)
    print(f"\nFeatures: {X.shape} | classes: {len(classes)} -> {classes}")

    # Stratified train / val / test.
    # NOTE: when you move to REAL camera-trap data with location metadata,
    # replace this with a LOCATION-DISJOINT split (GroupShuffleSplit on site)
    # to avoid the 'Terra Incognita' background-memorization leak.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=args.test_size + args.val_size,
        stratify=y, random_state=args.seed)
    rel_test = args.test_size / (args.test_size + args.val_size)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=rel_test, stratify=y_tmp,
        random_state=args.seed)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_val_s, X_te_s = (scaler.transform(a)
                               for a in (X_tr, X_val, X_te))

    # Small sweep over regularization strength on the val set.
    # scikit-learn 1.9 removed the legacy multi_class/n_jobs kwargs from
    # LogisticRegression; the default multinomial lbfgs solver is the
    # compatible path for this multiclass probe.
    best = None
    for C in [0.01, 0.05, 0.1, 0.5, 1.0]:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        clf.fit(X_tr_s, y_tr)
        vf1 = f1_score(y_val, clf.predict(X_val_s), average="macro")
        print(f"  C={C:<5} val macro-F1={vf1:.4f}")
        if best is None or vf1 > best[0]:
            best = (vf1, C, clf)
    _, bestC, clf = best
    print(f"Best C={bestC}")

    # Honest test-set evaluation.
    y_pred = clf.predict(X_te_s)
    macro_f1 = f1_score(y_te, y_pred, average="macro")
    acc = (y_pred == y_te).mean()
    print(f"\n=== TEST ===  accuracy={acc:.4f}  macro-F1={macro_f1:.4f}")
    report = classification_report(y_te, y_pred, target_names=classes,
                                   digits=3, zero_division=0)
    print(report)

    # Save confusion matrix.
    cm = confusion_matrix(y_te, y_pred)
    fig, axm = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(
        ax=axm, xticks_rotation=45, cmap="Blues", colorbar=False)
    plt.tight_layout()
    plt.savefig(out / f"confusion_{args.backbone}.png", dpi=150)
    plt.close()

    # Save the model bundle + metrics.
    joblib.dump({"backbone": args.backbone, "scaler": scaler, "clf": clf,
                 "classes": classes},
                out / f"probe_{args.backbone}.joblib")
    (out / f"metrics_{args.backbone}.json").write_text(json.dumps(
        {"backbone": args.backbone, "test_accuracy": float(acc),
         "test_macro_f1": float(macro_f1), "best_C": bestC,
         "n_classes": len(classes), "classes": classes,
         "report": classification_report(y_te, y_pred, target_names=classes,
                                          output_dict=True, zero_division=0)},
        indent=2))
    print(f"\nSaved model + metrics + confusion matrix to {out.resolve()}")
    print("Watch macro-F1, not accuracy. If it's ~0.99 on web images, remember "
          "that's the EASY setting — real trap images will be harder, and that "
          "gap is the whole point of the project.")


if __name__ == "__main__":
    main()
