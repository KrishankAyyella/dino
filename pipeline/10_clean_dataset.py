"""
10_clean_dataset.py — find likely mislabelled or unusable training images
=========================================================================
Web-sourced data is never perfectly clean, even from iNaturalist. Typical
problems in a scraped wildlife set:

  * genuinely wrong species (misidentified, or the photo shows a different
    animal than the observation's subject)
  * captive/zoo animals with backgrounds unlike any field image
  * images where the animal is tiny, absent, or heavily obscured
  * duplicates and near-duplicates that inflate scores

Rather than eyeballing 12,000 images, this uses the model itself.

Method — out-of-fold prediction
-------------------------------
Train on K-1 folds, predict the held-out fold, repeat. Every image therefore
gets a prediction from a model that never saw it. Images where the model is
*confidently wrong* are the strongest mislabel candidates: the features say one
species, the folder says another.

This is the standard "confident learning" idea, and it works well on frozen
features because the representation is fixed and trustworthy — disagreement
points at the label, not at an undertrained network.

The script never deletes anything. It writes a CSV ranked by suspicion and
optionally builds a contact sheet so you can check the worst cases in seconds.

Usage
-----
    python 10_clean_dataset.py --data ../data/crops --backbone dinov2_vits14
    python 10_clean_dataset.py --data ../data/crops --contact-sheet suspects.png
    # then, if you agree with the flags:
    python 10_clean_dataset.py --data ../data/crops --apply --quarantine ../data/suspect
"""

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_backbone(name, device):
    if name.startswith("dinov2"):
        model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    else:
        from torchvision import models as tvm
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        model = nn.Sequential(net.features, net.avgpool, nn.Flatten())
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def extract(data_dir, backbone, device, batch_size):
    tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    ds = datasets.ImageFolder(data_dir, transform=tf)
    model = build_backbone(backbone, device)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    feats, labels = [], []
    for x, y in tqdm(loader, desc="features"):
        feats.append(model(x.to(device)).float().cpu().numpy())
        labels.append(y.numpy())
    return (np.concatenate(feats), np.concatenate(labels),
            ds.classes, [s[0] for s in ds.samples])


def out_of_fold_probs(X, y, folds=5, seed=42):
    """Every image predicted by a model that never saw it."""
    P = np.zeros((len(y), len(np.unique(y))))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in tqdm(list(skf.split(X, y)), desc="out-of-fold"):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=0.05, max_iter=4000,
                                 class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        P[te] = clf.predict_proba(sc.transform(X[te]))
    return P


def near_duplicates(X, files, thresh=0.995):
    """Cosine-similarity duplicate pairs — these leak across splits."""
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    dupes, n = [], len(Xn)
    block = 512
    for i in range(0, n, block):
        sims = Xn[i:i + block] @ Xn.T
        for r in range(sims.shape[0]):
            gi = i + r
            hits = np.where(sims[r] > thresh)[0]
            for j in hits:
                if j > gi:
                    dupes.append((files[gi], files[j], float(sims[r, j])))
    return dupes


def contact_sheet(rows, out_png, n=24, cols=6, size=160):
    picks = rows[:n]
    if not picks:
        return
    r = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, r * size), "black")
    for i, row in enumerate(picks):
        try:
            im = Image.open(row["path"]).convert("RGB").resize((size, size))
        except Exception:
            continue
        sheet.paste(im, ((i % cols) * size, (i // cols) * size))
    sheet.save(out_png)
    print(f"contact sheet -> {out_png} (worst {len(picks)}; "
          f"order matches the top of the CSV)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/crops")
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--out", default="dataset_audit.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.70,
                    help="flag if the model gives the TRUE class less than "
                         "this probability while confidently predicting another")
    ap.add_argument("--contact-sheet", default=None)
    ap.add_argument("--check-duplicates", action="store_true")
    ap.add_argument("--apply", action="store_true",
                    help="move flagged images into --quarantine")
    ap.add_argument("--quarantine", default="../data/suspect")
    args = ap.parse_args()

    device = pick_device()
    X, y, classes, files = extract(args.data, args.backbone, device,
                                   args.batch_size)
    print(f"{len(y)} images, {len(classes)} classes\n")

    P = out_of_fold_probs(X, y, args.folds)
    pred = P.argmax(1)
    true_p = P[np.arange(len(y)), y]
    pred_p = P[np.arange(len(y)), pred]

    rows = []
    for i in range(len(y)):
        suspicious = (pred[i] != y[i]) and (true_p[i] < args.threshold)
        rows.append({
            "path": files[i],
            "labelled": classes[y[i]],
            "predicted": classes[pred[i]],
            "prob_labelled": round(float(true_p[i]), 4),
            "prob_predicted": round(float(pred_p[i]), 4),
            "suspicion": round(float(pred_p[i] - true_p[i]), 4),
            "flagged": suspicious,
        })
    rows.sort(key=lambda r: -r["suspicion"])

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    flagged = [r for r in rows if r["flagged"]]
    print(f"flagged {len(flagged)} / {len(rows)} images "
          f"({100*len(flagged)/len(rows):.1f}%) -> {args.out}")

    per_class = {}
    for r in flagged:
        per_class[r["labelled"]] = per_class.get(r["labelled"], 0) + 1
    if per_class:
        print("\nmost-affected classes (high counts suggest a genuinely hard "
              "class OR contaminated scraping):")
        for c, n in sorted(per_class.items(), key=lambda kv: -kv[1])[:8]:
            total = int((y == classes.index(c)).sum())
            print(f"  {c:24s} {n:4d} / {total}  ({100*n/total:.0f}%)")

    print("\ntop 10 most suspicious:")
    for r in rows[:10]:
        print(f"  {r['labelled']:20s} -> {r['predicted']:20s} "
              f"({r['prob_predicted']:.2f} vs {r['prob_labelled']:.2f})  "
              f"{Path(r['path']).name}")

    if args.check_duplicates:
        d = near_duplicates(X, files)
        print(f"\nnear-duplicate pairs (cos > 0.995): {len(d)}")
        for a, b, s in d[:5]:
            print(f"  {s:.4f}  {Path(a).name}  ==  {Path(b).name}")
        if d:
            print("  These can leak across train/test — consider removing one "
                  "of each pair.")

    if args.contact_sheet:
        contact_sheet(flagged, args.contact_sheet)

    if args.apply:
        q = Path(args.quarantine)
        moved = 0
        for r in flagged:
            dest = q / r["labelled"]
            dest.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(r["path"], dest / Path(r["path"]).name)
                moved += 1
            except Exception:
                pass
        print(f"\nmoved {moved} flagged images -> {q.resolve()}")
        print("Retrain to see the effect. Review them first — some flags are "
              "genuinely hard images rather than wrong labels, and removing "
              "those makes the model look better without being better.")
    else:
        print("\n(no files changed — review the CSV, then re-run with --apply)")


if __name__ == "__main__":
    main()
