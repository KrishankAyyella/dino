"""
04_predict.py
-------------
Run the trained model on new image(s). Includes an "uncertain -> human review"
gate (open-set handling) so the system never silently forces a confident-looking
wrong label. This is the seed of the real deployment / review workflow.

Usage:
    python 04_predict.py --model models/probe_dinov2_vits14.joblib --image some.jpg
    python 04_predict.py --model models/probe_dinov2_vits14.joblib --folder ../data/new_captures --csv preds.csv
"""

import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

# NOTE: this script re-defines the same backbone + transform used in training
# (03_train_dino_probe.py) so the features match exactly. Keep them in sync.

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def build_transform():
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_backbone(name, device):
    import torch.nn as nn
    if name.startswith("dinov2"):
        from backbone import load_dinov2           # vendored DINOv2 code: works offline
        model = load_dinov2(name, device)
        fwd = lambda x: model(x)
    elif name == "effnet_b0":
        from torchvision import models
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model = nn.Sequential(net.features, net.avgpool, nn.Flatten())
        fwd = lambda x: model(x)
    else:
        raise ValueError(name)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, fwd


@torch.no_grad()
def embed(paths, backbone, device, tf):
    model, fwd = build_backbone(backbone, device)
    feats = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        feats.append(fwd(x).float().cpu().numpy()[0])
    return np.array(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image")
    ap.add_argument("--folder")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--threshold", type=float, default=0.55,
                    help="below this max-probability -> 'uncertain (review)'")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    backbone, scaler, clf, classes = (bundle["backbone"], bundle["scaler"],
                                      bundle["clf"], bundle["classes"])
    device = pick_device()
    tf = build_transform()

    if args.image:
        paths = [Path(args.image)]
    elif args.folder:
        paths = [p for p in Path(args.folder).rglob("*")
                 if p.suffix.lower() in IMG_EXTS]
    else:
        raise SystemExit("pass --image or --folder")

    X = embed(paths, backbone, device, tf)
    Xs = scaler.transform(X)
    proba = clf.predict_proba(Xs)
    rows = []
    for p, pr in zip(paths, proba):
        idx = int(pr.argmax())
        conf = float(pr[idx])
        label = classes[idx] if conf >= args.threshold else "uncertain (review)"
        rows.append((str(p), label, f"{conf:.3f}",
                     classes[idx], f"{conf:.3f}"))
        print(f"{label:22s} {conf:5.2f}   {p.name}")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "prediction", "confidence",
                        "top_class", "top_prob"])
            w.writerows(rows)
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
