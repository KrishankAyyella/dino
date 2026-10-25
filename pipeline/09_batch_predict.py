"""
09_batch_predict.py — process a whole folder of camera-trap images
==================================================================
This is what a field team actually needs: point it at an SD-card dump, get a
spreadsheet back. The web app is for demonstration; this is for work.

For every image it reports: whether an animal was found, the species, the
confidence, whether it needs human review, and — unlike the demo — it handles
**multiple animals per frame**, writing one row per detection.

Review flags
------------
  empty        no animal detected (typically 70-90% of real triggers)
  ok           confident prediction
  review       below the confidence gate — a human should check
  unknown      doesn't resemble any known species (open-set detector);
               likely a species outside the roster

Usage
-----
    python 09_batch_predict.py --model models_advanced/probe_dinov2_vits14.joblib \
        --in /Volumes/CAMERA_SD --out results.csv

    # also copy detections into per-species folders for quick browsing
    python 09_batch_predict.py --model ... --in ./frames --out results.csv \
        --sort-into ./sorted

    # summary only
    python 09_batch_predict.py --model ... --in ./frames --out results.csv --quiet
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))   # heads.py, md_compat

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_backbone(name, device):
    import torch.nn as nn
    if name.startswith("dinov2"):
        model = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    elif name == "effnet_b0":
        from torchvision import models as tvm
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        model = nn.Sequential(net.features, net.avgpool, nn.Flatten())
    else:
        raise ValueError(name)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_transform(size=224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(int(size * 1.15)), transforms.CenterCrop(size),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def crop_bbox(img, bbox, margin=0.06):
    W, H = img.size
    x, y, w, h = bbox
    box = (max(0, (x - margin) * W), max(0, (y - margin) * H),
           min(W, (x + w + margin) * W), min(H, (y + h + margin) * H))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return img.crop(box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--gate", type=float, default=0.55,
                    help="confidence below this -> flagged for review")
    ap.add_argument("--det-conf", type=float, default=0.2)
    ap.add_argument("--no-detect", action="store_true",
                    help="classify whole frames (not recommended)")
    ap.add_argument("--max-animals", type=int, default=5,
                    help="max detections classified per frame")
    ap.add_argument("--sort-into", default=None,
                    help="also copy each image into <dir>/<label>/")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    classes = [str(c) for c in bundle["classes"]]
    scaler, clf = bundle["scaler"], bundle["clf"]
    osd = bundle.get("openset")
    device = pick_device()
    model = build_backbone(bundle["backbone"], device)
    tf = build_transform()

    detector = None
    if not args.no_detect:
        try:
            from md_compat import load_megadetector
            detector = load_megadetector("MDV5A", verbose=not args.quiet)
        except Exception as e:
            print(f"! MegaDetector unavailable ({type(e).__name__}); "
                  f"classifying whole frames. Empty-frame filtering is OFF.")

    root = Path(args.inp)
    images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"no images found under {root.resolve()}")
    print(f"{len(images)} images from {root.resolve()}\n")

    rows, tally = [], Counter()

    for p in tqdm(images, desc="processing"):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            rows.append([str(p), "", "unreadable", "", "", "", "", ""])
            tally["unreadable"] += 1
            continue

        # ---- detection -------------------------------------------------
        dets = []
        if detector is not None:
            try:
                res = detector.generate_detections_one_image(
                    img, str(p), detection_threshold=args.det_conf)
                dets = [d for d in res.get("detections", [])
                        if d["conf"] >= args.det_conf]
            except Exception:
                dets = []
            animals = [d for d in dets if d["category"] == "1"]
            people = [d for d in dets if d["category"] == "2"]
            vehicles = [d for d in dets if d["category"] == "3"]

            if not animals:
                if people:
                    rows.append([str(p), "", "human", "", f"{people[0]['conf']:.3f}",
                                 "person detected", "", ""])
                    tally["human"] += 1
                elif vehicles:
                    rows.append([str(p), "", "vehicle", "", f"{vehicles[0]['conf']:.3f}",
                                 "vehicle detected", "", ""])
                    tally["vehicle"] += 1
                else:
                    rows.append([str(p), "", "empty", "", "", "no animal detected", "", ""])
                    tally["empty"] += 1
                continue
            animals = sorted(animals, key=lambda d: -d["conf"])[:args.max_animals]
            targets = [(crop_bbox(img, d["bbox"]), d["conf"]) for d in animals]
            targets = [(c, cf) for c, cf in targets if c is not None]
        else:
            targets = [(img, "")]

        # ---- classification -------------------------------------------
        for i, (crop, dconf) in enumerate(targets):
            with torch.no_grad():
                feat = model(tf(crop).unsqueeze(0).to(device)).float().cpu().numpy()
            fs = scaler.transform(feat)
            probs = clf.predict_proba(fs)[0]
            k = int(probs.argmax())
            label, conf = classes[k], float(probs[k])

            status = "ok"
            note = ""
            if osd is not None and bool(osd.is_outlier(fs)[0]):
                status, note = "unknown", "unlike any known species"
                tally["unknown"] += 1
            elif conf < args.gate:
                status = "review"
                tally["review"] += 1
            else:
                tally[label] += 1

            top3 = np.argsort(probs)[::-1][:3]
            rows.append([
                str(p), i, status, label if status != "unknown" else "",
                f"{conf:.3f}",
                note or ("" if status == "ok" else "below confidence gate"),
                f"{dconf:.3f}" if dconf != "" else "",
                "; ".join(f"{classes[j]}:{probs[j]:.2f}" for j in top3),
            ])

            if args.sort_into:
                dest = Path(args.sort_into) / (
                    label if status == "ok" else status)
                dest.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(p, dest / p.name)
                except Exception:
                    pass

    # ---- write CSV -----------------------------------------------------
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "detection_index", "status", "species",
                    "confidence", "note", "detector_confidence", "top3"])
        w.writerows(rows)

    # ---- summary --------------------------------------------------------
    n_empty = tally["empty"]
    print(f"\nWrote {len(rows)} rows -> {args.out}")
    print("\nSummary")
    print(f"  images processed     {len(images)}")
    if detector is not None:
        pct = 100 * n_empty / max(1, len(images))
        print(f"  empty frames removed {n_empty}  ({pct:.1f}%)")
        print(f"  -> human review avoided on {n_empty} images")
    print(f"  needs review         {tally['review']}")
    print(f"  unknown species      {tally['unknown']}")
    print("\n  species detected:")
    for lbl, n in tally.most_common():
        if lbl in classes:
            print(f"    {lbl:24s} {n}")


if __name__ == "__main__":
    main()
