"""
05_eval_on_dataset.py
---------------------
Evaluate an ALREADY-TRAINED probe on a NEW labeled image folder — i.e. test how
well the model transfers to data it was never trained on.

Two uses:
  * The LILA real-trap test (point 2): download a small subset of a real
    camera-trap dataset (e.g. SWG Vietnam/Lao) for species that overlap ours,
    arrange as  <folder>/<class>/*.jpg,  and run this. The macro-F1 here vs. the
    0.933 on iNat photos = the size of the web->trap domain gap.
  * The Balipara test (later): the moment the NGO sends real images, point this
    at them to get an honest field-accuracy number.

Because real datasets name classes differently (scientific names, LILA
categories), pass an optional --class-map JSON:  {"Rusa unicolor": "sambar", ...}
Folders whose (mapped) name isn't one of the model's classes are reported as
"out-of-vocabulary" — the model has no output for them, so they can't be right.

Optional --detect runs MegaDetector to crop the animal first (needs
`pip install megadetector`), which is how you'd score the real deployment path.

Usage:
    python 05_eval_on_dataset.py --model models/probe_dinov2_vits14.joblib \
        --data ../data/lila_swg --out models/eval_lila --detect \
        --class-map class_map.json
"""

import argparse
import json
from pathlib import Path

import sys
import joblib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_backbone(name, device):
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


def build_transform(img_size=224):
    from torchvision import transforms
    # Match 03_train_dino_probe.py exactly so features are comparable.
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def maybe_load_detector(use_detect, model="MDV5A"):
    if not use_detect:
        return None
    from md_compat import load_megadetector
    return load_megadetector(model)


def crop_animal(detector, img, path, conf=0.2, margin=0.06):
    res = detector.generate_detections_one_image(img, str(path),
                                                 detection_threshold=conf)
    animals = [d for d in res.get("detections", [])
               if d["category"] == "1" and d["conf"] >= conf]
    if not animals:
        return None  # blank -> skip (or count as empty)
    b = max(animals, key=lambda d: d["conf"])["bbox"]
    W, H = img.size
    x, y, w, h = b
    box = (max(0, (x - margin) * W), max(0, (y - margin) * H),
           min(W, (x + w + margin) * W), min(H, (y + h + margin) * H))
    return img.crop(box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="folder with <class>/*.jpg")
    ap.add_argument("--out", default="models/eval_external")
    ap.add_argument("--class-map", default=None,
                    help="JSON mapping dataset folder name -> model class")
    ap.add_argument("--detect", action="store_true",
                    help="crop with MegaDetector before classifying")
    ap.add_argument("--reference-f1", type=float, default=0.933,
                    help="the in-domain (iNat) macro-F1 to compare against")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="images per forward pass (was 1; ~10x faster on CPU)")
    ap.add_argument("--min-support", type=int, default=20,
                    help="classes with fewer test images than this are excluded "
                         "from the headline macro-F1 (too few to be meaningful)")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    backbone, scaler, clf = bundle["backbone"], bundle["scaler"], bundle["clf"]
    model_classes = [str(c) for c in bundle["classes"]]
    cls_to_idx = {c: i for i, c in enumerate(model_classes)}

    cmap = {}
    if args.class_map:
        cmap = json.loads(Path(args.class_map).read_text())

    device = pick_device()
    model, fwd = build_backbone(backbone, device)
    tf = build_transform()
    detector = maybe_load_detector(args.detect)

    y_true, y_pred, oov, skipped = [], [], {}, 0
    data_root = Path(args.data)
    folders = sorted([d for d in data_root.iterdir() if d.is_dir()])
    buf_x, buf_y = [], []

    def flush():
        if not buf_x:
            return
        with torch.no_grad():
            feats = fwd(torch.stack(buf_x).to(device)).float().cpu().numpy()
        preds = clf.predict(scaler.transform(feats))
        y_pred.extend(int(q) for q in preds)
        y_true.extend(buf_y)
        buf_x.clear()
        buf_y.clear()

    for folder in folders:
        raw_name = folder.name
        mapped = cmap.get(raw_name, raw_name)
        in_vocab = mapped in cls_to_idx
        imgs = [p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS]
        if not imgs:
            continue                      # empty folder — skip, don't crash
        if not in_vocab:
            oov[raw_name] = len(imgs)
            continue
        for p in imgs:
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                continue
            if detector is not None:
                crop = crop_animal(detector, img, p)
                if crop is None:
                    skipped += 1
                    continue
                img = crop
            buf_x.append(tf(img))
            buf_y.append(cls_to_idx[mapped])
            if len(buf_x) >= args.batch_size:
                flush()
    flush()

    if not y_true:
        raise SystemExit("No evaluable images (check --class-map / folder names).")

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    labels = [model_classes[i] for i in present]

    acc = (y_true == y_pred).mean()

    # ---- macro-F1, computed honestly ---------------------------------
    # A class the external dataset simply does NOT contain must not be
    # averaged in as F1 = 0. Those classes appear only because the model
    # predicted them (false positives); scoring them as total failures makes
    # the domain gap look catastrophic when it isn't. We therefore report
    # macro-F1 over classes that are actually PRESENT, and — because a class
    # with 3 images is statistically meaningless — also over classes with at
    # least --min-support examples. The latter is the number to quote.
    evaluated = sorted(set(y_true.tolist()))
    f1_all = f1_score(y_true, y_pred, average="macro")            # includes empties
    f1_present = f1_score(y_true, y_pred, labels=evaluated,
                          average="macro", zero_division=0)
    counts = {c: int((y_true == c).sum()) for c in evaluated}
    solid = [c for c in evaluated if counts[c] >= args.min_support]
    f1_solid = (f1_score(y_true, y_pred, labels=solid, average="macro",
                         zero_division=0) if solid else float("nan"))
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n=== EXTERNAL EVAL ({data_root.name}) ===")
    print(f"images evaluated: {len(y_true)} | detect={args.detect} "
          f"| skipped(blank): {skipped}")
    print(f"classes present in this dataset: {len(evaluated)} / "
          f"{len(model_classes)} known to the model")
    print(f"\n  accuracy                              {acc:.4f}")
    print(f"  weighted F1                           {f1_weighted:.4f}")
    print(f"  macro-F1 (classes present)            {f1_present:.4f}")
    print(f"  macro-F1 (>= {args.min_support} images)  "
          f"{f1_solid:.4f}   <- quote this one")
    missing = [model_classes[c] for c in range(len(model_classes))
               if c not in evaluated]
    if missing:
        print(f"\n  {len(missing)} known classes absent from this dataset "
              f"(excluded from macro-F1, as they should be):")
        print("    " + ", ".join(missing))
    thin = [model_classes[c] for c in evaluated if counts[c] < args.min_support]
    if thin:
        print(f"  {len(thin)} class(es) below {args.min_support} images "
              f"(too few to be meaningful): "
              + ", ".join(f"{m}({counts[model_classes.index(m)]})" for m in thin))

    print(f"\n  in-domain reference macro-F1          {args.reference_f1:.3f}")
    print(f"  DOMAIN GAP                            "
          f"{f1_solid - args.reference_f1:+.3f}")
    if oov:
        print(f"\nout-of-vocabulary folders (not classes the model knows): {oov}")
    print("\n" + classification_report(y_true, y_pred, labels=present,
                                        target_names=labels, digits=3,
                                        zero_division=0))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=present)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, xticks_rotation=45, cmap="Oranges", colorbar=False)
    plt.tight_layout()
    plt.savefig(out / "confusion_external.png", dpi=150)
    plt.close()
    (out / "eval.json").write_text(json.dumps(
        {"dataset": data_root.name, "detect": args.detect,
         "n_images": int(len(y_true)), "accuracy": float(acc),
         "weighted_f1": float(f1_weighted),
         "macro_f1_present": float(f1_present),
         "macro_f1_min_support": float(f1_solid),
         "min_support": args.min_support,
         "macro_f1_naive_incl_absent_classes": float(f1_all),
         "n_classes_present": len(evaluated),
         "classes_absent": missing,
         "reference_f1": args.reference_f1,
         "domain_gap": float(f1_solid - args.reference_f1),
         "per_class_support": {model_classes[c]: counts[c] for c in evaluated},
         "out_of_vocab": oov, "skipped_blank": skipped}, indent=2))
    print(f"\nSaved -> {out.resolve()}")


if __name__ == "__main__":
    main()
