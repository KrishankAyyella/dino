"""
02_run_megadetector.py  (OPTIONAL for Phase 1, ESSENTIAL for real trap data)
----------------------------------------------------------------------------
Run MegaDetector to (a) find the animal, (b) crop it out, (c) drop blanks.

Why:
  * On REAL camera-trap images this filters the 70-90% empty frames and crops
    the animal so the classifier stops cheating off the background (the
    'Terra Incognita' problem). This is the single biggest robustness upgrade.
  * On iNaturalist images it's less critical (they're already animal-centric),
    but cropping still helps by removing distracting background, so it's a
    good habit to keep the two datasets consistent.

Install first:
    pip install megadetector

Usage:
    python 02_run_megadetector.py --in ../data/inat_raw --out ../data/crops
    # real trap data later:
    python 02_run_megadetector.py --in ../data/balipara_raw --out ../data/crops --keep-empty

Category ids from MegaDetector:  1 = animal, 2 = person, 3 = vehicle.
"""

import argparse
import json
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def load_detector(model="MDV5A"):
    """MDV5A is very stable. For MegaDetector v6 pass e.g. "MDV6-yolov9-c"."""
    from md_compat import load_megadetector
    return load_megadetector(model)


def crop_box(img, bbox, margin=0.06):
    """bbox = normalized [xmin, ymin, w, h] -> PIL crop with a small margin."""
    W, H = img.size
    x, y, w, h = bbox
    x0 = max(0, (x - margin) * W)
    y0 = max(0, (y - margin) * H)
    x1 = min(W, (x + w + margin) * W)
    y1 = min(H, (y + h + margin) * H)
    if x1 <= x0 or y1 <= y0:
        return None
    return img.crop((x0, y0, x1, y1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True,
                    help="root with class subfolders")
    ap.add_argument("--out", default="../data/crops")
    ap.add_argument("--model", default="MDV5A")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--image-size", type=int, default=None,
                    help="inference size (default: model's native, 1280 for "
                         "MDv5). 640 is ~4x faster on CPU and loses nothing "
                         "for sources whose long side is <= ~640 px")
    ap.add_argument("--save-detections", default=None,
                    help="append one JSON line per image (all detections >= "
                         "--conf, blanks included) to this file; lets later "
                         "experiments reuse boxes (e.g. background masking) "
                         "without re-running the detector")
    ap.add_argument("--keep-empty", action="store_true",
                    help="save blanks into an 'empty' class (for real traps)")
    args = ap.parse_args()

    detector = load_detector(args.model)
    in_root, out_root = Path(args.inp), Path(args.out)
    classes = [d for d in in_root.iterdir() if d.is_dir()]

    det_fh = open(args.save_detections, "a") if args.save_detections else None
    n_crop, n_empty = 0, 0
    for cls_dir in classes:
        imgs = [p for p in cls_dir.rglob("*") if p.suffix.lower() in IMG_EXTS]
        out_dir = out_root / cls_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in tqdm(imgs, desc=f"{cls_dir.name:20s}"):
            if (out_dir / f"{p.stem}.jpg").exists():
                continue          # resume support
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                continue
            res = detector.generate_detections_one_image(
                img, str(p), detection_threshold=args.conf,
                image_size=args.image_size)
            if det_fh is not None:
                det_fh.write(json.dumps({
                    "file": str(p.relative_to(in_root)), "size": list(img.size),
                    "detections": [{"category": d["category"],
                                    "conf": round(d["conf"], 4),
                                    "bbox": [round(v, 5) for v in d["bbox"]]}
                                   for d in res.get("detections", [])]}) + "\n")
                det_fh.flush()
            animals = [d for d in res.get("detections", [])
                       if d["category"] == "1" and d["conf"] >= args.conf]
            if not animals:
                n_empty += 1
                if args.keep_empty:
                    ed = out_root / "empty"
                    ed.mkdir(parents=True, exist_ok=True)
                    img.save(ed / f"{cls_dir.name}_{p.stem}.jpg")
                continue
            best = max(animals, key=lambda d: d["conf"])
            crop = crop_box(img, best["bbox"])
            if crop is not None:
                crop.save(out_dir / f"{p.stem}.jpg")
                n_crop += 1

    print(f"\nDone. {n_crop} crops saved, {n_empty} blanks "
          f"({'kept' if args.keep_empty else 'skipped'}).")
    print(f"Crops -> {out_root.resolve()}")
    print("Next: python 03_train_dino_probe.py --data ../data/crops")


if __name__ == "__main__":
    main()
