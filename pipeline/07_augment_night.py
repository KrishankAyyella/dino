"""
07_augment_night.py — simulate nocturnal infrared camera-trap frames
====================================================================
Roughly half of all camera-trap captures are taken at night under infrared
illumination. Those frames look nothing like daytime photographs: they are
monochrome, low-contrast, noisy, lit by a harsh central flash that falls off
sharply toward the edges, and often motion-blurred.

We have no real IR data yet. But we can *approximate* it well enough to teach
the classifier not to depend on colour — which is the single biggest reason a
daytime-trained model collapses at night.

The transform chain (applied with randomised strength):
  1. desaturate            IR sensors are monochrome
  2. red-weighted mixing   IR response is not the same as luminance; fur that
                           reflects IR appears brighter than it looks by eye
  3. contrast compression  IR frames are flatter than daylight
  4. flash falloff         bright centre, dark corners (vignette)
  5. sensor noise          higher ISO at night
  6. slight blur           motion + longer exposure

This is deliberately *approximate*. It is not a substitute for real night
imagery — it is a regulariser that removes colour dependence and makes the
model robust to monochrome, low-contrast input.

Usage
-----
    # create an IR-simulated copy of the cropped dataset
    python 07_augment_night.py --in ../data/crops --out ../data/crops_night

    # preview a few before/after pairs (writes a PNG contact sheet)
    python 07_augment_night.py --in ../data/crops --preview night_preview.png

Then train on both together:
    python 08_train_advanced.py --data ../data/crops --extra-data ../data/crops_night
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def to_infrared(img: Image.Image, rng: random.Random) -> Image.Image:
    """Convert a daytime RGB photo into a plausible IR night frame."""
    a = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0

    # 1+2. IR-weighted monochrome. Real IR sensors respond strongly in the
    # near-infrared, where chlorophyll and many animal coats are bright, so we
    # weight red/green upward rather than using perceptual luminance.
    w = np.array([0.50, 0.35, 0.15], dtype=np.float32)
    w = w * rng.uniform(0.9, 1.1)          # per-image sensor variation
    w = w / w.sum()
    gray = (a * w).sum(axis=2)

    # Vegetation lift: foliage reflects IR strongly (the "Wood effect").
    veg = np.clip((a[..., 1] - a[..., 0]) * rng.uniform(0.2, 0.5), 0, None)
    gray = np.clip(gray + veg, 0, 1)

    # 3. Contrast compression toward mid-grey.
    c = rng.uniform(0.55, 0.85)
    gray = np.clip((gray - 0.5) * c + 0.5 * rng.uniform(0.85, 1.0), 0, 1)

    # 4. IR flash falloff — bright centre, dark corners.
    h, wd = gray.shape
    yy, xx = np.mgrid[0:h, 0:wd].astype(np.float32)
    cy, cx = h / 2 + rng.uniform(-h * .08, h * .08), wd / 2 + rng.uniform(-wd * .08, wd * .08)
    r = np.sqrt(((yy - cy) / (h / 2)) ** 2 + ((xx - cx) / (wd / 2)) ** 2)
    strength = rng.uniform(0.25, 0.60)
    gray = np.clip(gray * (1.0 - strength * np.clip(r, 0, 1.6) ** 2), 0, 1)

    # Occasional hot-spot: subject very close to the flash blows out.
    if rng.random() < 0.25:
        gray = np.clip(gray * (1.0 + 0.5 * np.exp(-(r ** 2) * 3)), 0, 1)

    # 5. Sensor noise.
    gray = np.clip(gray + np.random.normal(0, rng.uniform(0.01, 0.05), gray.shape), 0, 1)

    out = Image.fromarray((gray * 255).astype(np.uint8)).convert("RGB")

    # 6. Motion / focus blur.
    if rng.random() < 0.55:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4)))

    # Final brightness jitter — some night frames are very dark.
    out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.6, 1.05))
    return out


def make_preview(in_root: Path, out_png: Path, n=6, seed=0):
    rng = random.Random(seed)
    imgs = [p for p in in_root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if not imgs:
        raise SystemExit(f"no images under {in_root}")
    picks = rng.sample(imgs, min(n, len(imgs)))

    tiles, size = [], 224
    for p in picks:
        day = Image.open(p).convert("RGB").resize((size, size))
        night = to_infrared(day, rng)
        tiles.append((day, night))

    sheet = Image.new("RGB", (size * len(tiles), size * 2), "black")
    for i, (d, n_) in enumerate(tiles):
        sheet.paste(d, (i * size, 0))
        sheet.paste(n_, (i * size, size))
    sheet.save(out_png)
    print(f"Preview written to {out_png}  (top row = original, bottom = simulated IR)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="../data/crops")
    ap.add_argument("--out", default="../data/crops_night")
    ap.add_argument("--preview", default=None,
                    help="write a before/after contact sheet and exit")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="fraction of images to convert (default all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    in_root = Path(args.inp)
    if not in_root.exists():
        raise SystemExit(f"input not found: {in_root.resolve()}")

    if args.preview:
        make_preview(in_root, Path(args.preview), seed=args.seed)
        return

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    out_root = Path(args.out)
    classes = sorted([d for d in in_root.iterdir() if d.is_dir()])
    if not classes:
        raise SystemExit(f"no class folders in {in_root.resolve()}")

    total = 0
    for cls in classes:
        imgs = [p for p in cls.rglob("*") if p.suffix.lower() in IMG_EXTS]
        if args.fraction < 1.0:
            imgs = rng.sample(imgs, max(1, int(len(imgs) * args.fraction)))
        dst = out_root / cls.name
        dst.mkdir(parents=True, exist_ok=True)
        for p in tqdm(imgs, desc=f"{cls.name:24s}"):
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                continue
            to_infrared(img, rng).save(dst / f"night_{p.stem}.jpg", quality=90)
            total += 1

    print(f"\nCreated {total} simulated night frames -> {out_root.resolve()}")
    print("\nTrain on day + simulated night together:")
    print(f"  python 08_train_advanced.py --data {args.inp} "
          f"--extra-data {args.out}")
    print("\nSanity-check realism first:")
    print(f"  python 07_augment_night.py --in {args.inp} --preview night_preview.png")


if __name__ == "__main__":
    main()
