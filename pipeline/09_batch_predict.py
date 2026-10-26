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
  empty          no animal detected (typically 70-90% of real triggers)
  ok             confident prediction
  higher_taxon   species unclear but a genus/family/order holds most of the probability (--node-gate)
  review         below the confidence gate — a human should check
  unknown        doesn't resemble any known species (open-set detector)
  unidentifiable crop no classifier could label (tiny, over-exposed, near-black, no contrast, weak detection)

Field-shift options (all off by default; evidence in experiments/LOG.md, policies in policy.py)
  --sequence-gap S      average predictions over bursts (same folder = same camera, EXIF/mtime gap <= S seconds): +7.7 pt
  --adapt-unlabelled    re-standardise features AND re-estimate the class prior on this folder's own crops
                        (always both: each alone hurts 3-5 pt, together +2 pt)
  --species-list FILE   park checklist (one species key per line) used as a soft prior
  --records OUT.csv     per-camera species list: species with confident detections in >= --min-sequences sequences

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
import time
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))   # heads.py, md_compat, policy, backbone
import policy
from backbone import load_dinov2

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
        return load_dinov2(name, device)     # vendored code: works offline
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


def image_time(p):
    """Seconds since epoch: EXIF DateTimeOriginal if present, else file mtime."""
    try:
        ex = Image.open(p).getexif()
        v = ex.get_ifd(0x8769).get(0x9003) or ex.get(0x0132)
        if v:
            return time.mktime(time.strptime(str(v), "%Y:%m:%d %H:%M:%S"))
    except Exception:
        pass
    try:
        return float(Path(p).stat().st_mtime)
    except Exception:
        return None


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
    # --- field-shift options -------------------------------------------------
    ap.add_argument("--sequence-gap", type=float, default=0.0,
                    help="seconds; >0 averages predictions over bursts (camera = parent folder)")
    ap.add_argument("--adapt-unlabelled", action="store_true",
                    help="re-standardise features and re-estimate the class prior on this folder's own crops")
    ap.add_argument("--species-list", default=None, help="text file, one species key per line (soft prior)")
    ap.add_argument("--list-strength", type=float, default=0.5,
                    help="prior weight of species NOT on the list (0 = hard mask)")
    ap.add_argument("--node-gate", type=float, default=0.8,
                    help="answer at genus/family/order when that node holds >= this probability mass (0 = off)")
    ap.add_argument("--no-identifiability", action="store_true", help="disable the 'unidentifiable' route")
    ap.add_argument("--records", default=None, help="write per-camera species records CSV")
    ap.add_argument("--min-record-conf", type=float, default=0.9)
    ap.add_argument("--min-sequences", type=int, default=2)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    classes = [str(c) for c in bundle["classes"]]
    scaler, clf = bundle["scaler"], bundle["clf"]
    osd = bundle.get("openset")
    device = pick_device()
    model = build_backbone(bundle["backbone"], device)
    tf = build_transform()
    tax = policy.load_taxonomy() if args.node_gate > 0 and all(
        c in policy.load_taxonomy() for c in classes) else None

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
    items = []        # one per classified detection: dict(path, idx, dconf, feat, reasons)

    # ---------------- pass 1: detect + extract features ------------------------
    for p in tqdm(images, desc="detecting/extracting"):
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            rows.append([str(p), "", "unreadable", "", "", "", "", "", "", ""])
            tally["unreadable"] += 1
            continue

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
                                 "person detected", "", "", "", ""])
                    tally["human"] += 1
                elif vehicles:
                    rows.append([str(p), "", "vehicle", "", f"{vehicles[0]['conf']:.3f}",
                                 "vehicle detected", "", "", "", ""])
                    tally["vehicle"] += 1
                else:
                    rows.append([str(p), "", "empty", "", "", "no animal detected", "", "", "", ""])
                    tally["empty"] += 1
                continue
            animals = sorted(animals, key=lambda d: -d["conf"])[:args.max_animals]
            targets = [(crop_bbox(img, d["bbox"]), d["conf"]) for d in animals]
            targets = [(c, cf) for c, cf in targets if c is not None]
        else:
            targets = [(img, "")]

        for i, (crop, dconf) in enumerate(targets):
            with torch.no_grad():
                feat = model(tf(crop).unsqueeze(0).to(device)).float().cpu().numpy()[0]
            reasons = [] if args.no_identifiability else policy.unidentifiable_reasons(
                policy.crop_quality(crop), None if dconf == "" else float(dconf))
            items.append({"path": p, "idx": i, "dconf": dconf, "feat": feat, "reasons": reasons})

    # ---------------- pass 2: adaptation, aggregation, routing -----------------
    if items:
        F = np.stack([it["feat"] for it in items])
        if args.adapt_unlabelled:
            if len(F) < 50:
                print(f"! --adapt-unlabelled needs >= 50 crops (have {len(F)}); skipped")
                S = scaler.transform(F)
            else:
                S = (F - F.mean(0)) / (F.std(0) + 1e-6)        # target statistics (never applied alone)
        else:
            S = scaler.transform(F)
        P = clf.predict_proba(S)
        if args.adapt_unlabelled and len(F) >= 50:
            source_prior = np.asarray(bundle.get("train_prior", np.full(len(classes), 1 / len(classes))), float)
            pi = policy.em_prior(P, source_prior)
            P = P * (pi / source_prior)
            P /= P.sum(1, keepdims=True)
        if args.species_list:
            listed = [l.strip() for l in open(args.species_list) if l.strip() and not l.startswith("#")]
            miss = [s for s in listed if s not in classes]
            if miss:
                print(f"! species list entries not in the model's classes (ignored): {miss}")
            P = P * policy.species_list_prior(classes, listed, args.list_strength)
            P /= P.sum(1, keepdims=True)
        cams = [it["path"].parent.name for it in items]
        if args.sequence_gap > 0:
            seq = policy.group_sequences(cams, [image_time(it["path"]) for it in items], args.sequence_gap)
            P = policy.aggregate_sequences(P, seq)
        else:
            seq = np.arange(len(items))
        outl = osd.is_outlier(S) if osd is not None else np.zeros(len(items), bool)

        rec_rows = []
        for j, it in enumerate(items):
            status, label, conf, note = policy.route(
                P[j], classes, gate=args.gate, unknown=bool(outl[j]), reasons=it["reasons"],
                tax=tax, node_gate=args.node_gate)
            tally[{"ok": label}.get(status, status)] += 1
            top3 = np.argsort(P[j])[::-1][:3]
            dconf = it["dconf"]
            rows.append([str(it["path"]), it["idx"], status, label, f"{conf:.3f}", note,
                         f"{dconf:.3f}" if dconf != "" else "",
                         "; ".join(f"{classes[k]}:{P[j][k]:.2f}" for k in top3), int(seq[j]), cams[j]])
            rec_rows.append({"camera": cams[j], "sequence": int(seq[j]), "status": status,
                             "species": label, "confidence": conf})
            if args.sort_into:
                dest = Path(args.sort_into) / (label.replace(":", "_") if status in ("ok", "higher_taxon") else status)
                dest.mkdir(parents=True, exist_ok=True)
                try:
                    shutil.copy2(it["path"], dest / it["path"].name)
                except Exception:
                    pass
        if args.records:
            recs = policy.species_records(rec_rows, args.min_record_conf, args.min_sequences)
            with open(args.records, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["camera", "species", "n_sequences"])
                for cam, d in sorted(recs.items()):
                    for sp, n in sorted(d.items(), key=lambda kv: -kv[1]):
                        w.writerow([cam, sp, n])
            print(f"species records ({args.min_record_conf} conf, >= {args.min_sequences} sequences) -> {args.records}")

    # ---------------- write CSV ------------------------------------------------
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "detection_index", "status", "species",
                    "confidence", "note", "detector_confidence", "top3", "sequence", "camera"])
        w.writerows(rows)

    n_empty = tally["empty"]
    print(f"\nWrote {len(rows)} rows -> {args.out}")
    print("\nSummary")
    print(f"  images processed     {len(images)}")
    if detector is not None:
        pct = 100 * n_empty / max(1, len(images))
        print(f"  empty frames removed {n_empty}  ({pct:.1f}%)")
        print(f"  -> human review avoided on {n_empty} images")
    print(f"  needs review         {tally['review']}")
    print(f"  higher-taxon answers {tally['higher_taxon']}")
    print(f"  unidentifiable       {tally['unidentifiable']}")
    print(f"  unknown species      {tally['unknown']}")
    print("\n  species detected:")
    for lbl, n in tally.most_common():
        if lbl in classes:
            print(f"    {lbl:24s} {n}")


if __name__ == "__main__":
    main()
