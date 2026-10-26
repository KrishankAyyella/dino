"""
exp08a_detect.py -- run one detector over an image list, write detections (conf >= 0.05) as jsonl
=============================================================================================
  --model v5a   MegaDetector v5a  (megadetector pkg, YOLOv5, native 1280 px)         [main venv]
  --model v6c   MDV6-yolov9-c     (Ultralytics YOLOv9-compact, imgsz 1280)           [.venv_sn]
  --model v6e   MDV6-yolov9-e / v6r = MDV6-rtdetr-c                                   [.venv_sn]
Weights for v6*: Zenodo record 15398270 (data/md_models/*.pt). Single thread per process; --shards N --shard i
splits the list so several processes can run in parallel.  Category ids are normalised to MD's
'1' animal / '2' person / '3' vehicle.
Usage: python exp08a_detect.py --model v6c --list data/exp08/images.txt --out data/exp08/det_v6c_0.jsonl --shards 4 --shard 0
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shards", type=int, default=1)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--conf", type=float, default=0.05)
a = ap.parse_args()
os.environ["OMP_NUM_THREADS"] = "1"
import torch
torch.set_num_threads(1)
from PIL import Image

paths = [l.strip() for l in open(a.list) if l.strip()][a.shard::a.shards]
done = set()
if Path(a.out).exists():
    done = {json.loads(l)["file"] for l in open(a.out)}
if a.model == "v5a":
    sys.path.insert(0, str(ROOT / "pipeline"))
    from md_compat import load_megadetector
    det = load_megadetector("MDV5A", verbose=False)

    def run(img, p):
        r = det.generate_detections_one_image(img, p, detection_threshold=a.conf)
        return [{"category": d["category"], "conf": round(d["conf"], 4),
                 "bbox": [round(v, 5) for v in d["bbox"]]} for d in r.get("detections", [])]
else:
    from ultralytics import YOLO
    w = {"v6c": "MDV6-yolov9-c.pt", "v6e": "MDV6-yolov9-e.pt", "v6r": "MDV6-rtdetr-c.pt"}[a.model]
    yolo = YOLO(str(ROOT / "data/md_models" / w))

    def run(img, p):
        r = yolo.predict(img, imgsz=1280, conf=a.conf, verbose=False, device="cpu")[0]
        W, H = img.size
        out = []
        for (x1, y1, x2, y2), c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            out.append({"category": str(int(k) + 1), "conf": round(c, 4),
                        "bbox": [round(x1 / W, 5), round(y1 / H, 5), round((x2 - x1) / W, 5), round((y2 - y1) / H, 5)]})
        return out

fh = open(a.out, "a")
t0 = time.time()
for i, p in enumerate(paths):
    if p in done:
        continue
    img = Image.open(p).convert("RGB")
    t = time.time()
    d = run(img, p)
    fh.write(json.dumps({"file": p, "size": list(img.size), "sec": round(time.time() - t, 2),
                         "detections": d}) + "\n")
    fh.flush()
    if i % 50 == 0:
        print(a.model, a.shard, i, "/", len(paths), f"{time.time() - t0:.0f}s", flush=True)
