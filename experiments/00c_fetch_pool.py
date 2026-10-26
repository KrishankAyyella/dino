"""
00c_fetch_pool.py -- large LILA crop pool for the data-scaling experiment (06)
=============================================================================
Streams  download -> MegaDetector v5a (640 px, conf 0.2, best animal box,
6% margin: identical crop rule to 02_run_megadetector.py) -> save crop ->
delete the full frame, so ~20k frames never sit on disk.  Sharded over
--workers processes, 1 thread each, resumable.

Pool = the abundant roster species in LILA (SWG + WCS Camera Traps), up to
--per-class frames each, <=3 per sequence, spread across cameras (seed 0).
Outputs: data/lila_pool/crops/<class>/<id>.jpg, data/lila_pool/meta.csv,
         data/lila_pool/detections_<shard>.jsonl
"""
import argparse
import importlib.util
import io
import json
import os
import random
import sys
from multiprocessing import Process
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

spec = importlib.util.spec_from_file_location(
    "b00", Path(__file__).with_name("00_build_lila_eval.py"))
b00 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b00)

CLASSES = ["wild_boar", "sambar", "yellow_throated_marten", "asian_palm_civet",
           "barking_deer", "large_indian_civet"]


def work(shard, nshard, rows, out, size, conf):
    os.environ["OMP_NUM_THREADS"] = "1"
    import requests
    import torch
    from PIL import Image
    torch.set_num_threads(1)
    from md_compat import load_megadetector
    det = load_megadetector("MDV5A", verbose=False)
    fh = open(out / f"detections_{shard}.jsonl", "a")
    for n, (cid, url, cls) in enumerate(rows):
        if n % nshard != shard:
            continue
        fp = out / "crops" / cls / f"{cid}.jpg"
        if fp.exists():
            continue
        fp.parent.mkdir(parents=True, exist_ok=True)
        try:
            r = requests.get(url, headers=b00.HEADERS, timeout=60)
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            continue
        res = det.generate_detections_one_image(img, cid, detection_threshold=conf,
                                                image_size=size)
        dets = res.get("detections", [])
        fh.write(json.dumps({"file": f"{cls}/{cid}", "size": list(img.size),
                             "detections": [{"category": d["category"],
                                             "conf": round(d["conf"], 4),
                                             "bbox": [round(v, 5) for v in d["bbox"]]}
                                            for d in dets]}) + "\n")
        fh.flush()
        an = [d for d in dets if d["category"] == "1" and d["conf"] >= conf]
        if not an:
            continue
        x, y, w, h = max(an, key=lambda d: d["conf"])["bbox"]
        W, H = img.size
        m = 0.06
        box = (max(0, (x - m) * W), max(0, (y - m) * H),
               min(W, (x + w + m) * W), min(H, (y + h + m) * H))
        if box[2] > box[0] and box[3] > box[1]:
            img.crop(box).save(fp, quality=92)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lila_pool")
    ap.add_argument("--per-class", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--image-size", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/lila_candidates.csv", dtype=str)
    df = df[df.dataset_name.isin(["SWG Camera Traps", "WCS Camera Traps"])
            & df.key.isin(CLASSES)]
    rng = random.Random(a.seed)
    rows, meta = [], []
    for key, d in sorted(df.groupby("key")):
        for k, r in enumerate(b00.sample_class(d, a.per_class, 3, rng)):
            cid = f"{key[:4]}{k:05d}"
            rows.append((cid, r.url_gcp, key))
            meta.append(dict(id=cid, **{"class": key}, dataset=r.dataset_name,
                             location=f"{r.dataset_name}|{r.location_id}",
                             sequence=r.sequence_id, datetime=r.datetime))
    pd.DataFrame(meta).to_csv(out / "meta.csv", index=False)
    # process round-robin over classes so that stopping early leaves the classes balanced
    byc = {}
    for r in rows:
        byc.setdefault(r[2], []).append(r)
    rows = [r for grp in zip(*[byc[k] for k in sorted(byc) if len(byc[k]) >= min(len(v) for v in byc.values())])
            for r in grp] + [r for k in byc for r in byc[k][min(len(v) for v in byc.values()):]]
    print(len(rows), "frames queued", flush=True)
    ps = [Process(target=work, args=(i, a.workers, rows, out, a.image_size, a.conf))
          for i in range(a.workers)]
    [p.start() for p in ps]
    [p.join() for p in ps]
    print("done")
