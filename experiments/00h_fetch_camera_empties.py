"""
00h_fetch_camera_empties.py -- empty frames from the SAME cameras as the camera-dense set (PLAN 2.7)
===================================================================================================
exp03 hid the animal behind a grey box, which leaks the animal's size (box geometry alone gave 34-36 %). A cleaner background-only control uses
genuinely EMPTY frames from the same cameras, with no mask at all. Streams the LILA index from the zip, keeps frames labelled empty in SWG/WCS
for the 161 dense-set cameras, samples <= --per-camera (spread over sequences) and downloads them.
Outputs (git-ignored): data/lila_dense_empty/raw/<class>/*.jpg (class = the species the camera shows in the dense set), meta.csv
"""
import argparse
import importlib.util
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

spec = importlib.util.spec_from_file_location("b00", Path(__file__).with_name("00_build_lila_eval.py"))
b00 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b00)
ap = argparse.ArgumentParser()
ap.add_argument("--per-camera", type=int, default=6)
ap.add_argument("--out", default="data/lila_dense_empty")
a = ap.parse_args()
dense = pd.read_csv("data/lila_dense/meta.csv")
cams = {l.split("|", 1)[1]: l for l in dense["location"].unique()}
cam_class = dense.groupby("location")["class"].agg(lambda s: s.value_counts().index[0]).to_dict()
n_cls = dense.groupby("location")["class"].nunique()
zp = Path("data/lila_cache/lila_index.csv.zip")
if not zp.exists():
    zp.parent.mkdir(parents=True, exist_ok=True)
    with requests.get("https://lila.science/public/lila_image_urls_and_labels.csv.zip", stream=True, timeout=120) as r, open(zp, "wb") as f:
        for ch in r.iter_content(1 << 20):
            f.write(ch)
cols = ["dataset_name", "url_gcp", "sequence_id", "location_id", "original_label", "scientific_name"]
keep = []
with zipfile.ZipFile(zp) as z:
    name = next(n for n in z.namelist() if n.endswith(".csv"))
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=cols, chunksize=2_000_000, dtype=str):
            m = ch.dataset_name.isin(["SWG Camera Traps", "WCS Camera Traps"]) & ch.scientific_name.isna() \
                & ch.original_label.str.lower().eq("empty") & ch.location_id.isin(cams)
            keep.append(ch[m])
df = pd.concat(keep)
print(len(df), "empty frames at", df.location_id.nunique(), "of", len(cams), "dense cameras")
rng = random.Random(0)
out = Path(a.out)
meta, jobs = [], []
for lid, g in df.groupby("location_id"):
    loc = cams[lid]
    if n_cls[loc] != 1:           # cameras showing several species cannot give a clean background label
        continue
    cls = cam_class[loc]
    rows = g.sample(min(len(g), a.per_camera), random_state=0).itertuples()
    for i, r in enumerate(rows):
        fp = out / "raw" / cls / f"e_{lid}_{i}.jpg".replace("/", "_").replace(" ", "_")
        fp.parent.mkdir(parents=True, exist_ok=True)
        meta.append(dict(file=fp.name, **{"class": cls}, location=loc, sequence=r.sequence_id))
        jobs.append((r.url_gcp, fp))
with ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(b00.fetch, jobs))
m = pd.DataFrame(meta)
m[pd.Series(ok).values].to_csv(out / "meta.csv", index=False)
print(sum(ok), "empty frames;", m["location"].nunique(), "cameras")
zp.unlink()
