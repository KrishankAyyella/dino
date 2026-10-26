"""
00d_fetch_empties.py -- blank (empty) camera-trap frames from LILA for the detector comparison
============================================================================================
Streams the LILA index straight from the (re-downloaded) zip, keeps rows labelled empty in
SWG / WCS Camera Traps, samples --n frames spread over cameras (<=2 per sequence, seed 0) and
downloads them to data/lila_empty/raw. Also records the original_label values seen.
"""
import argparse
import random
import zipfile
from pathlib import Path

import pandas as pd
import requests

import importlib.util
spec = importlib.util.spec_from_file_location("b00", Path(__file__).with_name("00_build_lila_eval.py"))
b00 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b00)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=800)
ap.add_argument("--out", default="data/lila_empty")
a = ap.parse_args()
cache = Path("data/lila_cache")
zp = cache / "lila_index.csv.zip"
if not zp.exists():
    cache.mkdir(parents=True, exist_ok=True)
    with requests.get("https://lila.science/public/lila_image_urls_and_labels.csv.zip",
                      stream=True, timeout=120) as r, open(zp, "wb") as f:
        for ch in r.iter_content(1 << 20):
            f.write(ch)
cols = ["dataset_name", "url_gcp", "sequence_id", "location_id", "original_label",
        "scientific_name", "datetime"]
keep, labels = [], {}
with zipfile.ZipFile(zp) as z:
    name = next(n for n in z.namelist() if n.endswith(".csv"))
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=cols, chunksize=2_000_000, dtype=str):
            m = ch.dataset_name.isin(["SWG Camera Traps", "WCS Camera Traps"]) & ch.scientific_name.isna()
            c = ch[m]
            for k, v in c.original_label.value_counts().items():
                labels[k] = labels.get(k, 0) + int(v)
            keep.append(c[c.original_label.str.lower().isin(["empty", "blank", "nothing", "no animal"])])
df = pd.concat(keep)
print("labels without scientific name:", dict(sorted(labels.items(), key=lambda kv: -kv[1])[:10]))
print(len(df), "empty rows;", df.location_id.nunique(), "cameras")
df = df.rename(columns={"original_label": "key"})
rng = random.Random(0)
rows = b00.sample_class(df, a.n, 2, rng)
out = Path(a.out)
meta, jobs = [], []
for i, r in enumerate(rows):
    fp = out / "raw" / "empty" / f"empty_{i:05d}.jpg"
    fp.parent.mkdir(parents=True, exist_ok=True)
    meta.append(dict(file=fp.name, dataset=r.dataset_name, location=f"{r.dataset_name}|{r.location_id}",
                     sequence=r.sequence_id, url=r.url_gcp))
    jobs.append((r.url_gcp, fp))
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(b00.fetch, jobs))
m = pd.DataFrame(meta)
m[pd.Series(ok).values].to_csv(out / "meta.csv", index=False)
print(sum(ok), "empties downloaded")
zp.unlink()            # 1 GB, not needed again
