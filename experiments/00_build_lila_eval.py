"""
00_build_lila_eval.py -- location/sequence-aware LILA evaluation set
====================================================================
06_download_lila.py takes the *first* N index rows per species, which are
frames from a handful of cameras and discards location/sequence metadata.
Experiments 1-2 need both, so this script rebuilds the LILA set from the same
cached index (data/lila_cache/lila_image_urls_and_labels.csv) while keeping
metadata and spreading the sample across cameras.

Sampling (seeded): restrict to the Asian datasets (SWG + WCS Camera Traps),
at most --per-seq frames per sequence, round-robin over locations until
--per-class images are picked.

Outputs (outside git, in --out):
    raw/<class>/lila_<idx>.jpg      images
    meta.csv                        file,class,dataset,location,sequence,...
Usage:
    python experiments/00_build_lila_eval.py --out data/lila_eval
"""
import argparse
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
import yaml

INDEX = "data/lila_cache/lila_image_urls_and_labels.csv"
COLS = ["dataset_name", "url_gcp", "image_id", "sequence_id", "location_id",
        "frame_num", "original_label", "scientific_name", "datetime",
        "annotation_level"]
HEADERS = {"User-Agent": "KazirangaMammalID/0.1 (student research project)"}


def candidates(cache_csv, wanted):
    cache = Path(cache_csv)
    if cache.exists():
        return pd.read_csv(cache, dtype=str)
    out = []
    for ch in pd.read_csv(INDEX, usecols=COLS, chunksize=2_000_000, dtype=str):
        out.append(ch[ch["scientific_name"].str.lower().isin(wanted)])
    df = pd.concat(out)
    df["key"] = df["scientific_name"].str.lower().map(wanted)
    df.to_csv(cache, index=False)
    return df


def sample_class(d, per_class, per_seq, rng):
    """Round-robin over locations; <= per_seq frames per sequence."""
    by_loc = defaultdict(lambda: defaultdict(list))
    for r in d.itertuples():
        by_loc[r.location_id][r.sequence_id].append(r)
    pools = []
    for loc, seqs in by_loc.items():
        items = []
        for sid, rows in seqs.items():
            rng.shuffle(rows)
            items.append(rows[:per_seq])
        rng.shuffle(items)
        pools.append([r for grp in items for r in grp])
    rng.shuffle(pools)
    picked = []
    while len(picked) < per_class and any(pools):
        for p in pools:
            if p and len(picked) < per_class:
                picked.append(p.pop())
    return picked


def fetch(args):
    url, fp = args
    if fp.exists():
        return True
    for _ in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=60)
            if r.status_code == 200 and len(r.content) > 3000:
                fp.write_bytes(r.content)
                return True
        except requests.RequestException:
            pass
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lila_eval")
    ap.add_argument("--config", default="pipeline/species.yaml")
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--per-seq", type=int, default=3)
    ap.add_argument("--datasets", default="SWG Camera Traps,WCS Camera Traps")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())["species"]
    wanted = {s["scientific"].lower(): s["key"] for s in cfg
              if s.get("tier", 1) in (1, 2)}          # the 32-class roster
    df = candidates("data/lila_candidates.csv", wanted)
    df = df[df.dataset_name.isin(args.datasets.split(","))]
    rng = random.Random(args.seed)

    out = Path(args.out)
    rows = []
    for key, d in sorted(df.groupby("key")):
        for r in sample_class(d, args.per_class, args.per_seq, rng):
            rows.append((key, r))
    meta, jobs = [], []
    for i, (key, r) in enumerate(rows):
        fp = out / "raw" / key / f"lila_{i:06d}.jpg"
        fp.parent.mkdir(parents=True, exist_ok=True)
        meta.append(dict(file=fp.name, **{"class": key},
                         dataset=r.dataset_name, location=f"{r.dataset_name}|{r.location_id}",
                         sequence=r.sequence_id, frame_num=r.frame_num,
                         datetime=r.datetime, annotation_level=r.annotation_level,
                         original_label=r.original_label, url=r.url_gcp))
        jobs.append((r.url_gcp, fp))
    with ThreadPoolExecutor(16) as ex:
        ok = list(ex.map(fetch, jobs))
    m = pd.DataFrame(meta)
    m["downloaded"] = ok
    m = m[m.downloaded].drop(columns="downloaded")
    m.to_csv(out / "meta.csv", index=False)
    print(m.groupby("class").agg(n=("file", "size"), locs=("location", "nunique"),
                                 seqs=("sequence", "nunique")).to_string())
    print("total", len(m), "failed", int((~pd.Series(ok)).sum()))


if __name__ == "__main__":
    main()
