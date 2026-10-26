"""
00b_build_lila_unknown.py -- "unknown species" images for the open-set study
===========================================================================
Camera-trap frames (LILA: SWG Camera Traps, Indochina) of mammals and birds
that are NOT in species.yaml. They share sensors/habitat/domain with the LILA
known-species set, so known-vs-unknown separation is not confounded by domain.
Species-level binomials only (genus-level labels such as 'muntiacus' may hide
roster species), humans and domestic dogs excluded.  <=--per-species images,
spread over cameras, <=3 frames per sequence.  Seed 0.

Outputs (git-ignored): data/lila_unknown/raw/<class>/*.jpg, meta.csv
"""
import argparse
import importlib.util
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location(
    "b00", Path(__file__).with_name("00_build_lila_eval.py"))
b00 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b00)

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/lila_unknown")
ap.add_argument("--per-species", type=int, default=30)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

df = pd.read_csv("data/lila_nonroster.csv", dtype=str)
df = df[(df.dataset_name == "SWG Camera Traps")
        & df.scientific_name.str.contains(" ", na=False)
        & ~df.scientific_name.isin(["homo sapiens", "canis familiaris"])
        & df["class"].isin(["mammalia", "aves"])]
counts = df.scientific_name.value_counts()
df = df[df.scientific_name.isin(counts[counts >= 15].index)]
df = df.rename(columns={"scientific_name": "key"})
rng = random.Random(args.seed)
out = Path(args.out)
meta, jobs = [], []
i = 0
for key, d in sorted(df.groupby("key")):
    for r in b00.sample_class(d, args.per_species, 3, rng):
        slug = key.replace(" ", "_")
        fp = out / "raw" / slug / f"unk_{i:06d}.jpg"
        fp.parent.mkdir(parents=True, exist_ok=True)
        meta.append(dict(file=fp.name, **{"class": slug}, taxon_class=r._asdict()["class"]
                         if hasattr(r, "_asdict") and "class" in r._asdict() else "",
                         order=r.order, family=r.family, genus=r.genus,
                         location=f"{r.dataset_name}|{r.location_id}", sequence=r.sequence_id,
                         url=r.url_gcp))
        jobs.append((r.url_gcp, fp))
        i += 1
with ThreadPoolExecutor(16) as ex:
    ok = list(ex.map(b00.fetch, jobs))
m = pd.DataFrame(meta)
m["ok"] = ok
m = m[m.ok].drop(columns="ok")
m.to_csv(out / "meta.csv", index=False)
print(len(m), "images,", m["class"].nunique(), "species")
print(m.groupby(["order"]).size().to_string())
