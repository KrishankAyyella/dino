"""
06_download_lila.py — REAL camera-trap images from LILA BC
==========================================================
This is the most important script in the project after training, because it
supplies the one thing iNaturalist cannot: **genuine camera-trap frames**.

Why it matters
--------------
The model is trained on human-composed photographs. Real trap frames are
blurred, oblique, harshly lit, and often show only part of an animal. The gap
between those two distributions ("domain gap") is the largest unknown in the
project. LILA BC publishes millions of labelled real trap images, several of
which overlap the Kaziranga roster (sambar, muntjac, wild boar, macaques,
leopard cat, civets, porcupine...).

Two uses:
  1. EVALUATE  -> 05_eval_on_dataset.py gives an honest "web vs. field" number.
  2. TRAIN     -> mix real frames into training for genuine robustness.

How it works
------------
LILA publishes one master index of every camera-trap image it hosts, with a
direct URL and a mapping into the iNaturalist taxonomy:

    https://lila.science/public/lila_image_urls_and_labels.csv.zip   (~1 GB)

We download that index once, filter it to our species, and fetch a capped
number of images per class. The index is cached, so subsequent runs are fast.

Usage
-----
    # first run downloads + caches the ~1 GB index (be patient, once only)
    python 06_download_lila.py --config species.yaml --out ../data/lila_real \
        --per-class 120

    # then measure the domain gap
    python 05_eval_on_dataset.py --model models_crops/probe_dinov2_vits14.joblib \
        --data ../data/lila_real --detect --reference-f1 0.951

Notes
-----
* Only species present in BOTH species.yaml and LILA will appear — that's
  expected and fine; a 6-8 species overlap is plenty to measure the gap.
* Images are matched on scientific name, so a Kaziranga sambar and a Lao
  sambar are the same class. Sub-specific differences exist but are minor
  next to the domain gap we're measuring.
"""

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

INDEX_URL = "https://lila.science/public/lila_image_urls_and_labels.csv.zip"
HEADERS = {"User-Agent": "KazirangaMammalID/0.1 (student research project)"}

# Columns vary slightly between LILA releases; detect rather than hardcode.
URL_COLUMN_PREFERENCE = ["url_gcp", "url", "url_aws", "url_azure", "image_url"]
NAME_COLUMN_PREFERENCE = ["scientific_name", "species", "binomial_name"]


def fetch_index(cache_dir: Path) -> Path:
    """Download + cache the LILA master CSV. Returns the path to the .csv."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "lila_image_urls_and_labels.csv"
    if csv_path.exists():
        size_mb = csv_path.stat().st_size / 1e6
        print(f"Using cached LILA index ({size_mb:.0f} MB): {csv_path}")
        return csv_path

    print(f"Downloading LILA master index from {INDEX_URL}")
    print("  This is roughly 1 GB and only happens once. Go make tea.")
    zip_path = cache_dir / "lila_index.csv.zip"
    with requests.get(INDEX_URL, headers=HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc="index") as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))

    print("Extracting …")
    with zipfile.ZipFile(zip_path) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(member) as src, open(csv_path, "wb") as dst:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                dst.write(chunk)
    zip_path.unlink(missing_ok=True)
    return csv_path


def detect_columns(header):
    lower = {h.lower(): h for h in header}
    url_col = next((lower[c] for c in URL_COLUMN_PREFERENCE if c in lower), None)
    name_col = next((lower[c] for c in NAME_COLUMN_PREFERENCE if c in lower), None)
    if url_col is None or name_col is None:
        raise SystemExit(
            "Could not identify the URL / scientific-name columns.\n"
            f"  columns present: {header}\n"
            "  Update URL_COLUMN_PREFERENCE / NAME_COLUMN_PREFERENCE.")
    ds_col = lower.get("dataset_name")
    return url_col, name_col, ds_col


def scan_index(csv_path, wanted, per_class, datasets_filter=None):
    """
    Stream the (huge) CSV once, collecting up to `per_class` URLs for each
    wanted scientific name. Streaming keeps memory flat.
    """
    picked = defaultdict(list)
    seen_urls = set()
    wanted_lower = {s.lower(): key for key, s in wanted.items()}

    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader)
        url_col, name_col, ds_col = detect_columns(header)
        ui, ni = header.index(url_col), header.index(name_col)
        di = header.index(ds_col) if ds_col else None
        print(f"  matching on '{name_col}', downloading from '{url_col}'")

        rows = 0
        bar = tqdm(desc="scanning index", unit=" rows", unit_scale=True)
        for row in reader:
            rows += 1
            if rows % 50000 == 0:
                bar.update(50000)
            try:
                sci = row[ni].strip().lower()
            except IndexError:
                continue
            key = wanted_lower.get(sci)
            if key is None or len(picked[key]) >= per_class:
                continue
            if datasets_filter and di is not None:
                if row[di] not in datasets_filter:
                    continue
            url = row[ui].strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            picked[key].append(url)

            if all(len(picked[k]) >= per_class for k in wanted):
                break     # everything satisfied, stop early
        bar.close()
    return picked


def download_images(picked, out_root: Path):
    out_root.mkdir(parents=True, exist_ok=True)
    counts = {}
    for key, urls in sorted(picked.items()):
        d = out_root / key
        d.mkdir(parents=True, exist_ok=True)
        got = 0
        for i, url in enumerate(tqdm(urls, desc=f"{key:22s}", leave=True)):
            fp = d / f"lila_{i:05d}.jpg"
            if fp.exists():
                got += 1
                continue
            try:
                r = requests.get(url, headers=HEADERS, timeout=45)
                if r.status_code == 200 and len(r.content) > 3000:
                    fp.write_bytes(r.content)
                    got += 1
            except requests.RequestException:
                continue
        counts[key] = got
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="species.yaml")
    ap.add_argument("--out", default="../data/lila_real")
    ap.add_argument("--cache", default="../data/lila_cache")
    ap.add_argument("--per-class", type=int, default=120)
    ap.add_argument("--datasets", default=None,
                    help="comma-separated LILA dataset names to restrict to "
                         "(default: all). e.g. 'SWG Camera Traps'")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    wanted = {s["key"]: s["scientific"] for s in cfg["species"]}
    print(f"Looking for {len(wanted)} species from species.yaml in LILA\n")

    csv_path = fetch_index(Path(args.cache))
    ds_filter = set(args.datasets.split(",")) if args.datasets else None

    picked = scan_index(csv_path, wanted, args.per_class, ds_filter)
    found = {k: len(v) for k, v in picked.items() if v}

    if not found:
        print("\nNo overlapping species found. Check that species.yaml uses "
              "accepted scientific names, or try --datasets to widen scope.")
        sys.exit(1)

    print(f"\nMatched {len(found)}/{len(wanted)} species in LILA:")
    for k, n in sorted(found.items(), key=lambda kv: -kv[1]):
        print(f"  {k:24s} {n:5d} images available")
    missing = [k for k in wanted if k not in found]
    if missing:
        print(f"\nNot in LILA (expected — mostly Indian-endemic): "
              f"{', '.join(missing)}")

    print("\nDownloading …")
    counts = download_images(picked, Path(args.out))

    out_root = Path(args.out)
    (out_root / "lila_manifest.json").write_text(json.dumps(
        {"per_class_requested": args.per_class, "downloaded": counts,
         "species_matched": list(found), "species_missing": missing,
         "source": INDEX_URL}, indent=2))

    total = sum(counts.values())
    print(f"\nDone — {total} real camera-trap images across {len(counts)} "
          f"species -> {out_root.resolve()}")
    print("\nNext, measure the domain gap:")
    print("  python 05_eval_on_dataset.py \\")
    print("      --model models_crops/probe_dinov2_vits14.joblib \\")
    print(f"      --data {args.out} --detect --reference-f1 0.951")
    print("\nThat number — accuracy on REAL trap frames — is the most "
          "important result you can produce before the NGO data arrives.")


if __name__ == "__main__":
    main()
