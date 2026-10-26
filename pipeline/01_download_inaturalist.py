"""
01_download_inaturalist.py
--------------------------
Download research-grade, labeled images per species from iNaturalist.

Why iNaturalist instead of Google-image scraping?
  * Every photo is labeled and *research-grade* (multiple humans agreed on the
    species) -> far fewer wrong labels than Google.
  * Stable IDs let us DEDUPLICATE, so the same photo can't leak across
    train/test (this is what secretly inflated the old 98%).
  * Clear provenance / licensing for a real project.

This is still "web data", so it has a domain gap vs. real camera traps. We
close that gap later with (a) MegaDetector cropping [02] and (b) Balipara's
real trap images. For a first DAYTIME model, this is a clean starting point.

Usage:
    python 01_download_inaturalist.py --config species.yaml \
        --out ../data/inat_raw --per-class 400 --phase day

Notes:
  * Be polite to the API: it allows ~60 requests/min, ~10k/day. We sleep
    between pages and set a User-Agent. Downloading 14 classes x 400 imgs
    takes a while — let it run.
  * iNaturalist paginates to at most 10,000 records (page * per_page <= 1e4).
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "KazirangaMammalID/0.1 (student research project)"}


def resolve_taxon_id(scientific: str) -> int | None:
    """Look up the iNaturalist taxon_id for a scientific name."""
    r = requests.get(
        f"{API}/taxa",
        params={"q": scientific, "rank": "species", "per_page": 5},
        headers=HEADERS,
        timeout=30,
    )
    r.raise_for_status()
    results = r.json().get("results", [])
    # Prefer an exact (case-insensitive) name match.
    for res in results:
        if res.get("name", "").lower() == scientific.lower():
            return res["id"]
    return results[0]["id"] if results else None


def photo_url(photo: dict, size: str = "medium") -> str | None:
    """iNat photo URLs come as '.../square.jpg'; swap the size token."""
    url = photo.get("url")
    if not url:
        return None
    for s in ("square", "thumb", "small"):
        url = url.replace(f"/{s}.", f"/{size}.")
    return url


def download_species(key, taxon_id, out_dir: Path, per_class: int, place_ids=None,
                     order_by="votes", exclude_obs=frozenset(), extra_params=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_photo_ids, saved = set(), 0
    page, per_page = 1, 200

    pbar = tqdm(total=per_class, desc=f"{key:20s}", leave=True)
    while saved < per_class and page * per_page <= 10000:
        r = requests.get(
            f"{API}/observations",
            params={
                "taxon_id": taxon_id,
                "photos": "true",
                "quality_grade": "research",
                "per_page": per_page,
                "page": page,
                "order_by": order_by,  # "votes" (default, best-voted first) or "random"
                "order": "desc",
                **({"place_id": place_ids} if place_ids else {}),
                **(extra_params or {}),
            },
            headers=HEADERS,
            timeout=60,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
        if not results:
            break

        for obs in results:
            if saved >= per_class:
                break
            if obs["id"] in exclude_obs:
                continue
            for ph in obs.get("photos", []):
                if saved >= per_class:
                    break
                pid = ph.get("id")
                if pid in seen_photo_ids:
                    continue
                seen_photo_ids.add(pid)
                url = photo_url(ph, "medium")
                if not url:
                    continue
                try:
                    img = requests.get(url, headers=HEADERS, timeout=60)
                    if img.status_code == 200 and len(img.content) > 3000:
                        fp = out_dir / f"{obs['id']}_{pid}.jpg"
                        fp.write_bytes(img.content)
                        saved += 1
                        pbar.update(1)
                except requests.RequestException:
                    continue
        page += 1
        time.sleep(1.0)  # be nice to the API
    pbar.close()
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="species.yaml")
    ap.add_argument("--out", default="../data/inat_raw")
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--phase", default="all", choices=["day", "night", "all"])
    ap.add_argument("--tier", default="1,2",
                    help='tiers to download: "1", "1,2" (default) or "all"')
    ap.add_argument("--place-ids", default=None,
                    help="comma-separated iNaturalist place ids (e.g. 6681 = India); restricts observations geographically")
    ap.add_argument("--order-by", default="votes", choices=["votes", "random"],
                    help="'random' avoids the 'most attractive photo' bias of vote ordering")
    ap.add_argument("--exclude-obs-file", default=None,
                    help="text file of iNaturalist observation ids to skip (e.g. a held-out evaluation set)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip classes that already have >= --per-class images")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    species = cfg["species"]
    if args.phase != "all":
        species = [s for s in species if s.get("phase") == args.phase]
    if args.tier != "all":
        keep = {int(t) for t in args.tier.split(",")}
        species = [s for s in species if s.get("tier", 1) in keep]

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    exclude_obs = frozenset(int(x) for x in Path(args.exclude_obs_file).read_text().split()) \
        if args.exclude_obs_file else frozenset()

    # Merge with any previous manifest so re-runs are additive.
    man_fp = out_root / "download_manifest.json"
    manifest = json.loads(man_fp.read_text()) if man_fp.exists() else {}

    print(f"Downloading {len(species)} classes "
          f"(tier={args.tier}, phase={args.phase}) -> {out_root.resolve()}\n")

    for sp in species:
        key, sci = sp["key"], sp["scientific"]

        if args.skip_existing:
            have = len(list((out_root / key).glob("*.jpg"))) if (out_root / key).exists() else 0
            if have >= args.per_class:
                print(f"{key:22s} skip ({have} already present)")
                continue

        try:
            tid = sp.get("inat_taxon_id") or resolve_taxon_id(sci)
        except Exception as e:
            print(f"  !! taxon lookup failed for {sci} ({key}): {e}")
            continue
        if not tid:
            print(f"  !! could not resolve taxon for {sci} ({key}) — skipping")
            continue

        try:
            n = download_species(key, tid, out_root / key, args.per_class, args.place_ids,
                                 args.order_by, exclude_obs)
        except Exception as e:
            print(f"  !! download failed for {key}: {e}")
            continue

        manifest[key] = {"scientific": sci, "taxon_id": tid, "downloaded": n,
                         "tier": sp.get("tier", 1), "phase": sp.get("phase")}
        man_fp.write_text(json.dumps(manifest, indent=2))   # save as we go
        time.sleep(1.0)

    man_fp.write_text(json.dumps(manifest, indent=2))
    print("\nDone. Per-class counts:")
    thin = []
    for k, v in sorted(manifest.items(), key=lambda kv: kv[1]["downloaded"]):
        flag = ""
        if v["downloaded"] < args.per_class * 0.4:
            flag = "  <- thin, may underperform"
            thin.append(k)
        print(f"  {k:24s} {v['downloaded']:5d}{flag}")
    if thin:
        print(f"\n{len(thin)} class(es) are data-poor: {', '.join(thin)}")
        print("Class weighting handles some of this, but expect lower recall "
              "there. Consider dropping them or accepting the imbalance.")
    print(f"\nManifest: {man_fp}")
    print("Next: 02_run_megadetector.py  ->  08_train_advanced.py")


if __name__ == "__main__":
    main()
