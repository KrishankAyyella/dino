"""
build_taxonomy.py -- species -> genus -> family -> order tree for the 32-class roster
====================================================================================
Genus comes from the binomial in species.yaml; family and order come from the
iNaturalist taxa API (ancestors of the taxon). Writes experiments/taxonomy.json.
Usage: python experiments/build_taxonomy.py
"""
import json
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
H = {"User-Agent": "KazirangaMammalID/0.1 (student research project)"}
sp = [s for s in yaml.safe_load((ROOT / "pipeline/species.yaml").read_text())["species"]
      if s.get("tier", 1) in (1, 2)]
out = {}
for s in sp:
    r = requests.get("https://api.inaturalist.org/v1/taxa",
                     params={"q": s["scientific"], "rank": "species", "per_page": 5},
                     headers=H, timeout=30).json()["results"]
    t = next((x for x in r if x["name"].lower() == s["scientific"].lower()), r[0])  # same fallback as 01_download
    t = requests.get(f"https://api.inaturalist.org/v1/taxa/{t['id']}",
                     headers=H, timeout=30).json()["results"][0]
    anc = {a["rank"]: a["name"] for a in t["ancestors"]}
    out[s["key"]] = {"scientific": s["scientific"], "genus": s["scientific"].split()[0],
                     "family": anc.get("family"), "order": anc.get("order"),
                     "inat_taxon_id": t["id"]}
    print(s["key"], out[s["key"]])
(ROOT / "experiments/taxonomy.json").write_text(json.dumps(out, indent=2, sort_keys=True))
