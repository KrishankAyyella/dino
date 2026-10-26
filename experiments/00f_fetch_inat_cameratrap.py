"""
00f_fetch_inat_cameratrap.py -- iNaturalist observations whose text mentions a camera trap
=========================================================================================
PLAN.md 2.2: look for field-like images of the species LILA does not cover. iNaturalist has no camera-trap annotation, so we search
q in {"camera trap", "trail camera", "trail cam"} (any quality grade 'research' or 'needs_id', all regions), per roster species.
Result (see LOG.md): only a few hundred images exist, and none for rhino, hog deer, swamp deer, wild water buffalo, sloth bear, hog badger,
pangolin... -- iNaturalist cannot replace field data for those species.
Outputs (git-ignored): data/inat_cameratrap/<class>/<obs>_<photo>.jpg, data/inat_cameratrap/obs_ids.txt, manifest.json
"""
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dl01", ROOT / "pipeline/01_download_inaturalist.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)
tax = json.loads((ROOT / "experiments/taxonomy.json").read_text())
out = ROOT / "data/inat_cameratrap"
ids, man = set(), {}
for key, v in sorted(tax.items()):
    got = 0
    for q in ("camera trap", "trail camera", "trail cam"):
        n = dl.download_species(key, v["inat_taxon_id"], out / key, 60 - got, None, "votes", frozenset(ids),
                                {"q": q, "quality_grade": "research,needs_id"})
        got += n
        time.sleep(0.5)
    man[key] = len(list((out / key).glob("*.jpg"))) if (out / key).exists() else 0
    for f in (out / key).glob("*.jpg") if (out / key).exists() else []:
        ids.add(int(f.stem.split("_")[0]))
(out / "obs_ids.txt").write_text("\n".join(map(str, sorted(ids))))
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print(sum(man.values()), "images;", {k: v for k, v in man.items() if v})
