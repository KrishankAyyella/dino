"""
00g_fetch_other_animals.py -- iNaturalist photos of NON-roster South/Southeast-Asian mammals (outlier exposure, PLAN 2.3)
======================================================================================================================
Training-time stand-ins for "an animal the roster does not contain": the head learns an 'other_animal' class instead of forcing a
roster species. Species list = Asian mammals that occur around Kaziranga or in the LILA SWG/WCS cameras and are NOT in species.yaml.
IMPORTANT: the LILA unknown set used in exp04 (the evaluation) must stay disjoint from these *training* images -- they are different sources
(iNaturalist photos vs camera-trap frames), but species overlap is intended and reported (near-OOD vs far-OOD).
Outputs (git-ignored): data/inat_other/<species_slug>/*.jpg, manifest.json
"""
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("dl01", ROOT / "pipeline/01_download_inaturalist.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)
PLACES = "6681,7335,7707,7154,6992,6967,7001,6847,7002,7155,7077"
SPECIES = [
    "Capricornis sumatraensis", "Naemorhedus goral", "Budorcas taxicolor", "Moschiola indica", "Muntiacus vaginalis",
    "Muntiacus muntjak", "Axis axis", "Cervus eldii", "Macaca nemestrina", "Macaca arctoides", "Macaca radiata",
    "Semnopithecus entellus", "Trachypithecus geei", "Hoolock hoolock", "Nycticebus bengalensis", "Helarctos malayanus",
    "Neofelis nebulosa", "Pardofelis marmorata", "Catopuma temminckii", "Paguma larvata", "Urva urva", "Melogale personata",
    "Mustela sibirica", "Lutra lutra", "Aonyx cinereus", "Cuon alpinus", "Vulpes bengalensis", "Canis lupus",
    "Hyaena hyaena", "Hystrix brachyura", "Atherurus macrourus", "Ratufa indica", "Callosciurus erythraeus",
    "Funambulus pennantii", "Petaurista petaurista", "Tupaia belangeri", "Manis crassicaudata", "Ailurus fulgens",
    "Viverra megaspila", "Prionodon linsang", "Arctogalidia trivirgata", "Rattus rattus", "Bandicota indica",
    "Pteropus giganteus", "Bos javanicus", "Rusa unicolor timorensis",
]
SPECIES = [s for s in SPECIES if s != "Rusa unicolor timorensis"]       # roster species (sambar), excluded
out = ROOT / "data/inat_other"
man = {}
for sci in SPECIES:
    try:
        tid = dl.resolve_taxon_id(sci)
        if not tid:
            continue
        slug = sci.lower().replace(" ", "_")
        n = dl.download_species(slug, tid, out / slug, 60, PLACES, "random")
        man[slug] = {"scientific": sci, "taxon_id": tid, "n": n}
    except Exception as e:
        print("failed", sci, e)
    time.sleep(1)
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print(sum(v["n"] for v in man.values()), "images,", len(man), "species")
