"""
make_relabel_package.py -- build the expert re-labelling package (PLAN.md 3.1)
=============================================================================
Stratified sample of LILA evaluation crops (seed 0) shown WITHOUT the sequence-level label or any model prediction (no anchoring), plus
50 images repeated under new ids for an inter-annotator / intra-annotator agreement check. Output folder is meant to be zipped and given to
an expert (no internet needed: open index.html in a browser; labels are saved in the browser and exported as CSV).

  data/relabel_package/images/<id>.jpg
  data/relabel_package/index.html           offline labelling page
  data/relabel_package/labels_template.csv  id, species, identifiable, notes
  data/relabel_package/KEY_do_not_share.csv id -> original LILA label, class, location, sequence, duplicate_of
Usage: python experiments/make_relabel_package.py --n 300
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--dups", type=int, default=50)
a = ap.parse_args()
rng = random.Random(0)
L = lila_set("eval")
meta = L["meta"].copy()
meta["path"] = L["files"]
classes = sorted(meta["class"].unique())
per = max(8, a.n // len(classes))
take = []
for c in classes:
    g = meta[meta["class"] == c]
    # one frame per camera where possible
    g = g.sample(frac=1, random_state=0).drop_duplicates("location")
    take.append(g.head(per))
sel = pd.concat(take).sample(frac=1, random_state=1).head(a.n).reset_index(drop=True)
out = DATA / "relabel_package"
shutil.rmtree(out, ignore_errors=True)
(out / "images").mkdir(parents=True)
rows = []
for i, r in sel.iterrows():
    rid = f"{i:04d}"
    shutil.copy(r["path"], out / "images" / f"{rid}.jpg")
    rows.append(dict(id=rid, orig_class=r["class"], location=r["location"], sequence=r["sequence"], duplicate_of=""))
dup = rng.sample(range(len(sel)), min(a.dups, len(sel)))
for j, i in enumerate(dup):
    rid = f"{len(sel) + j:04d}"
    shutil.copy(out / "images" / f"{i:04d}.jpg", out / "images" / f"{rid}.jpg")
    rows.append(dict(id=rid, orig_class=sel.loc[i, "class"], location=sel.loc[i, "location"], sequence=sel.loc[i, "sequence"],
                     duplicate_of=f"{i:04d}"))
order = [r["id"] for r in rows]
rng.shuffle(order)                                    # duplicates are scattered, ids carry no class information
pd.DataFrame(rows).to_csv(out / "KEY_do_not_share.csv", index=False)
pd.DataFrame({"id": order, "species": "", "identifiable": "", "notes": ""}).to_csv(out / "labels_template.csv", index=False)
roster = sorted(json.loads((EXP / "taxonomy.json").read_text()))
opts = roster + ["other_wildlife", "domestic_cattle_or_buffalo", "domestic_dog", "domestic_goat", "human", "empty_no_animal",
                 "mammal_unsure_genus_or_family", "bird", "cannot_tell"]
html = """<!doctype html><meta charset=utf-8><title>Dino expert re-label</title>
<style>body{font-family:system-ui;margin:16px;max-width:1100px}img{max-width:100%;max-height:68vh;border:1px solid #ccc}
.row{display:flex;gap:24px;flex-wrap:wrap}.box{min-width:300px}select,input,textarea{font-size:15px;margin:4px 0;width:100%}
button{font-size:15px;padding:6px 12px;margin:4px}small{color:#555}</style>
<h2>Dino expert re-labelling <small id=prog></small></h2>
<p><small>For each crop choose the species you can identify from the image alone (do not guess from context). If more than one animal is visible, label the largest/central one.
'Identifiable?' = could an expert name at least the family from THIS crop. Your answers are saved automatically in this browser;
use <b>Export CSV</b> at the end and send the file back.</small></p>
<div class=row><div><img id=im></div><div class=box>
<label>Species</label><select id=sp><option value="">-- choose --</option>@@OPTS@@</select>
<label>Identifiable from this crop?</label><select id=idf><option value="">-- choose --</option><option>yes_species</option>
<option>yes_genus_or_family_only</option><option>no_unidentifiable</option></select>
<label>Notes (optional)</label><textarea id=nt rows=3></textarea>
<div><button onclick="prev()">&larr; Back</button><button onclick="next()">Save &amp; next &rarr;</button><button onclick="exp()">Export CSV</button></div>
<p id=msg></p></div></div>
<script>
const ids=@@IDS@@;let i=0;const S=JSON.parse(localStorage.getItem('dino_labels')||'{}');
function show(){const id=ids[i];document.getElementById('im').src='images/'+id+'.jpg';const s=S[id]||{};
document.getElementById('sp').value=s.species||'';document.getElementById('idf').value=s.identifiable||'';document.getElementById('nt').value=s.notes||'';
document.getElementById('prog').textContent='('+(i+1)+' / '+ids.length+', done '+Object.keys(S).length+')';}
function save(){const id=ids[i];const sp=document.getElementById('sp').value,idf=document.getElementById('idf').value;
if(sp||idf){S[id]={species:sp,identifiable:idf,notes:document.getElementById('nt').value};localStorage.setItem('dino_labels',JSON.stringify(S));}}
function next(){save();if(i<ids.length-1){i++;show();}else{document.getElementById('msg').textContent='Last image saved. Click Export CSV.';}}
function prev(){save();if(i>0){i--;show();}}
function exp(){save();let c='id,species,identifiable,notes\\n';for(const id of ids){const s=S[id]||{};c+=[id,s.species||'',s.identifiable||'','"'+(s.notes||'').replace(/"/g,'""')+'"'].join(',')+'\\n';}
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([c],{type:'text/csv'}));a.download='expert_labels.csv';a.click();}
show();</script>"""
html = html.replace("@@OPTS@@", "".join(f"<option>{o}</option>" for o in opts)).replace("@@IDS@@", json.dumps(order))
(out / "index.html").write_text(html)
(out / "README.txt").write_text("Open index.html in a browser. Label every image, then Export CSV and send expert_labels.csv back.\n"
                                "KEY_do_not_share.csv must NOT be given to the annotator (it holds the original labels).\n")
print(len(sel), "images +", len(dup), "duplicates ->", out)
