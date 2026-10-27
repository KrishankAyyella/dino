# GPU kit — run Phase 5 the day compute arrives (Kaggle / Colab / HPC)

Everything below was smoke-tested on CPU in this repo (`finetune_gpu.py --smoke`, `phase4_run.py` dry run on LILA). Nothing here needs code changes.

## 0. Environment (any GPU box; ~3 min)
```bash
git clone https://github.com/DevilHunter695/dino && cd dino
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision                       # CUDA wheels from pytorch.org on a GPU machine
pip install -r pipeline/requirements.lock           # exact versions used for all experiments (drop the +cpu suffixes if pip complains)
pip install open_clip_torch
```
DINOv2 code is vendored (`pipeline/vendor/dinov2`); weights download once from dl.fbaipublicfiles.com. BioCLIP 2 comes from the Hugging Face hub.

## 1. Data (not in git)
Rebuild with the commands in `experiments/LOG.md` ("Data rebuild" + "Phase 2"), or copy `data/crops`, `data/crops_asia`, `data/feature_cache` from the CPU machine (≈ 2 GB). Balipara crops: run `pipeline/02_run_megadetector.py` (MDv5a; ~0.25 s/image on a T4), then build `manifest.csv` as described in `phase4_run.py`.

## 2. Jobs, in order
| Job | Command | Expected | Notes |
|---|---|---|---|
| Pre-registered evaluation | `python experiments/phase4_run.py --manifest data/phase4/manifest.csv --out experiments/phase4_kaziranga` | minutes | writes `split_<sha>.csv` — commit it before anything else |
| Fine-tune DINOv2-S, last 4 blocks | `python experiments/finetune_gpu.py --epochs 8 --unfreeze-blocks 4 --field-manifest data/phase4/manifest.csv --split-csv experiments/phase4_kaziranga/split_<sha>.csv` | ~20 min on a T4 | validation = disjoint *field* stations; test stations never loaded |
| DINOv2-B/L | add `--backbone dinov2_vitb14 --batch-size 32` (or `dinov2_vitl14 --batch-size 16 --unfreeze-blocks 6`) | 1–3 h | compare against the frozen small head *and* report laptop speed |
| BioCLIP 2 features, full sets | `python experiments/exp07_bioclip2.py` (raise the subset caps at the top of the file) | ~1 h | ~6 CPU-s/image vs <0.1 s on GPU |
| Full SpeciesNet comparison | `pip install speciesnet` in a separate venv; `python -m speciesnet.scripts.run_model --country IND --admin1_region AS ...` | ~1 h | geofence ON for the India run |
| Sequence model | `python experiments/exp14_sequence_model.py` on real Kaziranga sequences | minutes | always include the field-trained-head control |

## 3. Rules (from PLAN.md)
Never tune on test stations; validate on disjoint field stations; 3 seeds; report cost (parameters, laptop speed); run the leakage checklist (BioCLIP ⊃ iNaturalist!).

## 4. Free / cheap compute to apply for (check current terms)
Kaggle notebooks (free GPU quota), Google Colab, university HPC through a collaborator, Microsoft AI for Good / Google.org / cloud research-credit programs, NVIDIA academic grants.
