# Experiment log

Machine: fresh Linux cloud container, **no GPU** (`nvidia-smi` not found), 4 vCPU
(Intel Xeon @ 2.1 GHz), 15 GB RAM, 252 GB volume of which ~31 GB was free at start
(per-session write allowance; ~28 GB after installing the venv).
Everything runs on CPU. Raw data, crops, caches and weights live in `data/`
(git-ignored). All experiments use fixed seeds (stated per run).

Environment notes (not repo changes):
* venv at `.venv` (python 3.13, torch 2.14.1+cpu, torchvision 0.29.1, sklearn 1.9.1,
  megadetector 10.0.28).
* `torch.hub.load("facebookresearch/dinov2")` fails here (the egress proxy returns 400 for
  github.com web URLs). Worked around by `git clone`-ing the DINOv2 repo (commit
  `7764ea0f`) into `~/.cache/torch/hub/facebookresearch_dinov2_main` and patching the
  venv copy of `torch/hub.py` so the default-branch probe falls back to `main` instead of
  raising. Weights come from `dl.fbaipublicfiles.com`, unchanged. No repo file touched.
* MegaDetector v5a on CPU needs ~4.7 s/image at its native 1280 px; ~1.1 s at 640 px
  (single thread). `pipeline/02_run_megadetector.py` got two backward-compatible
  additions: `--image-size` and resume (skip crops that already exist).

