Vendored copy of facebookresearch/dinov2 (Apache-2.0, commit 7764ea0f) so the pipeline works offline / when github.com is blocked.
Only the code is vendored; the ViT-S/14 weights (84 MB) are still fetched once from dl.fbaipublicfiles.com into the torch cache
(or place `dinov2_vits14_pretrain.pth` in `~/.cache/torch/hub/checkpoints/`). Used via `load_dinov2()` in `pipeline/backbone.py`.
