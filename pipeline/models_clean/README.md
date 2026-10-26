# models_clean — the probe to ship

Trained by `08_train_advanced.py --data ../data/crops --aug-views 2 --tta --head mlp` on iNaturalist crops only
(no infrared twins, no LILA frames) — see experiments/LOG.md ("Baseline reproduction"). Honest numbers:

| | accuracy | macro-F1 |
|---|---|---|
| iNaturalist test (in-domain) | 92.76 % | 0.928 |
| LILA field crops, 18 species / 1,340 cameras (exp01) | 72.6 % (CI 70.6-74.7) | 0.730 (support >= 20) |

`../models_advanced/probe_dinov2_vits14.joblib` (the previous default) was trained with infrared copies of test crops and
LILA frames: its 92.3 % is inflated and it must not be evaluated on LILA. It is left untouched for traceability.
The weight file is git-ignored (`*.joblib`); regenerate with the command above, or copy it from your training machine.
