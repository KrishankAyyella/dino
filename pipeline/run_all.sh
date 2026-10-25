#!/usr/bin/env bash
# Full pipeline: data -> crops -> night simulation -> real trap data -> train.
# Run from the pipeline/ folder:  bash run_all.sh
#
# Env overrides:
#   PER_CLASS=400  TIERS=1,2  BACKBONE=dinov2_vits14
#   SKIP_LILA=1    (skip the ~1 GB LILA index download)
#   SKIP_NIGHT=1   (skip simulated infrared generation)
set -e

PER_CLASS="${PER_CLASS:-400}"
TIERS="${TIERS:-1,2}"
BACKBONE="${BACKBONE:-dinov2_vits14}"
LILA_PER_CLASS="${LILA_PER_CLASS:-120}"

echo "==> 1/6  downloading iNaturalist images (tier $TIERS, ~$PER_CLASS/class)"
python 01_download_inaturalist.py --tier "$TIERS" --per-class "$PER_CLASS" \
    --skip-existing

echo "==> 2/6  detecting + cropping animals"
python 02_run_megadetector.py --in ../data/inat_raw --out ../data/crops

EXTRA=""

if [ "${SKIP_NIGHT:-0}" != "1" ]; then
  echo "==> 3/6  simulating infrared night frames"
  python 07_augment_night.py --in ../data/crops --out ../data/crops_night
  python 07_augment_night.py --in ../data/crops --preview night_preview.png
  EXTRA="$EXTRA ../data/crops_night"
else
  echo "==> 3/6  skipping night simulation"
fi

if [ "${SKIP_LILA:-0}" != "1" ]; then
  echo "==> 4/6  fetching REAL camera-trap images from LILA"
  python 06_download_lila.py --per-class "$LILA_PER_CLASS" || \
    echo "    (LILA step failed — continuing without it)"
  [ -d ../data/lila_real ] && EXTRA="$EXTRA ../data/lila_real"
else
  echo "==> 4/6  skipping LILA download"
fi

echo "==> 5/6  training (extra data:${EXTRA:- none})"
# shellcheck disable=SC2086
python 08_train_advanced.py --data ../data/crops --backbone "$BACKBONE" \
    ${EXTRA:+--extra-data $EXTRA} --aug-views 2 --tta --head all

echo "==> 6/6  writing results"
python report_metrics.py --models-dir models_advanced --out models_advanced/RESULTS.md

if [ -d ../data/lila_real ]; then
  echo ""
  echo "==> domain-gap check on REAL camera-trap frames"
  python 05_eval_on_dataset.py \
      --model models_advanced/probe_${BACKBONE}.joblib \
      --data ../data/lila_real --detect --reference-f1 0.951 \
      --out models_advanced/eval_lila || true
fi

echo ""
echo "Done. See models_advanced/RESULTS.md"
echo "Launch the app:  cd ../webapp && python server.py"
