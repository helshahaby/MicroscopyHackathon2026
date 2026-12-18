#!/usr/bin/env bash
# Reproduce every model used in the report. Resumable: a run is skipped when its finished log
# (<out_dir>/member_<k>_log.json) exists. Usage:
#   PY=python bash experiments/run_training.sh            # everything, sequentially (~2.5 h, RTX 4070 laptop)
#   PY=python bash experiments/run_training.sh sicm       # one stream: sicm | temporal | ablation | stem
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
STREAM=${1:-all}

run() {   # run <out_dir> <member> <log> <args...>
  local out=$1 m=$2 log=$3; shift 3
  if [ -f "$out/member_${m}_log.json" ]; then echo "skip $out m$m"; return; fi
  echo "train $out m$m"
  $PY -u experiments/train.py --member "$m" "$@" > "outputs/logs/$log.log" 2>&1
}

if [ "$STREAM" = all ] || [ "$STREAM" = sicm ]; then
  for m in 0 1 2 3 4; do run outputs/models/sicm_ensemble $m sicm_m$m --config config/sicm.yaml; done
fi
if [ "$STREAM" = all ] || [ "$STREAM" = temporal ]; then
  for m in 0 1 2; do run outputs/models/sicm_temporal $m temporal_m$m --config config/sicm_temporal.yaml; done
fi
if [ "$STREAM" = all ] || [ "$STREAM" = ablation ]; then
  # controls / ablations: single members with the same seed as member 0
  run outputs/models/abl_pngonly 0 abl_pngonly --config config/sicm.yaml \
      --set "data.sequences=['png_2020-06-09','png_2020-06-16']" --set ensemble.out_dir=outputs/models/abl_pngonly
  run outputs/models/abl_nograd 0 abl_nograd --config config/sicm.yaml --set loss.w_grad=0 \
      --set ensemble.out_dir=outputs/models/abl_nograd
fi
if [ "$STREAM" = all ] || [ "$STREAM" = stem ]; then
  for m in 0 1 2; do run outputs/models/stem_fft $m stem_fft_m$m --config config/stem.yaml; done
  run outputs/models/stem_nofft 0 stem_nofft --config config/stem.yaml --set loss.w_fft=0 \
      --set ensemble.out_dir=outputs/models/stem_nofft
fi
echo "TRAINING_DONE $STREAM"
