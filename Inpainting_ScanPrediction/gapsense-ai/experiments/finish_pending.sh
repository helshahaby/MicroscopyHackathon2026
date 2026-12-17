#!/usr/bin/env bash
# Finish all remaining training + evaluation STRICTLY SEQUENTIALLY (one GPU job at a time, low RAM).
# Resumable: every step is skipped when its output already exists. Progress: outputs/logs/finish_pending.log
cd "$(dirname "$0")/.."
PY=${PY:-python}
L=outputs/logs
M=outputs/models
log() { echo "[$(date +%H:%M:%S)] $*"; }
step() {  # step <done-marker-file> <logname> <cmd...>
  local done=$1 name=$2; shift 2
  if [ -s "$done" ]; then log "skip $name"; return 0; fi
  log "run  $name"
  if "$@" > "$L/$name.log" 2>&1; then log "ok   $name"; else log "FAIL $name (see $L/$name.log)"; fi
}

# 1) remaining training
step $M/sicm_temporal/member_2_log.json temporal_m2 $PY -u experiments/train.py --member 2 --config config/sicm_temporal.yaml
step $M/abl_nograd/member_0_log.json abl_nograd $PY -u experiments/train.py --member 0 --config config/sicm.yaml \
     --set loss.w_grad=0 --set ensemble.out_dir=$M/abl_nograd

# 2) calibrations (validation split / synthetic-STEM validation only)
step $M/sicm_temporal/calibration.json          cal_temporal    $PY experiments/calibrate.py --model $M/sicm_temporal
step $M/sicm_temporal/calibration_member_0.json cal_temporal_m0 $PY experiments/calibrate.py --model $M/sicm_temporal --pattern member_0.pt
step $M/abl_nograd/calibration_member_0.json    cal_nograd      $PY experiments/calibrate.py --model $M/abl_nograd --pattern member_0.pt
step $M/abl_pngonly/calibration_member_0.json   cal_pngonly     $PY experiments/calibrate.py --model $M/abl_pngonly --pattern member_0.pt
step $M/stem_fft/calibration.json               cal_stem        $PY experiments/calibrate.py --model $M/stem_fft --stem
step $M/stem_fft/calibration_member_0.json      cal_stem_m0     $PY experiments/calibrate.py --model $M/stem_fft --pattern member_0.pt --stem
step $M/stem_nofft/calibration_member_0.json    cal_stem_nofft  $PY experiments/calibrate.py --model $M/stem_nofft --pattern member_0.pt --stem

# 3) test benchmark on identical cases (baselines + laplace already done)
step outputs/benchmark/models_main_cases.csv bench_models_main $PY experiments/benchmark.py --max-per-sequence 15 --methods "" \
     --model ensemble=$M/sicm_ensemble --model ensemble_raw=$M/sicm_ensemble:raw \
     --model unet=$M/sicm_ensemble:member_0.pt --tag models_main
step outputs/benchmark/models_ablation_cases.csv bench_models_ablation $PY experiments/benchmark.py --max-per-sequence 15 --methods "" \
     --model unet_nograd=$M/abl_nograd:member_0.pt --model unet_pngonly=$M/abl_pngonly:member_0.pt \
     --model temporal=$M/sicm_temporal --model temporal_m0=$M/sicm_temporal:member_0.pt --tag models_ablation
step outputs/benchmark/merge_final.marker merge bash -c "$PY experiments/merge_results.py baselines laplace models_main models_ablation && touch outputs/benchmark/merge_final.marker"

# 4) official CLI, adaptive scanning, synthetic STEM
step outputs/official_eval/ensemble/evaluation.csv official_ensemble $PY experiments/official_eval.py --model $M/sicm_ensemble --name ensemble
step outputs/acquisition/acquisition_A_final.marker acq_A bash -c "$PY experiments/acquisition.py --part A --n-images 21 && touch outputs/acquisition/acquisition_A_final.marker"
step outputs/acquisition/acquisition_B_final.marker acq_B bash -c "$PY experiments/acquisition.py --part B --temporal-model $M/sicm_temporal && touch outputs/acquisition/acquisition_B_final.marker"
step outputs/stem/stem_synthetic_cases.csv stem $PY experiments/stem_synthetic.py --model unet_fft=$M/stem_fft:member_0.pt \
     --model unet_nofft=$M/stem_nofft:member_0.pt --model ensemble_fft=$M/stem_fft

# 5) figures + report (always regenerated)
log "run  figures+report"
$PY experiments/make_figures.py > $L/make_figures.log 2>&1 && $PY experiments/make_report.py > $L/make_report.log 2>&1 \
  && log "ok   figures+report" || log "FAIL figures+report"
log "ALL_DONE"
