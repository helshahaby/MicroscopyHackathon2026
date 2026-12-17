#!/usr/bin/env bash
# All evaluation after training (experiments/run_training.sh). Test data are touched only here.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
L=outputs/logs
# 1) calibration on the validation split only
$PY experiments/calibrate.py --model outputs/models/sicm_ensemble               > $L/cal_ens.log
$PY experiments/calibrate.py --model outputs/models/sicm_ensemble --pattern member_0.pt > $L/cal_m0.log
$PY experiments/calibrate.py --model outputs/models/sicm_temporal               > $L/cal_temporal.log
$PY experiments/calibrate.py --model outputs/models/sicm_temporal --pattern member_0.pt > $L/cal_temporal_m0.log
$PY experiments/calibrate.py --model outputs/models/abl_nograd  --pattern member_0.pt > $L/cal_nograd.log
$PY experiments/calibrate.py --model outputs/models/abl_pngonly --pattern member_0.pt > $L/cal_pngonly.log
$PY experiments/calibrate.py --model outputs/models/stem_fft --stem                > $L/cal_stem.log
$PY experiments/calibrate.py --model outputs/models/stem_nofft --pattern member_0.pt --stem > $L/cal_stem_nofft.log
$PY experiments/calibrate.py --model outputs/models/stem_fft --pattern member_0.pt --stem > $L/cal_stem_m0.log
# 2) benchmark on identical test cases (baselines are in outputs/benchmark/baselines_cases.csv)
[ -f outputs/benchmark/laplace_cases.csv ] || $PY experiments/benchmark.py --max-per-sequence 15 --methods laplace --tag laplace > $L/bench_laplace.log
$PY experiments/benchmark.py --max-per-sequence 15 --methods "" \
   --model ensemble=outputs/models/sicm_ensemble --model ensemble_raw=outputs/models/sicm_ensemble:raw \
   --model unet=outputs/models/sicm_ensemble:member_0.pt --tag models_main > $L/bench_models_main.log
$PY experiments/benchmark.py --max-per-sequence 15 --methods "" \
   --model unet_nograd=outputs/models/abl_nograd:member_0.pt \
   --model unet_pngonly=outputs/models/abl_pngonly:member_0.pt \
   --model temporal=outputs/models/sicm_temporal --model temporal_m0=outputs/models/sicm_temporal:member_0.pt \
   --tag models_ablation > $L/bench_models_ablation.log
$PY experiments/merge_results.py baselines laplace models_main models_ablation > $L/merge.log
# 3) official evaluate.py CLI on the official-format export
$PY experiments/official_eval.py --model outputs/models/sicm_ensemble --name ensemble > $L/official_ensemble.log
# 4) adaptive scanning
$PY experiments/acquisition.py --part A --n-images 21 > $L/acq_A.log
$PY experiments/acquisition.py --part B --temporal-model outputs/models/sicm_temporal > $L/acq_B.log
# 5) synthetic STEM
$PY experiments/stem_synthetic.py --model unet_fft=outputs/models/stem_fft:member_0.pt \
   --model unet_nofft=outputs/models/stem_nofft:member_0.pt --model ensemble_fft=outputs/models/stem_fft > $L/stem.log
echo ALL_EVALUATION_DONE
