# Configuration change log
- Draft (2026-12-17 21:40): survey 10 kx / -6 um / 0.25 s for all strategies (training frames, survey variants study);
  zoom 100 kx / -0.3 um / 1 s; zoom_hi 200 kx / -0.15 um / 1 s; prior beta 1.0, tau 0.10 (prior LOO on train);
  alpha 40, temper 1.0 (untuned defaults); stopping defaults.
- FROZEN (2026-12-17 ~23:55): tuned on the training subset S1 S2 S3 S10 S11 S12 S21 (37 runs) by
  experiments/tune_on_train.py: temper 0.5, contamination 0.05, alpha 1e9 (blend off); stopping u_target 0.4,
  min_value_rate 0.01, patience 3, min_tubes 5. Leave-one-sample-out: same estimator winner in 7/7.
  Training objective (area-under-curve + final W1): 2.537 -> 1.671. Code version: dedupe gap 350 nm / 60 deg,
  vision model trained on 1716 training frames (models/chunk_model.pkl).
