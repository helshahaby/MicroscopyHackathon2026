# CNT Autopilot benchmark: `eval` split - REDUCED held-out evaluation

Samples (6): S8, S12, S13, S18, S22, S24. Seeds: autopilot [0], random [0]; fixed and greedy are deterministic. A subset this small supports no claim of statistical significance; paired tests are descriptive only.

6 samples; every strategy driven on the same real simulator frames (replay cache), budget 62 s of instrument time; official 1-Wasserstein score (1000 quantiles, reproduced from score.py). Configuration frozen in config/autopilot.toml before this run.

## Summary (per-sample means; seeds averaged within sample)

| policy         |   mean_W1_nm |   median_W1_nm |   sem_W1 |   mean_time_s |   mean_acquisitions |   mean_unique_tubes |   mean_confidence |   max_dose_e_per_A2 |   samples |
|:---------------|-------------:|---------------:|---------:|--------------:|--------------------:|--------------------:|------------------:|--------------------:|----------:|
| autopilot_stop |        0.29  |          0.151 |    0.11  |        35.549 |              52     |              12.5   |             0.815 |             1534.64 |         6 |
| autopilot      |        0.343 |          0.337 |    0.111 |        60.378 |              86.833 |              20.333 |             0.815 |             1534.64 |         6 |
| fixed          |        0.362 |          0.192 |    0.154 |        60.669 |              79.5   |              20.5   |             0.879 |             2310.66 |         6 |
| reactor_only   |        0.271 |          0.216 |    0.117 |         0     |               0     |               0     |           nan     |                0    |         6 |

## Paired per-sample comparisons

| a              | b            |   n |   wins |   losses |   mean_diff_nm |   sign_test_p |   wilcoxon_p |
|:---------------|:-------------|----:|-------:|---------:|---------------:|--------------:|-------------:|
| autopilot_stop | fixed        |   6 |      2 |        4 |        -0.0722 |        0.6875 |       1      |
| autopilot_stop | reactor_only |   6 |      3 |        3 |         0.019  |        1      |       0.8438 |
| autopilot      | fixed        |   6 |      3 |        3 |        -0.0194 |        1      |       1      |
| fixed          | reactor_only |   6 |      3 |        3 |         0.0912 |        1      |       1      |

## Unimodal vs multimodal samples (mean / median W1, nm)

| policy         |   ('mean', 'unimodal') |   ('median', 'unimodal') |   ('count', 'unimodal') |
|:---------------|-----------------------:|-------------------------:|------------------------:|
| autopilot      |                  0.343 |                    0.337 |                       6 |
| autopilot_stop |                  0.29  |                    0.151 |                       6 |
| fixed          |                  0.362 |                    0.192 |                       6 |
| reactor_only   |                  0.271 |                    0.216 |                       6 |

Acquisition time saved by adaptive stopping vs the fixed protocol's full budget: 41.4 %

## Time to match the fixed protocol

Autopilot reaches the W1 that the fixed raster protocol has at its full budget in 4 of 6 samples; median fraction of the fixed protocol's time needed: 0.24 (1.0 where never reached).

Official score.py on outputs/submission/predictions_eval.npz: `mean 0.290 over the 6 evaluated samples (score.py's all-25 mean 3.411 counts the 19 unrun samples as zero predictions)`

![time](w1_vs_time_eval.png)

![acq](w1_vs_acquisitions_eval.png)

![per](per_sample_eval.png)

## Per-sample W1 (nm)

| sid   |   autopilot |   autopilot_stop |   fixed |   reactor_only |   autopilot_stop_time_s |   fixed_time_s |   autopilot_stop_tubes |   fixed_tubes |
|:------|------------:|-----------------:|--------:|---------------:|------------------------:|---------------:|-----------------------:|--------------:|
| S8    |       0.751 |            0.751 |   0.295 |          0.813 |                  60.074 |         60.071 |                     29 |            12 |
| S12   |       0.458 |            0.132 |   0.933 |          0.052 |                   7.208 |         60.632 |                      5 |            39 |
| S13   |       0.025 |            0.104 |   0.079 |          0.17  |                  18.616 |         61.988 |                      5 |            33 |
| S18   |       0.216 |            0.094 |   0.089 |          0.029 |                  24.012 |         60.02  |                      5 |            10 |
| S22   |       0.118 |            0.17  |   0.05  |          0.262 |                  42.816 |         60.932 |                      5 |            19 |
| S24   |       0.489 |            0.489 |   0.725 |          0.299 |                  60.566 |         60.371 |                     26 |            10 |