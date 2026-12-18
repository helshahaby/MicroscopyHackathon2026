# CNT Autopilot benchmark: `train` split - REDUCED training benchmark (tuning set)

Samples (7): S1, S2, S3, S10, S11, S12, S21. Seeds: autopilot [0, 1], random [0]; fixed and greedy are deterministic. A subset this small supports no claim of statistical significance; paired tests are descriptive only.

7 samples; every strategy driven on the same real simulator frames (replay cache), budget 62 s of instrument time; official 1-Wasserstein score (1000 quantiles, reproduced from score.py). Configuration frozen in config/autopilot.toml before this run.

## Summary (per-sample means; seeds averaged within sample)

| policy         |   mean_W1_nm |   median_W1_nm |   sem_W1 |   mean_time_s |   mean_acquisitions |   mean_unique_tubes |   mean_confidence |   max_dose_e_per_A2 |   samples |
|:---------------|-------------:|---------------:|---------:|--------------:|--------------------:|--------------------:|------------------:|--------------------:|----------:|
| autopilot_stop |        0.694 |          0.67  |    0.154 |        42.64  |              62.714 |              23.214 |             0.865 |            1543.34  |         7 |
| autopilot      |        0.735 |          0.614 |    0.123 |        60.433 |              87.786 |              50.714 |             0.865 |            1543.34  |         7 |
| fixed          |        2.052 |          0.942 |    0.763 |        60.627 |              91.286 |              15.286 |             0.891 |            1159.68  |         7 |
| greedy         |        1.806 |          0.942 |    0.669 |        60.272 |              91.286 |              22.714 |             0.874 |            1168.38  |         7 |
| random         |        1.804 |          1.158 |    0.682 |        60.775 |              55.143 |              16     |             0.767 |             776.022 |         7 |
| reactor_only   |        1.281 |          1.064 |    0.42  |         0     |               0     |               0     |           nan     |               0     |         7 |

## Paired per-sample comparisons

| a              | b            |   n |   wins |   losses |   mean_diff_nm |   sign_test_p |   wilcoxon_p |
|:---------------|:-------------|----:|-------:|---------:|---------------:|--------------:|-------------:|
| autopilot_stop | fixed        |   7 |      5 |        2 |        -1.358  |        0.4531 |       0.0781 |
| autopilot_stop | random       |   7 |      5 |        2 |        -1.1091 |        0.4531 |       0.0781 |
| autopilot_stop | greedy       |   7 |      6 |        1 |        -1.112  |        0.125  |       0.0469 |
| autopilot_stop | reactor_only |   7 |      5 |        2 |        -0.5867 |        0.4531 |       0.2188 |
| autopilot      | fixed        |   7 |      4 |        3 |        -1.3169 |        1      |       0.375  |
| autopilot      | random       |   7 |      4 |        3 |        -1.0681 |        1      |       0.2969 |
| autopilot      | greedy       |   7 |      4 |        3 |        -1.071  |        1      |       0.2969 |
| fixed          | reactor_only |   7 |      3 |        4 |         0.7713 |        1      |       0.5781 |

## Unimodal vs multimodal samples (mean / median W1, nm)

| policy         |   ('mean', 'multimodal') |   ('mean', 'unimodal') |   ('median', 'multimodal') |   ('median', 'unimodal') |   ('count', 'multimodal') |   ('count', 'unimodal') |
|:---------------|-------------------------:|-----------------------:|---------------------------:|-------------------------:|--------------------------:|------------------------:|
| autopilot      |                    0.737 |                  0.732 |                      0.537 |                    0.732 |                         5 |                       2 |
| autopilot_stop |                    0.682 |                  0.727 |                      0.397 |                    0.727 |                         5 |                       2 |
| fixed          |                    1.023 |                  4.626 |                      0.481 |                    4.626 |                         5 |                       2 |
| greedy         |                    0.816 |                  4.283 |                      0.481 |                    4.283 |                         5 |                       2 |
| random         |                    0.799 |                  4.316 |                      0.397 |                    4.316 |                         5 |                       2 |
| reactor_only   |                    1.507 |                  0.716 |                      1.064 |                    0.716 |                         5 |                       2 |

Acquisition time saved by adaptive stopping vs the fixed protocol's full budget: 29.7 %

## Time to match the fixed protocol

Autopilot reaches the W1 that the fixed raster protocol has at its full budget in 7 of 7 samples; median fraction of the fixed protocol's time needed: 0.00 (1.0 where never reached).



![time](w1_vs_time_train.png)

![acq](w1_vs_acquisitions_train.png)

![per](per_sample_train.png)

## Per-sample W1 (nm)

| sid   |   autopilot |   autopilot_stop |   fixed |   greedy |   random |   reactor_only |   autopilot_stop_time_s |   fixed_time_s |   autopilot_stop_tubes |   fixed_tubes |
|:------|------------:|-----------------:|--------:|---------:|---------:|---------------:|------------------------:|---------------:|-----------------------:|--------------:|
| S1    |       1     |            1     |   0.942 |    0.942 |    1.158 |          1.064 |                  60.563 |         60.407 |                    3.5 |             3 |
| S2    |       0.614 |            0.67  |   5.203 |    4.518 |    4.549 |          0.218 |                  47.611 |         60.944 |                   82.5 |            27 |
| S3    |       1.291 |            1.396 |   3.022 |    1.837 |    1.796 |          2.798 |                  59.081 |         60.431 |                   24.5 |            15 |
| S10   |       0.392 |            0.392 |   0.481 |    0.481 |    0.387 |          0.387 |                  60.179 |         60.155 |                    0.5 |             1 |
| S11   |       0.849 |            0.784 |   4.049 |    4.049 |    4.083 |          1.215 |                   8.628 |         60.443 |                   14.5 |            27 |
| S12   |       0.465 |            0.223 |   0.329 |    0.423 |    0.255 |          0.444 |                  17.893 |         60.479 |                    5   |            15 |
| S21   |       0.537 |            0.397 |   0.341 |    0.397 |    0.397 |          2.843 |                  44.527 |         61.532 |                   32   |            19 |