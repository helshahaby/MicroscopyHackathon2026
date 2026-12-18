# CNT Autopilot: status checkpoint (2026-12-18 ~00:15; earlier: 12-17 20:45, 11:35)

## Done and verified
- **Simulator**: temtwin built from source on Windows (rustup GNU toolchain, Rust 1.100). 7/8 official tests pass;
  the failing one launches a POSIX script as its viewer. Requires `TEM_GPU=0`, because the wgpu path crashes
  atomistic frames; the controller sets it.
- **Scoring**: `evaluation/truth.py` reproduces score.py (max diff 0.0005 = its print precision).
- **Prior**: reactor-informed template prior. LOO on train: W1 **0.550 mean / 0.320 median** nm.
  `models/prior_library.json`.
- **Vision**: 726 training calibration frames (`outputs/calib/`); learned acceptance + calibration
  (`models/chunk_model.pkl`, per-fold `chunk_model_cv.pkl`). Held out by synthesis: AUC 0.984; median abs. error
  0.24 / 0.12 / 0.11 nm (survey / 100 kx / 200 kx); false positives 0.9 / 0.2 / 0%. The noise model is in
  `models/meas_noise.json`.
- **Detection curves**: refitted on isolated tubes only (`experiments/fit_detection.py` → `models/detection.json`).
- **Agent stack**: controller, live/replay sessions (shared real-frame cache in `outputs/frame_cache/`),
  population with cross-frame dedupe, posterior, preposterior planner, 4 policies + reactor-only, stopping rules,
  benchmark harness, report generator, Streamlit `app.py`, README, `docs/METHODOLOGY.md`. 25 fast tests pass.

## Fixed today (found by inspecting real runs against the oracle)
1. **Curved long tubes were counted several times** across survey tiles. Now curvature-aware chain dedupe.
2. **Thin survey detections (< 6 nm) were dropped**, which censored whole thin modes. They are now censored
   evidence (P(d < 6 nm) likelihood + imputation). S21: W1 2.24 → **0.51** nm (prior 2.84).
3. **IPW over-weighted small isolated MW tubes.** Recall is now fitted on isolated tubes only (bundles are
   handled by censoring).

## Session 2 (evening, after the folder was renamed to `3.6 CarbonNanoTubeCharacterization`)
- The rename broke the editable install. Fixed with `pip install --no-deps -e ./cnt-autopilot`; temtwin is intact.
  21 fast tests pass (+3 simulator tests, not yet run).
- **S3 re-run with all fixes** (train, 60 s, seed 0, cached real frames): prior 2.799, fixed 3.497, **autopilot 1.206**
  (empirical part 0.724 vs parametric 1.575: the blend alpha is a tuning target). The fixed raster saw 8 tubes, all
  from the small mode: a sampling failure of the protocol, not a code bug.
- **Reactor-prior baseline** (`outputs/reactor_prior_results.json`): train LOO 0.550 / 0.320 (mean / median), eval
  **0.447 / 0.316**; bimodal subsets: train n=9 mean 1.116, eval n=7 mean 0.622.
- `docs/TECHNICAL_DOCUMENTATION.{html,pdf}`: the 2-page technical document. Benchmark rows are marked pending.
- RAM at session start: ~0.5 GB free (Chrome/VS Code). The SICM train.py jobs were no longer running.
- Invalidated runs: the 6 dev-benchmark runs made before the dedupe/censoring/IPW fixes were deleted (not reported).

## Session 3 (night of 2026-12-17): audit, fixes, protocol changes (all chosen on TRAINING data)
Audit fixes:
- **Replay clock undercharged**: temtwin charges TWO exposures for an acquisition after a stage move with unchanged
  settings. Replay and the planners' `expected_cost()` now mirror the measured rule (sim tests: live == replay).
- Live microscope: no re-drive to the current position; plans with the commanded position (the readout is offset by
  the stage play). `TEM_GPU` forced to 0 (opt-out CNT_ALLOW_GPU=1).
- Disk: lean cache (frames newly acquired by benchmark runs keep metadata + measurement only, ~1 KB).
- RAM: new runner `experiments/benchmark.py` with one subprocess per job, a free-memory gate, crash retry, <= 4
  workers and STOP awareness.
- Trace now stores censored weights and limits (post-hoc posterior recomputation for tuning).

Protocol / science (training only):
- **Survey = 10 kx, -6 um, 0.25 s for ALL strategies.** Labelled training frames at the same positions
  (`experiments/make_survey_variants.py`): ~6x the tube yield per second of 20 kx / 0.5 s, with similar accuracy for
  d >= 6 nm (held-out abs. error 0.29 vs 0.28 nm). The vision model was retrained on 1716 frames (AUC 0.986). Survey
  diameters < 6 nm stay censored for every survey setting (bundle confounding measured per setting).
- **Dedupe fixed (second bug)**: pieces of a long tube first seen at survey with discordant coarse diameters were never
  re-merged after zoom. Now an uncertainty-aware diameter gate plus consolidation after every frame; gap 350 nm /
  turn 60 deg chosen on S3 against the oracle (`experiments/validate_dedupe.py`): duplicates 21 -> 5 of 45 tubes,
  0 false merges.
- Superseded runs archived (not deleted) in `outputs/benchmark_archive/` with README notes.
- Draft config `config/autopilot.toml` (survey setting; alpha/temper/stopping still untuned defaults).
- Training benchmark launched (198 jobs, 4 workers, 60 s budget): `outputs/bench_train.log`.
- Tests: 27 pass (incl. 4 simulator integration tests).

## Session 4 (2026-12-18 ~00:15): reduced benchmark finished (plan: outputs/REDUCED_PLAN.md)
- The full 198-job training benchmark was stopped after 16 runs. Adopted a **reduced plan**: 7 train samples
  (S1 S2 S3 S21 S11 S12 S10) with all strategies, then 6 eval samples (S24 S18 S22 S8 S12 S13) with autopilot s0 + fixed.
- Tuning on the 7 training samples only (`outputs/tuning_train.json`): temper 0.5, contam 0.05, alpha 1e9 (blend off);
  stopping u_target 0.4, patience 3, min_tubes 5. `config/autopilot.toml` FROZEN before the eval run.
- Results (`outputs/report/`, mean/median W1 in nm):
  - train: autopilot_stop 0.694/0.670 (42.6 s), autopilot 0.735, fixed 2.052, greedy 1.806, random 1.804, prior 1.281.
  - **eval (held out)**: autopilot_stop 0.290/0.151 (35.5 s), autopilot 0.343, fixed 0.362, prior **0.271**.
    vs fixed: 2 wins / 4 losses (lower mean); vs prior: 3/3. All 6 eval samples are unimodal. Not significant.
- make_report.py fix: score.py scores unrun samples as zeros (an all-25 mean of 3.411 is meaningless). The report now
  prints the mean over the evaluated samples (0.290, which equals our W1).
- README results table and tech doc section 8 filled in; PDF regenerated with headless Edge (still 2 pages).
- Tests: 29 fast + 5 sim pass (venv python: `../.venv/Scripts/python.exe`; `source activate` did not work in bash).

- Dashboard (app.py) demo fixes: "Run to stop" button; CNT vision tab opens on zoomed-in frames (with a frame-info pill row);
  Autonomous agent + Scientific results tabs show the estimated density with **distinct populations marked**
  (`reporting/populations.py`, KDE in log d, tests in tests/test_populations.py); Benchmark tab shows the report scope, the
  official-score.py check (0.290 nm over 6 eval samples), paired win/loss tests and per-sample plot.
  Best demo sample: **train/S21** (estimate resolves 3.1 nm 35% + 10.3 nm 66%; truth 3.1 / 10.8). eval/S12 stops in ~7 s.
  Unexplained: a dashboard session on train/S3 ended at W1 2.75, but the benchmark trace at its adaptive stop gives 1.47.

## Open / next
- Optional: run the bimodal eval samples (the prior is weakest there, and train suggests the autopilot helps most):
  `--split eval --samples <bimodal ids> --policies autopilot fixed --autopilot-seeds 0`. Choose the ids from the
  reactor log only; truth modality must not be used for selection.
- Full 33 + 25 benchmark (future work, ~hours at 2-4 workers).
- Not written yet: `docs/DEMO_SCRIPT.md`; the dashboard has not been launched end-to-end.

## Stopping long jobs safely
`touch outputs/STOP`: every benchmark run writes `<run>.partial.pkl` (decisions + trace) and exits. It also
checkpoints every 10 steps. Frames are cached, so a rerun replays them cheaply, and finished runs are skipped on
relaunch. A fresh `experiments/benchmark.py` launch clears the STOP file.
