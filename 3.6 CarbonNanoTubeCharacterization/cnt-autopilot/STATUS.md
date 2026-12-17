# CNT Autopilot: status checkpoint (2026-12-17, ~11:35)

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

## Open / next
- Re-check S3 (bimodal 7.7/17.4 nm) with fix 3: fixed and autopilot were ~3.6 nm vs prior 2.8, caused by local
  sampling missing the 28% big mode plus IPW. *(The command was interrupted; not yet re-run.)*
- Relaunch the dev benchmark (train S3 S21 S11 S26 S12 S19, 60 s budget) with **4 workers**
  (~0.6 GB each; the other project's train.py jobs use ~5 GB).
- `python experiments/tune_on_train.py --write` → freezes `config/autopilot.toml` (α, stopping thresholds).
- Then the eval benchmark (25 samples, 60 s) → `make_report.py` → fill in the README/demo results, and run the
  `pytest -m sim` integration tests.
- Not written yet: `docs/DEMO_SCRIPT.md`; dashboard not yet launched end-to-end.

## Stopping long jobs safely
`touch outputs/STOP`: every benchmark run writes `<run>.partial.pkl` (decisions + trace) and exits. It also
checkpoints every 10 steps. Frames are cached, so a rerun replays them cheaply, and finished runs are skipped on
relaunch. A fresh `experiments/benchmark.py` launch clears the STOP file.
