# GapSense AI

Uncertainty-aware reconstruction and autonomous scan planning for scanning microscopy:
**ML for Microscopy Hackathon 2026, Challenge 1.2, "Fill the Gaps: Probabilistic Microscopy Inpainting and Scan
Prediction"** (Kalinin group starter kit, Zenodo record 24306933).

Closed loop: observe a partial scan → reconstruct missing pixels → per-pixel calibrated uncertainty → choose the next
scan lines within a budget (or the lines to skip in the next frame of a time-lapse) → measure → reconstruct again →
score against hidden ground truth with the official `evaluate.py`.

<!-- RESULTS -->

## Repository

```
gapsense-ai/
  starter_kit/        official scar.py / evaluate.py, UNMODIFIED (upstream commit in UPSTREAM_COMMIT.txt)
  config/             sicm.yaml, sicm_temporal.yaml, stem.yaml (modality-specific losses, all hyper-parameters)
  data/               raw/ (Zenodo Images.zip, not committed), catalog.csv, leakage_report.csv, official_test/
  src/gapsense/
    data/             catalog + sequence detection + leakage-safe split, patch sampler, synthetic STEM
    masking/          7 calibrated patterns built on the official scar.py primitives
    models/           baselines (nearest, linear, Telea, Navier-Stokes, Laplace), residual U-Net, losses
    uncertainty/      deep ensemble inference, validation-only calibration
    acquisition/      ScanSimulator (only holder of ground truth), planners, closed loop
    evaluation/       official metrics wrapper + calibration, STEM lattice and SPM texture metrics
  experiments/        prepare_data, train, calibrate, benchmark, official_eval, acquisition, stem_synthetic,
                      merge_results, make_figures, make_report, run_training.sh, run_evaluation.sh
  app/                Streamlit dashboard (Home + 6 pages)
  tests/              unit tests (masks, baselines, metrics, calibration, planner leakage) + headless app tests
  outputs/            benchmark CSVs, acquisition CSVs, calibration, ablations, checkpoints, logs
  reports/            REPORT.md (generated), DATASET.md, DEMO_SCRIPT.md, figures/
```

## Install

```bash
python -m venv .venv && .venv\Scripts\activate          # (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu126   # GPU build; CPU works but is slow
pip install -r requirements.txt
```
Download `Images.zip` from https://zenodo.org/records/24306933 and extract it to `data/raw/` (so that
`data/raw/Images/*.png|tiff` exist).

## Run

```bash
python experiments/prepare_data.py           # catalog, split, leakage check, mask bank, official-format test export
bash   experiments/run_training.sh           # 5-member SICM ensemble, temporal ensemble, ablations, synthetic STEM
python experiments/benchmark.py --max-per-sequence 15 --methods nearest,linear,telea,navier_stokes --tag baselines
bash   experiments/run_evaluation.sh         # calibration (val only), benchmark, official CLI, scanning, STEM
python experiments/make_figures.py && python experiments/make_report.py
pytest tests
streamlit run app/Home.py
```
Set `PY=/path/to/python` for the two shell scripts if `python` is not the environment with torch.

## Scientific safeguards
* **No leakage:** split by sequence/session (consecutive frames correlate at r≈0.99); cross-split near-duplicate
  check in `data/leakage_report.csv`; the test split is used only by `run_evaluation.sh`.
* **Original scale:** metrics use the official `compute_metrics` on stored intensities, missing pixels only
  (verified identical to the official CLI to 5e-5 dB).
* **Data consistency:** every method returns measured pixels bit-exactly (asserted in the benchmark).
* **Planner cannot see ground truth:** `PlannerInput` has no ground-truth field; a unit test perturbs hidden pixels
  and checks that the selected lines do not change; the simulator counts every revealed line (budget asserted).
* **Calibration on validation only:** one scale factor; test coverage is reported, never tuned.
* **STEM is synthetic:** the official record contains SICM only; all STEM results are labelled synthetic.

See `reports/REPORT.md` for methodology, results, ablations and limitations, and `reports/DEMO_SCRIPT.md` for the
5-minute walkthrough.
