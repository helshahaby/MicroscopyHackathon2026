# Cascade Hunters: calibration-aware inference of magic-angle graphene cascades

Solution to **MIC Hackathon 3, challenge 2.3 "Cascade Hunters"**
([challenge repo](https://github.com/omniscale-ai/cascade-hunters) · [dataset](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) · [solver](https://github.com/omniscale-ai/tbg-ipt)).

Built on the organisers' starter kit `cascade_hunters` (unmodified: loaders, forward model, baseline, scorer, `features`,
`params`) and their notebooks (executed copies in `notebooks/official_runs/`).

| | Baseline | **This work** |
|---|---|---|
| dev, 60 items (official scorer) | 0.833 | **1.000** (exact hits 1.00 / 1.00 / 1.00) |
| synthetic holdout, 300 items, never used for any choice | 0.785 | **1.000** (exact 1.00 / 0.99 / 1.00) |
| synthetic val, 300 items (used to fit τ and β) | 0.840 | **1.000** |
| stress test, distortions ×3 (1.5 × "hard"), 240 items | 0.20–0.95 | **0.97–1.00** |
| test, 240 items | 0.842 (published) | `submissions/cascade_ai_test.csv` (format-validated; score is the organisers') |

Scores are weighted near-hit rates (easy 1 : medium 2 : hard 3), computed with `cascade_hunters.score` unchanged.

## 1. The idea (task 2)

All baseline failures on dev are `miscalibrated`/`mixed` items with a wrong θ. A wrong gate lever arm stretches the ν axis,
and a stretched cascade looks like a cascade at a different twist angle. The baseline renders theory on the *nominal*
calibration ν = V_g/9.5 V and cannot see this.

**Calibration-aware matcher** (`src/cascade_ai/matcher.py`). For every one of the 86 grid cascades, the instrument
parameters of the public forward model are fitted, and the cascade is scored by its best rendering (a profile likelihood):

| nuisance | how |
|---|---|
| gate map V_g = V_cnp + dV·ν + c_nl·ν² | the measurement drops gate columns outside the cascade's ν range, so the first/last column sit at ∓ν_max within one gate step: 5×5 edge positions × 21 c_nl values, the analogue of calibrating on the ν = ±4 band insulators |
| bias offset dE0, tip gating γ (shift dE0 + γν) | 9 × 9 grid, ±1.6 meV, ±1.6 meV/ν |
| energy resolution + c weight | one "warm-broad" scale s ∈ {0, 0.5, 1, 1.5, 2, 2.6} × nominal (T, lock-in, σ_E, r_cf) |
| setpoint, column jitter, glitches | removed exactly by per-column normalisation |

Pearson correlation of column-normalised maps decomposes over columns. So each hypothesis costs one gather from a
precomputed (data column × theory column) table: ~10⁵ hypotheses per candidate, ~2 s per map on one core.
Stage 1 profiles the gate map for all 86 candidates; stage 2 adds the energy shifts for the top 12.

**Posterior and decision** (`src/cascade_ai/posterior.py`, `scripts/predict.py`).
p(c) ∝ exp(τ·r_c) · p_ET(c)^β. τ = 370 is fitted by maximum likelihood on synthetic val. β = 1 pools an Extra-Trees
classifier on physics features; it was chosen by val NLL and lowers held-out NLL from 0.028 to 0.011 (holdout) and from
0.036 to 0.009 (dev). The reported point maximises the posterior mass inside the near-hit window
(|Δθ| ≤ 0.02, |Δε| ≤ 1, same w0/w1); it stays at the MAP grid node unless moving gains ≥ 1 %. σ is the posterior sd
combined with half a grid step (2σ coverage 1.00 on all held-out sets). Flags: ambiguous if P(near) < 0.9 (none on test);
OOD if the best correlation is 0.02 below every synthetic item of the same cascade (1 test item, pe_0550, whose
neighbour cascade wins; predictions on either side are within each other's near window).

**Validation without touching the test.** Synthetic sets come from the 86 public cascades through the *public* forward
model, following the documented protocol (4 profiles × 3 levels, 0.7–1.3 jitter, random signs) with our own seeds
(val 1001, ML train 2001, holdout 3001). The secret test seed is never involved and no test label is used. Check: the
baseline scores 0.840 on synthetic val vs 0.842 on the official test.

### Model comparison (`scripts/train_ml.py`, `outputs/ml_results.json`)
Trained on 3000 synthetic items; near-hit score after snapping to the grid.

| model | CV \|Δθ\| (°) | CV \|Δε\| | val | holdout | dev | w0/w1 acc. (holdout) |
|---|---|---|---|---|---|---|
| Random Forest, physics features | 0.0067 | 0.096 | 0.957 | 0.948 | 0.950 | 1.00 |
| Extra Trees, physics features | 0.0056 | 0.074 | 0.967 | 0.970 | 0.925 | 1.00 |
| LightGBM, physics features | 0.0054 | 0.045 | 0.973 | 0.978 | 0.925 | 1.00 |
| Multi-output Ridge, physics + PCA image | 0.0089 | 0.141 | 0.940 | 0.957 | 0.925 | 1.00 |
| MLP spectral encoder, edge-calibrated image | 0.0066 | 0.250 | 0.947 | 0.943 | 0.925 | 0.99 |
| MLP spectral encoder, nominal calibration (ablation) | 0.0084 | 0.271 | 0.895 | 0.898 | 0.900 | 0.97 |
| LightGBM, physics + PCA image | 0.0055 | 0.045 | 0.978 | 0.973 | 0.925 | 1.00 |
| **calibration-aware matcher** | – | – | **1.000** | **1.000** | **1.000** | 1.00 |
| **matcher + Extra-Trees (final)** | – | – | **1.000** | **1.000** | **1.000** | 1.00 |

Physics features (`src/cascade_ai/features.py`): ridge, upper/lower branch energies, weight at E_F, spectral width, gap
per filling bin; pinned fraction, pin onset, reset count/position, gap and width per integer interval. All ML models beat
the baseline, and the edge calibration alone is worth ~5 points (MLP ablation). Simulation-based matching with explicit
nuisance fitting is clearly best, and the ML posterior helps only as a calibration aid.

Stress test (`scripts/stress_test.py`, n = 40 per row, near-hit):

| distortion ×3 | matcher | baseline |
|---|---|---|
| miscalibrated profile | 1.00 | 0.20 |
| mixed profile | 1.00 | 0.33 |
| gate calibration only | 1.00 | 0.38 |
| gate non-linearity only | 1.00 | 0.85 |
| tip gating only | 1.00 | 0.55 |
| energy resolution + ν inhomogeneity + c weight | 0.97 | 0.95 |

## 2. Real experiments (tasks 1 and 3)

Full write-up with numbers: [`outputs/real/REPORT.md`](outputs/real/REPORT.md). Figures: `outputs/real/*.png`,
`outputs/figures/solver_bias.png`. Table: `submissions/real_experiments.csv`.

Short version:
* **Blind fits are poor fits.** Best Pearson r is 0.17–0.43 on STM maps (0.66 on the QTM map), against 0.9–0.99 on
  pseudo-experiments. The measured cascades are dominated by two broad flat-band humps that drift with ν and show weak,
  wide pinning. IPT shows a full-amplitude sawtooth in every integer interval. Compressing the IPT energy axis (λ < 1)
  does not help any measured map, so the mismatch is in shape, not in an energy scale.
* **θ is the robust output**: 1.03–1.08° for all STM/QTM maps; measured 1.05–1.06° (Wong, Choi) within 0.5–1.4σ.
  Oh 2021 (measured 1.13°) fits 1.079 ± 0.020°, pinned near the grid edge (1.10°).
* **Same device (Wong 2020 vs Oh 2021):** θ and w0/w1 agree. In the same energy window (±37 meV) Wong gives θ 1.06,
  w0/w1 0.70 and Oh gives θ 1.08, w0/w1 0.70. ε moves by 4 (6 → 10) when only Wong's window changes, so ε is not
  constrained by these data under IPT.
* **Solver bias.** With the organisers' feature definitions, IPT pinned windows are 0.41 ν wide (median over the grid)
  against 0.60 ν in QMC, and IPT pins 0.40 ν after the integer against 0.24 ν. Only 9 of 86 IPT cascades reach QMC-like
  widths. The one map with clean, QMC-like windows (Oh, 0.57 ν) is fitted by exactly such a cascade (θ 1.08, w0/w1 0.7,
  ε 8; width 0.70). So the fitted ε and w0/w1 track where IPT compensates its narrow windows, not the sample's
  screening, and ε should not be quoted from IPT fits.
* **Beyond the grid (stretch).** A new tbg-ipt cascade at ε = 12 (θ 1.08, w0/w1 0.7) changes r by at most +0.016 (and
  −0.10 for Oh). Leaving the grid does not close the gap; the missing ingredient is the cascade shape.

## 3. Layout
```
src/cascade_ai/   data, synth (official forward model, own seeds), preprocess, matcher, posterior, features, evaluate,
                  submission (format check), real (experiment fitter), qmc (QMC reader + cascade metrics)
scripts/          download_data, make_synthetic, run_matcher, eval_scores, baseline_eval, build_features, train_ml,
                  predict (ensemble -> submission), stress_test, fit_real, solver_bias, run_official_notebooks, run_all
notebooks/        official_runs/ (organisers' notebooks 00-02, executed), results_overview.ipynb
models/           PCA of the ML image representation, model configuration
outputs/          scores/, features/, synth/, real/, figures/, *.json summaries, solver/ (new IPT cascade)
submissions/      cascade_ai_test.csv (official), cascade_ai_dev.csv, real_experiments.csv
app.py            Streamlit dashboard
```

## 4. Reproduce
```bash
python -m venv .venv && source .venv/Scripts/activate     # Windows Git Bash; use bin/activate elsewhere
pip install -r requirements.txt && pip install -e . --no-deps
python scripts/download_data.py                           # fresh snapshot (test set of 15 Dec 2026) -> data/cascade-hunters
export CASCADE_HUNTERS_DATA=$PWD/data/cascade-hunters     # also needed for `python -m cascade_hunters.score`
python scripts/run_all.py                                 # ~25 min on 4 cores; writes submissions/cascade_ai_test.csv
python -m cascade_hunters.score submissions/cascade_ai_dev.csv
streamlit run app.py
```
Everything is deterministic (fixed seeds). The matcher alone (`scripts/run_matcher.py` + `scripts/predict.py` with no ML
file) also reproduces the submission's near-hit decisions.

## 5. Limitations
* The test set is drawn from the documented generator. A distortion outside the forward model's families is not covered
  by the nuisance fit; the OOD flag exists for that case.
* Real-data σ comes from a block bootstrap over filling: it covers data noise, not model error, which dominates here.
* QMC reference parameters (θ, ε) are not given in the dataset, so the solver-bias argument is made at feature level, not
  as a calibrated mapping ε_IPT → ε_QMC.

## Licence and attribution
Code: MIT. Starter kit `cascade_hunters` and solver `tbg-ipt`: MIT, © the organisers (Omniscale AI / Constructor,
University of Hamburg). Theory grid and pseudo-experiments: CC BY 4.0. Experimental data keep their source licences
(Wong 2020, Oh 2021, Choi 2021, Hu 2025, Zhang 2026: CC BY 4.0; Xiao 2026 and Yu 2022: shared by their authors for the
hackathon only, not redistributed here). THF model and DMFT: G. Rai, L. Crippa et al., PRX 14, 031045 (2024);
parameters: D. Călugăru et al., arXiv:2303.03429. QMC reference: L. Crippa.
