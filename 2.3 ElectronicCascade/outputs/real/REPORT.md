# Tasks 1 and 3: real cascades against the IPT grid

Every number here comes from `scripts/fit_real.py`, `scripts/solver_bias.py` or `scripts/beyond_grid.py`
(outputs in `outputs/real/`, `outputs/solver/`). The fits are blind: the authors' twist angle (`twist_angle_deg`) is read
only after the fit, for the last column of the table.

## Method
* **Fit.** Same profile-likelihood idea as task 2, generalised to each panel's own grid (`src/cascade_ai/real.py`). The
  ν axis starts from the panel's published gate calibration and gets a fitted lever-arm scale (0.90–1.10) and offset
  (±0.2 ν), because published calibrations are read off figure ticks. Energy shift dE0 + γν. Broadening from the
  reported temperature and lock-in, plus a free extra width (0, 1.5, 3 meV) and c weight (0, 0.2). Pearson correlation
  of column-normalised maps over |E| ≤ min(60 meV, bias range).
* **Uncertainty.** Block bootstrap over filling (blocks of 0.25 ν, 200 replicas). The top 12 grid models are re-scored
  on each replica, and the reported θ, ε, w0/w1 are win-frequency weighted means. σ = bootstrap sd + half a grid step.
  This reflects data noise only, not model error.
* **Features.** The organisers' definitions (`cascade_hunters.features`: ridge, pinned, windows, resets), applied
  identically to the measured map, the IPT grid and the QMC reference.
  - Cascade window |E| ≤ 20 meV, pinned = ridge within 3 meV of E_F, reset = ridge jump > 6 meV.
  - With |E| ≤ 60 meV the ridge locks onto the broad flat-band humps of the measured maps and finds no windows.

## Blind fits

| sample | best grid model | r | θ fit (°) | ε fit | w0/w1 fit | θ measured |
|---|---|---|---|---|---|---|
| Wong 2020 Fig 1c (low-res), device A | th1.08 w0.7 ε6 | 0.227 | 1.076 ± 0.034 | 5.7 ± 1.1 | 0.74 ± 0.10 | 1.06 |
| Wong 2020 Fig 1c (high-res, hole side only) | th1.00 w0.9 ε6 | 0.290 | 1.030 ± 0.045 | 5.5 ± 1.4 | 0.81 ± 0.14 | 1.06 |
| Oh 2021 Fig 1c, device A | th1.08 w0.7 ε8 | 0.376 | 1.079 ± 0.020 | 8.5 ± 1.3 | 0.71 ± 0.07 | 1.13 |
| Wong 2020 Fig 3a, device B (AB site) | th1.08 w0.7 ε10 | 0.432 | 1.075 ± 0.018 | 10.0 ± 0.5 | 0.70 ± 0.05 | 1.05 |
| Choi 2021 Fig 4a (AB site, WSe2) | th1.08 w0.7 ε10 | 0.416 | 1.065 ± 0.036 | 9.7 ± 1.2 | 0.71 ± 0.08 | 1.06 |
| Zhang 2026 Fig 1b (planar tunnelling) | th1.00 w0.7 ε4 | 0.166 | 1.022 ± 0.037 | 4.0 ± 0.5 | 0.73 ± 0.09 | 1.06 |
| Xiao 2026 Fig 4a (QTM, flat-band momentum) | th1.08 w0.7 ε10 | 0.660 | 1.048 ± 0.044 | 10.0 ± 0.7 | 0.70 ± 0.05 | – |
| *QMC reference (theory, as a test)* | th1.00 w0.9 ε6 | 0.767 | 1.025 ± 0.047 | 7.5 ± 2.2 | 0.85 ± 0.12 | – |

For calibration: pseudo-experiments reach r = 0.90–0.99, and the best and second-best grid models here differ by only
0.004–0.03 in r. These are **poor fits with weak model selection**. The nuisance fit sits at its bounds on most maps
(dE0 = ±3 meV, γ = −2 meV/ν, extra width 3 meV): the instrument model is spending its freedom on a theory mismatch.

## Task 1: where theory works and where it fails
Side by side (`outputs/real/*.png`, `outputs/figures/exp_vs_theory_overview.png`):
* **Works.** The direction of the cascade is right. Inside an integer interval the peak climbs toward E_F with
  increasing ν and resets downward at the integer. The global drift of the flat bands, above E_F at ν = −4 and below at
  ν = +4, is reproduced, and so are resets near ν ≈ 0 and ±1 (Oh: resets at −1.84, −0.13, +1.52; Xiao: −1.90, −0.04,
  +0.94).
* **Fails, shape.** IPT has a full-amplitude sawtooth in *every* integer interval, with excursions of 40–60 meV. The
  measured maps show two broad humps (Hubbard-like bands ~25–35 meV from E_F) and a pinned ridge that is clear only
  for 0 < |ν| ≲ 2.
* **Fails, not a simple energy scale.** Letting the IPT energy axis shrink (λ = 0.8 … 0.4; λ ~ ε_eff/ε) never improves a
  measured map (best λ = 1 for all seven). Only the QMC map prefers λ = 0.8.
* **Fails, pinning.** Where the measurement has clean pinned windows (Oh 2021: 0.50 and 0.64 ν wide), they are as wide
  as QMC's (0.60 ν mean) and wider than the typical IPT window (0.41 ν).

## Task 3: what drives the fit
1. **Which features.** The full-map correlation is driven by the particle-hole asymmetry of the flat-band humps (where
   the bright weight sits relative to E_F at each ν) and by the resets near ν = 0, ±1. This is what pins θ: the
   bandwidth and the ν-dependence of the hump energies. Pinned-window widths matter only where windows are resolved (Oh).
   The w0/w1 = 0.7 preference (6 of 7 maps) comes from the same asymmetry.
2. **θ is the robust output.** 1.03–1.08° on all STM/QTM maps.
   * Within 0.5–1.4σ of the measured 1.05–1.06° (Wong, Choi).
   * Oh (1.13° measured) fits 1.079 ± 0.020°, close to the grid edge (1.10°).
   * The planar-tunnelling map (Zhang 2026, r = 0.17) is not cascade-resolved and should not be trusted.
3. **Same device, Wong 2020 vs Oh 2021** (`outputs/solver/beyond_grid.json`):

   | fit | θ (score-weighted top-5) | ε | w0/w1 |
   |---|---|---|---|
   | Wong, \|E\| ≤ 60 meV | 1.076 | 6.0 | 0.74 |
   | Wong, \|E\| ≤ 37 meV (Oh's window) | 1.058 | 10.0 | 0.70 |
   | Oh, \|E\| ≤ 37 meV | 1.076 | 8.2 | 0.70 |

   * θ and w0/w1 are consistent between the two measurements.
   * ε moves by 4 when only the energy window changes. **ε is not constrained by these data under IPT**, so a
     Wong–Oh difference in ε is not evidence of anything.
   * The authors' own angles for the two papers differ (1.06° vs 1.13°). The blind fits put both at ≈ 1.06–1.08°.
4. **Solver bias (IPT vs QMC)** (`outputs/real/solver_bias.json`, `outputs/figures/solver_bias.png`), with identical
   feature definitions:
   * Mean pinned-window width: QMC 0.60 ν; IPT median 0.41 ν over the 86 cascades. Only 9 IPT cascades reach the QMC
     width, mostly at w0/w1 = 0.7 or ε = 9–10.
   * Pin onset after the integer: QMC 0.24 ν; IPT median 0.40 ν. IPT pins later, so its windows are narrower and its
     peaks leave E_F earlier relative to the window.
   * Width vs ε: the grid-median width rises from 0.27 ν (ε = 4) to 0.48 ν (ε = 8) and then saturates (0.45 at ε = 10).
     It is not monotonic for individual (θ, w0/w1): at θ = 1.08, w0/w1 = 0.7 it is 0.70 (ε = 8), 0.24 (ε = 10) and
     0.225 (ε = 12, new run).
   * Consequence: when a measurement has QMC-like windows (Oh), the IPT fit is drawn to the few IPT cascades with
     unusually wide windows (Oh → th1.08 w0.7 ε8, width 0.70). **The fitted ε and w0/w1 then reflect where IPT happens
     to compensate its own narrow windows, not the sample's screening.** Without stated QMC parameters this bias cannot
     be turned into a numerical ε correction; it is a reason not to quote ε from IPT fits.
   * The QMC map itself, fitted as if it were data, lands on th1.00 w0.9 ε6–8 with r = 0.77. Even the accurate solver's
     cascade is only moderately matched by IPT at any grid point.

## Stretch goal: beyond the grid
We costed and ran one new IPT cascade where the fits pile up: θ = 1.08°, w0/w1 = 0.7, **ε = 12**. Setup:
* tbg-ipt with the grid's settings (lmf, T = 11.6 K, ν = 0…4 step 0.1, parameters from `cascade_hunters.params`).
* 40/41 points converged; ν = 4.0 did not, as in other grid cascades.
* Pre-check: one recomputed grid point (θ 1.08, w0.7, ε 10, ν = 1.5) reproduces the published spectrum with
  correlation 0.99991.

| map | ε = 8 | ε = 10 | **ε = 12 (new)** |
|---|---|---|---|
| Oh 2021 Fig 1c | **0.376** | 0.344 | 0.274 |
| Wong 2020 Fig 3a | 0.373 | 0.432 | **0.448** |
| Choi 2021 Fig 4a | 0.381 | **0.416** | 0.416 |
| Xiao 2026 Fig 4a | 0.620 | 0.660 | **0.671** |

Weaker interactions help two maps marginally (Δr ≤ 0.016), are neutral for one and hurt Oh. **Going past the ε edge does
not bring IPT close to experiment.** The missing ingredient is the cascade shape, and a symmetric-phase IPT parameter
does not fix it. Candidates suggested by the reference data: the QMC-like broader pinning (solver), ordered phases
(QMC cascade_plot_5) and heterostrain (QMC cascade_plot_3; Wong device B and Oh report 0.2–0.4 %).

## Caveats
* Model error dominates; bootstrap σ is a lower bound on the real uncertainty.
* Published gate calibrations are read off figure ticks; our fitted lever-arm scales (0.91–1.07) are within that accuracy.
* Hu 2025 (optical), Yu 2022 and the Zhang/Xiao μ(ν) panels are compressibility-type data, not dI/dV maps, and were not
  fitted.
