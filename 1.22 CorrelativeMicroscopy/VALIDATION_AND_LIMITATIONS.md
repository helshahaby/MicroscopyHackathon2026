# Validation and limitations — MicroScope AI Copilot

This document sorts every result into one of four evidence classes. Each number is traceable: run
`python scripts/verify_claims.py`, which re-reads it from `outputs/` (85/85 claims verified, report in
`outputs/validation/claims_traceability.md`).

| Class | Meaning |
|---|---|
| **M — Measured** | Computed directly from instrument data with a stated uncertainty, or validated on held-out data. |
| **H — Heuristic** | A documented scoring rule that ranks or combines evidence. It is not a probability and not calibrated unless stated. |
| **P — Hypothesis** | A scientific interpretation consistent with the evidence but requiring a further experiment. |
| **U — Unverifiable** | Cannot be validated because ground truth or the required measurement does not exist in the dataset. |

---

## 1. Measured results (M)

### Registration (validated)
Source: `outputs/*/registration.json`, `outputs/validation/registration_audit.md`.

| Result | Value | How it was validated |
|---|---|---|
| Brass AFM → SEM offset | (−10.57, +6.16) µm, σ ≈ 0.20 µm, NCC 0.73 | Audit **ACCEPTED**. Confirmed by an independent SIFT feature match (scale 1.003 relative to the adopted 1.016), stable within 0.07 µm under preprocessing and initialisation changes. An SE-based solution agrees within 0.32 µm. |
| Brass provider landmark transform vs ours | differs by 2.24 µm | Comparison computed in `registration.json`. The provider transform was never used. |
| Brass AFM/SEM lateral scale | 1.016 | Two independent references agree (BSD SfS 1.0172, SE 1.0148). |
| Brass EDS → SEM | stage error ≈ 4.36 µm | Audit **ACCEPTED_WITH_LIMITATIONS**: two references plus an inclusion-centroid landmark; usable for feature-level statistics. |
| Wire EDS-60 → SE-60 | offset ≈ 1.6 µm, NCC 0.56 | Audit **ACCEPTED**. |
| Wire "60 µm" AFM | true FOV ≈ 20.2 µm | NCC 0.09 at the stated scale. After scale correction it matches the 20 µm AFM with NCC 0.94. |
| Audit totals (17 pairs) | 6 ACCEPTED · 8 ACCEPTED_WITH_LIMITATIONS · 3 REJECTED | Every rejection followed 4+ recovery attempts (see §4). |

The audit's own accuracy was checked on synthetic images with known transforms (`tests/test_registration_audit.py`, 7 tests):
- sub-pixel translation recovery
- scale and rotation recovery by SIFT
- correct acceptance of clean and nonlinearly-inverted multimodal pairs
- correct rejection of unrelated images

### Instrument calibration and noise
- **EDS energy axis (brass):** 5 usable lines; correction gain 1.0003, offset +4.0 eV, residual 6.2 eV (< 1 bin). Detector FWHM 124 eV at Mn Kα.
- **AFM repeatability (brass):** single-pass height noise 6.6 nm, from trace vs retrace with the fast-axis lag removed.

### Demo 1 — BSD vs AFM
Out-of-fold metrics: spatial block cross-validation, model trained on one block set and tested on the complementary set.

| | Brass | Polymer fine | Polymer broad |
|---|---|---|---|
| BSD-derived vs AFM height r (all pixels) | 0.85 (RMSE 24 nm) | 0.46 | 0.76 |
| Slope r ∂z/∂x / ∂z/∂y, matrix | 0.28 / 0.30 | 0.47 / — | — |
| Slope r on the **held-out inclusion** (calibrated on matrix only) | 0.79 / 0.82 | — | — |
| Matrix local relief r (λ < 3 µm) | 0.60 | — | — |
| Vendor SfS vs AFM: r · OLS slope AFM/SfS | 0.62 · 0.52 | — · 0.80 | — · 0.39 |

The effective detector azimuths, measured against AFM, match the stored pipeline azimuths, not the quadrant names (`demo1_bsd_vs_afm_main.json → azimuths`).

### Demo 2 — the brass inclusion BR-D-022
- Equivalent diameter 4.5 µm.
- AFM Δh = −132 ± 8 nm, with registration error included.
- EDS total counts 6248 vs 7372 per pixel (z = −7.6). Cu:Zn ratio unchanged.
- ROI spectrum (75 EDS pixels inside vs 87 in the surround): **no line in significant excess (z ≥ 5)**. Sub-threshold O Kα z = 4.0 and Si Kα z = 2.9.

### Two EDS phases (brass)
- A 2-component GMM on our own Cu/Zn peak fits beats 1 component by ΔBIC ≈ −7250.
- The phase difference is measured as *line-intensity fractions*, not concentrations.

---

## 2. Heuristic scores (H)

| Quantity | Status | Evidence about its quality |
|---|---|---|
| **Priority score** (`recommendations.json`) | Weighted sum of normalised components. Weights are documented in `processing_parameters.json`. | Ranking heuristic only. Its components are separated in `outputs/validation/recommendation_quantities.csv`: predicted gain, detection confidence, interpretation entropy, AFM Δh uncertainty, registration σ and status, expected cost. |
| **Heuristic EIG** (binary C/T model in `engine.py`) | Heuristic | Retrospective check with AFM hidden then revealed: Spearman 0.91 (wire), 0.50 (polymer fine), 0.15 (brass). On the stricter realised-Δh metric of §2b it gives 0.19 (brass) and −0.22 (wire). **Not calibrated.** |
| **Hypothesis weights / "interpretation confidence"** | Clipped log-odds of channel z-scores | Not probabilities. Missing or sub-resolution channels contribute 0. |
| **Detection confidence** | Fraction of perturbed segmentations reproducing a feature (IoU > 0.5) | A reproducibility measure, not accuracy. |

### 2b. Information-gain framework — what *is* and *is not* calibrated
Source: `outputs/validation/eig_calibration.md`, `src/recommendations/calibration.py`.

**Definitions.**
- Target T = AFM height difference Δh of a feature.
- Predicted gain G = ½·log₂(1 + σ²_pred/σ²_meas), from a heteroscedastic model that uses only non-AFM channels.
- Realised gain is computed from the actual error after AFM is revealed.

**Leakage controls.**
- Features are detected without AFM.
- Spatial strip cross-validation with a 1 µm buffer.
- σ_meas and every model parameter come from training folds only.
- A *strict* variant excludes the AFM-calibrated BSD-height channel.

**Pre-set pass criteria** (fixed in code before results were inspected):
- 68 % coverage within ±0.15
- 95 % coverage within ±0.10
- MACE ≤ 0.25 bits
- n ≥ 30 held-out predictions from ≥ 3 folds

| Field (predictors) | n | Spearman (ranking) | MACE | Coverage 68/95 % | Verdict |
|---|---|---|---|---|---|
| Brass (full) | 97 | 0.24 | 0.29 | 0.84 / 0.98 | ranking > 0, **miscalibrated** (conservative) |
| Brass (strict) | 97 | 0.28 | 1.03 | 0.90 / 0.96 | **no predictive skill** (R² −0.09) |
| Polymer fine (strict) | 79 | 0.30 | 0.15 | 0.81 / 0.97 | **calibrated within the pre-set tolerance** (R² 0.56) |
| Wire 20 µm (strict) | 40 | 0.23 (95 % CI includes 0) | 0.20 | 0.85 / 0.95 | miscalibrated (68 % over-coverage) |
| Polymer broad | 5 | — | — | — | **not statistically supported** |
| Brass composition (EDS hidden) | 12 usable | — | — | — | **not statistically supported** |

Pooled (strict, 3 materials, n = 216): Spearman 0.17.

**Conclusions.**
- Ranking skill is real but modest.
- Calibration is demonstrated for one field only.
- For brass, the BSD-height channel carries all the predictive power, and that channel is AFM-calibrated (its scale cancels in cross-fitting, but the κx/κy ratio used all AFM data).
- The priority score therefore keeps its heuristic label.

**Prospective validation (not yet performed).**
1. Take the top-N recommendations and their best alternative action.
2. Run both measurements in randomised order, recording live time.
3. Compute the realised variance or entropy reduction of the stated target.
4. Compare realised gain per minute between recommended and alternative actions.
5. Test calibration of the predicted gain on these *new* data only.

---

## 3. Hypotheses requiring further experiments (P)

### P1 — Brass inclusion BR-D-022: recess with oxide or residue, or a void with a brass floor?
The engine's verdict is **"mixed (material + topography)"**:
- Topography is unambiguous (−132 ± 8 nm).
- The material evidence is moderate: BSD composition, total counts and the sub-threshold O excess. Two of those three channels are also topography-sensitive.

The dataset's only point spectrum (25 s live) lies ≈4.6 µm from the inclusion centroid, outside the detected inclusion. This assumes it shares the EDS map's stage frame. It is therefore a *matrix* spectrum, and **the inclusion has never been point-measured.**

> #### PROPOSED FOLLOW-UP EXPERIMENT — not performed; no results exist
> **Question.** Is the weak O Kα excess (z = 4.0) inside BR-D-022 real chemistry (oxide or polishing residue) or an
> artefact of geometry and counting statistics?
>
> **Measurement.** High-dwell EDS point spectra, 15 kV (same as the map):
> - ≥ 3 points inside the inclusion, at least 1 µm from its rim. The 0.95 µm X-ray range is smaller than the 4.5 µm
>   equivalent diameter, so the excitation volume stays inside the feature.
> - ≥ 3 points on the surrounding matrix within ~3 µm, including one at similar local tilt as a topography control.
> - Optional: 5 kV spectra for higher surface sensitivity to a thin oxide film.
>
> **Planned counting time (estimate from existing data, not a result).**
> - In the map ROI, the O excess was 827 counts per 10⁶ with σ ≈ 208 per 10⁶ (from 4.7 × 10⁵ inside and 6.4 × 10⁵
>   surround counts).
> - Poisson scaling: ≈ 9 × 10⁵ counts per spectrum would reach z ≥ 5 if the effect is real at that size. That is
>   ≈ 60 s live time at the 15,100 cps output rate recorded in the point-spectrum metadata.
> - Use **120–300 s per point**, which also allows a 2× smaller true effect to be detected.
>
> **Pre-registered decision rule.**
> - *Supports* "oxide / residue in the recess": O Kα excess inside vs matrix at z ≥ 5, consistent across inside points.
>   Co-excess of Si Kα (z ≥ 3) would point to colloidal-silica polishing residue; O without Si to an oxide.
> - *Contradicts* it: O inside indistinguishable from matrix (|z| < 2) with the tilt-matched control showing no
>   geometry effect. The contrast would then be attributed to the recess (a void with a brass floor, lower X-ray yield
>   from shadowing).
> - *Inconclusive*: the tilt-matched matrix point shows a comparable O change, meaning low-energy absorption geometry
>   dominates. Next step would then be AFM-guided tilt correction or lower-kV spectra.
>
> **Expected value:** the engine predicts 0.29 bits of information about C for this action, a heuristic EIG (§2).

### P2 — Polymer domain identity
- The round domains are dark in BSD composition, softer and less adhesive in FIRE (relative), and differ in AFM height.
- "LDPE domains in a PS matrix" is a **hypothesis**:
  - FIRE is uncalibrated (deflection sensitivity calibrated = false);
  - EDS cannot discriminate PS from LDPE (§4).
- A confirming experiment would need calibrated nanomechanics, or a chemically specific technique such as Raman/IR
  micro-spectroscopy. Neither is available in this dataset.

### P3 — Wire overview "Si" signal follows the filament core
- The 1.74 keV peak in the supplement spectra sits at the Si Kα energy, not Ta Mα (1.71 keV).
- Fitting Ta Lα/Lβ (8.15 / 9.34 keV) gives *negative* amplitudes in all three supplement spectra, so Ta is not detected.
- The core-shaped spatial pattern in the 700 µm overview map is unexplained. Candidates:
  - (a) genuine Si, e.g. polishing residue trapped in the multifilament region;
  - (b) a detector artefact (Si internal fluorescence) whose instrument-normalised map follows the high-count region;
  - (c) bremsstrahlung structure in a weak, normalised map.
- **It cannot be resolved from the exports**, because the overview has no spectral cube and its SE↔EDS image
  registration was REJECTED by the audit.
- Resolving experiment: acquire a spectrum image over a core/stabiliser boundary and compare the Si Kα net intensity,
  after background fitting, between the core and the Cu stabiliser at matched total counts.

---

## 4. Cannot be validated (U) — and why

| Item | Reason |
|---|---|
| Segmentation / feature-detection accuracy | No ground-truth labels exist for any dataset. Reproducibility under perturbation is reported instead. |
| Phase / material identities (α/β brass, PS/LDPE, Nb₃Sn vs Nb) | No standards, no crystallography, no chemically specific technique. Names are descriptive. |
| Absolute EDS concentrations | No standards, k-factors or ZAF corrections. Only line-intensity fractions are reported. |
| Absolute BSD-derived heights | Integration constant and tilt are unobservable from slopes. Heights are relative and AFM-calibrated. |
| **Polymer EDS** | The sum spectrum is dominated by Si Kα from the substrate. PS and LDPE are both C/H, so no element discriminates them. The Ne, Sc, Rh and Xe maps are physically implausible and excluded. EDS↔SE registration was **REJECTED** after 4 recovery routes (alternative preprocessing, alternative references incl. AFM, structured-ROI restriction, NMI search). Polymer EDS is used only as a non-informative channel and never counts as contradicting evidence. *Recovery requires a new acquisition*: SE and EDS in one session with shared fiducials. |
| Polymer SE 15 kV ↔ 7.5 kV | **REJECTED**: beam-energy-dependent SE contrast shares too little structure. Not used. |
| Polymer SE ↔ BSD ("same frame") | 0.31 µm representation-dependent apparent offset with inconsistent landmarks. **ACCEPTED_WITH_LIMITATIONS**; polymer SE contrasts carry this caveat. |
| Wire overview SE ↔ EDS | **REJECTED** at 0.7 µm sampling. Region-level statistics only. |
| Superconducting performance | No transport or Jc data are included in the dataset. |
| Prospective value of recommendations | Requires new measurements (protocol in §2b). |
