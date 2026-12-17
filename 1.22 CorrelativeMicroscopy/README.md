# MicroScope AI Copilot

**Find it · Measure it · Explain the evidence · Validate the geometry · Decide what to measure next**

An AI copilot for correlative SE / BSD / EDS / AFM microscopy, built for the *Find It, Measure It — AI-Guided
Correlative Microscopy* challenge (Quantum Design FusionScope data). One analysis engine runs on all three provided
materials (Cu–Zn brass, PS/LDPE polymer, Nb₃Sn wire). The same engine powers three demonstrations:

| Demo | Question | How it is answered |
|---|---|---|
| **1 · BSD vs AFM** | How does four-quadrant BSD respond to surface relief, and how well do BSD-derived estimates agree with AFM? | The effective detector azimuths are measured against AFM gradients. Slopes come from a physics-prior model (stored detector azimuths plus 2 learned gains) with spatial block cross-validation. Heights are integrated with Frankot–Chellappa and compared with AFM and the vendor shape-from-shading. Every metric is held-out. |
| **2 · Find a feature** | What is this feature, and why do we think so? | Unsupervised detection is followed by measurements in µm. An evidence engine combines channel-wise contrast z-scores into log-odds for *material differs* (C) and *topography differs* (T). Missing or sub-resolution channels contribute zero. Explanations are generated **from** the numbers, and channels can be excluded live to challenge the conclusion. |
| **3 · What next?** | Which region, which measurement, and why? | Expected information gain (binary-symmetric-channel model, d′ from measured noise and effect sizes) feeds a documented priority heuristic. Each candidate gets alternatives, support/contradict criteria, costs from metadata, and a retrospective validation on AFM already in the dataset. |

> The software **recommends** measurements to the operator. It does not control the microscope. Priority scores are
> ranking heuristics, not probabilities. No ground-truth labels exist for any dataset, so no supervised accuracy is claimed.

---

## Quick start

```bash
pip install -r requirements.txt
# dataset: extract the four FusionScope archives into data/raw/ (see "Data" below)
python run.py --all            # inventory + all three materials + cross-material evaluation + HTML reports (~5 min)
streamlit run dashboard/app.py # interactive dashboard
python run.py --validate       # registration audit + information-gain calibration (~10 min)
python -m pytest -q tests      # 39 tests: scientific core, registration audit, calibration, integration
python scripts/verify_claims.py # checks every number in README/guides against outputs/
```

Other commands: `python run.py --material brass` (a single material), `--fast` (skips scale refinement and segmentation
stability; for testing only), `--figures-only`, `--report`, `--inventory`, `--validate`.

**For judges:** start with [`JUDGING_GUIDE.md`](JUDGING_GUIDE.md); the evidence status of every result is in
[`VALIDATION_AND_LIMITATIONS.md`](VALIDATION_AND_LIMITATIONS.md).

Outputs are written to `outputs/<material>/`:

| File | Content |
|---|---|
| `features.csv` / `features.json` | One row per feature. Geometry is in µm (area, perimeter, equivalent diameter, axes, aspect ratio, circularity, solidity). Also per-channel contrast vs a surrounding annulus, AFM Δh ± total uncertainty, local Sq, EDS stats and resolution status, detection reproducibility, and the full interpretation with its evidence ledger. |
| `recommendations.csv` / `.json` | Ranked candidates with score breakdown, action, EIG, alternatives and decision text. |
| `demo1_bsd_vs_afm_<field>.json` | Detector azimuths, slope models (per fold and pooled), height validation, vendor SfS comparison, agreement map statistics, registration sensitivity. |
| `registration.json` | Transform matrices (reference-world → moving-world), offsets, σ, NCC/z, NMI before/after, and comparisons with provider transforms. |
| `uncertainty.json` | Measurement / registration / segmentation / classification / model uncertainty. |
| `retrospective_validation.json` | Predicted vs realised information gain when existing AFM is hidden and then revealed. |
| `processing_parameters.json`, `software_versions.json` | Every parameter, weight and assumption, plus package versions. |
| `arrays.npz`, `figures/*.png`, `report.html` | Registered layers, label maps, Demo 1 maps, figures, self-contained HTML report. |

Also produced: `outputs/inventory/dataset_inventory.{csv,json}`, `dataset_analysis_report.md`,
`outputs/cross_material/*`, and `outputs/final_technical_report.html`.

---

## Data

Downloaded from the challenge Dropbox on 2026-12-16 (887 MB). Archives are preserved unmodified in `data/archives/`.
Open-format exports are extracted to `data/raw/`; the proprietary `.fsexp` containers are not extracted. All arrays load
read-only, so no step can modify source data. See **`dataset_analysis_report.md`** for the full inventory (323 files,
channel tables, metadata, units, geometry, missing/problematic data).

Key data findings (from our own checks, not assumed from the documentation):

1. **Brass AFM↔SEM:** stage coordinates alone fail (NCC ≈ 0). The provider's single-landmark transform disagrees with our
   image registration by **≈2.2 µm**. Our solution: offset (−10.57, +6.16) µm, NCC 0.73, σ ≈ 0.2 µm, cross-checked with SE
   as an independent reference (agreement 0.3 µm). Two references independently support a **1.6 % AFM/SEM lateral scale
   mismatch**.
2. **Brass EDS↔SEM:** registered via EDS *total counts* (composition-independent) plus an inclusion-centroid landmark. The
   stage offset is **≈4.4 µm**, so the provider's EDS-on-SEM grid product (stage coordinates only) is misaligned by that much.
3. **BSD detector geometry:** the effective quadrant azimuths measured against AFM gradients match the **stored instrument
   pipeline azimuths** (NE 225°, NW 45°, SE 315°, SW 135°), not the compass names. The truly opposite pairs are NE↔NW and
   SE↔SW. This holds for brass and polymer.
4. **Brass EDS:** the energy axis was checked against 6 X-ray lines by local Gaussian fits. Five lines were usable
   (Zn Lα is flagged and excluded because its fit is pulled by the neighbouring, stronger Cu Lα). The linear correction
   is gain 1.0003, offset +4.0 eV, residual 6.2 eV (less than one 10 eV bin). The detector resolution was fitted at
   124 eV FWHM at Mn Kα. Two phases separate cleanly in our own Cu/Zn peak fits (ΔBIC ≈ −7250 in favour of two
   components).
   They are **invisible in BSD/SE**, as expected from Z(Cu) = 29 vs Z(Zn) = 30.
5. **Wire:** the "60 µm" AFM file matches the SE only at **≈20 µm** field of view (NCC 0.09 at the stated scale; after
   scale correction it matches the 20 µm AFM scan with NCC 0.94), so it is excluded from measurements. EDS-60 registers to SE-60 (≈1.6 µm stage offset).
6. **Polymer:** EDS is Si-substrate dominated, and PS/LDPE are both C/H, so EDS **cannot** discriminate the domains. The
   FIRE mechanical maps are uncalibrated (relative only).
7. Unusable files: brass `composition_raw.tif` and `height_shape_from_shading_raw.tif` contain no finite values. Polymer
   EDS maps for Ne, Sc, Rh and Xe are implausible and are excluded.

---

## Headline results (real data, out-of-fold where applicable)

Numbers below are copied from `outputs/` after the final run; the HTML reports regenerate them automatically.

**Demo 1 — BSD vs AFM** (geometry-prior model: detector azimuths from stored metadata, 2 learned gains; spatial block CV)

| | Brass | Polymer fine | Polymer broad |
|---|---|---|---|
| Slope r (∂z/∂x, ∂z/∂y), held-out blocks | 0.28, 0.30 (matrix) | 0.47, 0.40 | 0.53, 0.43 |
| Slope r on the held-out inclusion (model calibrated on matrix only) | **0.79, 0.82** | — | — |
| Height r, BSD-derived vs AFM, all pixels (RMSE) | **0.85** (24 nm) | 0.46 (10 nm) | 0.76 (31 nm) |
| Local-relief r (λ < 3 µm), matrix | 0.60 | 0.56 | 0.74 |
| Vendor SfS height r · AFM/SfS scale | 0.62 · 0.52 | 0.57 · 0.80 | 0.81 · 0.39 |
| Pixels with local agreement r ≥ 0.6 | 13 % | 18 % | 18 % |

Reading the brass numbers:
- BSD geometry is reliable for the dominant relief: the inclusion is predicted out-of-distribution. It is not reliable
  for nanometre-scale matrix scratches. Shifting the AFM by ±σ_reg (0.2 µm) changes matrix slope r substantially, so
  registration, not BSD noise, limits the matrix comparison.
- The vendor shape-from-shading correlates with AFM but over-states relief: by about 1.9× on brass and 1.25–2.6× on the
  polymer.
- BSD-derived heights are relative only.

**Demo 2 — the brass inclusion BR-D-022 (4.5 µm equivalent diameter):**
- AFM: recessed **−132 ± 8 nm** (registration error included).
- BSD: strongly darker, with marked quadrant asymmetry.
- EDS: total counts 15 % lower (z = −7.6) and Cu:Zn ratio unchanged. The ROI spectrum vs surround shows no line in
  significant excess; the only sub-threshold indication is O (z = 4.0).
- Engine verdict: **mixed (material + topography)**. Topography is unambiguous. The material evidence is moderate and
  partly topography-sensitive (BSD composition and total counts), so it is flagged as a hypothesis.
- Recommended next step: a high-dwell EDS point spectrum on the inclusion (EIG 0.29 bits), which would test the weak O
  indication (oxide or residue vs a void with a brass floor).

**Demo 3:** ranked candidates for every material (147 brass, 287 polymer, 587 wire features). In the retrospective
validation, existing AFM is hidden, an AFM scan's information gain is predicted, and the AFM is then revealed. Spearman
between predicted and realised gain:

| Field | Spearman (predicted vs realised gain) |
|---|---|
| Wire 20 µm field | **0.91** |
| Polymer fine | 0.50 |
| Brass | 0.15 (weak) |
| Polymer broad | −0.15 (only 5 features) |

BSD-predicted Δh had the same sign as AFM for every feature with significant relief in brass and polymer. Weak results
are reported as they are.

---

## Architecture

```
src/
  ingestion/       metadata.py (3 sidecar schemas → FrameGeometry), loaders.py (read-only typed channels), inventory.py
  registration/    core.py (masked NCC, bootstrap σ, NMI, resampling), plans.py (per-material pairs), workspace.py (reference-grid stacks)
  detection/       segmentation.py (robust-z hysteresis, GMM, Isolation Forest, Poisson hot spots, stability), discover.py (configs)
  multimodal/      bsd.py (Demo 1 engine), afm.py (ISO 25178-style metrology), eds.py (calibration, peak fits, ROI screen), interpretation.py
  measurements/    morphometry.py (µm geometry, annulus contrast with independent-pixel n_eff, AFM Δh with registration propagation)
  uncertainty/     summary.py (five uncertainty categories)
  recommendations/ engine.py (EIG, actions, priority, decision text)
  reporting/       figures.py, report.py (HTML), cross_material.py
  pipeline.py      one engine: load → register → stack → detect → Demo 1 → measure → interpret → recommend → outputs
dashboard/         app.py + views/ (Overview, Explorer, Demo 1–3, Cross-material, Reports)
tests/             synthetic ground-truth unit tests + real-data integration tests
notebooks/         demo_scenario.ipynb (Scenes 1–6 from saved outputs)
run.py             CLI
```

**Interpretable by design:** classical, deterministic algorithms with fixed seeds (NCC, GMM, Isolation Forest, linear
models, FFT integration). No deep learning is used, because nothing in these datasets required it and there are no labels
to train or validate it on.

### Scientific safeguards (implemented, not just stated)

- Dimensionless BSD contrasts are never reported as heights. Heights labelled "BSD-derived" come from AFM-calibrated slopes
  on held-out blocks and are relative only.
- Missing, out-of-field or sub-resolution channels contribute **zero** evidence. Ratio channels (Cu:Zn) count only as
  positive evidence, because an unchanged ratio does not show that the material is unchanged.
- EDS significance uses independent native pixels and the X-ray range (Kanaya–Okayama, ≈0.95 µm for brass at 15 kV).
  Oversampling cannot inflate z.
- Conflicts are labelled "possibly registration-limited" when registration σ exceeds half the feature radius.
- Registration failures (polymer EDS, polymer SE 7.5↔15 kV, wire overview) are reported, not forced.
- AFM phase and FIRE are treated as mechanical/interaction contrast, never as chemistry.
- Retrospective validation is labelled as using existing data.

### What generalises

Ingestion, the registration engine, blob/GMM/Poisson detection, the Demo 1 geometry-prior model (azimuths are read from
each dataset's own metadata), the evidence framework and the recommendation engine are all shared. Material-specific
items are the contrast channel, thresholds, channel→latent weights, the relevance prior and the EDS line groups. They are
listed in `processing_parameters.json` and in `outputs/cross_material/generalisation.csv`, and were chosen from each
material's physics and metadata rather than tuned against another material.

## Limitations

- There is no ground truth for segmentation or phase identity. Detection reproducibility is measured under parameter
  perturbation instead.
- Brass: the registered AFM covers 72 % of the SE frame, and EDS sampling (0.45 µm) limits sub-micron features.
- Polymer: domain identity (PS vs LDPE) is a hypothesis; FIRE is uncalibrated and EDS is non-discriminating.
- Wire: there is no BSD, so Demo 1 does not apply. The overview and fine field are separate experiments and are never
  linked. The overview "Si" signal follows the filament core, and its origin is unresolved without a spectral cube of that
  field. No Ta L-lines were detected in the supplement spectra.
- Registration audit (`outputs/validation/registration_audit.md`): 6 pairs ACCEPTED, 8 ACCEPTED_WITH_LIMITATIONS,
  3 REJECTED after recovery attempts (polymer EDS, polymer SE 15↔7.5 kV, wire overview EDS). The polymer "same-frame"
  SE↔BSD pairs show a 0.3 µm representation-dependent apparent offset, so polymer SE contrasts carry that positional
  caveat. Demo 1 polymer results use only BSD and AFM.
- The heuristic EIG in `recommendations.json` is a ranking heuristic. A separate Gaussian information-gain model was
  validated retrospectively with spatial cross-validation (`outputs/validation/eig_calibration.md`). Its ranking skill
  is modest (Spearman 0.23–0.30), and calibration passes the pre-set criteria only for the polymer fine field.
- The EIG model assumes binary latent variables and a symmetric measurement channel. Planned acquisition times are stated
  assumptions in `processing_parameters.json`, and SEM dwell costs are unknown, so they are not used.
