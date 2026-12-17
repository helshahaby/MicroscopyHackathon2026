# Dataset analysis report — MicroScope AI Copilot (Phase 1)

> Later validation: every registration discussed below was re-audited with independent methods
> (`outputs/validation/registration_audit.md`). Final values are in `outputs/*/registration.json` and are checked by
> `scripts/verify_claims.py`. Peak energies quoted in §2 come from the Phase-1 quick inspection; the calibrated values are
> in `outputs/brass/uncertainty.json`.

Generated from direct inspection of the extracted package (`data/raw/`) on 2026-12-16.
Machine-readable inventory: `outputs/inventory/dataset_inventory.csv` / `.json` (323 files, 650 MB extracted,
produced by `src/ingestion/inventory.py`). Original zip archives are preserved unmodified in `data/archives/`.
Proprietary `.fsexp` containers were **not** extracted (they remain inside the archives); the open TIFF/NPY/JSON
exports are used throughout, as the provider documentation states they are sufficient.

## 1. Package structure

| Archive | Extracted root | Material |
|---|---|---|
| FusionScope_Hackathon_Brass_Dataset_20261202.zip | `FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass` | Duplex Cu–Zn brass |
| FusionScope_Hackathon_Polymer_Dataset_20261202.zip | `FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer` | PS/LDPE on Si |
| FusionScope_Hackathon_Superconducting_Wire_Dataset_20261202_shortpaths.zip | `Wire_Dataset/data/Superconducting_Wire` | Nb3Sn wire |
| Wire_EDS_Supplement_20261215.zip | `Wire_EDS_Supplement_20261215/` | Nb3Sn wire, supplemental EDS cubes |

Sidecar JSON schemas differ per material (handled by `src/ingestion/metadata.py`):
brass `frame_info`/`frame_attributes.FRAME_INFO`, polymer `source_frame_info`, wire `scan_width_um + region_origin_*`,
supplement `frame`. Geometry convention (stated in sidecars): xStart/yStart → first column/row, xEnd/yEnd → last
column/row; display origin upper-left; rotation ≈ 0° everywhere (|rot| < 1e-4°).

## 2. Brass (Dataset A)

Single SE/BSD frame and an AFM frame from experiment "Hackathon SEM/BSD/AFM"; EDS from separate experiment "Hackathon EDS".

| Channel | File(s) | Shape | Units | Pixel (µm) | FOV (µm) | Notes |
|---|---|---|---|---|---|---|
| SE | `sem_secondary_electron.tif` | 1000² f32 | instrument a.u. | 0.0279 | 27.87² | 15 kV, WD 15.9 mm, 32 px avg |
| BSD quadrants NE/NW/SE/SW | `bsd_*.tif` | 1000² f32 | a.u. | 0.0279 | 27.87² | first 3 rows NaN (2246 px) |
| BSD composition (processed) | `composition_processed.tif` | 1000² | a.u. | 0.0279 | 27.87² | vendor sum-type reconstruction |
| BSD SfS height (processed) | `height_shape_from_shading_processed.tif` | 1000² | µm (vendor) | 0.0279 | 27.87² | range 0–0.617 µm |
| BSD composition / SfS **raw** | `composition_raw.tif`, `height_shape_from_shading_raw.tif` | 1000² | — | — | — | **100 % NaN — unusable** |
| AFM height trace/retrace, acquired & processed | `afm_height_*.tif` | 500² | µm | 0.0481 × 0.0483 | 24.01 × 24.08 | tapping, 0.5 Hz lines; processed = 1st-order detrend |
| AFM resampled to SEM grid | `*_feature_aligned_to_sem.npy/tif` | 1000² | µm | — | — | provider landmark transform; NaN outside |
| BSD height on AFM grid | `bsd_height_on_afm_coordinate_grid.npy` | 500² | µm | — | — | stage-coordinate only (provider: not validated) |
| EDS Cu, Zn maps | `eds_{Cu,Zn}_element_map.tif` | 90² | labelled "%", values ~1e-5 | 0.449 | 40² | values are **not** plausible wt%; treated as relative signal |
| EDS maps on SEM grid | `eds_*_map_on_sem_grid.npy` | 1000² | — | — | — | bilinear, stage coordinates |
| EDS spectrum image | `eds_spectral_cube_counts.npy` | 90×90×2048 f64 | counts | 0.449 | 40² | 7,383 counts/px mean; 4050 s real time |
| EDS energy axis | `eds_spectral_energy_eV.npy` | 2048 | eV | 9.998 eV/bin | 0–20.5 keV | **verified**: Cu Lα 930, Zn Lα 1010, Cu Kα 8038, Zn Kα 8628 eV (≤ 1 bin from tabulated) |
| EDS point spectrum | `eds_point_spectrum_*.npy` | 4096 | counts | 5.0 eV/bin | 0.39 µm spot | at (524.87, −266.60) µm, 25 s live |
| Optional SE survey | `optional_survey/.../sem_secondary_electron_survey.tif` | 1000² | a.u. | 0.0300 | 30² | different location/scale |

**Detector configuration (decoded from the stored instrument pipeline):** BSD composition uses all 4 quadrants;
shape-from-shading uses NE azimuth 225°, NW 45°, SE 315°, SW 135°, detector inner/outer radius 3 / 9.35,
height offset 2.8, signal offset 0.048, geometric correction on, slope gain 1. The azimuth sign convention is not
documented, so quadrant-difference orientation is determined **empirically against AFM gradients** (Demo 1) rather than assumed.

**Registration status (provider metadata + our check):**
* SE ↔ BSD: same frame, same scan coordinates → direct pixel correspondence (registered by construction).
* AFM ↔ SE/BSD: stage coordinates alone give NCC ≈ −0.01 (provider's own assessment) — **stage coordinates are not
  sufficient**. Provider then used a manual single-landmark similarity transform (scale from pixel sizes, AFM px (280,70) →
  SEM px (360,270)). This must be independently re-estimated; we do so in Module 1 and report the discrepancy.
* EDS ↔ SE: saved stage coordinates only (EDS 40 µm field contains the 27.9 µm SE field). The inclusion is visible
  in Cu/Zn maps, permitting an independent check.

Distinctive content: an elongated dark inclusion with a bright rim (all channels), polishing scratches, small pits, and
two Cu–Zn phases visible as broad bands in the EDS maps (not obvious in SE).

## 3. PS/LDPE polymer (Dataset B)

Two fields; all `regionIsCorrelated` flags are false.

**Fine area (main field)** — SE (7.5 kV and 15 kV), BSD NE/NW/SE/SW + composition + SfS height: 1000², 0.040 µm px, 40×40 µm
(4824 NaN px in BSD). AFM topography trace/retrace (raw & processed) and FIRE topography/stiffness/adhesion/error
(trace & retrace): 500², 0.0441 µm px, 21.99 × 22.01 µm, nominally nested inside the 40 µm field by stage coordinates.
EDS: 90×90×2048 cube over 40 µm plus 12 element maps (N, Ne, Mg, Al, Si, Sc, Fe, Co, Ni, Zn, Rh, Xe).

**Broad area** — SE, BSD quadrants, composition, height: 1000², 0.0341 µm px, 34.06 µm; AFM topography and FIRE
stiffness/adhesion: 500², 22 µm. No EDS.

Findings:
* EDS sum spectrum is dominated by **Si Kα (1730 eV, substrate)**; no usable C/O contrast. PS and LDPE are both C/H, so
  EDS cannot chemically discriminate them. Ne, Sc, Rh, Xe maps are physically implausible for this sample and are
  treated as fit artefacts. EDS is therefore used only as a negative/consistency channel.
* FIRE stiffness/adhesion are explicitly **uncalibrated** (deflection sensitivity calibrated = false) → relative only.
* "Contact-mode maps" in the brief correspond to the FIRE channels (`fire_topography`, `fire_error`, stiffness, adhesion);
  no separate contact-mode export exists.
* Visible content: round domains (dark in BSD composition, raised in AFM, low stiffness/adhesion) plus raised flake debris.

## 4. Nb3Sn superconducting wire (Dataset C)

| Field | Channels | Shape | Stated FOV | Pixel |
|---|---|---|---|---|
| "60 µm multimodal" (Wire10) | SE | 4000² | 60 µm | 0.015 µm |
| | EDS Cu, Nb, Sn, Ta (normalised 0–1) | 1000² | 60 µm | 0.060 µm |
| | AFM topography retrace (flag correlated = true) | 500² | 60 µm | 0.120 µm |
| nested 20 µm (Wire10) | AFM topography + phase (rad) retrace | 500² | 20 µm | 0.040 µm |
| 700 µm overview (Wire11, separate experiment) | SE; EDS C, N, O, Al, Si, Cu, Nb, Sn | 1000² | 700 × 674.4 µm | 0.701 × 0.675 µm (**anisotropic**) |
| Supplement ring1 | SE r01 (200 µm), r02 (200×89 µm); EDS cube 400×400×1024; maps Al C Cu Nb O Si Sn Ti | | 200 µm | 0.50 µm |
| Supplement ring2 | SE r04/r05 (440 µm), r07 (600 µm); EDS cube 400×400×2048; maps C Cu Nb O Si Sn | | 440 µm | 1.10 µm |
| Supplement point / survey | point spectrum (location not established); SE survey (10 mm) | | | |

**Integrity findings from our own checks (scale-sweep normalised cross-correlation, `scripts/` exploratory, reproduced in Module 1):**
1. The "60 µm" AFM topography correlates pixelwise with the "20 µm" AFM at r = 0.89, and matches the SE only when
   rescaled to **≈ 20 µm FOV** (NCC 0.52 at scale 0.33; ≤ 0.05 at its stated scale). The stated 60 µm scan size of
   `afm_topography_retrace_60um_500px.tif` is therefore **inconsistent with the image content**; it is most likely a ~20 µm
   scan. We flag this and never use its stated pixel size for measurements without the image-based correction.
2. The 20 µm AFM matches the SE at its stated scale (NCC 0.51) → a real, image-validated AFM↔SE registration exists.
3. **Correction (Phase 3):** an exploratory template sweep in Phase 1 (without high-pass filtering) suggested that the
   60 µm EDS maps did not match the SE. The proper masked-NCC registration with 1.5 µm high-pass filtering (Module 1)
   shows that the EDS Nb and Cu maps **do** match the SE at the stated scale (NCC +0.56 for Nb, −0.56 for Cu — opposite
   contrast polarity as expected — z = 25, offset ≈ (−1.47, −0.63) µm from stage coordinates), visually confirmed by Nb
   contours falling on the SE filaments. The earlier failure was caused by the large-scale bundle pattern dominating the
   un-filtered correlation. EDS↔SE in this field is therefore **image-registered**, not merely nominal.
4. Ring 1 cube is a partially updated frame (actual_num_lines = 10, mixed frame numbers) — provider note.
5. No Ta map in the supplement; Ta Mα (1.71 keV) overlaps Si Kα (1.74 keV), so Ta identification needs spectra.
6. No superconducting performance data are included (provider statement).

## 5. Cross-channel correlation feasibility

| Pair | Brass | Polymer (fine) | Wire |
|---|---|---|---|
| SE ↔ BSD | identical frame | identical frame | n/a (no BSD) |
| BSD ↔ AFM | needs image registration (stage coords fail) | stage-nested; refine by image | n/a |
| SE ↔ EDS | stage coords; image check fails (EDS too coarse) | stage coords; EDS weak, image check fails | 60 µm: image-registered (NCC 0.56); 700 µm: shared coords, image check fails |
| AFM ↔ EDS | via SE | via SE (EDS weak) | 20 µm AFM ↔ EDS-60 via SE |
| AFM topo ↔ AFM phase | n/a | FIRE maps same scan | 20 µm: same scan (registered) |
| Overview ↔ fine field | n/a | separate fields | separate experiments — **never linked** |

## 6. Missing or problematic data

* Brass raw BSD reconstructions: all NaN. EDS "%" units implausible (values ~1e-5). BSD first 3 rows NaN.
* Polymer: no calibrated FIRE; EDS non-discriminating; spurious element maps; no contact-mode export separate from FIRE.
* Wire: no spectral cube for main dataset (supplement provides cubes for different fields); EDS 60 µm offset ≈1.6 µm from stage coordinates (corrected by registration);
  "60 µm" AFM scale inconsistent; 700 µm field anisotropic pixels; no BSD; Ta only in 60 µm field.
* No ground-truth labels for any segmentation → no supervised accuracy is claimed anywhere.

## 7. Processing strategy (implemented in subsequent phases)

1. **Loaders** build `Channel` objects (array + verified geometry + units + provenance) per field; never mutate sources.
2. **Registration**: stage-coordinate resampling as the prior; image-based refinement (phase correlation / NCC search with
   scale fixed from metadata, plus mutual information as a modality-robust check); compare with provider landmark
   transforms; bootstrap over sub-patches for registration uncertainty; flag when the peak is not significant.
3. **Brass Demo 1**: quadrant sums/differences, empirical detector-orientation fit to AFM gradients, BSD-derived slope
   calibration trained on one half of the overlap and tested on the other (independent validation), slope integration to
   relative height, comparison with AFM and vendor SfS (Pearson/Spearman/R²/MAE/RMSE, profiles, agreement maps).
   AFM trace vs retrace provides a measured repeatability floor.
4. **Brass Demo 2**: phase segmentation from our own EDS cube peak integrals (Cu/Zn K and L lines, Poisson errors),
   inclusion/pit detection from SE/BSD, per-feature evidence across SE/BSD/EDS/AFM with an annulus-contrast evidence engine.
5. **Demo 3**: hypothesis posterior (compositional / topographic / mixed / insufficient) per feature, expected entropy
   reduction per candidate measurement, transparent priority score, retrospective validation by hiding AFM.
6. **Polymer & wire**: same engine with material-specific detection parameters documented.
