# Judging guide — MicroScope AI Copilot

*Find it · Measure it · Explain the evidence · Validate the geometry · Decide what to measure next*

Every number in this guide is re-checked against the repository outputs by `python scripts/verify_claims.py`
(95/95 verified; table in `outputs/validation/claims_traceability.md`). The evidence class of each result (measured /
heuristic / hypothesis / unverifiable) is in [`VALIDATION_AND_LIMITATIONS.md`](VALIDATION_AND_LIMITATIONS.md).

## 1. The problem

Correlative SEM/BSD/EDS/AFM instruments produce co-located but *differently formed* images. A microscopist must decide:

- whether a contrast is **compositional or topographic**;
- whether the channels are **actually aligned**;
- **where to spend the next measurement**.

The Quantum Design *Find It, Measure It* challenge asks for an AI workflow that finds features with fast electron
imaging, explains their contrast with all channels, predicts surface geometry from four-quadrant BSD, and recommends
where detailed AFM or EDS is most valuable. This must transfer across three materials and report uncertainty honestly.

Our answer is **one deterministic, interpretable engine** (`src/pipeline.py`). It powers all three demos for all three
materials. There is no deep learning, because no labels exist to train or validate it on.

## 2. Data actually used

323 files were inventoried (`outputs/inventory/`, `dataset_analysis_report.md`). Open TIFF/NPY/JSON exports were used;
the proprietary `.fsexp` files were not.

| Material | Fields | Modalities used |
|---|---|---|
| Cu–Zn brass | 27.9 µm SE/BSD frame; 24 µm AFM (72 % of the frame after registration); 40 µm EDS map | SE, 4 BSD quadrants, vendor BSD composition and shape-from-shading height, AFM trace/retrace, EDS spectrum image (90×90×2048) and Cu/Zn maps, point spectrum |
| PS/LDPE on Si | fine 40 µm + broad 34 µm SE/BSD; 22 µm AFM/FIRE in each | SE (7.5/15 kV), 4 BSD quadrants, vendor reconstructions, AFM, FIRE stiffness/adhesion/topography (uncalibrated), EDS cube |
| Nb₃Sn wire | 60 µm SE + EDS (Cu/Nb/Sn/Ta); nested 20 µm AFM topography/phase; separate 700 µm SE/EDS overview; supplement spectra | SE, EDS maps, AFM topography and phase, summed supplement spectra |

Data findings made by the software itself, not by the documentation:
- the provider's brass AFM alignment is off by 2.24 µm;
- the brass EDS stage coordinates are off by 4.36 µm;
- the "60 µm" wire AFM is really ≈20 µm across;
- two brass raw reconstructions are 100 % NaN;
- polymer EDS cannot discriminate the two polymers.

## 3. Reproduce everything

```bash
pip install -r requirements.txt               # Python 3.11
python run.py --all                           # inventory, 3 materials, cross-material, HTML reports  (~5 min)
python run.py --validate                      # registration audit + information-gain calibration     (~10 min)
python -m pytest -q tests                     # 39 tests (27 original + 12 validation tests)
python scripts/verify_claims.py               # every quoted number re-read from outputs/
streamlit run dashboard/app.py                # 8-page dashboard
```

The dataset must be extracted to `data/raw/`. The archives are kept unmodified in `data/archives/`.

## 4. The three demos — what to look at and how to reproduce

### Demo 1 — BSD vs AFM  (dashboard page *Demo 1*, file `outputs/brass/demo1_bsd_vs_afm_main.json`)

**Method.**
- The effective quadrant azimuths are **measured** against AFM gradients. They match the stored pipeline azimuths, not
  the quadrant names.
- A 2-parameter physics-prior model turns quadrant contrast into slopes. It is trained and tested on complementary
  spatial blocks.
- The slopes are integrated to relative height and compared with AFM and the vendor shape-from-shading.

**Strongest results (brass).**
- A model calibrated **only on the matrix** predicts the slopes of the held-out inclusion at r = 0.79 / 0.82.
- BSD-derived height vs AFM: r = 0.85 (RMSE 24 nm).
- The vendor shape-from-shading correlates (r = 0.62) but over-states relief ≈1.9× (OLS slope AFM/SfS 0.52).
- The same code on the polymer gives height r = 0.46 (fine) and 0.76 (broad).

**Limits.**
- Matrix slopes are weak (r = 0.28 / 0.30). Matrix agreement is limited by the 0.2 µm registration σ relative to the
  scratch width, as shown by shifting the AFM by ±σ.
- BSD heights are relative only.

**Try it:** draw a line profile and move the ROI. The statistics are recomputed live from the saved maps.

### Demo 2 — Find a feature  (page *Demo 2*, `outputs/brass/features.json`)

147 brass features are detected without labels. Each gets measurements in µm, contrast vs a surrounding annulus for
every channel, and an evidence ledger:
- Channels contribute log-odds to C (material differs) and T (topography differs).
- Missing or sub-resolution channels contribute **zero**.

**Showcase: inclusion BR-D-022.**
- AFM: −132 ± 8 nm.
- EDS: total counts 15 % lower (z = −7.6), Cu:Zn ratio unchanged.
- ROI spectrum: no line in significant excess; only a sub-threshold O Kα signal (z = 4.0).
- Engine verdict: **"mixed"**. The material part is flagged as a hypothesis.

**Try it:** in "Challenge", exclude channels and watch the conclusion change.

### Demo 3 — What to measure next  (page *Demo 3*; *Validation* page; `outputs/*/recommendations.json`)

**Method.**
- Every feature receives candidate actions: EDS point spectrum, AFM scan, higher-resolution SEM, boundary line scans,
  re-registration.
- Each action carries an expected information gain, measured-noise basis, cost from metadata where recorded,
  support/contradict criteria and alternatives.
- The priority score is a documented **heuristic**.

**Validation of information gain (retrospective; AFM hidden, then revealed).**
- A Gaussian model with spatial cross-validation and leakage controls ranks features with Spearman 0.23–0.30 per field.
- It is **calibrated within pre-set tolerances only for the polymer fine field** (MACE 0.15 bits, 95 % coverage 0.97,
  n = 79).
- Other fields are conservative or lack skill; two are statistically unsupported.
- The earlier heuristic EIG ranks worse on the same metric.

**Try it:** move the priority-weight sliders to re-rank live, and export the decision report.

## 5. How the system handles hard cases

| Situation | Behaviour (and where to see it) |
|---|---|
| **Registration uncertainty** | σ from sub-field bootstrap, independent references and landmarks. Propagated into AFM Δh (shifted-mask re-measurement) and into Demo 1 (metrics re-computed with AFM shifted ±σ). |
| **Failed registration** | Audit of all 17 pairs (`outputs/validation/registration_audit.md`): 6 ACCEPTED, 8 ACCEPTED_WITH_LIMITATIONS, 3 REJECTED. Each rejection follows ≥4 recovery attempts (alternative preprocessing, alternative references, ROI restriction, mutual-information search) and comes with a likely reason and a recovery action. Rejected pairs are never used pixel-wise. |
| **Missing data** | Reported as `unavailable` with a reason, never imputed. Zero evidence weight. Out-of-field and sub-resolution (EDS X-ray range 0.95 µm in brass) states are distinguished. |
| **Conflicting evidence** | Conflicts are listed per feature. They are labelled "possibly registration-limited" when σ exceeds half the feature radius. Ratio channels (Cu:Zn) can only support, never contradict, a material difference. |
| **Over-claiming** | Heuristics are labelled. Calibration is claimed only where the pre-set criteria pass. Every quoted number is machine-verified. |

## 6. Honest limitations (details in VALIDATION_AND_LIMITATIONS.md)

- No ground truth exists for segmentation or identities, so no accuracy is claimed.
- EDS gives line-intensity fractions, not concentrations.
- FIRE is uncalibrated.
- The **polymer EDS** is substrate-dominated and chemically non-discriminating, and its registration is rejected.
- The **wire overview Si** signal follows the core, and its origin is unresolved (Ta not detected; no overview cube).
- Brass information-gain predictions depend on an AFM-calibrated BSD channel (strict variant R² −0.09).
- Prospective validation needs new measurements; the protocol is written out.

A **proposed** (not performed) follow-up experiment for the inclusion's weak O signal is specified in
VALIDATION_AND_LIMITATIONS.md §3 (P1), with counting times and a pre-registered decision rule.

---

## 7. Judge demonstration script (≈2.5 minutes)

**0:00 — Hook (Overview page).**
"Correlative microscopes give you five images of one spot. The hard part is knowing whether they agree and what to
measure next. This copilot runs one auditable engine on all three challenge datasets: 147, 287 and 587 features."

**0:20 — Trust the alignment (Validation page).**
"Before any science, we audited every registration. Stage coordinates put the brass EDS 4.4 µm off. The provider's
AFM landmark was off by 2.2 µm. Our AFM alignment is confirmed by an independent feature match. Three pairs could not
be aligned, even after four recovery strategies, so they are rejected and never used. We don't force alignment."

**0:45 — Demo 1 (Demo 1 page, brass).**
"Four BSD quadrants. We *measured* each detector's direction against AFM; it matches the instrument settings, not the
quadrant names. Trained only on the flat matrix, the model predicts the held-out inclusion's slopes at r ≈ 0.8, and
heights at r = 0.85 against AFM. The vendor reconstruction over-states depth about 2×." *(Draw a profile across the
inclusion.)* "On the fine scratches it struggles, because registration, not BSD noise, is the limit, and we show that."

**1:25 — Demo 2 (Demo 2 page, feature BR-D-022).**
"The system found this inclusion by itself. AFM: 132 nm deep. EDS: 15 % fewer X-rays but the same Cu:Zn ratio, and no
significant extra element, only a weak oxygen hint. So the verdict is 'mixed', with the chemistry flagged as a
hypothesis." *(Exclude the AFM channel in Challenge.)* "Remove AFM and you see exactly how the conclusion depends on it."

**1:55 — Demo 3 (Demo 3 page).**
"Here's what to measure next, ranked, with alternatives and the reason each one wins. For this inclusion: a
high-dwell EDS point spectrum. We wrote out the exact experiment, but we haven't run it, and we say so. We also tested
our information-gain predictions by hiding AFM and revealing it later. The ranking skill is real but modest, and
calibration holds in one field. We report that rather than claim it everywhere."

**2:25 — Close.**
"Every number you heard is re-checked by a script against the outputs. Find it, measure it, explain it, check it,
decide what's next, and know where the evidence stops."
