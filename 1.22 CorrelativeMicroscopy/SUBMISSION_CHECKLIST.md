# Final submission checklist

Status as verified on 2026-12-16. Commands are run from the project root.

## Reproducibility
- [x] `pip install -r requirements.txt` (Python 3.11; tested versions are pinned as minimums in the file)
- [x] `python run.py --all` regenerates inventory, three materials, cross-material evaluation and HTML reports
- [x] `python run.py --validate` regenerates the registration audit and information-gain calibration (`outputs/validation/`)
- [x] `python -m pytest -q tests` → **39 passed**: 27 original + 7 synthetic registration-audit + 5 synthetic calibration
- [x] `python scripts/verify_claims.py` → **113/113 claims verified** against `outputs/` (`outputs/validation/claims_traceability.md`)
- [x] `streamlit run dashboard/app.py` launches; health endpoint OK; all **8 pages** execute without exceptions on all 3 materials (`python scripts/smoke_dashboard.py <material>`)
- [x] Deterministic: fixed seeds; processing parameters and software versions saved per material

## Data integrity
- [x] Original archives preserved unmodified in `data/archives/` (sizes unchanged)
- [x] Supplement files match the provider's SHA256SUMS (64/64; one `.fsexp` intentionally not extracted)
- [x] All arrays loaded read-only; no source file modified
- [x] Pipeline results (`outputs/<material>/*.json|csv`) unchanged by the validation work; the validation layer is additive

## Deliverables
- [x] Dataset inventory: `outputs/inventory/dataset_inventory.{csv,json}`, `dataset_analysis_report.md`
- [x] Feature measurements (CSV) and machine-readable JSON per material: `outputs/<material>/features.{csv,json}`
- [x] BSD-vs-AFM comparison: `outputs/brass|polymer/demo1_bsd_vs_afm_*.json` + figures
- [x] Ranked recommendations: `outputs/<material>/recommendations.{csv,json}`; separated quantities in `outputs/validation/recommendation_quantities.csv`
- [x] Registration report for every pair: `outputs/validation/registration_audit.md` (6 accepted / 8 with limitations / 3 rejected)
- [x] Information-gain calibration: `outputs/validation/eig_calibration.{md,json,png}`
- [x] Reports: `outputs/<material>/report.html`, `outputs/final_technical_report.html` (now with a validation section)
- [x] `README.md`, `JUDGING_GUIDE.md` (includes the 2.5-minute demo script), `VALIDATION_AND_LIMITATIONS.md`
- [x] Demo notebook: `notebooks/demo_scenario.ipynb` (Scenes 1–6 from saved outputs)

## Scientific integrity
- [x] No fabricated ground truth, measurements, accuracy or validation; "not statistically supported" is reported where n is too small (polymer broad; brass composition target)
- [x] Heuristic priority / EIG scores labelled as heuristics; calibration claimed only for the field that passes pre-set criteria (polymer fine)
- [x] Rejected registrations reported with reasons and recovery actions; never used pixel-wise; missing alignment never treated as conflict
- [x] Retrospective validation clearly distinguished from prospective validation (protocol documented, not performed)
- [x] Proposed O-signal experiment clearly labelled as not performed (VALIDATION_AND_LIMITATIONS.md §3 P1)
- [x] Stale documentation numbers found by the claims verifier were corrected:
  - brass EDS calibration values updated to the final run;
  - AFM coverage corrected from 38 % to the registered 72 %;
  - an exploratory r = 0.89 replaced by the saved NCC 0.94

## Before presenting
- [ ] Run `python run.py --validate` and `python scripts/verify_claims.py` once more on the presentation machine (~10 min)
- [ ] Open the dashboard on *Overview* with brass selected; keep feature **BR-D-022** ready on *Demo 2*
- [ ] Optional: delete `data/archives/dataset.zip` (887 MB duplicate of the four inner archives) to save space
