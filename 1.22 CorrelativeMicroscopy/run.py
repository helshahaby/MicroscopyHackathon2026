"""MicroScope AI Copilot — command-line entry point.

Examples
  python run.py --inventory                      # rebuild dataset inventory (outputs/inventory)
  python run.py --material brass                 # full analysis of one material
  python run.py --all                            # inventory + all three materials + cross-material + reports
  python run.py --material brass --fast          # quick run (no scale refinement / stability analysis) for testing
  python run.py --figures-only --material brass  # regenerate figures and report from saved outputs
  python run.py --report                         # cross-material evaluation + HTML reports from saved outputs
  python run.py --validate                       # registration audit + information-gain calibration (outputs/validation)
Dashboard:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

MATERIALS = ["brass", "polymer", "superconducting_wire"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--material", choices=MATERIALS, action="append")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--fast", action="store_true", help="skip scale refinement and segmentation-stability analysis")
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--validate", action="store_true", help="registration audit + EIG calibration (outputs/validation)")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"), help="extracted dataset root")
    a = ap.parse_args(argv)
    raw = Path(a.raw)
    if not raw.exists():
        sys.exit(f"Dataset not found at {raw}. Extract the FusionScope archives there (see README).")
    if a.inventory or a.all:
        from src.ingestion.inventory import write_inventory
        df = write_inventory(raw, ROOT / "outputs" / "inventory")
        print(f"inventory: {len(df)} files → outputs/inventory/")
    mats = MATERIALS if a.all else (a.material or [])
    for m in mats:
        if a.figures_only:
            from src.reporting.figures import make_all
            make_all(m, ROOT / "outputs" / m)
            print(f"figures regenerated for {m}")
        else:
            from src.pipeline import run_material
            run_material(m, raw=raw, fast=a.fast)
    if a.report or a.all:
        from src.reporting.cross_material import write_cross_material
        from src.reporting.report import write_all_reports
        write_cross_material(ROOT / "outputs")
        write_all_reports(ROOT / "outputs")
        print("reports written → outputs/*/report.html, outputs/final_technical_report.html")
    if a.validate:
        from src.registration.audit import write_audit
        from src.recommendations.calibration import write_calibration
        write_audit(ROOT / "outputs")
        write_calibration(ROOT / "outputs")
        print("validation written → outputs/validation/")
    if not (mats or a.inventory or a.report or a.all or a.validate):
        ap.print_help()


if __name__ == "__main__":
    main()
