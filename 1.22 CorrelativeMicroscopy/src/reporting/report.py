"""Self-contained HTML scientific reports generated from saved outputs only (figures embedded as base64)."""
from __future__ import annotations

import base64
import html
import json
from datetime import date
from pathlib import Path

import pandas as pd

MATS = ["brass", "polymer", "superconducting_wire"]

CSS = """
<style>
:root{--bg:#ffffff;--ink:#191919;--ink2:#555;--rule:#e3e3e3;--accent:#257de0;--card:#f7f8fa;color-scheme:light}
@media (prefers-color-scheme: dark){:root{--bg:#16181b;--ink:#ececec;--ink2:#a5a5a5;--rule:#33373c;--accent:#4c9bf0;--card:#1f2226;color-scheme:dark}
 img{background:#fff;border-radius:4px}}
body{font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;margin:0;background:var(--bg);color:var(--ink)}
main{max-width:1180px;margin:0 auto;padding:28px 20px 80px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:36px 0 8px;padding-top:10px;border-top:1px solid var(--rule)}
h3{font-size:16px;margin:22px 0 6px}.sub{color:var(--ink2)}
table{border-collapse:collapse;font-size:12.5px;margin:8px 0;min-width:600px}td,th{border-bottom:1px solid var(--rule);padding:4px 8px;text-align:left;vertical-align:top}
th{font-weight:600}.wrap{overflow-x:auto}img{max-width:100%;margin:8px 0}
.card{background:var(--card);border-radius:8px;padding:12px 16px;margin:10px 0}
.tag{display:inline-block;font-size:11px;padding:1px 7px;border-radius:9px;border:1px solid var(--rule);margin-right:4px}
code{font-size:12.5px}.kpis{display:flex;flex-wrap:wrap;gap:12px}.kpi{background:var(--card);border-radius:8px;padding:10px 14px;min-width:150px}
.kpi b{display:block;font-size:22px}.kpi span{font-size:12px;color:var(--ink2)}
</style>"""


def _img(p: Path) -> str:
    if not p.exists():
        return ""
    return f'<img alt="{html.escape(p.stem)}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def _table(df: pd.DataFrame, max_rows: int = 30) -> str:
    return '<div class="wrap">' + df.head(max_rows).to_html(index=False, escape=True, float_format=lambda v: f"{v:.4g}", border=0) + "</div>"


def _j(out: Path, n: str):
    p = out / n
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def _fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}g}"
    except (TypeError, ValueError):
        return "n/a"


def material_report(out: Path) -> str:
    S, R, U = _j(out, "summary.json"), _j(out, "registration.json"), _j(out, "uncertainty.json")
    recs = _j(out, "recommendations.json") or []
    feats = _j(out, "features.json") or []
    retro = _j(out, "retrospective_validation.json") or {}
    params = _j(out, "processing_parameters.json") or {}
    vers = _j(out, "software_versions.json") or {}
    name = S["display_name"]
    h = [f"<title>{html.escape(name)} report</title>", CSS, "<main>",
         f"<h1>{html.escape(name)} — MicroScope AI Copilot report</h1>",
         f'<p class="sub">Generated {date.today().isoformat()} from <code>outputs/{out.name}/</code>. Every number below is computed from the '
         f"dataset in <code>{html.escape(S.get('raw_root', ''))}</code>; nothing is hand-entered. Tags: "
         '<span class="tag">measured</span><span class="tag">algorithmic estimate</span><span class="tag">hypothesis</span></p>']
    h.append('<div class="kpis">' + "".join(f'<div class="kpi"><b>{v}</b><span>{k}</span></div>' for k, v in [
        ("features detected", S["n_features_total"]), ("fields", len(S["fields"])),
        ("registrations reliable", sum(1 for v in S["registration_status"].values() if v == "reliable")),
        ("registrations failed (reported)", sum(1 for v in S["registration_status"].values() if v == "failed")),
        ("ranked recommendations", S["n_recommendations"])]) + "</div>")
    h.append("<h2>1. Objective</h2><p>Find features, measure them, explain the contrast with SE/BSD/EDS/AFM evidence, validate "
             "BSD-derived geometry against AFM where possible, and rank what to measure next — with explicit uncertainty.</p>")
    h.append("<h2>2. Data</h2>")
    for fn, f in S["fields"].items():
        g = f["geometry"]
        h.append(f"<h3>Field “{fn}” — reference {f['reference']}, {g['width_um']:.2f} × {g['height_um']:.2f} µm, "
                 f"pixel {g['pixel_x_um']:.4f} × {g['pixel_y_um']:.4f} µm</h3>")
        h.append(_table(pd.DataFrame(f["layers"])))
    if S.get("warnings"):
        h.append('<div class="card"><b>Data warnings</b><ul>' + "".join(f"<li>{html.escape(w)}</li>" for w in S["warnings"]) + "</ul></div>")
    for fn in S["fields"]:
        h.append(_img(out / "figures" / f"overview_{fn}.png"))
    h.append("<h2>3. Image registration</h2><p>Masked normalised cross-correlation on high-pass representations, scale fixed "
             "from metadata unless two independent references agree on a correction; σ from sub-patch bootstrap / independent estimates. "
             "Failures are listed, not forced.</p>")
    rr = [{"pair": k, "status": v["status"], "offset_x_um": v["world_offset_um"][0], "offset_y_um": v["world_offset_um"][1],
           "sigma_um": v.get("sigma_um"), "peak_NCC": v.get("peak_ncc"), "peak_z": v.get("peak_z"), "scale": v.get("scale"),
           "NMI stage→registered": f"{_fmt(v.get('nmi_stage'), 4)} → {_fmt(v.get('nmi_registered'), 4)}",
           "comparison": json.dumps(v.get("comparison", {}), default=str)[:220]} for k, v in R["results"].items()]
    h.append(_table(pd.DataFrame(rr)))
    if R.get("notes"):
        h.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in R["notes"]) + "</ul>")
    h.append("<p>By construction: " + "; ".join(html.escape(f"{k}: {v}") for k, v in list(R["by_construction"].items())[:3]) + " …</p>")
    h.append("<h2>4. Feature discovery</h2>")
    for fn, f in S["fields"].items():
        h.append(f"<h3>{fn}: {f['n_features']} features</h3>")
        h.append(_table(pd.DataFrame([{"feature type": k, "count": v} for k, v in f["feature_type_counts"].items()])))
        if f.get("detection_config"):
            h.append(f"<p class='sub'>Parameters: {html.escape(json.dumps(f['detection_config'], ensure_ascii=False)[:600])}</p>")
        ds = f.get("detection_summary", {})
        if ds:
            h.append(f"<div class='card'><b>Model summaries</b><pre style='white-space:pre-wrap;font-size:12px'>{html.escape(json.dumps(ds, indent=1, default=str, ensure_ascii=False)[:2500])}</pre></div>")
        h.append(_img(out / "figures" / f"features_{fn}.png"))
    h.append("<h2>5. Quantitative measurements</h2><p>Full table: <code>features.csv</code> (one row per feature; unavailable values "
             "are blank with a status column, never imputed). Largest features:</p>")
    df = pd.read_csv(out / "features.csv")
    cols = [c for c in ["feature_id", "feature_type", "centroid_x_um", "centroid_y_um", "area_um2", "equivalent_diameter_um",
                        "aspect_ratio", "circularity", "afm_height_difference_um", "afm_height_difference_total_uncertainty_um",
                        "afm_local_Sq_um_plane_removed", "detection_confidence", "eds_resolution_status"] if c in df]
    h.append(_table(df.sort_values("area_um2", ascending=False)[cols], 15))
    for fn, f in S["fields"].items():
        a = f.get("afm_surface_statistics", {})
        if a.get("stats"):
            h.append(f"<p><span class='tag'>measured</span> AFM ({fn}, {html.escape(a['source'])}; {html.escape(a['leveling'])}): " +
                     ", ".join(f"{k} = {_fmt(v)}" for k, v in a["stats"].items()) + " (heights in µm).</p>")
    h.append("<h2>6. BSD vs AFM (Demo 1)</h2>")
    if not S.get("demo1_fields"):
        h.append("<p>Not applicable: this dataset has no four-quadrant BSD channels.</p>")
    for fn in S.get("demo1_fields", []):
        d = _j(out, f"demo1_bsd_vs_afm_{fn}.json")
        az = pd.DataFrame([{"quadrant": k, "empirical azimuth (°)": v["empirical_compass_azimuth_deg"],
                            "stored pipeline azimuth (°)": (d.get("azimuths_from_pipeline") or {}).get(k),
                            "nominal name azimuth (°)": v["nominal_compass_azimuth_deg"], "R²": v["r2"],
                            "sensitivity per unit slope": v["sensitivity_per_unit_slope"]} for k, v in d["azimuths"].items()])
        h.append(f"<h3>{fn}: detector geometry measured against AFM gradients</h3>" + _table(az))
        mrows = []
        for m in d["folds"]:
            po = m["pooled_out_of_fold"]
            mrows.append({"model": m["model"], "gx Pearson": po["gx"].get("pearson"), "gy Pearson": po["gy"].get("pearson"),
                          "gx RMSE": po["gx"].get("rmse"), "gy RMSE": po["gy"].get("rmse"),
                          "excluded-region gx r": (po.get("gx_excluded_region") or {}).get("pearson"),
                          "excluded-region gy r": (po.get("gy_excluded_region") or {}).get("pearson"),
                          "fold coefficients": json.dumps([f["coefficients"] for f in m["folds"]])[:160]})
        h.append("<p><span class='tag'>algorithmic estimate</span> Slope models, spatial block cross-validation "
                 "(out-of-fold, units µm/µm):</p>" + _table(pd.DataFrame(mrows)))
        hv = d["height_validation"]
        hvrows = [{"subset": k, **{kk: hv[k].get(kk) for kk in ("n", "pearson", "spearman", "r2", "rmse", "mae", "ols_slope_truth_on_pred")}}
                  for k in hv if isinstance(hv[k], dict)]
        vs = d.get("vendor_sfs_validation") or {}
        for k in ("absolute_um", "absolute_um_including_excluded"):
            if k in vs:
                hvrows.append({"subset": f"vendor SfS {k}", **{kk: vs[k].get(kk) for kk in ("n", "pearson", "spearman", "r2", "rmse", "mae", "ols_slope_truth_on_pred")}})
        h.append("<p>Height (µm, plane removed; BSD heights are relative):</p>" + _table(pd.DataFrame(hvrows)))
        ag = d["agreement_summary"]
        h.append(f"<p>Agreement map: agree {ag['fraction_agree']:.1%}, weak {ag['fraction_weak']:.1%}, disagree "
                 f"{ag['fraction_disagree']:.1%}, not testable {ag['fraction_not_testable']:.1%} ({html.escape(ag['definition'])}). "
                 f"Registration sensitivity (±σ = {_fmt(d['registration_sensitivity'].get('sigma_um'))} µm): gx r range "
                 f"{d['registration_sensitivity'].get('gx_pearson_range')}, gy r range {d['registration_sensitivity'].get('gy_pearson_range')}.</p>")
        if d["agreement_regions"]:
            h.append(_table(pd.DataFrame([{"region": r["region_id"], "area_um2": r["area_um2"], "mean local r": r["mean_local_r"],
                                           "possible reasons": "; ".join(r["possible_reasons"])} for r in d["agreement_regions"]]), 8))
        h.append("<ul>" + "".join(f"<li>{html.escape(n)}</li>" for n in d["notes"]) + "</ul>")
        for p in ("quadrants", "geometry", "comparison"):
            h.append(_img(out / "figures" / f"demo1_{p}_{fn}.png"))
    h.append("<h2>7. Multimodal interpretation (Demo 2)</h2><p>Evidence engine: each channel contributes a weighted, clipped "
             "log-odds to C (material differs) or T (topography differs); missing / sub-resolution channels contribute zero. "
             "Weights in <code>processing_parameters.json</code>. Five highest-priority features:</p>")
    byid = {f["feature_id"]: f for f in feats}
    for r in recs[:5]:
        f = byid[r["feature_id"]]
        nar = f["interpretation"]["narrative"]
        h.append(f"<div class='card'><b>{html.escape(r['feature_id'])}</b> — {html.escape(f['feature_type'])}<br>" +
                 "".join(f"<div><b>{html.escape(k)}:</b> {html.escape(str(v))}</div>" for k, v in nar.items()) + "</div>")
    h.append("<h2>8. What to measure next (Demo 3)</h2><p>Priority = documented weighted sum of normalised components "
             "(heuristic ranking, not a probability). EIG from a binary-symmetric-channel model with d′ from measured noise "
             "and effect sizes. The system recommends; the operator decides.</p>")
    h.append(_img(out / "figures" / "recommendations.png"))
    h.append(_table(pd.DataFrame([{k: r[k] for k in ("rank", "feature_id", "x_um", "y_um", "priority_score", "recommended_action",
                                                     "uncertainty_targeted", "expected_information_gain_bits", "reason",
                                                     "would_support_if", "would_contradict_if", "estimated_cost_s")} for r in recs[:15]])))
    for fn, d in retro.items():
        h.append(f"<h3>Retrospective validation ({fn})</h3><div class='card'><b>{html.escape(d['label'])}</b><br>" +
                 ", ".join(f"{k} = {_fmt(v)}" for k, v in d.items() if k not in ("rows", "label")) + "</div>")
        h.append(_img(out / "figures" / f"retrospective_{fn}.png"))
    h.append("<h2>9. Uncertainty</h2>")
    for k in ("measurement_uncertainty", "registration_uncertainty", "segmentation_uncertainty", "classification_uncertainty", "model_uncertainty"):
        h.append(f"<h3>{k.replace('_', ' ')}</h3><pre style='white-space:pre-wrap;font-size:12px'>{html.escape(json.dumps(U[k], indent=1, default=str, ensure_ascii=False)[:3000])}</pre>")
    h.append(f"<p><b>Ground truth:</b> {html.escape(U['ground_truth'])}</p>")
    h.append("<h2>10. Reproducibility</h2><p>Command: <code>python run.py --material " + out.name + "</code>. Parameters: "
             "<code>processing_parameters.json</code>; software: " + html.escape(", ".join(f"{k} {v}" for k, v in vers.items() if k not in ("python", "platform"))) + ".</p>")
    h.append("</main>")
    return "\n".join(h)


def final_report(out_root: Path) -> str:
    X = json.load(open(out_root / "cross_material" / "cross_material_evaluation.json", encoding="utf-8"))
    h = ["<title>MicroScope AI Copilot — final technical report</title>", CSS, "<main>",
         "<h1>MicroScope AI Copilot — final technical report</h1>",
         f"<p class='sub'>Find it, measure it, explain the evidence, validate the geometry, decide what to measure next. "
         f"Generated {date.today().isoformat()} from saved outputs.</p>",
         "<h2>Cross-material evaluation</h2>", _table(pd.DataFrame(X["table"])),
         f"<p>{html.escape(X['note'])}</p>", "<h2>What generalises</h2>", _table(pd.DataFrame(X["generalisation"])),
         "<h2>Material-specific limitations</h2>"]
    for m, L in X["material_limitations"].items():
        h.append(f"<h3>{m}</h3><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in L) + "</ul>")
    for m, d in X["detail"].items():
        if d.get("demo1"):
            h.append(f"<h3>{m}: Demo 1 summary</h3>" + _table(pd.DataFrame([{"field": k, **{kk: (json.dumps(vv) if isinstance(vv, dict) else vv)
                                                                                         for kk, vv in v.items()}} for k, v in d["demo1"].items()])))
    v = out_root / "validation"
    if (v / "eig_calibration.json").exists():
        h.append("<h2>Validation (registration audit and information-gain calibration)</h2>")
        rows = []
        for m in MATS:
            p = v / f"registration_audit_{m}.json"
            if p.exists():
                for a in json.load(open(p, encoding="utf-8")):
                    rows.append({"material": m, "pair": a["pair"], "decision": a["decision"], "sigma_um": a.get("consensus_sigma_um"),
                                 "reasons": "; ".join(a["reasons"]), "recovery action": a.get("recommended_recovery_action", "")})
        h.append("<p>Every modality pair re-examined with independent methods; rejected pairs underwent recovery attempts "
                 "(details: <code>outputs/validation/registration_audit.md</code>).</p>" + _table(pd.DataFrame(rows), 40))
        E = json.load(open(v / "eig_calibration.json", encoding="utf-8"))["experiments"]
        h.append("<p>Information-gain predictions validated retrospectively (hidden modality revealed after prediction; spatial CV; "
                 "pre-set calibration criteria). Retrospective with existing data — not prospective.</p>" +
                 _table(pd.DataFrame([{"material": e["material"], "field": e["field"], "target": e["target"],
                                       "predictors": e["predictor_set"], "n": e.get("n_heldout", e.get("n", 0)),
                                       "Spearman": e.get("ranking", {}).get("spearman"),
                                       "MACE_bits": e.get("calibration", {}).get("MACE_bits"),
                                       "coverage_95": e.get("calibration", {}).get("coverage_95"),
                                       "status": e["status"], "verdict": e.get("calibration_verdict", e.get("reason", ""))} for e in E])))
        h.append(_img(v / "eig_calibration.png"))
    h.append("<h2>Per-material reports</h2><ul>" + "".join(f'<li><a href="{m}/report.html">{m}</a></li>' for m in MATS
                                                       if (out_root / m / "report.html").exists()) + "</ul></main>")
    return "\n".join(h)


def write_all_reports(out_root: Path):
    out_root = Path(out_root)
    for m in MATS:
        if (out_root / m / "summary.json").exists():
            (out_root / m / "report.html").write_text(material_report(out_root / m), encoding="utf-8")
    if (out_root / "cross_material" / "cross_material_evaluation.json").exists():
        (out_root / "final_technical_report.html").write_text(final_report(out_root), encoding="utf-8")
