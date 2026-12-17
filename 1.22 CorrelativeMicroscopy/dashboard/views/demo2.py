import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import SLOT, arr, extent, fmt, heat, jload, select_material
from src.multimodal.interpretation import interpret


def _crop(m, field, key, bbox, pad):
    a = arr(m, f"{field}__layer__{key}")
    if a is None:
        return None, None
    r0, c0, r1, c1 = bbox
    H, W = a.shape
    sl = (slice(max(r0 - pad, 0), min(r1 + pad, H)), slice(max(c0 - pad, 0), min(c1 + pad, W)))
    return a[sl], sl


def render():
    st.title("Demo 2 — Find a Feature")
    st.markdown("Features are found automatically; each explanation is generated **from measured numbers**. "
                "Exclude channels to challenge the interpretation — it is recomputed live.")
    m = select_material()
    if not m:
        return
    feats = jload(m, "features.json") or []
    recs = jload(m, "recommendations.json") or []
    rank = {r["feature_id"]: r["rank"] for r in recs}
    S = jload(m, "summary.json")
    field = st.sidebar.selectbox("Field", list(S["fields"]))
    F = sorted([f for f in feats if f["field"] == field], key=lambda f: rank.get(f["feature_id"], 1e9))
    types = sorted({f["feature_type"] for f in F})
    tsel = st.sidebar.multiselect("Feature types", types, default=types)
    F = [f for f in F if f["feature_type"] in tsel]
    if not F:
        st.warning("No features of the selected types.")
        return
    lab = lambda f: f"{f['feature_id']} · {f['feature_type']} · {f['area_um2']:.2f} µm² (priority rank {rank.get(f['feature_id'], '–')})"
    f = st.selectbox("Feature (ordered by priority)", F, format_func=lab)

    # --- map with all features
    ext = extent(m, field)
    base = heat(arr(m, f"{field}__layer__se"), ext, title="SE with detected features (click a marker's ID to select above)", height=480)
    xs = [g["centroid_x_um"] for g in F]
    ys = [g["centroid_y_um"] for g in F]
    base.add_trace(go.Scatter(x=xs, y=ys, mode="markers", marker=dict(size=6, color=SLOT[0], line=dict(color="white", width=1)),
                              text=[g["feature_id"] for g in F], hovertemplate="%{text}<extra></extra>", name="features"))
    base.add_trace(go.Scatter(x=[f["centroid_x_um"]], y=[f["centroid_y_um"]], mode="markers",
                              marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=SLOT[1], width=3)), name="selected"))
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(base, width="stretch")
    with c2:
        st.markdown(f"### {f['feature_id']}")
        st.caption(f"{f['feature_type']} — candidate: {f['candidate_interpretation']}")
        g = st.columns(2)
        g[0].metric("Area (µm²)", fmt(f["area_um2"]))
        g[1].metric("Equiv. diameter (µm)", fmt(f["equivalent_diameter_um"]))
        g[0].metric("Aspect ratio", fmt(f["aspect_ratio"]))
        g[1].metric("Circularity", fmt(f["circularity"]))
        a = f.get("afm", {})
        if a.get("status") == "measured":
            g[0].metric("AFM Δh vs surround (nm)", f"{1000 * a['height_difference_um']:+.1f}",
                        help=f"± {1000 * a['height_difference_total_uncertainty_um']:.1f} nm incl. registration")
            g[1].metric("Local Sq (nm)", fmt(1000 * (a.get("local_Sq_um_plane_removed") or np.nan)))
        else:
            st.caption(f"AFM: {a.get('reason', 'unavailable')}")
        st.caption(f"Stage coordinates ({f['centroid_x_um']:.2f}, {f['centroid_y_um']:.2f}) µm · detection reproducibility "
                   f"{fmt(f.get('detection_confidence'), 2)} · area CV {fmt(f.get('area_cv'), 2)}")

    # --- channel crops (synchronised extent)
    st.subheader("Evidence, channel by channel")
    pad = max(int(0.6 * max(f["bbox_px"][2] - f["bbox_px"][0], f["bbox_px"][3] - f["bbox_px"][1]) if "bbox_px" in f else 40), 25)
    layers = [k for k in ("se", "bsd_sum", "bsd_composition", "bsd_NE", "bsd_SW", "bsd_sfs_height", "afm_trace", "afm_topography",
                          "afm_phase", "eds_Cu_fraction_L", "eds_CuZn_Ka_sum", "eds_Nb", "eds_Cu", "eds_Sn", "fire_stiffness",
                          "fire_adhesion", "bsd_height_estimate") if arr(m, f"{field}__layer__{k}") is not None]
    sel = st.multiselect("Channels to inspect", layers, default=layers[:6])
    lbl = None
    feat_full = next((x for x in feats if x["feature_id"] == f["feature_id"]), f)
    cols = st.columns(3)
    r0 = int(f["centroid_row_px"]); c0 = int(f["centroid_col_px"])
    half = int(max(np.sqrt(f["area_um2"]) / (ext[1] - ext[0]) * arr(m, f"{field}__layer__se").shape[1] * 1.5, 30))
    bbox = (r0 - half, c0 - half, r0 + half, c0 + half)
    for i, k in enumerate(sel):
        crop, sl = _crop(m, field, k, bbox, 0)
        if crop is None:
            continue
        g = arr(m, f"{field}__geometry")
        px = (g[1] - g[0]) / (arr(m, f"{field}__layer__se").shape[1] - 1)
        e = (g[0] + sl[1].start * px, g[0] + (sl[1].stop - 1) * px, g[2] + sl[0].start * px, g[2] + (sl[0].stop - 1) * px)
        cm = "seq" if k.startswith(("afm", "eds", "fire", "bsd_height")) else "gray"
        fig = heat(crop, e, cmap=cm, title=k, height=300, stride=1)
        cols[i % 3].plotly_chart(fig, width="stretch")

    # --- contrast table
    rows = []
    for k, c in f["contrasts"].items():
        if c.get("status") == "measured":
            rows.append({"channel": k, "Δ vs surround": c["difference"], "z": c["z"], "units": c.get("units", ""),
                         "registration": c.get("registration_status", ""), "reg σ (µm)": c.get("registration_sigma_um")})
        else:
            rows.append({"channel": k, "Δ vs surround": None, "z": None, "units": "", "registration": c.get("status"), "reg σ (µm)": None})
    df = pd.DataFrame(rows)
    st.markdown("**Quantitative contrast vs a surrounding annulus** (z uses independent native pixels; oversampled channels "
                "cannot inflate significance)")
    st.dataframe(df, hide_index=True, width="stretch")
    dm = df.dropna(subset=["z"])
    if len(dm):
        fz = go.Figure(go.Bar(x=dm["z"].clip(-40, 40), y=dm["channel"], orientation="h", marker_color=SLOT[0],
                              text=[f"{z:.1f}" for z in dm["z"]], textposition="outside"))
        fz.add_vline(x=3, line_dash="dot", line_color="#666"); fz.add_vline(x=-3, line_dash="dot", line_color="#666")
        fz.update_layout(height=26 * len(dm) + 80, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="contrast z (clipped ±40)")
        st.plotly_chart(fz, width="stretch")
    scr = f.get("eds_roi_screen")
    if scr and scr.get("status") == "ok":
        with st.expander("EDS ROI spectrum screen (feature vs surround, existing spectrum image)", expanded=True):
            L = pd.DataFrame([{"line": k, **v} for k, v in scr["lines"].items()])
            st.dataframe(L[["line", "energy_eV", "inside_per_1e6", "surround_per_1e6", "z", "overlap_warning"]], hide_index=True,
                         width="stretch")
            st.caption(f"{scr['counts_per_pixel_inside']:.0f} vs {scr['counts_per_pixel_surround']:.0f} counts/pixel. {scr['note']}")

    # --- interpretation, challengeable
    st.subheader("Scientific interpretation")
    all_ch = sorted({e["channel"] for lat in ("C", "T") for e in feat_full["interpretation"]["evidence"][lat]
                     if e["status"] == "measured"})
    hidden = st.multiselect("Challenge: treat these channels as not acquired", all_ch, default=[])
    it = interpret(feat_full, hidden=tuple(hidden)) if hidden else feat_full["interpretation"]
    h = it["hypotheses"]
    fh = go.Figure(go.Bar(x=list(h.values()), y=[k.replace("_", " ") for k in h], orientation="h",
                          marker_color=[SLOT[1] if k == it["best_hypothesis"] else "#9cc4f2" for k in h],
                          text=[f"{v:.2f}" for v in h.values()], textposition="outside"))
    fh.update_layout(height=200, margin=dict(l=10, r=40, t=10, b=10), xaxis=dict(range=[0, 1.15], title="heuristic weight"))
    a1, a2 = st.columns([2, 3])
    a1.plotly_chart(fh, width="stretch")
    a1.caption(f"P(material differs) {it['p_C']:.2f} · P(topography differs) {it['p_T']:.2f} · entropy {it['entropy_bits']:.2f} bits · "
               f"evidence quality {it['evidence_quality']:.2f} — heuristic, not calibrated probabilities")
    with a2:
        for kk, v in it["narrative"].items():
            st.markdown(f"**{kk}** — {v}")
    ev = pd.DataFrame([{"latent": lat, **{k: e.get(k) for k in ("channel", "status", "weight", "z", "llr", "positive_evidence_only", "description")}}
                       for lat in ("C", "T") for e in it["evidence"][lat]])
    with st.expander("Evidence ledger (log-odds contributions; missing channels contribute 0)"):
        st.dataframe(ev, hide_index=True, width="stretch")
    if hidden:
        st.info(f"Recomputed without {', '.join(hidden)}: best hypothesis changed from "
                f"**{feat_full['interpretation']['best_hypothesis']}** to **{it['best_hypothesis']}**."
                if it["best_hypothesis"] != feat_full["interpretation"]["best_hypothesis"] else
                f"Recomputed without {', '.join(hidden)}: the most supported hypothesis is unchanged "
                f"({it['best_hypothesis']}); entropy {feat_full['interpretation']['entropy_bits']:.2f} → {it['entropy_bits']:.2f} bits.")
