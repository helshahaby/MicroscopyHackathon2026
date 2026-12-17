import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data import SLOT, arr, fmt, heat, jload, select_material
from src.multimodal.bsd import metrics


def render():
    st.title("Demo 1 — BSD vs AFM")
    st.markdown("*What surface features are visible, how does BSD respond to them, and how closely do BSD-derived "
                "estimates agree with independent AFM measurements?*")
    m = select_material()
    if not m:
        return
    S = jload(m, "summary.json")
    fields = S.get("demo1_fields", [])
    if not fields:
        st.warning("This dataset has no four-quadrant BSD channels, so Demo 1 is not applicable. "
                   "(Brass and polymer support it.)")
        return
    field = st.sidebar.selectbox("Field", fields)
    d = jload(m, f"demo1_bsd_vs_afm_{field}.json")
    p = f"{field}__demo1__"
    r0, r1, c0, c1 = arr(m, f"{p}rect")
    g = arr(m, f"{field}__geometry")
    se = arr(m, f"{field}__layer__se")
    px = (g[1] - g[0]) / (se.shape[1] - 1)
    ext = (g[0] + c0 * px, g[0] + c1 * px, g[2] + r0 * px, g[2] + r1 * px)

    # ---- headline numbers
    gp = next((x for x in d["folds"] if x["model"] == "geometry_prior"), d["folds"][0])
    po = gp["pooled_out_of_fold"]
    hv = d["height_validation"]
    k = st.columns(5)
    k[0].metric("Slope r (∂z/∂x), held-out", fmt(po["gx"].get("pearson"), 2))
    k[1].metric("Slope r (∂z/∂y), held-out", fmt(po["gy"].get("pearson"), 2))
    k[2].metric("Height r (all pixels)", fmt(hv["all_valid"].get("pearson"), 2),
                help="BSD-derived relative height vs AFM after plane removal; out-of-fold slopes integrated.")
    lr = hv.get("local_relief_highpass_3um_excluding_mask", {})
    k[3].metric("Local relief r (λ<3 µm, excl. mask)", fmt(lr.get("pearson"), 2))
    vs = (d.get("vendor_sfs_validation") or {}).get("absolute_um", {})
    k[4].metric("Vendor SfS height r", fmt(vs.get("pearson"), 2),
                help=f"OLS slope AFM/SfS = {fmt(vs.get('ols_slope_truth_on_pred'), 3)} → vendor relief scale factor")

    st.subheader("1 · Four quadrants and directional contrast")
    t1, t2 = st.tabs(["Quadrants", "Combinations"])
    with t1:
        cs = st.columns(4)
        for c, q in zip(cs, ("NE", "NW", "SE", "SW")):
            c.plotly_chart(heat(arr(m, f"{field}__layer__bsd_{q}")[r0:r1 + 1, c0:c1 + 1], ext, title=f"BSD {q}", height=300),
                           width="stretch")
    with t2:
        cs = st.columns(4)
        for c, (kk, tt) in zip(cs, (("S", "Sum (gain-normalised)"), ("D_NE_SW", "(NE−SW)/(NE+SW)"),
                                    ("D_NW_SE", "(NW−SE)/(NW+SE)"), ("D_saddle", "(NE+SW−NW−SE)/ΣQ"))):
            c.plotly_chart(heat(arr(m, p + kk), ext, cmap="gray" if kk == "S" else "div", sym=kk != "S", title=tt, height=300),
                           width="stretch")
    az = pd.DataFrame([{"quadrant": q, "empirical azimuth (°)": round(v["empirical_compass_azimuth_deg"], 1),
                        "stored pipeline azimuth (°)": (d.get("azimuths_from_pipeline") or {}).get(q),
                        "azimuth implied by name (°)": v["nominal_compass_azimuth_deg"], "R²": round(v["r2"], 3)}
                       for q, v in d["azimuths"].items()])
    st.markdown("**Detector geometry measured, not assumed.** Each quadrant's relative excess is regressed on the AFM "
                "gradient; the direction of maximum response is its effective azimuth (compass convention, 0° = image right, "
                "90° = image up).")
    st.dataframe(az, hide_index=True, width="stretch")

    st.subheader("2 · BSD-derived geometry vs AFM (registered)")
    view = st.radio("Show", ["Heights", "Slopes ∂z/∂x", "Slopes ∂z/∂y", "Agreement map"], horizontal=True)
    cs = st.columns(3)
    if view == "Heights":
        for c, (kk, tt) in zip(cs, (("afm_height_levelled", "AFM (plane removed)"), ("bsd_height_levelled", "BSD-derived (relative)"),
                                    ("vendor_sfs_levelled", "Vendor SfS (plane removed)"))):
            a = arr(m, p + kk)
            if a is not None:
                c.plotly_chart(heat(a * 1000, ext, cmap="seq", title=tt, colorbar_title="nm", height=360), width="stretch")
    elif view.startswith("Slopes"):
        ax = "gx" if "x" in view.split()[-1] else "gy"
        cs[0].plotly_chart(heat(arr(m, f"{p}afm_{ax}"), ext, cmap="div", sym=True, title=f"AFM {ax}", height=360), width="stretch")
        cs[1].plotly_chart(heat(arr(m, f"{p}bsd_pred_{ax}"), ext, cmap="div", sym=True, title=f"BSD-predicted {ax} (held-out)", height=360), width="stretch")
        cs[2].plotly_chart(heat(arr(m, f"{p}bsd_pred_{ax}") - arr(m, f"{p}afm_{ax}"), ext, cmap="div", sym=True,
                                title="difference (same units: µm/µm)", height=360), width="stretch")
    else:
        cls = arr(m, p + "agreement_class").astype(float)
        cls[cls == 0] = np.nan
        f = heat(cls, ext, cmap=[[0, "#d9d9d9"], [0.33, SLOT[1]], [0.66, SLOT[3]], [1, SLOT[0]]], pct=(0, 100), height=420,
                 categorical=True)
        f.data[0].zmin, f.data[0].zmax = 1, 4
        f.data[0].colorbar = dict(tickvals=[1, 2, 3, 4], ticktext=["not testable", "disagree", "weak", "agree"])
        cs[0].plotly_chart(f, width="stretch")
        ag = d["agreement_summary"]
        cs[1].markdown(f"**Agreement** {ag['fraction_agree']:.0%} · weak {ag['fraction_weak']:.0%} · "
                       f"disagree {ag['fraction_disagree']:.0%} · not testable {ag['fraction_not_testable']:.0%}")
        cs[1].caption(ag["definition"])
        for r in d["agreement_regions"][:5]:
            cs[1].markdown(f"- **{r['region_id']}** {r['area_um2']:.1f} µm², local r {r['mean_local_r']:.2f}: "
                           + "; ".join(r["possible_reasons"]))
        rs = d["registration_sensitivity"]
        cs[2].markdown(f"**Registration sensitivity** (AFM shifted ±σ = {fmt(rs.get('sigma_um'))} µm): ∂z/∂x r ∈ "
                       f"{[round(x, 2) for x in rs.get('gx_pearson_range', [])]}, ∂z/∂y r ∈ "
                       f"{[round(x, 2) for x in rs.get('gy_pearson_range', [])]}")

    st.subheader("3 · Region of interest and line profile (computed live)")
    H, W = arr(m, p + "afm_height_levelled").shape
    c1_, c2_ = st.columns([1, 2])
    with c1_:
        st.markdown("**ROI (µm, stage)**")
        xr = st.slider("x range", float(ext[0]), float(ext[1]), (float(ext[0]), float(ext[1])), step=0.1)
        yr = st.slider("y range", float(ext[2]), float(ext[3]), (float(ext[2]), float(ext[3])), step=0.1)
        st.markdown("**Profile line (µm)**")
        mid_y = float((ext[2] + ext[3]) / 2)
        p0x = st.number_input("start x", value=float(ext[0]) + 0.5, step=0.5)
        p0y = st.number_input("start y", value=mid_y, step=0.5)
        p1x = st.number_input("end x", value=float(ext[1]) - 0.5, step=0.5)
        p1y = st.number_input("end y", value=mid_y, step=0.5)
    ci = lambda x: int(np.clip(round((x - ext[0]) / px), 0, W - 1))
    ri = lambda y: int(np.clip(round((y - ext[2]) / px), 0, H - 1))
    sl = (slice(ri(yr[0]), ri(yr[1]) + 1), slice(ci(xr[0]), ci(xr[1]) + 1))
    zA, zB = arr(m, p + "afm_height_levelled"), arr(m, p + "bsd_height_levelled")
    zV = arr(m, p + "vendor_sfs_levelled")
    mt = []
    for nm, pred, truth in (("BSD-derived height vs AFM (µm)", zB, zA), ("Vendor SfS vs AFM (µm)", zV, zA),
                            ("BSD ∂z/∂x vs AFM", arr(m, p + "bsd_pred_gx"), arr(m, p + "afm_gx")),
                            ("BSD ∂z/∂y vs AFM", arr(m, p + "bsd_pred_gy"), arr(m, p + "afm_gy"))):
        if pred is None:
            continue
        a, b = pred[sl], truth[sl]
        if nm.endswith("(µm)"):   # re-level both inside the ROI
            def lev(z):
                yy, xx = np.indices(z.shape)
                f = np.isfinite(z)
                if f.sum() < 10:
                    return z
                A = np.stack([xx[f], yy[f], np.ones(f.sum())], 1)
                c, *_ = np.linalg.lstsq(A, z[f], rcond=None)
                return z - (c[0] * xx + c[1] * yy + c[2])
            a, b = lev(a), lev(b)
        r = metrics(a, b)
        mt.append({"comparison": nm, **{kk: r.get(kk) for kk in ("n", "pearson", "spearman", "r2", "mae", "rmse")}})
    with c2_:
        st.markdown("**ROI statistics** (heights re-levelled inside the ROI; BSD heights are relative)")
        st.dataframe(pd.DataFrame(mt), hide_index=True, width="stretch")
        n = 400
        xs = np.linspace(p0x, p1x, n)
        ys = np.linspace(p0y, p1y, n)
        cc = np.clip(((xs - ext[0]) / px).astype(int), 0, W - 1)
        rr = np.clip(((ys - ext[2]) / px).astype(int), 0, H - 1)
        dist = np.hypot(xs - xs[0], ys - ys[0])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=("Height profile (nm)", "Slope along the line (µm/µm)"))
        for nm, a, col in (("AFM", zA, SLOT[0]), ("BSD-derived", zB, SLOT[1]), ("Vendor SfS", zV, SLOT[2])):
            if a is not None:
                fig.add_trace(go.Scatter(x=dist, y=1000 * a[rr, cc], name=nm, line=dict(color=col, width=2)), 1, 1)
        u = np.array([p1x - p0x, p1y - p0y])
        u = u / (np.linalg.norm(u) + 1e-12)
        for nm, gx, gy, col in (("AFM slope", arr(m, p + "afm_gx"), arr(m, p + "afm_gy"), SLOT[0]),
                                ("BSD slope", arr(m, p + "bsd_pred_gx"), arr(m, p + "bsd_pred_gy"), SLOT[1])):
            fig.add_trace(go.Scatter(x=dist, y=u[0] * gx[rr, cc] + u[1] * gy[rr, cc], name=nm,
                                     line=dict(color=col, width=2, dash="dot" if "BSD" in nm else None)), 2, 1)
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
        fig.update_xaxes(title="distance (µm)", row=2, col=1)
        st.plotly_chart(fig, width="stretch")
    show = heat(zA * 1000, ext, cmap="seq", title="AFM height with ROI and profile", height=380, colorbar_title="nm")
    show.add_shape(type="rect", x0=xr[0], x1=xr[1], y0=yr[0], y1=yr[1], line=dict(color=SLOT[1], width=2))
    show.add_trace(go.Scatter(x=[p0x, p1x], y=[p0y, p1y], mode="lines+markers", line=dict(color="#191919", width=2), name="profile"))
    st.plotly_chart(show, width="stretch")

    with st.expander("Validation details (all models, folds, controls)"):
        for mm in d["folds"]:
            st.markdown(f"**{mm['model']}** — pooled out-of-fold")
            st.json(mm["pooled_out_of_fold"], expanded=False)
            st.json([f["coefficients"] for f in mm["folds"]], expanded=False)
        st.markdown("**Height validation**")
        st.json(d["height_validation"], expanded=False)
        st.markdown("**Vendor shape-from-shading**")
        st.json(d.get("vendor_sfs_validation", {}), expanded=False)
        st.markdown("**Sum-signal and control combinations**")
        st.json({"sum": d["sum_signal_vs_height"], "saddle": d["saddle_control"], "raw": d["raw_correlations"]}, expanded=False)
        for n in d["notes"]:
            st.write("•", n)
    st.info("Interpretation rules: dimensionless BSD contrasts are never reported as heights. Heights shown as "
            "'BSD-derived' come from slopes calibrated against AFM on spatial blocks and evaluated on complementary blocks; "
            "they are relative (integration constant and tilt are unobservable).")
