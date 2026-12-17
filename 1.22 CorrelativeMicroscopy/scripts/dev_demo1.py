"""Developer check of the Demo 1 engine on brass (prints key metrics)."""
import json, sys
import numpy as np
sys.path.insert(0, ".")
from src.ingestion.loaders import load_brass
from src.registration.core import register_translation, apply_registration, resample_to_frame, translation_matrix
from src.multimodal.bsd import analyse_bsd_vs_afm
from src.multimodal.afm import trace_retrace_repeatability

s = load_brass(); f = s.fields["main"]; se = f.get("se"); afm = f.get("afm_trace")
r = register_translation(f.get("bsd_sfs_height"), afm, representation="highpass", work_pixel_um=0.0558,
                         highpass_um=1.0, n_boot=9, mov_scale=1.016)
A = apply_registration(afm, se, r); T = np.array(r.transform_world)
shift = lambda dx, dy: resample_to_frame(afm.data, afm.geometry, se.geometry, se.shape, translation_matrix(dx, dy) @ T)
pipe = {c["name"]: c["parameters"] for c in s.provider_metadata["bsd_pipeline"]}["Shape From Shading Height"]
az = {k: pipe[f"{k} Channel Azimuth"] for k in ["NE", "NW", "SE", "SW"]}
excl = None
if len(sys.argv) > 1:
    from scipy import ndimage as ndi
    S = sum(np.asarray(f.get("bsd_" + k).data, float) for k in ["NE", "NW", "SE", "SW"])
    Ss = ndi.gaussian_filter(np.nan_to_num(S, nan=np.nanmedian(S)), 3)
    m = Ss < np.percentile(Ss, 2); lab, n = ndi.label(m); sz = ndi.sum(m, lab, range(1, n + 1))
    excl = ndi.binary_dilation(lab == (np.argmax(sz) + 1), iterations=int(sys.argv[1]))
q = {k: f.get("bsd_" + k).data for k in ["NE", "NW", "SE", "SW"]}
res = analyse_bsd_vs_afm(q, A, se.geometry.pixel_x_um, vendor_sfs=f.get("bsd_sfs_height").data, afm_shift_fn=shift,
                         registration_sigma_um=r.sigma_um, azimuths_deg=az, exclude_mask=excl)
d = res.to_dict()
def rnd(o):
    if isinstance(o, dict): return {k: rnd(v) for k, v in o.items() if k not in ("ols_intercept",)}
    if isinstance(o, list): return [rnd(v) for v in o]
    if isinstance(o, float): return round(o, 3)
    return o
for m in d["folds"]:
    print("MODEL", m["model"]); print(" pooled", json.dumps(rnd(m["pooled_out_of_fold"])))
    for fo in m["folds"]: print("  ", fo["fold"], rnd(fo["coefficients"]), "gx r", round(fo["test_gx"]["pearson"], 3), "gy r", round(fo["test_gy"]["pearson"], 3), "neff", fo["n_eff_test"])
print("HEIGHT", json.dumps(rnd(d["height_validation"])))
print("VENDOR", json.dumps(rnd(d["vendor_sfs_validation"]))[:900])
print("REGSENS", rnd(d["registration_sensitivity"]).get("gx_pearson_range"), rnd(d["registration_sensitivity"]).get("gy_pearson_range"))
print("AGREE", rnd(d["agreement_summary"]));print("REGIONS", [(x["region_id"], round(x["area_um2"], 1), x["possible_reasons"]) for x in d["agreement_regions"][:6]])
