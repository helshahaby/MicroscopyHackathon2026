"""Per-material registration plans built on the generic engine in ``core``.

Only the *choice of channel pairs and search parameters* is material-specific; the algorithm is shared.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from scipy import ndimage as ndi

from ..ingestion.loaders import Channel, Sample
from .core import RegistrationResult, landmark_offset_um, register_translation, translation_matrix


def eds_total_counts_channel(field) -> Optional[Channel]:
    """Derived channel: total X-ray counts per pixel (sum over energy).  Composition-independent structure
    (e.g. the brass inclusion, polymer thickness via substrate attenuation) makes it a good registration target."""
    cube = field.eds_cube
    if cube is None:
        return None
    tot = np.asarray(cube.counts).sum(-1).astype(np.float32)
    tot.setflags(write=False)
    return Channel("eds_total_counts", tot, cube.geometry, "counts", "EDS_derived", cube.source + " (sum over energy)", True,
                   notes=["Derived: total counts over all energy bins."])


def dark_blob_centroid_world(img: np.ndarray, geom, sigma_px: float, pct: float = 1.5):
    a = np.asarray(img, float)
    a = ndi.gaussian_filter(np.nan_to_num(a, nan=np.nanmedian(a)), sigma_px)
    m = a < np.percentile(a, pct)
    lab, n = ndi.label(m)
    if n == 0:
        return None
    sz = ndi.sum(m, lab, range(1, n + 1))
    cy, cx = ndi.center_of_mass(lab == (np.argmax(sz) + 1))
    return geom.pixel_to_world(cx, cy)


@dataclass
class RegistrationSet:
    material: str
    results: dict[str, RegistrationResult] = field(default_factory=dict)
    by_construction: dict[str, str] = field(default_factory=dict)
    scale_scans: dict[str, list] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def get(self, name: str) -> Optional[RegistrationResult]:
        return self.results.get(name)

    def to_dict(self) -> dict:
        return {"material": self.material,
                "results": {k: v.to_dict() for k, v in self.results.items()},
                "by_construction": self.by_construction, "scale_scans": self.scale_scans, "notes": self.notes}


def scan_scale(ref, mov, scales, **kw) -> tuple[float, list]:
    """NCC peak vs moving-frame scale; returns parabola-refined best scale and the curve."""
    curve = []
    for s in scales:
        r = register_translation(ref, mov, mov_scale=float(s), n_boot=0, **kw)
        curve.append((float(s), float(abs(r.peak_ncc)) if np.isfinite(r.peak_ncc) else np.nan))
    c = np.array(curve)
    i = int(np.nanargmax(c[:, 1]))
    best = c[i, 0]
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1, 1], c[i, 1], c[i + 1, 1]
        d = y0 - 2 * y1 + y2
        if d < 0:
            best = c[i, 0] + 0.5 * (y0 - y2) / d * (c[1, 0] - c[0, 0])
    return float(best), curve


def _adopt_scale(rs: RegistrationSet, name: str, ref, mov, alt_ref, scales, min_gain=0.01, **kw) -> float:
    """Adopt a non-unity scale only if (a) NCC gain ≥ min_gain and (b) an independent reference agrees (±0.015)."""
    s1, c1 = scan_scale(ref, mov, scales, **kw)
    rs.scale_scans[f"{name}:{ref.key}"] = c1
    if alt_ref is None:
        return 1.0
    s2, c2 = scan_scale(alt_ref, mov, scales, **kw)
    rs.scale_scans[f"{name}:{alt_ref.key}"] = c2
    at1 = dict(c1).get(1.0, np.nan)
    gain = max(v for _, v in c1) - at1
    if gain >= min_gain and abs(s1 - s2) <= 0.015:
        s = round(0.5 * (s1 + s2), 4)
        rs.notes.append(f"{name}: scale {s:.4f} adopted (refs {ref.key}={s1:.4f}, {alt_ref.key}={s2:.4f}; NCC gain {gain:.3f}). "
                        "Interpreted as a ~{:.1f}% lateral calibration mismatch between instruments.".format(abs(s - 1) * 100))
        return s
    rs.notes.append(f"{name}: scale kept at metadata value (refs disagree or gain {gain:.3f} < {min_gain}).")
    return 1.0


def register_brass(sample: Sample, fast: bool = False) -> RegistrationSet:
    rs = RegistrationSet("brass")
    f = sample.fields["main"]
    for k in ("bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW", "bsd_composition", "bsd_sfs_height"):
        rs.by_construction[f"se<->{k}"] = "Same SEM frame and stored scan coordinates (direct pixel correspondence)."
    ref, alt = f.get("bsd_sfs_height"), f.get("se")
    kw = dict(representation="highpass", work_pixel_um=0.0558, highpass_um=1.0)
    scales = [1.0] if fast else [0.98, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05]
    s = _adopt_scale(rs, "afm_trace->sem", ref, f.get("afm_trace"), None if fast else alt, scales, **kw)
    for mk in ("afm_trace", "afm_retrace"):
        r = register_translation(ref, f.get(mk), mov_scale=s, n_boot=9, pair_name=f"{mk}->sem_frame", **kw)
        # Cross-check with SE as an alternative reference (independent of the BSD reconstruction)
        r2 = register_translation(alt, f.get(mk), mov_scale=s, n_boot=0, **kw)
        dd = float(np.hypot(*np.subtract(r.world_offset_um, r2.world_offset_um)))
        r.comparison["alt_reference_se_offset_um"] = r2.world_offset_um
        r.comparison["alt_reference_disagreement_um"] = dd
        if dd > max(3 * (r.sigma_um or 0), 0.3):
            r.notes.append(f"SE-referenced solution differs by {dd:.2f} µm; registration uncertainty inflated.")
            if r.bootstrap_sigma_um is not None:
                r.bootstrap_sigma_um = (float(np.hypot(r.bootstrap_sigma_um[0], dd / 2)), float(np.hypot(r.bootstrap_sigma_um[1], dd / 2)))
        prov = sample.provider_metadata.get("cross_modal_registration", {}).get("afm_to_sem")
        if prov:
            po = landmark_offset_um(f.get("se").geometry, tuple(prov["anchor_sem_xy_pixels"]), f.get(mk).geometry,
                                    tuple(prov["anchor_afm_xy_pixels"]))
            r.comparison["provider_landmark_offset_um"] = po
            r.comparison["difference_to_provider_um"] = float(np.hypot(*np.subtract(r.world_offset_um, po)))
        rs.results[r.pair] = r
    # EDS: total-count map (composition-independent; inclusion appears dark) → SEM frame, two references,
    # plus an independent landmark (inclusion centroid) check.  σ from the spread of the independent estimates.
    tot = eds_total_counts_channel(f)
    if tot is not None:
        ests = {}
        res = {}
        for rk in ("bsd_composition", "se"):
            rr = register_translation(f.get(rk), tot, representation="highpass", work_pixel_um=0.2245, highpass_um=4.0,
                                      search_um=6.0, n_boot=0, pair_name=f"eds->sem_frame[{rk}]")
            res[rk] = rr
            ests[f"ncc_{rk}"] = rr.world_offset_um
        c_eds = dark_blob_centroid_world(tot.data, tot.geometry, 0.7)
        for rk, sg in (("bsd_composition", 4), ("se", 4)):
            c_ref = dark_blob_centroid_world(f.get(rk).data, f.get(rk).geometry, sg)
            if c_eds and c_ref:
                ests[f"centroid_{rk}"] = (c_eds[0] - c_ref[0], c_eds[1] - c_ref[1])
        best = res["bsd_composition"]
        E = np.array(list(ests.values()))
        ncc_mean = np.mean([ests["ncc_bsd_composition"], ests["ncc_se"]], 0)
        spread = E.std(0, ddof=1) if len(E) > 1 else np.array([np.nan, np.nan])
        floor = 0.5 * abs(tot.geometry.pixel_x_um)
        best.world_offset_um = (float(ncc_mean[0]), float(ncc_mean[1]))
        best.transform_world = translation_matrix(*ncc_mean).tolist()
        best.bootstrap_sigma_um = (float(max(spread[0], floor)), float(max(spread[1], floor)))
        best.bootstrap_n, best.bootstrap_n_agree = len(E), int((np.hypot(*(E - ncc_mean).T) < 2 * abs(tot.geometry.pixel_x_um)).sum())
        best.pair = "eds->sem_frame"
        best.moving = "eds (all maps and cube; registered via total counts)"
        best.comparison = {"independent_estimates_um": {k: [float(v[0]), float(v[1])] for k, v in ests.items()},
                           "stage_coordinate_error_um": float(np.hypot(*ncc_mean)),
                           "provider_eds_on_sem_product": "stage coordinates only (no displacement) — misaligned by this amount"}
        best.status = "reliable" if best.bootstrap_n_agree == len(E) and min(r.peak_z for r in res.values()) > RELIABLE_Z_EDS else "uncertain"
        best.method = "masked NCC on EDS total counts (2 references) + inclusion-centroid landmark; σ = spread of estimates"
        rs.results[best.pair] = best
    return rs


def register_polymer(sample: Sample, fast: bool = False) -> RegistrationSet:
    rs = RegistrationSet("polymer")
    for fname in ("fine", "broad"):
        f = sample.fields[fname]
        for k in ("bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW", "bsd_composition", "bsd_sfs_height"):
            if k in f.channels:
                rs.by_construction[f"{fname}:se<->{k}"] = "Same SEM/BSD frame dimensions and stored scan coordinates."
        ref = f.get("bsd_sfs_height")
        kw = dict(representation="highpass", work_pixel_um=0.06, highpass_um=1.5, search_um=8.0)
        r = register_translation(ref, f.get("afm_trace"), n_boot=9, pair_name=f"{fname}:afm_trace->sem_frame", **kw)
        r2 = register_translation(f.get("bsd_composition"), f.get("afm_trace"), n_boot=0, **kw)
        r.comparison["alt_reference_bsd_composition_offset_um"] = r2.world_offset_um
        r.comparison["alt_reference_disagreement_um"] = float(np.hypot(*np.subtract(r.world_offset_um, r2.world_offset_um)))
        rs.results[r.pair] = r
        if fname == "fine":
            r = register_translation(f.get("afm_trace"), f.get("fire_topography"), representation="highpass",
                                     work_pixel_um=0.0441, highpass_um=1.5, search_um=6.0, n_boot=9,
                                     pair_name="fine:fire_topography->afm_frame")
            rs.results[r.pair] = r
            if "se_15kV" in f.channels:
                r = register_translation(f.get("se"), f.get("se_15kV"), representation="highpass",
                                         work_pixel_um=0.04, highpass_um=1.5, search_um=3.0, n_boot=4,
                                         pair_name="fine:se_15kV->se")
                rs.results[r.pair] = r
            tot = eds_total_counts_channel(f)
            if tot is not None:
                for rk in ("bsd_composition", "se"):
                    r = register_translation(f.get(rk), tot, representation="highpass", work_pixel_um=0.2222,
                                             highpass_um=4.0, search_um=6.0, n_boot=0,
                                             pair_name=f"fine:eds->sem_frame[{rk}]")
                    r.notes.append("Polymer EDS is weak (Si substrate dominated); failure is reported, never forced.")
                    rs.results[r.pair] = r
        else:
            r = register_translation(f.get("afm_trace"), f.get("fire_stiffness"), representation="highpass",
                                     work_pixel_um=0.0441, highpass_um=1.5, search_um=3.0, n_boot=0,
                                     pair_name="broad:fire_stiffness->afm_frame")
            rs.results[r.pair] = r
    return rs


def register_wire(sample: Sample, fast: bool = False) -> RegistrationSet:
    rs = RegistrationSet("superconducting_wire")
    f60, f20, f700 = sample.fields["field60"], sample.fields["field20"], sample.fields["overview700"]
    se = f60.get("se")
    rs.by_construction["field20:afm_topography<->afm_phase"] = "Same AFM scan (topography and phase channels)."
    r = register_translation(se, f20.get("afm_topography"), representation="highpass", work_pixel_um=0.06,
                             highpass_um=1.5, n_boot=9, pair_name="field20:afm_topography->se60")
    r.comparison["stage_coordinate_offset_note"] = ("offset relative to stored stage coordinates of the 20 µm AFM; "
                                                    "AFM is nested in the 60 µm field by metadata")
    rs.results[r.pair] = r
    # "60 µm"-labelled AFM: estimate the scale actually supported by the image content
    if "afm_labelled_60um" in f60.channels:
        mov = f60.get("afm_labelled_60um")
        best, curve = scan_scale(se, mov, [0.28, 0.30, 0.32, 0.333, 0.34, 0.36, 0.38, 0.5, 0.75, 1.0],
                                 representation="highpass", work_pixel_um=0.06, highpass_um=1.5)
        rs.scale_scans["afm_labelled_60um:se"] = curve
        r = register_translation(se, mov, representation="highpass", work_pixel_um=0.06, highpass_um=1.5,
                                 mov_scale=best, n_boot=9, pair_name="field60:afm_labelled_60um->se60 (scale-corrected)")
        r.comparison["best_scale_vs_stated"] = best
        r.comparison["implied_fov_um"] = 60.0 * best
        r.comparison["ncc_at_stated_scale"] = dict(curve).get(1.0)
        r.notes.append(f"Image content supports a FOV of ≈{60 * best:.1f} µm rather than the stated 60 µm.")
        rs.results[r.pair] = r
        r3 = register_translation(f20.get("afm_topography"), mov, representation="highpass", work_pixel_um=0.04,
                                  highpass_um=1.5, mov_scale=best, n_boot=0, pair_name="afm_labelled_60um->afm20")
        rs.results[r3.pair] = r3
    # EDS 60 µm field vs SE: tested at stated scale; failure is reported, not forced
    for el in ("Nb", "Cu"):
        r = register_translation(se, f60.get(f"eds_{el}"), representation="highpass", work_pixel_um=0.06,
                                 highpass_um=1.5, n_boot=4, pair_name=f"field60:eds_{el}->se60")
        rs.results[r.pair] = r
    rs.notes.append("A wider exploratory scale sweep (0.1×–12×) of EDS-60 vs SE-60 found no significant match "
                    "(max |NCC| 0.16); see dataset_analysis_report.md §4.")
    # Overview: SE vs EDS (same experiment, shared nominal coordinates)
    r = register_translation(f700.get("se"), f700.get("eds_Cu"), representation="gradmag", work_pixel_um=1.4,
                             highpass_um=40.0, search_um=40.0, n_boot=4, pair_name="overview700:eds_Cu->se700")
    rs.results[r.pair] = r
    rs.notes.append("Overview (Wire11) and fine field (Wire10) are separate experiments and are never registered to each other.")
    return rs


RELIABLE_Z_EDS = 8.0

PLANS = {"brass": register_brass, "polymer": register_polymer, "superconducting_wire": register_wire}


def register_sample(sample: Sample, fast: bool = False) -> RegistrationSet:
    return PLANS[sample.material](sample, fast=fast)
