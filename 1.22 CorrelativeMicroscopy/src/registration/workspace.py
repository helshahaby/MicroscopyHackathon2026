"""Reference-grid stacks: every channel of a field resampled onto one reference grid with its registration provenance.

Transform convention: a RegistrationResult's ``transform_world`` maps *reference-frame* world coordinates to the
moving channel's stage coordinates.  Chains compose by matrix product (ref → intermediate → moving).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..ingestion.loaders import Channel, Sample
from ..ingestion.metadata import FrameGeometry
from ..multimodal import eds as eds_mod
from .core import resample_to_frame
from .plans import RegistrationSet, eds_total_counts_channel


@dataclass
class GridStack:
    material: str
    field: str
    ref_key: str
    geometry: FrameGeometry
    layers: dict[str, np.ndarray] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    reg_sigma_um: dict[str, float] = field(default_factory=dict)
    reg_status: dict[str, str] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)
    native_pixel_um: dict[str, float] = field(default_factory=dict)
    extras: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.geometry.ny, self.geometry.nx)

    @property
    def pixel_um(self) -> float:
        return abs(self.geometry.pixel_x_um)

    def add(self, key: str, arr: np.ndarray, units: str, sigma: float, status: str, source: str, native_px: float):
        a = np.asarray(arr, np.float64)
        a.setflags(write=False)
        self.layers[key] = a
        self.units[key] = units
        self.reg_sigma_um[key] = float(sigma)
        self.reg_status[key] = status
        self.source[key] = source
        self.native_pixel_um[key] = float(native_px)

    def has(self, *keys) -> bool:
        return all(k in self.layers for k in keys)

    def provenance(self) -> list[dict]:
        return [{"layer": k, "units": self.units[k], "registration_status": self.reg_status[k],
                 "registration_sigma_um": self.reg_sigma_um[k], "native_pixel_um": self.native_pixel_um[k],
                 "source": self.source[k]} for k in self.layers]


def _T(res) -> Optional[np.ndarray]:
    return None if res is None else np.array(res.transform_world)


def _add_channel(gs: GridStack, ch: Channel, key: Optional[str] = None, T: Optional[np.ndarray] = None,
                 sigma: float = 0.0, status: str = "by_construction", order: int = 1):
    ref_shape = gs.shape
    arr = resample_to_frame(ch.data, ch.geometry, gs.geometry, ref_shape, transform=T, order=order)
    gs.add(key or ch.key, arr, ch.units, sigma, status, ch.source, abs(ch.geometry.pixel_x_um))


def downsample_channel(ch: Channel, factor: int, key: Optional[str] = None) -> Channel:
    """Block-mean downsampling with geometry adjusted for the first/last-pixel-centre convention."""
    a = np.asarray(ch.data, np.float64)
    H, W = a.shape
    h, w = H // factor, W // factor
    b = np.nanmean(a[: h * factor, : w * factor].reshape(h, factor, w, factor), axis=(1, 3)).astype(np.float32)
    g = ch.geometry
    off_x = (factor - 1) / 2 * g.pixel_x_um
    off_y = (factor - 1) / 2 * g.pixel_y_um
    ng = FrameGeometry(g.x_start + off_x, g.x_start + off_x + (w - 1) * factor * g.pixel_x_um,
                       g.y_start + off_y, g.y_start + off_y + (h - 1) * factor * g.pixel_y_um, w, h, g.rotation_deg,
                       g.source + f" (block-mean ×{factor})")
    b.setflags(write=False)
    return Channel(key or ch.key + f"_x{factor}", b, ng, ch.units, ch.modality, ch.source, ch.calibrated,
                   dict(ch.meta), ch.notes + [f"Block-mean downsampled ×{factor}."])


def build_brass(sample: Sample, rs: RegistrationSet) -> dict[str, GridStack]:
    f = sample.fields["main"]
    se = f.get("se")
    gs = GridStack("brass", "main", "se", se.geometry)
    for k in ("se", "bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW", "bsd_composition", "bsd_sfs_height"):
        _add_channel(gs, f.get(k))
    gs.add("bsd_sum", sum(np.asarray(f.get(f"bsd_{q}").data, float) for q in ("NE", "NW", "SE", "SW")),
           "a.u.", 0.0, "by_construction", "sum of bsd_NE/NW/SE/SW", abs(se.geometry.pixel_x_um))
    for k in ("afm_trace", "afm_retrace"):
        r = rs.get(f"{k}->sem_frame")
        if r is not None and r.status != "failed":
            _add_channel(gs, f.get(k), T=_T(r), sigma=r.sigma_um, status=r.status)
    # EDS: own-cube analysis on the EDS grid, then resampled with the EDS registration
    r = rs.get("eds->sem_frame")
    cube = f.eds_cube
    if cube is not None:
        comp = eds_mod.brass_composition_maps(cube.counts, cube.energy_eV)
        gs.extras["eds_native"] = {k: v for k, v in comp.items() if isinstance(v, np.ndarray)}
        gs.extras["eds_calibration"] = {"checks": comp["calibration_checks"], "correction": comp["energy_correction"],
                                        "fitted_resolution_fwhm_MnKa_eV": comp["fitted_resolution_fwhm_MnKa_eV"]}
        gs.extras["eds_geometry"] = cube.geometry
        T = _T(r) if (r is not None and r.status != "failed") else None
        sig = r.sigma_um if (r is not None and r.status != "failed") else float("nan")
        st = r.status if r is not None else "stage_coordinates_only"
        comp["CuZn_Ka_sum"] = comp["Cu_Ka"] + comp["Zn_Ka"]
        gs.extras["eds_native"]["CuZn_Ka_sum"] = comp["CuZn_Ka_sum"]
        for k in ("Cu_fraction_K", "Cu_fraction_K_sigma", "Cu_fraction_L", "Cu_fraction_L_sigma", "total_counts",
                  "Cu_Ka", "Zn_Ka", "CuZn_Ka_sum"):
            arr = resample_to_frame(comp[k], cube.geometry, gs.geometry, gs.shape, transform=T, order=1)
            gs.add(f"eds_{k}", arr, "counts" if k in ("total_counts", "Cu_Ka", "Zn_Ka", "CuZn_Ka_sum") else "intensity fraction",
                   sig, st, cube.source + f" (linear peak fit: {k})", abs(cube.geometry.pixel_x_um))
        gs.extras["eds_transform"] = T
    gs.notes.append("SE/BSD share one frame; AFM and EDS image-registered (see registration.json).")
    return {"main": gs}


def build_polymer(sample: Sample, rs: RegistrationSet) -> dict[str, GridStack]:
    out = {}
    for fname in ("fine", "broad"):
        f = sample.fields[fname]
        se = f.get("se")
        gs = GridStack("polymer", fname, "se", se.geometry)
        for k in ("se", "bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW", "bsd_composition", "bsd_sfs_height"):
            if k in f.channels:
                _add_channel(gs, f.get(k))
        gs.add("bsd_sum", sum(np.asarray(f.get(f"bsd_{q}").data, float) for q in ("NE", "NW", "SE", "SW")),
               "a.u.", 0.0, "by_construction", "sum of quadrants", abs(se.geometry.pixel_x_um))
        ra = rs.get(f"{fname}:afm_trace->sem_frame")
        if ra is not None and ra.status != "failed":
            for k in ("afm_trace", "afm_retrace"):
                if k in f.channels:
                    _add_channel(gs, f.get(k), T=_T(ra), sigma=ra.sigma_um, status=ra.status)
            chain_key = "fine:fire_topography->afm_frame" if fname == "fine" else "broad:fire_stiffness->afm_frame"
            rf = rs.get(chain_key)
            Tf = _T(ra) if rf is None or rf.status == "failed" else _T(rf) @ _T(ra)
            sf = ra.sigma_um if rf is None or rf.status == "failed" else float(np.hypot(ra.sigma_um, rf.sigma_um or 0))
            for k in ("fire_topography", "fire_stiffness", "fire_adhesion", "fire_error"):
                if k in f.channels:
                    _add_channel(gs, f.get(k), T=Tf, sigma=sf, status=ra.status)
        if fname == "fine" and f.eds_cube is not None:
            tot = eds_total_counts_channel(f)
            _add_channel(gs, tot, "eds_total_counts", T=None, sigma=float("nan"), status="stage_coordinates_only (image registration failed)")
            if "eds_Si" in f.channels:
                _add_channel(gs, f.get("eds_Si"), T=None, sigma=float("nan"), status="stage_coordinates_only (image registration failed)")
        out[fname] = gs
    return out


def build_wire(sample: Sample, rs: RegistrationSet) -> dict[str, GridStack]:
    out = {}
    f60, f20, f700 = sample.fields["field60"], sample.fields["field20"], sample.fields["overview700"]
    se = downsample_channel(f60.get("se"), 4, "se")
    gs = GridStack("superconducting_wire", "field60", "se", se.geometry)
    gs.add("se", se.data, se.units, 0.0, "reference", se.source + " (block-mean ×4 → 0.06 µm)", abs(se.geometry.pixel_x_um))
    gs.extras["se_full_resolution_pixel_um"] = abs(f60.get("se").geometry.pixel_x_um)
    re_ = rs.get("field60:eds_Nb->se60")
    for el in ("Cu", "Nb", "Sn", "Ta"):
        if f"eds_{el}" in f60.channels:
            # sparse event maps (Ta) use nearest-neighbour resampling to preserve counting statistics
            _add_channel(gs, f60.get(f"eds_{el}"), T=_T(re_) if re_ and re_.status != "failed" else None,
                         sigma=re_.sigma_um if re_ else float("nan"),
                         status=(re_.status if re_ else "stage_coordinates_only") + " (shared EDS acquisition; transform from Nb map)",
                         order=0 if el == "Ta" else 1)
    ra = rs.get("field20:afm_topography->se60")
    if ra is not None and ra.status != "failed":
        for k in ("afm_topography", "afm_phase"):
            _add_channel(gs, f20.get(k), T=_T(ra), sigma=ra.sigma_um, status=ra.status)
    gs.notes.append("'60 µm'-labelled AFM excluded from measurements (stated scan size inconsistent with content).")
    out["field60"] = gs

    se7 = f700.get("se")
    g7 = GridStack("superconducting_wire", "overview700", "se", se7.geometry)
    _add_channel(g7, se7, status="reference")
    for el in ("Cu", "Nb", "Sn", "C", "N", "O", "Al", "Si"):
        if f"eds_{el}" in f700.channels:
            _add_channel(g7, f700.get(f"eds_{el}"), sigma=float("nan"),
                         status="shared nominal coordinates (same experiment); image check inconclusive")
    g7.notes.append("Anisotropic pixels (0.701 × 0.675 µm); area/perimeter computed with both pitches.")
    out["overview700"] = g7
    return out


BUILDERS = {"brass": build_brass, "polymer": build_polymer, "superconducting_wire": build_wire}


def build_stacks(sample: Sample, rs: RegistrationSet) -> dict[str, GridStack]:
    return BUILDERS[sample.material](sample, rs)
