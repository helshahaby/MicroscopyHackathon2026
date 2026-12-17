"""Typed loaders for the three FusionScope datasets.

Every array is loaded read-only (``writeable=False``) so that no downstream step can silently modify source data.
Each Channel keeps its provenance (relative path), physical geometry from verified sidecar fields, units, and a
``calibrated`` flag that states whether the values carry physically meaningful units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile

from .metadata import (FrameGeometry, acquisition_summary, geometry_from_sidecar, load_json,
                       pipeline_components, region_correlated_flag, units_from_sidecar)

DEFAULT_RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

BRASS_ROOT = "FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass"
POLYMER_ROOT = "FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer"
WIRE_ROOT = "Wire_Dataset/data/Superconducting_Wire"
WIRE_SUPP_ROOT = "Wire_EDS_Supplement_20261215"


class DataIntegrityError(RuntimeError):
    """Raised when a required file is missing or unreadable."""


@dataclass
class Channel:
    key: str
    data: np.ndarray
    geometry: Optional[FrameGeometry]
    units: str
    modality: str
    source: str
    calibrated: bool = False
    meta: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[:2]

    @property
    def finite_fraction(self) -> float:
        return float(np.isfinite(self.data).mean())

    def summary(self) -> dict:
        d = np.asarray(self.data, dtype=np.float64)
        f = np.isfinite(d)
        return {
            "key": self.key, "modality": self.modality, "source": self.source, "units": self.units,
            "calibrated_units": self.calibrated, "shape": list(self.shape),
            "geometry": self.geometry.to_dict() if self.geometry else None,
            "finite_fraction": float(f.mean()),
            "min": float(d[f].min()) if f.any() else None, "max": float(d[f].max()) if f.any() else None,
            "notes": self.notes, "meta": self.meta,
        }


@dataclass
class EDSCube:
    """EDS spectrum image: counts[row, col, energy_bin] with an energy axis in eV."""
    key: str
    counts: np.ndarray            # memory-mapped, read-only
    energy_eV: np.ndarray
    geometry: Optional[FrameGeometry]
    source: str
    meta: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass
class Field:
    name: str
    description: str
    channels: dict[str, Channel] = field(default_factory=dict)
    eds_cube: Optional[EDSCube] = None
    reference_key: Optional[str] = None
    notes: list[str] = field(default_factory=list)

    def get(self, key: str) -> Optional[Channel]:
        return self.channels.get(key)

    def has(self, *keys: str) -> bool:
        return all(k in self.channels for k in keys)


@dataclass
class Sample:
    material: str
    display_name: str
    raw_root: Path
    fields: dict[str, Field] = field(default_factory=dict)
    provider_metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def channel_table(self) -> list[dict]:
        rows = []
        for fname, f in self.fields.items():
            for k, c in f.channels.items():
                s = c.summary()
                s["field"] = fname
                rows.append(s)
        return rows


# --------------------------------------------------------------------------------------------------------------
def _read_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise DataIntegrityError(f"Missing file: {path}")
    if path.suffix.lower() in (".tif", ".tiff"):
        a = tifffile.imread(path)
    elif path.suffix.lower() == ".npy":
        a = np.load(path, allow_pickle=False)
    else:
        raise DataIntegrityError(f"Unsupported array format: {path}")
    a = np.asarray(a, dtype=np.float32)
    a.setflags(write=False)
    return a


def _load_channel(raw: Path, rel: str, key: str, modality: str, calibrated: bool,
                  sidecar_rel: Optional[str] = None, geometry: Optional[FrameGeometry] = None,
                  units: Optional[str] = None, notes: Optional[list[str]] = None) -> Channel:
    p = raw / rel
    a = _read_array(p)
    sc = raw / (sidecar_rel or str(Path(rel).with_suffix(".json")))
    meta: dict = {}
    if sc.exists():
        m = load_json(sc)
        if geometry is None:
            geometry = geometry_from_sidecar(m, a.shape[:2])
        if units is None:
            units = units_from_sidecar(m)
        meta = {"acquisition": acquisition_summary(m), "region_is_correlated_flag": region_correlated_flag(m),
                "pipeline": [c["name"] for c in pipeline_components(m)]}
    nf = int((~np.isfinite(a)).sum())
    ch = Channel(key=key, data=a, geometry=geometry, units=units or "unknown", modality=modality,
                 source=rel, calibrated=calibrated, meta=meta, notes=list(notes or []))
    if nf:
        ch.notes.append(f"{nf} non-finite pixels in source ({nf / a.size:.2%})")
    if geometry is None:
        ch.notes.append("No physical geometry in sidecar; physical measurements unavailable for this channel.")
    return ch


def _optional(fn, warnings: list[str], *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except DataIntegrityError as e:
        warnings.append(str(e))
        return None


# --------------------------------------------------------------------------------------------------------------
def load_brass(raw: Path = DEFAULT_RAW) -> Sample:
    raw = Path(raw)
    R = BRASS_ROOT
    s = Sample("brass", "Duplex Cu–Zn brass", raw)
    sb = f"{R}/SEM_BSD_AFM"
    main = Field("main", "27.9 µm SE/BSD frame with overlapping 24 µm AFM scan and 40 µm EDS map",
                 reference_key="se")
    specs = [
        ("se", f"{sb}/sem_secondary_electron.tif", "SEM_SE", False),
        ("bsd_NE", f"{sb}/bsd_NE.tif", "BSD_quadrant", False),
        ("bsd_NW", f"{sb}/bsd_NW.tif", "BSD_quadrant", False),
        ("bsd_SE", f"{sb}/bsd_SE.tif", "BSD_quadrant", False),
        ("bsd_SW", f"{sb}/bsd_SW.tif", "BSD_quadrant", False),
        ("bsd_composition", f"{sb}/composition_processed.tif", "BSD_composition_reconstruction", False),
        ("bsd_sfs_height", f"{sb}/height_shape_from_shading_processed.tif", "BSD_height_reconstruction", False),
        ("afm_trace", f"{sb}/afm_height_trace_processed.tif", "AFM_topography", True),
        ("afm_retrace", f"{sb}/afm_height_retrace_processed.tif", "AFM_topography", True),
        ("afm_trace_acquired", f"{sb}/afm_height_trace_acquired.tif", "AFM_topography", True),
        ("afm_retrace_acquired", f"{sb}/afm_height_retrace_acquired.tif", "AFM_topography", True),
        ("eds_Cu", f"{R}/EDS/eds_Cu_element_map.tif", "EDS_element_map", False),
        ("eds_Zn", f"{R}/EDS/eds_Zn_element_map.tif", "EDS_element_map", False),
    ]
    for key, rel, mod, cal in specs:
        ch = _optional(_load_channel, s.warnings, raw, rel, key, mod, cal)
        if ch is not None:
            main.channels[key] = ch
    if "bsd_sfs_height" in main.channels:
        main.channels["bsd_sfs_height"].notes.append(
            "Vendor shape-from-shading output labelled µm; treated as a comparative reconstruction, not certified height.")
    for k in ("eds_Cu", "eds_Zn"):
        if k in main.channels:
            main.channels[k].notes.append(
                "Labelled '%' but values are ~1e-5; treated as relative map signal, not concentration.")
    # Provider-registered products (kept for comparison only, never as ground truth)
    for key, rel in [("provider_afm_trace_on_sem", f"{sb}/afm_height_trace_processed_feature_aligned_to_sem.npy"),
                     ("provider_eds_Cu_on_sem", f"{R}/EDS/eds_Cu_map_on_sem_grid.npy"),
                     ("provider_eds_Zn_on_sem", f"{R}/EDS/eds_Zn_map_on_sem_grid.npy")]:
        ch = _optional(_load_channel, s.warnings, raw, rel, key, "provider_registered_product",
                       key.startswith("provider_afm"), geometry=main.channels["se"].geometry)
        if ch is not None:
            ch.notes.append("Provider-resampled product (landmark/stage transform); used only for comparison.")
            main.channels[key] = ch
    # EDS spectrum image
    cube_p = raw / f"{R}/EDS/eds_spectral_cube_counts.npy"
    if cube_p.exists():
        counts = np.load(cube_p, mmap_mode="r")
        energy = np.load(raw / f"{R}/EDS/eds_spectral_energy_eV.npy")
        geo = main.channels["eds_Cu"].geometry if "eds_Cu" in main.channels else None
        ov = load_json(raw / f"{R}/metadata/EDS_overview_metadata.json")
        main.eds_cube = EDSCube("eds_cube", counts, energy, geo, f"{R}/EDS/eds_spectral_cube_counts.npy",
                                meta=ov)
    s.fields["main"] = main
    # Point spectrum
    try:
        s.provider_metadata["point_spectrum"] = {
            "counts": np.load(raw / f"{R}/EDS/eds_point_spectrum_counts.npy"),
            "energy_eV": np.load(raw / f"{R}/EDS/eds_point_spectrum_energy_eV.npy"),
            "meta": load_json(raw / f"{R}/EDS/eds_point_spectrum_counts.json"),
        }
    except FileNotFoundError as e:
        s.warnings.append(f"Point spectrum unavailable: {e}")
    for name in ("cross_modal_registration", "registration_assessment", "acquisition_metadata_SE_BSD_AFM"):
        p = raw / f"{R}/metadata/{name}.json"
        if p.exists():
            s.provider_metadata[name] = load_json(p)
    # Detector configuration decoded from the instrument pipeline
    bsd_meta = load_json(raw / f"{sb}/bsd_NE.json")
    s.provider_metadata["bsd_pipeline"] = pipeline_components(bsd_meta)
    for unusable in ("composition_raw.tif", "height_shape_from_shading_raw.tif"):
        a = _read_array(raw / f"{sb}/{unusable}")
        if not np.isfinite(a).any():
            s.warnings.append(f"{unusable} contains no finite values and is excluded.")
    return s


def load_polymer(raw: Path = DEFAULT_RAW) -> Sample:
    raw = Path(raw)
    R = POLYMER_ROOT
    s = Sample("polymer", "Phase-separated PS/LDPE on Si", raw)
    fs = f"{R}/fine_area/SEM_BSD_AFM"
    fine = Field("fine", "40 µm SE/BSD/EDS field with nominally nested 22 µm AFM/FIRE scans", reference_key="se")
    specs = [
        ("se", f"{fs}/sem_se_7p5kV.tif", "SEM_SE", False),
        ("se_15kV", f"{fs}/sem_se_15kV.tif", "SEM_SE", False),
        ("bsd_NE", f"{fs}/bsd_ne.tif", "BSD_quadrant", False),
        ("bsd_NW", f"{fs}/bsd_nw.tif", "BSD_quadrant", False),
        ("bsd_SE", f"{fs}/bsd_se.tif", "BSD_quadrant", False),
        ("bsd_SW", f"{fs}/bsd_sw.tif", "BSD_quadrant", False),
        ("bsd_composition", f"{fs}/bsd_composition.tif", "BSD_composition_reconstruction", False),
        ("bsd_sfs_height", f"{fs}/bsd_height_shape_from_shading.tif", "BSD_height_reconstruction", False),
        ("afm_trace", f"{fs}/afm_topography_trace_processed.tif", "AFM_topography", True),
        ("afm_retrace", f"{fs}/afm_topography_retrace_processed.tif", "AFM_topography", True),
        ("fire_topography", f"{fs}/fire_topography_trace_processed.tif", "AFM_FIRE", True),
        ("fire_stiffness", f"{fs}/fire_stiffness_trace.tif", "AFM_FIRE", False),
        ("fire_stiffness_retrace", f"{fs}/fire_stiffness_retrace.tif", "AFM_FIRE", False),
        ("fire_adhesion", f"{fs}/fire_adhesion_trace.tif", "AFM_FIRE", False),
        ("fire_adhesion_retrace", f"{fs}/fire_adhesion_retrace.tif", "AFM_FIRE", False),
        ("fire_error", f"{fs}/fire_error_trace.tif", "AFM_FIRE", True),
    ]
    for key, rel, mod, cal in specs:
        ch = _optional(_load_channel, s.warnings, raw, rel, key, mod, cal)
        if ch is not None:
            if key.startswith(("fire_stiffness", "fire_adhesion")):
                ch.notes.append("Uncalibrated deflection sensitivity: relative mechanical contrast only.")
            fine.channels[key] = ch
    ed = f"{R}/fine_area/EDS"
    for sym, z in [("Si", 14), ("Al", 13), ("N", 7), ("Zn", 30)]:
        ch = _optional(_load_channel, s.warnings, raw, f"{ed}/element_map_Z{z:02d}_{sym}.tif", f"eds_{sym}",
                       "EDS_element_map", False)
        if ch is not None:
            ch.notes.append("Weak/noisy polymer EDS; not chemical ground truth.")
            fine.channels[f"eds_{sym}"] = ch
    cube_p = raw / f"{ed}/eds_spectral_cube_counts.npy"
    if cube_p.exists():
        cm = load_json(raw / f"{ed}/eds_spectral_cube_counts.json")
        am = cm["acquisition_metadata"]
        x0, y0, w, h = am["scanXstart"], am["scanYstart"], am["scanW"], am["scanH"]
        geo = FrameGeometry(x0, x0 + w, y0, y0 + h, am["xCount"], am["yCount"], 0.0, "eds acquisition_metadata scan*")
        fine.eds_cube = EDSCube("eds_cube", np.load(cube_p, mmap_mode="r"),
                                np.load(raw / f"{ed}/eds_spectral_energy_eV.npy"), geo, f"{ed}/eds_spectral_cube_counts.npy",
                                meta=cm)
    s.fields["fine"] = fine

    bs = f"{R}/broad_area/SEM_BSD_AFM"
    broad = Field("broad", "34 µm SE/BSD field with nominally nested 22 µm AFM/FIRE scan (large boundary)",
                  reference_key="se")
    specs = [
        ("se", f"{bs}/sem_se_broad.tif", "SEM_SE", False),
        ("bsd_NE", f"{bs}/bsd_ne_broad.tif", "BSD_quadrant", False),
        ("bsd_NW", f"{bs}/bsd_nw_broad.tif", "BSD_quadrant", False),
        ("bsd_SE", f"{bs}/bsd_se_broad.tif", "BSD_quadrant", False),
        ("bsd_SW", f"{bs}/bsd_sw_broad.tif", "BSD_quadrant", False),
        ("bsd_composition", f"{bs}/bsd_composition_broad.tif", "BSD_composition_reconstruction", False),
        ("bsd_sfs_height", f"{bs}/bsd_height_broad.tif", "BSD_height_reconstruction", False),
        ("afm_trace", f"{bs}/afm_topography_trace.tif", "AFM_topography", True),
        ("afm_retrace", f"{bs}/afm_topography_retrace.tif", "AFM_topography", True),
        ("fire_stiffness", f"{bs}/fire_stiffness_trace.tif", "AFM_FIRE", False),
        ("fire_adhesion", f"{bs}/fire_adhesion_trace.tif", "AFM_FIRE", False),
    ]
    for key, rel, mod, cal in specs:
        ch = _optional(_load_channel, s.warnings, raw, rel, key, mod, cal)
        if ch is not None:
            broad.channels[key] = ch
    s.fields["broad"] = broad
    p = raw / f"{R}/metadata/registration_and_limitations.json"
    if p.exists():
        s.provider_metadata["registration_and_limitations"] = load_json(p)
    s.warnings.append("EDS maps Ne, Sc, Rh, Xe are implausible for PS/LDPE on Si and are not loaded (fit artefacts).")
    return s


def load_wire(raw: Path = DEFAULT_RAW, include_supplement: bool = True) -> Sample:
    raw = Path(raw)
    W = f"{WIRE_ROOT}/AFM_SEM_EDS"
    s = Sample("superconducting_wire", "Nb3Sn superconducting wire cross-section", raw)
    f60 = Field("field60", "Wire10 '60 µm' SE + EDS (Cu/Nb/Sn/Ta) field; EDS↔SE correspondence not established",
                reference_key="se")
    ch = _optional(_load_channel, s.warnings, raw, f"{W}/se_60um_4000px.tif", "se", "SEM_SE", False)
    if ch is not None:
        f60.channels["se"] = ch
    for el in ("Cu", "Nb", "Sn", "Ta"):
        ch = _optional(_load_channel, s.warnings, raw, f"{W}/eds_{el}_60um_1000px.tif", f"eds_{el}", "EDS_element_map", False)
        if ch is not None:
            ch.notes.append("Stored map intensity normalised 0–1 by the instrument; not concentration.")
            f60.channels[f"eds_{el}"] = ch
    ch = _optional(_load_channel, s.warnings, raw, f"{W}/afm_topography_retrace_60um_500px.tif", "afm_labelled_60um",
                   "AFM_topography", True)
    if ch is not None:
        ch.notes.append("Stated 60 µm scan size is inconsistent with image content (matches SE at ~20 µm FOV and "
                        "correlates r≈0.89 with the 20 µm AFM). Lateral measurements from this channel are not reported.")
        f60.channels["afm_labelled_60um"] = ch
    s.fields["field60"] = f60

    f20 = Field("field20", "Nested 20 µm AFM topography + phase (same scan)", reference_key="afm_topography")
    for key, rel, mod, cal in [("afm_topography", f"{W}/afm_topography_retrace_20um_500px.tif", "AFM_topography", True),
                               ("afm_phase", f"{W}/afm_phase_retrace_20um_500px.tif", "AFM_phase", False)]:
        ch = _optional(_load_channel, s.warnings, raw, rel, key, mod, cal)
        if ch is not None:
            if key == "afm_phase":
                ch.notes.append("AFM phase (rad) reflects tip–sample interaction (mechanics/adhesion/topography), "
                                "never direct chemical identification.")
            f20.channels[key] = ch
    s.fields["field20"] = f20

    f700 = Field("overview700", "Wire11 independent 700 × 674 µm SE/EDS overview (separate experiment)",
                 reference_key="se")
    ch = _optional(_load_channel, s.warnings, raw, f"{W}/se_700um_1000px.tif", "se", "SEM_SE", False)
    if ch is not None:
        f700.channels["se"] = ch
    for el in ("Cu", "Nb", "Sn", "C", "N", "O", "Al", "Si"):
        ch = _optional(_load_channel, s.warnings, raw, f"{W}/eds_{el}_700um_1000px.tif", f"eds_{el}", "EDS_element_map", False)
        if ch is not None:
            f700.channels[f"eds_{el}"] = ch
    f700.notes.append("Anisotropic pixels: 0.701 µm (x) × 0.675 µm (y); handled in all measurements.")
    s.fields["overview700"] = f700

    if include_supplement:
        S = WIRE_SUPP_ROOT
        for ring, se_key, maps in [("ring1_200um", "r01_sem_se", ["Cu", "Nb", "Sn", "Si", "O", "C", "Al", "Ti"]),
                                   ("ring2_440um", "r05_sem_se", ["Cu", "Nb", "Sn", "Si", "O", "C"])]:
            fr = Field(ring, f"Supplement {ring}: SE + EDS maps (cube on disk, loaded on demand)", reference_key="se")
            ch = _optional(_load_channel, s.warnings, raw, f"{S}/{ring}/{se_key}.tif", "se", "SEM_SE", False)
            if ch is not None:
                fr.channels["se"] = ch
            prefix = "r03" if ring.startswith("ring1") else "r06"
            for el in maps:
                ch = _optional(_load_channel, s.warnings, raw, f"{S}/{ring}/{prefix}_eds_{el}.tif", f"eds_{el}",
                               "EDS_element_map", False)
                if ch is not None:
                    fr.channels[f"eds_{el}"] = ch
            if ring.startswith("ring1"):
                fr.notes.append("Ring 1 EDS frame partially updated (actual_num_lines=10, mixed frame numbers).")
            s.fields[ring] = fr
    p = raw / f"{WIRE_ROOT}/metadata/dataset_metadata.json"
    if p.exists():
        s.provider_metadata["dataset_metadata"] = load_json(p)
    return s


LOADERS = {"brass": load_brass, "polymer": load_polymer, "superconducting_wire": load_wire}


def load_sample(material: str, raw: Path = DEFAULT_RAW) -> Sample:
    if material not in LOADERS:
        raise KeyError(f"Unknown material '{material}'. Options: {sorted(LOADERS)}")
    return LOADERS[material](raw)
