"""Single registry of every model input, tagged by provenance.

Provenance categories (used verbatim in the report):

* ``dataset``     – read from the starter-package files at run time.
* ``benchmark``   – published value quoted by the challenge (start-here.html).
* ``literature``  – material property from the literature (range given).
* ``assumption``  – modelling choice or unknown quantity with an assumed range.
* ``calibrated``  – fitted to the CW reference (computed in thermal_model).
* ``derived``     – computed from the above (computed in thermal_model).

Nothing here is a model *result*; results are produced by ``run_analysis.py``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from . import data_io


@dataclass(frozen=True)
class Parameter:
    name: str
    central: float
    low: float
    high: float
    unit: str
    kind: str
    source: str

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Dataset values (starter package). Pulled from the metadata rows S1-c and S2-c.
# --------------------------------------------------------------------------------------

def dataset_parameters() -> dict[str, Parameter]:
    g = data_io.metadata_record("S1-c")  # graphene, 9.2 mW
    m = data_io.metadata_record("S2-c")  # MoSe2,   9.2 mW
    for col in ("laser_wavelength_nm", "reported_spot_a_um", "reported_spot_b_um",
                "grid_tilt_deg", "grid_hole_diameter_um", "grid_hole_pitch_um",
                "grid_membrane_thickness_nm", "grid_window_width_mm",
                "estimated_initial_precursor_absorptance_at_785nm_pct",
                "estimated_grid_absorptance_at_785nm_pct"):
        if g[col] != m[col]:
            raise ValueError(f"S1-c and S2-c disagree on {col}; model assumes shared setup")
    src_g, src_m = "metadata S1-c", "metadata S2-c"
    a, b = float(g.reported_spot_a_um), float(g.reported_spot_b_um)
    P = {
        "T0": Parameter("Starting temperature", 298.0, 298.0, 298.0, "K", "dataset",
                        "start-here.html ('starting at 298 K')"),
        "P_inc": Parameter("Reported laser power (nominal pulse-on)", float(g.reported_laser_power_mW),
                           float(g.reported_laser_power_mW), float(g.reported_laser_power_mW), "mW",
                           "dataset", f"{src_g}/{src_m}; specimen-plane power column is empty"),
        "tp_published": Parameter("Published pulse width", float(g.pulse_width_ms), float(g.pulse_width_ms),
                                  float(g.pulse_width_ms), "ms", "dataset", src_g),
        "rep_rate": Parameter("Repetition rate", float(g.repetition_rate_Hz), float(g.repetition_rate_Hz),
                              float(g.repetition_rate_Hz), "Hz", "dataset", src_g),
        "pulses_per_step": Parameter("Pulses per power step", float(g.protocol_pulses_per_power_step),
                                     float(g.protocol_pulses_per_power_step),
                                     float(g.protocol_pulses_per_power_step), "-", "dataset", src_g),
        "wavelength": Parameter("Laser wavelength", float(g.laser_wavelength_nm), float(g.laser_wavelength_nm),
                                float(g.laser_wavelength_nm), "nm", "dataset", src_g),
        # The larger reported radius is assigned to y (wx = 3.7 µm, wy = 5.2 µm).
        "wx": Parameter("Beam 1/e^2 radius, x", min(a, b), 0.9 * min(a, b), 1.1 * min(a, b), "um",
                        "dataset", f"{src_g} (±10 % range is an assumption)"),
        "wy": Parameter("Beam 1/e^2 radius, y", max(a, b), 0.9 * max(a, b), 1.1 * max(a, b), "um",
                        "dataset", f"{src_g} (±10 % range is an assumption)"),
        "tilt": Parameter("Sample tilt", float(g.grid_tilt_deg), float(g.grid_tilt_deg), float(g.grid_tilt_deg),
                          "deg", "dataset", src_g),
        "A_graphene": Parameter("Graphene absorptance @785 nm",
                                float(g.estimated_substrate_absorptance_at_785nm_pct_low) / 100,
                                float(g.estimated_substrate_absorptance_at_785nm_pct_low) / 100,
                                float(g.estimated_substrate_absorptance_at_785nm_pct_high) / 100, "-",
                                "dataset", src_g),
        "A_MoSe2": Parameter("MoSe2 absorptance @785 nm",
                             0.5 * (float(m.estimated_substrate_absorptance_at_785nm_pct_low)
                                    + float(m.estimated_substrate_absorptance_at_785nm_pct_high)) / 100,
                             float(m.estimated_substrate_absorptance_at_785nm_pct_low) / 100,
                             float(m.estimated_substrate_absorptance_at_785nm_pct_high) / 100, "-",
                             "dataset", src_m),
        "A_precursor": Parameter("Initial WSex precursor absorptance @785 nm",
                                 float(g.estimated_initial_precursor_absorptance_at_785nm_pct) / 100,
                                 float(g.estimated_initial_precursor_absorptance_at_785nm_pct) / 100 - 0.01,
                                 float(g.estimated_initial_precursor_absorptance_at_785nm_pct) / 100 + 0.01,
                                 "-", "dataset", f"{src_g} (±1 %-point range is an assumption)"),
        "A_grid": Parameter("SiNx grid absorptance @785 nm",
                            float(g.estimated_grid_absorptance_at_785nm_pct) / 100,
                            float(g.estimated_grid_absorptance_at_785nm_pct) / 100,
                            float(g.estimated_grid_absorptance_at_785nm_pct) / 100, "-", "dataset", src_g),
        "hole_d": Parameter("Grid hole diameter", float(g.grid_hole_diameter_um), float(g.grid_hole_diameter_um),
                            float(g.grid_hole_diameter_um), "um", "dataset", src_g),
        "hole_pitch": Parameter("Grid hole pitch", float(g.grid_hole_pitch_um), float(g.grid_hole_pitch_um),
                                float(g.grid_hole_pitch_um), "um", "dataset", src_g),
        "t_SiNx": Parameter("SiNx membrane thickness", float(g.grid_membrane_thickness_nm),
                            float(g.grid_membrane_thickness_nm), float(g.grid_membrane_thickness_nm), "nm",
                            "dataset", src_g),
        "window_w": Parameter("Grid window width", float(g.grid_window_width_mm), float(g.grid_window_width_mm),
                              float(g.grid_window_width_mm), "mm", "dataset", src_g),
    }
    return P


# --------------------------------------------------------------------------------------
# Published CW benchmark (bare suspended MoSe2, 77 K mount).
# The low/high bounds are replaced at run time by the EELS-fit-derived range
# (see validation.cw_response_range); the numbers here are the published value only.
# --------------------------------------------------------------------------------------
CW_BENCHMARK = Parameter(
    "CW steady-state response, bare MoSe2", 17.0, 17.0, 17.0, "K/mW", "benchmark",
    "start-here.html / Liu et al. ACS Nano 2021 Note S1 & Fig. S10 (~17 K/mW)")

# Literature cross-check for the exciton thermometer implied by the benchmark.
DEDT_LITERATURE = Parameter(
    "|dE_A/dT| of monolayer MoSe2 A exciton (150-500 K)", 0.35, 0.28, 0.45, "meV/K", "literature",
    "typical range from temperature-dependent optical spectra of monolayer MoSe2, e.g. "
    "Tongay et al. Nano Lett. 12, 5576 (2012); Arora et al. Nanoscale 7, 10421 (2015)")

# --------------------------------------------------------------------------------------
# Material properties (literature) — used only for (i) the tau bracket,
# (ii) the graphene/MoSe2 conductance ratio, (iii) the radial stretch model.
# Sheet thicknesses: graphene 0.335 nm, MoSe2 monolayer 0.65 nm (interlayer spacings).
# --------------------------------------------------------------------------------------
LITERATURE = {
    "k_SiNx": Parameter("SiNx thin-film thermal conductivity", 3.0, 2.0, 4.0, "W/m/K", "literature",
                        "LPCVD SiNx membranes ~2-4 W/m/K (e.g. Ftouni et al. Rev. Sci. Instrum. 86, 114901 (2015))"),
    "cv_SiNx": Parameter("SiNx volumetric heat capacity", 2.1e6, 1.8e6, 2.4e6, "J/m^3/K", "literature",
                         "rho ~3.0 g/cm^3 x c_p ~0.7 J/g/K"),
    "k_graphene": Parameter("CVD graphene in-plane k (with overlayer)", 600.0, 160.0, 2500.0, "W/m/K",
                            "literature",
                            "encased ~160 (Jang et al. Nano Lett. 10, 3909 (2010)); supported ~600 "
                            "(Seol et al. Science 328, 213 (2010)); suspended CVD ~2500 (Cai et al. Nano Lett. 10, 1645 (2010))"),
    "t_graphene": Parameter("Graphene sheet thickness", 0.335, 0.335, 0.335, "nm", "literature", "interlayer spacing"),
    "cv_graphene": Parameter("Graphene volumetric heat capacity", 1.55e6, 1.5e6, 1.6e6, "J/m^3/K", "literature",
                             "c_p ~0.7 J/g/K, rho 2.2 g/cm^3"),
    "k_MoSe2": Parameter("Monolayer MoSe2 in-plane k", 40.0, 20.0, 60.0, "W/m/K", "literature",
                         "~59 W/m/K suspended (Zhang et al. ACS AMI 7, 25923 (2015)); first-principles ~20-55"),
    "t_MoSe2": Parameter("MoSe2 monolayer thickness", 0.65, 0.65, 0.65, "nm", "literature", "interlayer spacing"),
    "cv_MoSe2": Parameter("MoSe2 volumetric heat capacity", 1.9e6, 1.7e6, 2.1e6, "J/m^3/K", "literature",
                          "C_p ~70 J/mol/K, M 254 g/mol, rho 6.9 g/cm^3"),
    "k_prec": Parameter("Amorphous WSex in-plane k", 0.5, 0.1, 1.0, "W/m/K", "assumption",
                        "amorphous/disordered chalcogenide range; not measured for this film"),
    "t_prec": Parameter("Amorphous WSex precursor thickness", 2.0, 1.0, 5.0, "nm", "assumption",
                        "NOT given in the dataset; assumed range"),
    "cv_prec": Parameter("WSex volumetric heat capacity", 2.0e6, 1.7e6, 2.3e6, "J/m^3/K", "literature",
                         "WSe2: c_p ~0.22 J/g/K, rho ~9.3 g/cm^3"),
}

# --------------------------------------------------------------------------------------
# Modelling assumptions
# --------------------------------------------------------------------------------------
ASSUMPTIONS = {
    "g_transfer": Parameter(
        "G(precursor stack @298 K) / G(bare MoSe2, CW calibration)", 1.0, 0.8, 1.2, "-", "assumption",
        "precursor adds parallel conduction (>1); higher base temperature lowers k (<1); "
        "near-linear EELS shift up to ~500 K suggests modest k(T) effect"),
    "hole_lattice": Parameter("Hole lattice open-area fraction (square lattice)", float("nan"), float("nan"),
                              float("nan"), "-", "assumption",
                              "lattice symmetry not given; square lattice of pitch p assumed: pi d^2 / (4 p^2)"),
    "beam_footprint": Parameter("Reported spot = footprint on tilted sample", float("nan"), float("nan"),
                                float("nan"), "-", "assumption",
                                "wy*cos(40 deg)=3.98 um ~ wx=3.7 um, i.e. ellipticity is consistent with "
                                "a ~circular beam projected on the 40-deg-tilted grid"),
    "pulse_shape": Parameter("Pulse shape", float("nan"), float("nan"), float("nan"), "-", "assumption",
                             "ideal rectangular pulse at the reported (nominal) power"),
}

HYPOTHETICAL_PULSE_MS = 0.300  # Case 3 of the challenge (start-here.html): change only pulse width.


def parameter_table() -> pd.DataFrame:
    rows = []
    for d in (dataset_parameters(), {"R_cw": CW_BENCHMARK, "dEdT": DEDT_LITERATURE}, LITERATURE, ASSUMPTIONS):
        for key, p in d.items():
            rows.append({"key": key, **p.as_dict()})
    return pd.DataFrame(rows)


def open_fraction(hole_d_um: float, pitch_um: float) -> float:
    """Open-area fraction of a square lattice of circular holes (assumption, see ASSUMPTIONS)."""
    import math

    return math.pi * hole_d_um ** 2 / (4.0 * pitch_um ** 2)
