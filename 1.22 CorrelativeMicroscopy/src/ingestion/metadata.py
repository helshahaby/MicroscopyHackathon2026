"""Metadata parsing: physical geometry and units from the FusionScope JSON sidecars.

Three sidecar schemas occur in the package (verified by inspection, see dataset_analysis_report.md):

* Brass / Polymer exports: ``frame_info`` (or ``frame_attributes.FRAME_INFO``) with
  ``xStart, xEnd, yStart, yEnd`` in micrometres (stage/world coordinates).
* Wire exports: ``scan_width_um``, ``scan_height_um``, ``region_origin_x_um``, ``region_origin_y_um``.
* Wire EDS supplement: ``frame`` with ``xStart ...`` and ``region`` blocks.

Convention (stated in the sidecars): "per-frame xStart/yStart map to first column/row; xEnd/yEnd map
to last column/row".  Image origin is upper-left.  Pixel pitch is therefore (xEnd-xStart)/(N-1).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional


@dataclass(frozen=True)
class FrameGeometry:
    """Physical placement of a 2-D raster in stage (world) coordinates, micrometres."""

    x_start: float
    x_end: float
    y_start: float
    y_end: float
    nx: int
    ny: int
    rotation_deg: float = 0.0
    source: str = "unknown"  # which metadata fields were used

    @property
    def width_um(self) -> float:
        return abs(self.x_end - self.x_start)

    @property
    def height_um(self) -> float:
        return abs(self.y_end - self.y_start)

    @property
    def pixel_x_um(self) -> float:
        return (self.x_end - self.x_start) / max(self.nx - 1, 1)

    @property
    def pixel_y_um(self) -> float:
        return (self.y_end - self.y_start) / max(self.ny - 1, 1)

    def pixel_to_world(self, col: float, row: float) -> tuple[float, float]:
        return self.x_start + col * self.pixel_x_um, self.y_start + row * self.pixel_y_um

    def world_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.x_start) / self.pixel_x_um, (y - self.y_start) / self.pixel_y_um

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(width_um=self.width_um, height_um=self.height_um,
                 pixel_x_um=self.pixel_x_um, pixel_y_um=self.pixel_y_um)
        return d


def load_json(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _frame_info(meta: dict) -> Optional[dict]:
    for key in ("frame_info", "source_frame_info"):
        if key in meta and isinstance(meta[key], dict):
            return meta[key]
    fa = meta.get("frame_attributes")
    if isinstance(fa, dict) and isinstance(fa.get("FRAME_INFO"), dict):
        return fa["FRAME_INFO"]
    if isinstance(meta.get("frame"), dict) and "xStart" in meta["frame"]:
        return meta["frame"]
    return None


def geometry_from_sidecar(meta: dict, shape_yx: tuple[int, int]) -> Optional[FrameGeometry]:
    """Return physical frame geometry, or ``None`` if the sidecar does not encode it.

    Never guesses: if no recognised geometry fields are present, returns None.
    """
    ny, nx = int(shape_yx[0]), int(shape_yx[1])
    fi = _frame_info(meta)
    if fi is not None and all(k in fi for k in ("xStart", "xEnd", "yStart", "yEnd")):
        return FrameGeometry(float(fi["xStart"]), float(fi["xEnd"]), float(fi["yStart"]),
                             float(fi["yEnd"]), nx, ny, float(fi.get("rotation", 0.0) or 0.0),
                             source="frame_info.xStart/xEnd/yStart/yEnd")
    if "scan_width_um" in meta and "region_origin_x_um" in meta:
        x0 = float(meta["region_origin_x_um"])
        y0 = float(meta["region_origin_y_um"])
        w = float(meta["scan_width_um"])
        h = float(meta.get("scan_height_um", w))
        return FrameGeometry(x0, x0 + w, y0, y0 + h, nx, ny,
                             float(meta.get("region_rotation_angle", 0.0) or 0.0),
                             source="scan_width_um/region_origin_*_um (extent assumed to span first..last pixel)")
    return None


def units_from_sidecar(meta: dict) -> str:
    for k in ("units", "signal_units"):
        if isinstance(meta.get(k), str) and meta[k]:
            return meta[k]
    return "unknown"


def name_from_sidecar(meta: dict, default: str = "") -> str:
    for k in ("name", "channel"):
        if isinstance(meta.get(k), str) and meta[k]:
            return meta[k]
    da = meta.get("dataset_attributes", {})
    if isinstance(da, dict) and da.get("SUBCHANNEL_NAME"):
        return str(da["SUBCHANNEL_NAME"])
    return default


def region_correlated_flag(meta: dict) -> Optional[bool]:
    if "region_is_correlated_flag" in meta:
        return bool(meta["region_is_correlated_flag"])
    reg = meta.get("region")
    if isinstance(reg, dict) and "regionIsCorrelated" in reg:
        return bool(reg["regionIsCorrelated"])
    return None


def pipeline_components(meta: dict) -> list[dict[str, Any]]:
    """Decode the instrument processing pipeline stored in the sidecar (if any)."""
    fi = _frame_info(meta)
    if not fi or "pipeline_string" not in fi:
        return []
    try:
        ps = json.loads(fi["pipeline_string"])
    except (TypeError, json.JSONDecodeError):
        return []
    out = []
    for c in ps.get("components", []):
        try:
            c = json.loads(c) if isinstance(c, str) else c
        except json.JSONDecodeError:
            continue
        out.append({"name": c.get("componentName"), "parameters": c.get("componentParameters", {})})
    return out


def acquisition_summary(meta: dict) -> dict:
    """Small dict of acquisition conditions where recorded (beam voltage, WD, AFM setpoint...)."""
    fi = _frame_info(meta) or {}
    raw = fi.get("meta_data_raw_0") or meta.get("channel_metadata") or {}
    keys = ["beamVoltage", "workingDistance", "pixelAverages", "frameAverages", "tilt",
            "afm_mode", "afm_setpoint", "afm_setpoint_units", "afm_lineFrequency", "afm_tipType",
            "scanDirection", "timeStamp", "edsElementNumber"]
    return {k: raw[k] for k in keys if k in raw}
