"""Parametric ISO/DIN/GOST fastener generator using CadQuery.

Generates exact B-Rep STEP models for standard nuts, hex bolts,
socket head cap screws, and flat washers without needing LLM calls.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import cadquery as cq

FastenerType = Literal["hex_nut", "hex_bolt", "socket_screw", "washer"]

# Standard metric dimensions (mm):
# diameter: (pitch, hex_across_flats_s, nut_height_m, bolt_head_k,
#            socket_head_dk, socket_head_k, socket_hex_s,
#            washer_od, washer_thickness)
METRIC_TABLE: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {
    "M3":  (0.50,  5.5,  2.4,  2.0,  5.5,  3.0,  2.5,  7.0,  0.5),
    "M4":  (0.70,  7.0,  3.2,  2.8,  7.0,  4.0,  3.0,  9.0,  0.8),
    "M5":  (0.80,  8.0,  4.7,  3.5,  8.5,  5.0,  4.0, 10.0,  1.0),
    "M6":  (1.00, 10.0,  5.2,  4.0, 10.0,  6.0,  5.0, 12.0,  1.6),
    "M8":  (1.25, 13.0,  6.8,  5.3, 13.0,  8.0,  6.0, 16.0,  1.6),
    "M10": (1.50, 16.0,  8.4,  6.4, 16.0, 10.0,  8.0, 20.0,  2.0),
    "M12": (1.75, 18.0, 10.8,  7.5, 18.0, 12.0, 10.0, 24.0,  2.5),
    "M16": (2.00, 24.0, 14.8, 10.0, 24.0, 16.0, 14.0, 30.0,  3.0),
    "M20": (2.50, 30.0, 18.0, 12.5, 30.0, 20.0, 17.0, 37.0,  3.0),
    "M24": (3.00, 36.0, 21.5, 15.0, 36.0, 24.0, 19.0, 44.0,  4.0),
}


def normalize_size(size: str) -> str:
    """Normalize metric size string like 'm10' or '10' -> 'M10'."""
    s = size.strip().upper()
    if not s.startswith("M"):
        s = f"M{s}"
    if s not in METRIC_TABLE:
        supported = ", ".join(METRIC_TABLE.keys())
        raise ValueError(f"Unsupported metric size '{size}'. Supported: {supported}")
    return s


def _nominal_d(size: str) -> float:
    return float(size.lstrip("M"))


def _circumscribed_diameter(across_flats: float) -> float:
    """Convert hex across-flats (S) to circumscribed circle diameter for CadQuery polygon."""
    return across_flats / math.cos(math.radians(30))


def build_hex_nut(size: str) -> cq.Workplane:
    """Build an ISO 4032 / DIN 934 style hex nut with chamfered bore."""
    size = normalize_size(size)
    d = _nominal_d(size)
    pitch, s, m, *_ = METRIC_TABLE[size]
    # Minor thread diameter approximation for realistic bore
    bore_d = round(d - 1.0825 * pitch, 2)
    poly_d = _circumscribed_diameter(s)

    nut = (
        cq.Workplane("XY")
        .polygon(6, poly_d)
        .extrude(m)
        .faces(">Z or <Z")
        .edges()
        .chamfer(min(0.4 * pitch, m * 0.15))
        .faces(">Z")
        .workplane()
        .hole(bore_d)
    )
    return nut


def build_hex_bolt(size: str, length: float = 30.0) -> cq.Workplane:
    """Build an ISO 4017 / DIN 933 style hex bolt."""
    size = normalize_size(size)
    d = _nominal_d(size)
    pitch, s, _, k, *_ = METRIC_TABLE[size]
    poly_d = _circumscribed_diameter(s)

    head = (
        cq.Workplane("XY")
        .polygon(6, poly_d)
        .extrude(k)
        .faces("<Z")
        .edges()
        .chamfer(min(0.4 * pitch, k * 0.15))
    )
    shaft = (
        cq.Workplane("XY")
        .workplane(offset=k)
        .circle(d / 2.0)
        .extrude(length)
        .faces(">Z")
        .edges()
        .chamfer(min(0.5 * pitch, d * 0.12))
    )
    return head.union(shaft)


def build_socket_screw(size: str, length: float = 25.0) -> cq.Workplane:
    """Build an ISO 4762 / DIN 912 socket head cap screw (cylindrical head with hex socket)."""
    size = normalize_size(size)
    d = _nominal_d(size)
    pitch, _, _, _, dk, k, hex_s, *_ = METRIC_TABLE[size]
    socket_poly_d = _circumscribed_diameter(hex_s)
    socket_depth = round(k * 0.55, 2)

    head = (
        cq.Workplane("XY")
        .circle(dk / 2.0)
        .extrude(k)
        .faces("<Z")
        .edges()
        .chamfer(min(0.3 * pitch, k * 0.1))
    )
    shaft = (
        cq.Workplane("XY")
        .workplane(offset=k)
        .circle(d / 2.0)
        .extrude(length)
        .faces(">Z")
        .edges()
        .chamfer(min(0.5 * pitch, d * 0.12))
    )
    screw = head.union(shaft)
    # Cut hex socket into the bottom face (Z=0)
    screw = (
        screw.faces("<Z")
        .workplane()
        .polygon(6, socket_poly_d)
        .cutBlind(-socket_depth)
    )
    return screw


def build_washer(size: str) -> cq.Workplane:
    """Build an ISO 7089 / DIN 125 flat washer."""
    size = normalize_size(size)
    d = _nominal_d(size)
    *_, od, h = METRIC_TABLE[size]
    id_clearance = round(d * 1.05 + 0.2, 2)

    washer = (
        cq.Workplane("XY")
        .circle(od / 2.0)
        .circle(id_clearance / 2.0)
        .extrude(h)
    )
    return washer


def generate_fastener_step(
    fastener_type: FastenerType,
    size: str,
    output_path: str | Path,
    length: float = 30.0,
) -> Path:
    """Generate a parametric fastener and export it to a STEP file."""
    size = normalize_size(size)
    builders = {
        "hex_nut": lambda: build_hex_nut(size),
        "hex_bolt": lambda: build_hex_bolt(size, length=length),
        "socket_screw": lambda: build_socket_screw(size, length=length),
        "washer": lambda: build_washer(size),
    }
    if fastener_type not in builders:
        raise ValueError(f"Unknown fastener_type '{fastener_type}'. Choose from: {list(builders)}")

    model = builders[fastener_type]()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(model, str(out), exportType="STEP")
    return out.resolve()
