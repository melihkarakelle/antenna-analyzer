"""Design of the 2x2 phased patch array (same topology as the drawing) for an
arbitrary substrate, plus its layout as an FDTD board.

Topology: four inset-fed patches; the left column is fed from the left edge,
the right column from the right edge (current reversed). In each column the
two patches join through 70.7 ohm quarter-wave transformers (50 -> 100 ohm,
two in parallel = 50 ohm). Both column feeds run as 50 ohm lines to the port
tee, each ending in a 70.7 ohm quarter-wave transformer; the right branch is
half a guided wavelength longer (180 degrees), which brings the mirrored right
column back in phase.

Microstrip synthesis: Hammerstad-Jensen / Wheeler formulas; frequency
dispersion of eps_eff: Kirschning-Jansen.
"""
from __future__ import annotations

import math

import numpy as np

from . import patch as pm
from .fdtd_scene import Board, Shape

C0 = 299_792_458.0


# ----------------------------------------------------------------- microstrip
def ms_eps_eff0(u, er):
    """Quasi-static effective permittivity (Hammerstad-Jensen), u = w/h."""
    a = 1 + math.log((u ** 4 + (u / 52) ** 2) / (u ** 4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def ms_z0(u, er):
    """Characteristic impedance (Hammerstad-Jensen), u = w/h."""
    f = 6 + (2 * math.pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    z01 = 60 * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))
    return z01 / math.sqrt(ms_eps_eff0(u, er))


def ms_width(z0, er, h):
    """Width for impedance z0 (bisection on the Hammerstad-Jensen formula)."""
    lo, hi = 0.01, 30.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if ms_z0(mid, er) > z0:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi) * h


def ms_eps_eff(w, h, er, f):
    """Dispersive effective permittivity (Kirschning-Jansen)."""
    u = w / h
    fn = f * 1e-9 * h * 1e3                   # GHz * mm
    e0 = ms_eps_eff0(u, er)
    p1 = 0.27488 + (0.6315 + 0.525 / (1 + 0.0157 * fn) ** 20) * u - 0.065683 * math.exp(-8.7513 * u)
    p2 = 0.33622 * (1 - math.exp(-0.03442 * er))
    p3 = 0.0363 * math.exp(-4.6 * u) * (1 - math.exp(-((fn / 38.7) ** 4.97)))
    p4 = 1 + 2.751 * (1 - math.exp(-((er / 15.916) ** 8)))
    p = p1 * p2 * ((0.1844 + p3 * p4) * fn) ** 1.5763
    return er - (er - e0) / (1 + p)


def guided(w, h, er, f):
    return C0 / (f * math.sqrt(ms_eps_eff(w, h, er, f)))


# ----------------------------------------------------------------- design
def design(f0=5.8e9, er=4.4, h=1.6e-3, tan_d=0.02, pitch_lambda=0.55, slot=1.0e-3,
           length=None, inset=None):
    """Initial (closed-form) dimensions; `length` / `inset` override the patch
    length and inset depth after FDTD tuning."""
    L0, W = pm.design(f0, er, h)
    L = length if length else L0
    w50 = ms_width(50.0, er, h)
    w70 = ms_width(70.71, er, h)
    if inset is None:
        off = pm.feed_offset_for(50.0, L, W, h, er, tan_d)
        inset = L / 2 - off
    lam0 = C0 / f0
    return {
        "f0": f0, "er": er, "h": h, "tan_d": tan_d, "L": L, "W": W, "inset": inset, "slot": slot,
        "pitch": pitch_lambda * lam0, "w50": w50, "w70": w70,
        "q70": guided(w70, h, er, f0) / 4, "half50": guided(w50, h, er, f0) / 2,
        "z50": ms_z0(w50 / h, er), "z70": ms_z0(w70 / h, er),
        "ee50": ms_eps_eff(w50, h, er, f0), "ee70": ms_eps_eff(w70, h, er, f0),
    }


def _rect(x0, y0, x1, y1, hole=False):
    return Shape("poly", np.array([[min(x0, x1), min(y0, y1)], [max(x0, x1), min(y0, y1)],
                                   [max(x0, x1), max(y0, y1)], [min(x0, x1), max(y0, y1)]]), hole=hole)


def _patch(top, cx, cy, d, side):
    """Patch centred at (cx, cy) fed from the left (side=-1) or right (+1) edge."""
    L, W, w50, s, ins = d["L"], d["W"], d["w50"], d["slot"], d["inset"]
    top.append(_rect(cx - L / 2, cy - W / 2, cx + L / 2, cy + W / 2))
    edge = cx + side * L / 2
    xin = edge - side * ins
    for sg in (1, -1):
        top.append(_rect(edge, cy + sg * w50 / 2, xin, cy + sg * (w50 / 2 + s), hole=True))
    return edge, xin


def board_array(d, copper_t=35e-6):
    """2x2 array layout (origin at the array centre, x right, y up)."""
    L, W, p = d["L"], d["W"], d["pitch"]
    w50, w70, q70, half = d["w50"], d["w70"], d["q70"], d["half50"]
    gap = 2.5e-3 + w50                       # line-to-patch-edge clearance (centre line)
    top = []
    xl = -p / 2 - L / 2 - gap                # left column feed line
    xr = -xl
    for sx, xline in ((-1, xl), (1, xr)):
        for sy in (1, -1):
            cy = sy * p / 2
            edge, xin = _patch(top, sx * p / 2, cy, d, sx)
            top.append(Shape("line", np.array([[xline, cy], [xin, cy]]), w50))           # stub into the inset
            top.append(Shape("line", np.array([[xline, cy], [xline, sy * q70]]), w50))   # 50 ohm drop
            top.append(Shape("line", np.array([[xline, sy * q70], [xline, 0.0]]), w70))  # 70.7 ohm lambda/4
    # branches to the port tee below the array
    yb = -p / 2 - W / 2 - 4.0e-3 - w50 / 2
    out = 3.0e-3 + w50                        # step outwards from the column tee
    left = [[xl, 0.0], [xl - out, 0.0], [xl - out, yb], [-q70, yb]]
    top.append(Shape("line", np.array(left), w50))
    top.append(Shape("line", np.array([[-q70, yb], [0.0, yb]]), w70))
    # right branch: mirror of the left one plus a U detour adding half a wavelength
    dz = half / 2
    x1 = q70 + 2.0e-3 + w50
    x2 = x1 + 2 * w50 + 2.0e-3
    right = [[xr, 0.0], [xr + out, 0.0], [xr + out, yb], [x2, yb], [x2, yb - dz], [x1, yb - dz], [x1, yb], [q70, yb]]
    top.append(Shape("line", np.array(right), w50))
    top.append(Shape("line", np.array([[0.0, yb], [q70, yb]]), w70))
    y_port = yb - 6.0e-3
    top.append(Shape("line", np.array([[0.0, yb], [0.0, y_port]]), w50))
    # board: 6 mm margin around copper
    pts = np.vstack([s.pts for s in top])
    m = 6.0e-3 + w50
    x0, y0 = pts.min(axis=0) - m
    x1b, y1b = pts.max(axis=0) + m
    rect = np.array([[x0, y0], [x1b, y0], [x1b, y1b], [x0, y1b]])
    port = {"kind": "vertical", "at": (0.0, y_port + w50 / 4), "r": 50.0, "pos": (0.0, y_port + w50 / 4)}
    b = Board("Patch 2x2 FR4", d["er"], d["tan_d"], d["h"], [rect], {"top": top, "bottom": [Shape("poly", rect)]},
              [], port, copper_t, ground_facing={"top": 0.9, "bottom": 1.0})
    b.notes = [
        f"Redesigned for εr {d['er']}, {d['h'] * 1e3:.2f} mm at {d['f0'] / 1e9:.2f} GHz: patches "
        f"{L * 1e3:.2f} × {W * 1e3:.2f} mm (L × W), pitch {p * 1e3:.1f} mm, inset {d['inset'] * 1e3:.2f} mm, "
        f"slots {d['slot'] * 1e3:.1f} mm; 50 Ω lines {w50 * 1e3:.2f} mm, 70.7 Ω lines {w70 * 1e3:.2f} mm "
        f"(λ/4 = {q70 * 1e3:.2f} mm), 180° detour {half * 1e3:.2f} mm extra.",
        f"Board {(x1b - x0) * 1e3:.0f} × {(y1b - y0) * 1e3:.0f} mm, full ground plane, coaxial probe port.",
    ]
    b.design = d
    return b


def board_single(d, copper_t=35e-6, stub=8e-3):
    """One patch with its 50 ohm stub (for tuning)."""
    top = []
    edge, xin = _patch(top, 0.0, 0.0, d, -1)
    x_port = edge - stub
    top.append(Shape("line", np.array([[x_port, 0.0], [xin, 0.0]]), d["w50"]))
    pts = np.vstack([s.pts for s in top])
    m = 8e-3
    x0, y0 = pts.min(axis=0) - m
    x1, y1 = pts.max(axis=0) + m
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    port = {"kind": "vertical", "at": (x_port + d["w50"] / 4, 0.0), "r": 50.0, "pos": (x_port, 0.0)}
    b = Board("Single patch", d["er"], d["tan_d"], d["h"], [rect], {"top": top, "bottom": [Shape("poly", rect)]},
              [], port, copper_t, ground_facing={"top": 0.9, "bottom": 1.0})
    b.notes = []
    b.stub = (edge - (x_port + d["w50"] / 4))       # line length between probe and patch edge
    return b
