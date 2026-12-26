"""Antenna definitions (geometry builders + presets) and the analysis entry
points used by the server: analyze(), sweep(), benchmark()."""
from __future__ import annotations

import base64
import copy
import os
import time
from pathlib import Path

import numpy as np

from . import backend as be
from . import easyeda
from . import patch as pm
from . import post
from . import quasistatic as qs
from .mom import C0, Feed, Wire, WireSolver, radiation_intensity_scale

DESIGNS = Path(__file__).resolve().parent.parent / "designs"

MATERIALS = {"ideal": None, "copper": 5.8e7, "aluminium": 3.5e7, "steel": 1.4e6}
MATERIAL_OPTIONS = [
    {"value": "ideal", "label": "Perfect conductor"},
    {"value": "copper", "label": "Copper"},
    {"value": "aluminium", "label": "Aluminium"},
    {"value": "steel", "label": "Stainless steel"},
]


class UserError(ValueError):
    pass


def _num(params, key, lo=None, hi=None):
    try:
        v = float(params[key])
    except (KeyError, TypeError, ValueError):
        raise UserError(f"Missing or invalid parameter: {key}")
    if not np.isfinite(v) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise UserError(f"Parameter out of range: {key} = {v:g}")
    return v


def _even(n, lo=4, hi=200):
    n = int(round(n))
    n = max(lo, min(hi, n))
    return n + (n % 2)


# ----------------------------------------------------------------- builders
def build_dipole(p):
    length = _num(p, "length_mm", 0.1) * 1e-3
    a = _num(p, "radius_mm", 0.001) * 1e-3
    n = _even(_num(p, "segments", 4, 200))
    z = np.linspace(-length / 2, length / 2, n + 1)
    pts = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
    return {"kind": "wire", "name": "Half-wave dipole",
            "wires": [Wire(pts, a, "Dipole")], "feeds": [Feed(0, n // 2)], "ground": False,
            "notes": ["Centre-fed thin-wire dipole in free space, along the Z axis."]}


def build_yagi(p):
    a = _num(p, "radius_mm", 0.001) * 1e-3
    n = _even(_num(p, "segments", 4, 80))
    elems = [("Reflector", _num(p, "refl_len_mm", 0.1) * 1e-3, -_num(p, "refl_space_mm", 0.1) * 1e-3),
             ("Driven", _num(p, "driven_len_mm", 0.1) * 1e-3, 0.0)]
    x = 0.0
    i = 1
    while f"dir{i}_len_mm" in p:
        x += _num(p, f"dir{i}_space_mm", 0.1) * 1e-3
        elems.append((f"Director {i}", _num(p, f"dir{i}_len_mm", 0.1) * 1e-3, x))
        i += 1
    wires = []
    for role, length, xpos in elems:
        y = np.linspace(-length / 2, length / 2, n + 1)
        wires.append(Wire(np.stack([np.full_like(y, xpos), y, np.zeros_like(y)], axis=1), a, role))
    return {"kind": "wire", "name": f"Yagi-Uda, {len(elems)} elements", "wires": wires,
            "feeds": [Feed(1, n // 2)], "ground": False,
            "notes": ["Elements along Y, boom along X, main lobe toward +X.",
                      "Boom and element mounts are not modelled (insulated elements)."]}


def build_helix(p):
    a = _num(p, "radius_mm", 0.001) * 1e-3
    turns = _num(p, "turns", 0.5, 30)
    dia = _num(p, "diameter_mm", 0.1) * 1e-3
    pitch = _num(p, "pitch_mm", 0.1) * 1e-3
    stub = _num(p, "feed_height_mm", 0.1) * 1e-3
    spt = int(round(_num(p, "seg_per_turn", 8, 64)))
    sign = -1.0 if p.get("handed", "right") == "left" else 1.0
    n = max(4, int(round(turns * spt)))
    t = np.linspace(0, 2 * np.pi * turns, n + 1)
    r = dia / 2
    helix = np.stack([r * np.cos(t), sign * r * np.sin(t), stub + pitch * t / (2 * np.pi)], axis=1)
    pts = np.vstack([[r, 0.0, 0.0], helix])
    lam = C0 / (_num(p, "freq_mhz", 0.001) * 1e6)
    return {"kind": "wire", "name": "Axial-mode helix", "wires": [Wire(pts, a, "Helix")],
            "feeds": [Feed(0, 0)], "ground": True,
            "ground_size": max(1.0 * lam, 1.6 * dia),
            "notes": ["Infinite perfectly conducting ground plane (image theory); a real finite "
                      "reflector adds a back lobe and lowers the gain slightly.",
                      "Feed between the ground plane and the start of the helix. Helix impedance is typically "
                      "140–200 Ω; a matching section is needed for 50 Ω."]}


def build_patch(p):
    length = _num(p, "length_mm", 0.1) * 1e-3
    w = _num(p, "width_mm", 0.1) * 1e-3
    h = _num(p, "h_mm", 0.01) * 1e-3
    eps_r = _num(p, "eps_r", 1.0, 30)
    tan_d = _num(p, "tan_d", 0, 0.2)
    off = _num(p, "feed_offset_mm", 0) * 1e-3
    nx, ny = int(round(_num(p, "nx", 1, 8))), int(round(_num(p, "ny", 1, 8)))
    dx, dy = _num(p, "dx_mm", 0.1) * 1e-3, _num(p, "dy_mm", 0.1) * 1e-3
    xs = (np.arange(nx) - (nx - 1) / 2) * dx
    ys = (np.arange(ny) - (ny - 1) / 2) * dy
    centres = np.array([[x, y] for x in xs for y in ys])
    name = "Microstrip patch" if nx * ny == 1 else f"Patch array {nx}×{ny}"
    notes = ["Analytic cavity / transmission-line model (TM10) on an infinite ground plane; on a real "
             "finite ground the E-plane lobe narrows and a back lobe appears.",
             "Resonant length along X; linear polarization along X."]
    if nx * ny > 1:
        notes.append("Array: equal amplitude, in-phase feed; mutual coupling ignored; impedance is for a "
                     "single element.")
    return {"kind": "patch", "name": name, "length": length, "width": w, "h": h, "eps_r": eps_r,
            "tan_d": tan_d, "feed_offset": off, "centres": centres, "notes": notes}


_PCB_CACHE = {}


def design_path(name):
    name = os.path.basename(str(name or ""))
    path = DESIGNS / name
    if not name or not path.is_file():
        raise UserError(f"Design file not found: {name}")
    return path


def build_pcb(p):
    path = design_path(p.get("file"))
    seg = _num(p, "seg_mm", 1, 20) * 1e-3
    key = (str(path), path.stat().st_mtime, seg)
    if key not in _PCB_CACHE:
        try:
            _PCB_CACHE[key] = easyeda.build(path.read_text(encoding="utf-8"), seg)
        except easyeda.ImportErrorPCB as exc:
            raise UserError(str(exc))
    net = _PCB_CACHE[key]
    eps_r = _num(p, "eps_r", 1, 20)
    h = _num(p, "h_mm", 0.05, 10) * 1e-3
    tan_d = _num(p, "tan_d", 0, 0.1)
    mode = p.get("substrate", "coupled")
    wires = []
    for w in net["wires"]:
        delta = qs.strip_loading(round(w["width"], 7), h, eps_r, tan_d) if mode != "none" else 0.0
        wires.append(Wire(w["pts"], w["width"] / 4, w["role"], delta))
    couplings = []
    if mode == "coupled":
        for i, j, lat, gap in easyeda.coupled_pairs(net["wires"]):
            dp = qs.coupled_loading(round(net["wires"][i]["width"], 7), round(net["wires"][j]["width"], 7),
                                    round(gap, 7), h, eps_r, tan_d)
            couplings.append({"a": i, "b": j, "dP": dp, "spacing": lat})
    fl = net["feed_line"]
    z0, eeff, alpha = qs.microstrip(round(fl["w_top"], 7), round(fl["w_gnd"], 7), h, eps_r, tan_d)
    notes = [f"Imported from {path.name} (EasyEDA). Board in the XY plane: PCB top → +X, "
             "top copper facing +Z.",
             "Printed strips are thin wires of radius width/4; the substrate is included as "
             + {"coupled": "quasi-static loading of each strip plus coupling between close parallel strips.",
              "isolated": "quasi-static loading of each strip (no coupling between strips).",
              "none": "nothing (free space — for comparison only)."}[mode],
             f"Feed: {net['connector']['name']}. Microstrip feed line {fl['length'] * 1e3:.1f} mm, "
             f"{fl['w_top'] * 1e3:.2f} mm over a {fl['w_gnd'] * 1e3:.2f} mm ground strip: "
             f"Z0 = {z0:.1f} Ω, εeff = {eeff:.2f}. Impedance, SWR and return loss are at the connector.",
             "The feed cable is assumed not to carry current (common-mode choke / ferrite)."]
    notes += net["warnings"]
    return {"kind": "wire", "name": path.stem.replace("_", " "), "wires": wires,
            "feeds": [Feed(net["port_wire"], 0)], "ground": False, "couplings": couplings,
            "tl": {"z0": z0, "eeff": eeff, "alpha": alpha, "length": fl["length"]},
            "extra_lines": [{"role": "Feed line (microstrip, transmission-line model)",
                             "points": fl["pts"], "radius": fl["w_top"] / 4}],
            "board": net["outline"], "feed_marks": [net["connector"]["pos"]],
            "port_point": net["port_point"], "notes": notes}


def build_patch_feednet(p):
    """2x2 inset-fed patch array with a corporate feed (50 ohm lines, 70.7 ohm
    quarter-wave transformers). Right column fed from the opposite side
    (current reversed) through an extra half-wave line, as in the classic
    '180 degree phase shifter' layout."""
    m = build_patch(dict(p, nx=2, ny=2))
    length, w, h, eps_r, tan_d = m["length"], m["width"], m["h"], m["eps_r"], m["tan_d"]
    f0 = float(pm.resonance(length, w, eps_r, h))
    z50, e50, a50 = qs.microstrip(round(_num(p, "w50_mm", 0.05, 20) * 1e-3, 7), 0.05, h, eps_r, tan_d)
    z70, e70, a70 = qs.microstrip(round(_num(p, "w70_mm", 0.05, 20) * 1e-3, 7), 0.05, h, eps_r, tan_d)
    l70 = C0 / (f0 * np.sqrt(e70)) / 4
    l50h = C0 / (f0 * np.sqrt(e50)) / 2
    mode = p.get("right_feed", "phase180")

    def weights(freq):
        # centres order: x outer loop (left column first), y inner
        right = 1.0 + 0j
        if mode in ("phase180", "mirror_only"):
            right = -1.0                                     # fed from the other side
        if mode == "phase180":
            right *= np.exp(-1j * np.pi * freq / f0)          # extra half-wave line
        return np.array([1, 1, right, right], dtype=complex)

    def network(z_e, freq):
        tl = qs.tl_transform
        col = tl(z_e, z70, e70, l70, freq, a70) / 2           # two patches in parallel
        left = tl(col, z70, e70, l70, freq, a70)
        right = col
        if mode == "phase180":
            right = tl(col, z50, e50, l50h, freq, a50)
        right = tl(right, z70, e70, l70, freq, a70)
        return left * right / (left + right)

    m.update({"name": "Patch array 2×2 with 180° phase shifter", "weights": weights, "network": network,
              "feed_sign": [1, 1, 1, 1] if mode == "same" else [1, 1, -1, -1]})
    m["notes"] = [
        "Analytic cavity model per patch (TM10, infinite ground) and array factor; "
        "mutual coupling and feed-line radiation are ignored.",
        "Patches 2 and 4 are fed from the opposite side, which reverses their current; "
        + {"phase180": "the extra half-wave line (180° at the design frequency) brings them back "
                       "in phase. Away from that frequency the line's phase drifts and the beam squints.",
           "mirror_only": "without the phase line the two columns radiate in anti-phase (null at broadside).",
           "same": "here all four are fed from the same side, in phase."}[mode],
        f"Feed network: 50 Ω lines (Z0 = {z50:.1f} Ω, εeff {e50:.2f}) and 70.7 Ω quarter-wave "
        f"transformers (Z0 = {z70:.1f} Ω, length {l70 * 1e3:.2f} mm) designed for the patch "
        f"resonance {f0 / 1e9:.3f} GHz; ideal tees, no line or radiation loss in the network. "
        "Impedance is at the port.",
        "Substrate assumed from the drawing (1.6 mm = 50 Ω, 0.9 mm = 70.7 Ω fit Rogers RT5880, "
        "εr 2.2, 0.508 mm); change it if the board is different.",
    ]
    return m


BUILDERS = {"pcb": build_pcb, "patch_feednet": build_patch_feednet, "dipole": build_dipole, "yagi": build_yagi, "helix": build_helix, "patch": build_patch}


# ----------------------------------------------------------------- presets
def _f(key, label, unit, lo, hi, step):
    return {"key": key, "label": label, "unit": unit, "min": lo, "max": hi, "step": step}


_FREQ = _f("freq_mhz", "Frequency", "MHz", 1, 30000, 1)
_RAD = _f("radius_mm", "Wire radius", "mm", 0.01, 30, 0.05)
_SEG = _f("segments", "Segments per element", "", 4, 80, 2)
_MAT = {"key": "material", "label": "Material", "options": MATERIAL_OPTIONS}


def _yagi_schema(n_dir):
    s = [_FREQ, _f("refl_len_mm", "Reflector length", "mm", 1, 5000, 0.5),
         _f("driven_len_mm", "Driven element length", "mm", 1, 5000, 0.5)]
    s += [_f(f"dir{i}_len_mm", f"Director {i} length", "mm", 1, 5000, 0.5) for i in range(1, n_dir + 1)]
    s += [_f("refl_space_mm", "Reflector–driven spacing", "mm", 1, 5000, 0.5)]
    s += [_f(f"dir{i}_space_mm", "Driven–director 1 spacing" if i == 1 else f"Director {i-1}–{i} spacing",
             "mm", 1, 5000, 0.5) for i in range(1, n_dir + 1)]
    return s + [_RAD, _SEG, _MAT]


_DIPOLE_SCHEMA = [_FREQ, _f("length_mm", "Total length", "mm", 0.1, 20000, 0.1), _RAD,
                  _f("segments", "Segments", "", 4, 200, 2), _MAT]

_HELIX_SCHEMA = [_FREQ, _f("turns", "Turns", "", 1, 20, 0.5),
                 _f("diameter_mm", "Helix diameter", "mm", 1, 5000, 1),
                 _f("pitch_mm", "Turn spacing (pitch)", "mm", 1, 5000, 1),
                 _f("feed_height_mm", "Feed height", "mm", 1, 500, 1), _RAD,
                 _f("seg_per_turn", "Segments per turn", "", 8, 48, 2),
                 {"key": "handed", "label": "Winding sense",
                  "options": [{"value": "right", "label": "Right-hand (RHCP)"},
                              {"value": "left", "label": "Left-hand (LHCP)"}]}, _MAT]

_PATCH_SCHEMA = [_FREQ, _f("length_mm", "Patch length L (X)", "mm", 0.5, 2000, 0.05),
                 _f("width_mm", "Patch width W (Y)", "mm", 0.5, 2000, 0.05),
                 _f("h_mm", "Substrate thickness", "mm", 0.05, 50, 0.05),
                 _f("eps_r", "Relative permittivity εr", "", 1, 20, 0.05),
                 _f("tan_d", "Loss tangent", "", 0, 0.1, 0.001),
                 _f("feed_offset_mm", "Feed offset from centre (X)", "mm", 0, 500, 0.05)]
_ARRAY_SCHEMA = [_f("nx", "Elements along X", "", 1, 8, 1), _f("ny", "Elements along Y", "", 1, 8, 1),
                 _f("dx_mm", "X spacing", "mm", 1, 2000, 0.5), _f("dy_mm", "Y spacing", "mm", 1, 2000, 0.5)]


_PCB_SCHEMA = [_FREQ, _f("eps_r", "Substrate εr", "", 1, 20, 0.05),
               _f("h_mm", "Substrate thickness", "mm", 0.05, 10, 0.05),
               _f("tan_d", "Loss tangent", "", 0, 0.1, 0.001),
               {"key": "substrate", "label": "Substrate model",
                "options": [{"value": "coupled", "label": "Strip loading + coupling"},
                            {"value": "isolated", "label": "Strip loading only"},
                            {"value": "none", "label": "None (free space)"}]},
               _f("seg_mm", "Segment length", "mm", 1, 20, 0.5), _MAT]


def pcb_preset(file_name, freq_mhz=868.0, pid=None, name=None, group="Imported PCB"):
    stem = Path(file_name).stem
    return {"id": pid or "pcb_" + "".join(c if c.isalnum() else "_" for c in stem.lower()),
            "name": name or stem.replace("_", " "), "group": group, "type": "pcb",
            "description": f"EasyEDA design {file_name}: printed strips with the FR4 substrate, fed "
                           "through the RF connector and its microstrip line.",
            "sweep": {"start_mhz": round(freq_mhz * 0.85), "stop_mhz": round(freq_mhz * 1.15), "points": 61},
            "params": {"freq_mhz": freq_mhz, "eps_r": 4.4, "h_mm": 1.6, "tan_d": 0.02,
                       "substrate": "coupled", "seg_mm": 2.0, "material": "copper", "file": file_name},
            "schema": _PCB_SCHEMA}


_FDTD_COMMON = [_FREQ, _f("eps_r", "Substrate εr", "", 1, 20, 0.05),
                _f("h_mm", "Substrate thickness", "mm", 0.1, 10, 0.05),
                _f("tan_d", "Loss tangent", "", 0, 0.1, 0.001),
                _f("copper_um", "Copper thickness", "µm", 5, 200, 1),
                {"key": "mesh", "label": "Mesh", "options": [{"value": "coarse", "label": "Coarse (fast preview)"},
                                                             {"value": "normal", "label": "Normal"},
                                                             {"value": "fine", "label": "Fine (slow)"}]},
                _f("band_lo_mhz", "Band start", "MHz", 10, 30000, 10),
                _f("band_hi_mhz", "Band stop", "MHz", 10, 30000, 10)]


def fdtd_pcb_preset(file_name, freq_mhz=868.0, pid=None, name=None, group="Imported PCB"):
    stem = Path(file_name).stem
    return {"id": pid or "fdtd_" + "".join(c if c.isalnum() else "_" for c in stem.lower()),
            "name": name or f"{stem.replace('_', ' ')} · full-wave", "group": group, "type": "fdtd_pcb",
            "description": f"Full-wave FDTD of the whole board from {file_name}: every track, pad and via, "
                           "FR4 substrate, SMA port at the board edge. First run takes several minutes "
                           "(GPU, background); results are cached.",
            "sweep": {"start_mhz": round(freq_mhz * 0.81), "stop_mhz": round(freq_mhz * 1.27), "points": 161},
            "params": {"freq_mhz": freq_mhz, "eps_r": 4.4, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                       "mesh": "normal", "band_lo_mhz": round(freq_mhz * 0.81 / 10) * 10,
                       "band_hi_mhz": round(freq_mhz * 1.27 / 10) * 10, "file": file_name},
            "schema": _FDTD_COMMON}


def _patch_params(freq_mhz, eps_r, h_mm, tan_d, nx, ny, spacing_mm):
    length, w = pm.design(freq_mhz * 1e6, eps_r, h_mm * 1e-3)
    off = pm.feed_offset_for(50.0, length, w, h_mm * 1e-3, eps_r, tan_d)
    return {"freq_mhz": freq_mhz, "length_mm": round(length * 1e3, 2), "width_mm": round(w * 1e3, 2),
            "h_mm": h_mm, "eps_r": eps_r, "tan_d": tan_d, "feed_offset_mm": round(off * 1e3, 2),
            "nx": nx, "ny": ny, "dx_mm": spacing_mm, "dy_mm": spacing_mm}


def _edge_sma_presets():
    """Printed antennas with an edge SMA built by fdtd_boards.GEOMETRIES (tools/make_board.sh)."""
    from .fdtd_run import generic_defaults
    base = {"eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35, "mesh": "normal"}
    moxon = _FDTD_COMMON + [_f("A", "Element width", "mm", 10, 200, 0.1), _f("B", "Driven tails", "mm", 1, 50, 0.05),
                            _f("C", "Tip gap", "mm", 0.5, 30, 0.05), _f("D", "Reflector tails", "mm", 1, 60, 0.05),
                            _f("tw", "Track width", "mm", 0.3, 5, 0.1), _f("y_ref", "Reflector position", "mm", 6, 40, 0.5),
                            _f("w_top", "Feed line width at the front", "mm", 0.5, 8, 0.1),
                            _f("feed_g", "Feed gap", "mm", 0.3, 5, 0.1)]
    lpda = _FDTD_COMMON + [_f("l_max", "Longest half-element", "mm", 5, 70, 0.1), _f("tau", "Scale factor τ", "", 0.7, 0.97, 0.01),
                           _f("sigma", "Spacing σ", "", 0.03, 0.2, 0.005), _f("n_el", "Elements", "", 4, 24, 1),
                           _f("wb", "Boom width", "mm", 1, 8, 0.1), _f("tail", "Boom tail", "mm", 0, 40, 0.5)]
    loaded = _FDTD_COMMON + [_f("W", "Width", "mm", 15, 100, 0.5), _f("L_g", "Ground plate length", "mm", 20, 120, 0.5),
                             _f("n_u", "Meander passes", "", 1, 10, 1), _f("pu", "Meander pitch", "mm", 2, 30, 0.5),
                             _f("hat_h", "Top plate height (tunes the frequency)", "mm", 0, 60, 0.1),
                             _f("sec_w", "Matching pad width", "mm", 0, 45, 0.5), _f("sec_y", "Matching pad start", "mm", 8, 100, 0.5),
                             _f("sec_l", "Matching pad length", "mm", 0, 40, 0.5)]

    yagi = _FDTD_COMMON + [_f("L_ref", "Reflector length", "mm", 20, 300, 0.1), _f("L_drv", "Driven element length", "mm", 20, 300, 0.1),
                           _f("L_dir", "Director length", "mm", 20, 300, 0.1), _f("y_drv", "Driven element position", "mm", 15, 120, 0.05),
                           _f("y_dir", "Director position", "mm", 25, 250, 0.05), _f("s_fold", "Feed fold spacing", "mm", 2.8, 10, 0.05),
                           _f("wf", "Feed line width", "mm", 0.5, 4, 0.05), _f("tw", "Element track width", "mm", 1, 6, 0.1)]

    def make(pid, name, kind, desc, f0, band, sweep, schema, **geo):
        return {"id": pid, "name": name, "group": "Your designs", "type": kind, "description": desc,
                "sweep": {"start_mhz": sweep[0], "stop_mhz": sweep[1], "points": 161},
                "params": {"freq_mhz": f0, "f0_mhz": f0, **base, "band_lo_mhz": band[0], "band_hi_mhz": band[1],
                           **generic_defaults(kind), **geo}, "schema": schema}

    mox = ("Printed Moxon rectangle on 1.6 mm FR4 with windows cut out of the board (less loss), edge SMA on the "
           "reflector side, beam away from the SMA. ")
    yag = ("Printed 3-element Yagi on 1.6 mm FR4 with two windows cut out of the board, J-shaped feed, edge SMA on "
           "the reflector side, beam away from the SMA. ")
    m24 = dict(A=38.17, B=4.51, C=4.41, D=7.36, tw=1.0, compact=1, gw=9, feed_g=0.8, win_m=1.0, margin=1.5, window=1,
               y_ref=9, w_ps=3.8, w50=1.7, w_top=1.4)
    return [
        make("fdtd_moxon_868", "868 MHz PCB Moxon, edge SMA · full-wave", "fdtd_moxon", mox + "115.5 × 61.5 mm.",
             868, (677.04, 1076.32), (720, 1030), moxon, A=111.5, B=13.8, C=11.75, D=20.95, y_ref=12, window=1),
        make("fdtd_moxon_915", "915 MHz PCB Moxon, edge SMA · full-wave", "fdtd_moxon", mox + "112.2 × 60.1 mm.",
             915, (713.7, 1134.6), (760, 1090), moxon, A=108.2, B=13.39, C=11.4, D=20.34, y_ref=12, window=1,
             w50=2.0, w_top=2.6),
        make("fdtd_yagi_868", "868 MHz PCB Yagi, 3 elements, edge SMA · full-wave", "fdtd_yagi", yag + "153 × 90 mm.",
             868, (677.04, 1076.32), (780, 960), yagi, L_ref=149.0, L_drv=132.0, L_dir=125.2, wf=1.2),
        make("fdtd_yagi_915", "915 MHz PCB Yagi, 3 elements, edge SMA · full-wave", "fdtd_yagi", yag + "144 × 87 mm.",
             915, (713.7, 1134.6), (820, 1010), yagi, L_ref=140.0, L_drv=123.5, L_dir=117.0, y_drv=30.0, y_dir=81.0, wf=1.1),
        make("fdtd_moxon_2400", "2.4 GHz PCB Moxon, edge SMA · full-wave", "fdtd_moxon", mox + "41.2 × 27.3 mm.",
             2440, (1903.2, 3025.6), (2250, 2650), moxon, mesh="fine", **m24),
        make("fdtd_lpda_2400_6000", "2.4–6 GHz PCB log-periodic, edge SMA · full-wave", "fdtd_lpda",
             "Printed 15-element log-periodic dipole array on 1.6 mm FR4, edge SMA at the apex, beam towards the SMA. "
             "70.5 × 116.6 mm.", 2400, (2150, 6450), (2370, 6230), lpda, blk_w=7.6, y0=11, n_el=15, wb=3.0, tail=12.5),
        make("fdtd_dipole_433", "433 MHz short PCB dipole, edge SMA · full-wave", "fdtd_loaded",
             "Shortened vertical dipole on 1.6 mm FR4: ground plate below, meander and top plate above, capacitive "
             "matching pad. Narrow band. 49 × 135.8 mm.", 433.9, (338, 537), (400, 470), loaded,
             L_g=70, n_u=3, pu=12, sec_w=36, sec_y=60, sec_l=9, hat_h=24.3),
    ]


def _presets():
    return [
        pcb_preset("PCB_868mhz_2026-11-29.json", 868.0, "pcb_yagi3_868", "PCB Yagi 3-element · 868 MHz (yours)",
                   "Your designs"),
        fdtd_pcb_preset("PCB_868mhz_2026-11-29.json", 868.0, "fdtd_yagi3_868",
                        "PCB Yagi 868 MHz · full-wave (FDTD)", "Your designs"),
        {"id": "fdtd_patch2x2", "name": "Patch 2×2 phased · full-wave (FDTD, FR4)", "group": "Your designs",
         "type": "fdtd_patch2x2",
         "description": "Full-wave FDTD of the 2×2 inset-fed array with the 180° phase-shifter feed, traced "
                        "from the drawing, on 1.6 mm FR4 with a full ground plane. First run takes a few "
                        "minutes (GPU, background); results are cached.",
         "sweep": {"start_mhz": 3000, "stop_mhz": 6500, "points": 161},
         "params": {"freq_mhz": 4300, "eps_r": 4.4, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35, "mesh": "normal",
                    "band_lo_mhz": 3000, "band_hi_mhz": 6500, "w50_mm": 1.6, "w70_mm": 0.9,
                    "inset_mm": 5.0, "slot_mm": 0.8},
         "schema": _FDTD_COMMON + [_f("w50_mm", "50 Ω line width", "mm", 0.2, 10, 0.05),
                                   _f("w70_mm", "70.7 Ω line width", "mm", 0.2, 10, 0.05),
                                   _f("inset_mm", "Inset depth", "mm", 0, 8, 0.1),
                                   _f("slot_mm", "Inset slot width", "mm", 0.2, 3, 0.05)]},
        {"id": "fdtd_patch_fr4", "name": "Patch 2×2 phased · FR4 redesign 5.8 GHz · full-wave",
         "group": "Your designs", "type": "fdtd_patch_fr4",
         "description": "The 2×2 / 180° phase-shifter array redesigned for 1.6 mm FR4 at 5.8 GHz: same "
                        "topology, new patch size, inset, 50 / 70.7 Ω line widths and dispersive line "
                        "lengths; patch size and inset tuned with FDTD. Full ground plane, probe feed.",
         "sweep": {"start_mhz": 4600, "stop_mhz": 7000, "points": 161},
         "params": {"freq_mhz": 5800, "f0_mhz": 5800, "eps_r": 4.4, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 4600, "band_hi_mhz": 7000, "L_mm": 11.8, "inset_mm": 2.8,
                    "slot_mm": 1.0, "pitch_lambda": 0.55},
         "schema": _FDTD_COMMON + [_f("f0_mhz", "Design frequency", "MHz", 500, 20000, 10),
                                   _f("L_mm", "Patch length L", "mm", 2, 100, 0.05),
                                   _f("inset_mm", "Inset depth", "mm", 0, 20, 0.05),
                                   _f("slot_mm", "Inset slot width", "mm", 0.2, 3, 0.05),
                                   _f("pitch_lambda", "Element pitch", "λ", 0.3, 0.95, 0.01)]},
        {"id": "fdtd_adsb_1090", "name": "ADS-B 1090 MHz PCB dipole, edge SMA · full-wave",
         "group": "Your designs", "type": "fdtd_adsb",
         "description": "Printed vertical dipole for ADS-B (1090 MHz) on 1.6 mm FR4: lower arm = bottom "
                        "ground, upper arm on top, 50 Ω microstrip from an edge SMA with a low-impedance "
                        "matching section. Tuned with FDTD; KiCad board + JLCPCB gerbers via "
                        "tools/make_adsb_board.sh.",
         "sweep": {"start_mhz": 900, "stop_mhz": 1300, "points": 161},
         "params": {"freq_mhz": 1090, "f0_mhz": 1090, "eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 850, "band_hi_mhz": 1350, "L_gnd": 54.5, "L_arm": 50.0,
                    "W_gnd": 22.0, "W_arm": 10.0, "gap": 2.0, "w50": 3.0, "taper": 0.0,
                    "sec_w": 6.5, "sec_y": 9.0, "sec_l": 13.0, "corner_r": 8.0},
         "schema": _FDTD_COMMON + [_f("L_gnd", "Lower arm (ground) length", "mm", 20, 120, 0.1),
                                   _f("L_arm", "Upper arm length", "mm", 20, 120, 0.1),
                                   _f("W_gnd", "Lower arm width", "mm", 5, 60, 0.5),
                                   _f("W_arm", "Upper arm width", "mm", 2, 60, 0.5),
                                   _f("gap", "Feed gap", "mm", 0.5, 10, 0.1),
                                   _f("w50", "50 Ω line width", "mm", 0.5, 6, 0.05),
                                   _f("sec_w", "Matching section width", "mm", 0, 12, 0.05),
                                   _f("sec_y", "Matching section start", "mm", 8, 40, 0.1),
                                   _f("sec_l", "Matching section length", "mm", 0, 40, 0.1),
                                   _f("corner_r", "Top corner radius", "mm", 0, 12, 0.5)]},
        {"id": "fdtd_dipole_868", "name": "868/915 MHz PCB dipole, edge SMA · full-wave",
         "group": "Your designs", "type": "fdtd_adsb",
         "description": "Printed vertical dipole for 868 MHz LoRa / MeshCore on 1.6 mm FR4, same layout as the "
                        "ADS-B dipole scaled to 868 MHz: lower arm = bottom ground, upper arm on top, 50 Ω "
                        "microstrip from an edge SMA with a low-impedance matching section. 28 × 136 mm.",
         "sweep": {"start_mhz": 720, "stop_mhz": 1030, "points": 156},
         "params": {"freq_mhz": 868, "f0_mhz": 868, "eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 677, "band_hi_mhz": 1076, "L_gnd": 68.5, "L_arm": 64.5,
                    "W_gnd": 26.0, "W_arm": 12.0, "gap": 2.0, "w50": 3.0, "taper": 0.0,
                    "sec_w": 6.5, "sec_y": 9.0, "sec_l": 16.0, "corner_r": 10.0},
         "schema": None},
        *_edge_sma_presets(),
        {"id": "fdtd_adsb_collinear2", "name": "ADS-B 1090 MHz PCB collinear ×2, edge SMA · full-wave",
         "group": "Your designs", "type": "fdtd_adsb_collinear",
         "description": "Printed Franklin collinear for ADS-B: the edge-SMA-fed printed dipole plus one "
                        "half-wave element behind a sideways meander that reverses the current "
                        "phase; matched with two capacitive pads beside the feed line. 24 × 272 mm FR4.",
         "sweep": {"start_mhz": 900, "stop_mhz": 1300, "points": 161},
         "params": {"freq_mhz": 1090, "f0_mhz": 1090, "eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 850, "band_hi_mhz": 1350, "L_gnd": 59.0, "L_arm": 54.0,
                    "W_gnd": 22.0, "W_arm": 10.0, "gap": 2.0, "w50": 3.0, "taper": 0.0,
                    "sec_w": 0.0, "sec_y": 9.0, "sec_l": 0.0, "corner_r": 8.0, "tip_r": 8.0,
                    "pad_y": 14.25, "pad_w": 5.5, "pad_l": 7.0,
                    "n_up": 1, "L_e": 105.0, "W_e": 8.0, "m_w": 18.0, "m_n": 15, "m_pitch": 3.0,
                    "m_tw": 1.2, "m_lead": 1.5},
         "schema": None},
        {"id": "fdtd_adsb_collinear3", "name": "ADS-B 1090 MHz PCB collinear ×3, edge SMA · full-wave",
         "group": "Your designs", "type": "fdtd_adsb_collinear",
         "description": "Printed Franklin collinear for ADS-B: the edge-SMA-fed printed dipole plus two "
                        "half-wave elements, each behind a sideways meander that reverses the current "
                        "phase; matched with two capacitive pads beside the feed line. 24 × 416 mm FR4.",
         "sweep": {"start_mhz": 900, "stop_mhz": 1300, "points": 161},
         "params": {"freq_mhz": 1090, "f0_mhz": 1090, "eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 850, "band_hi_mhz": 1350, "L_gnd": 59.0, "L_arm": 54.0,
                    "W_gnd": 22.0, "W_arm": 10.0, "gap": 2.0, "w50": 3.0, "taper": 0.0,
                    "sec_w": 0.0, "sec_y": 9.0, "sec_l": 0.0, "corner_r": 8.0, "tip_r": 8.0,
                    "pad_y": 15.5, "pad_w": 9.0, "pad_l": 7.5,
                    "n_up": 2, "L_e": 105.0, "W_e": 8.0, "m_w": 18.0, "m_n": 13, "m_pitch": 3.0,
                    "m_tw": 1.2, "m_lead": 1.5},
         "schema": _FDTD_COMMON + [_f("n_up", "Half-wave elements above the dipole", "", 1, 4, 1),
                                   _f("L_e", "Element length", "mm", 40, 160, 0.5),
                                   _f("W_e", "Element width", "mm", 1, 20, 0.5),
                                   _f("m_n", "Meander passes", "", 2, 16, 1),
                                   _f("m_w", "Meander width", "mm", 4, 22, 0.5),
                                   _f("m_pitch", "Meander pitch", "mm", 1.2, 5, 0.1),
                                   _f("L_arm", "Dipole upper arm length", "mm", 20, 120, 0.1),
                                   _f("pad_y", "Matching pads centre", "mm", 9, 50, 0.5),
                                   _f("pad_w", "Matching pad height", "mm", 0, 15, 0.5),
                                   _f("pad_l", "Matching pad width (each side)", "mm", 0, 9.5, 0.25)]},
        {"id": "fdtd_collinear2_868", "name": "868/915 MHz PCB collinear ×2, edge SMA · full-wave",
         "group": "Your designs", "type": "fdtd_adsb_collinear",
         "description": "Printed Franklin collinear for 868 MHz LoRa / MeshCore: the edge-SMA-fed printed dipole "
                        "plus one half-wave element behind a phase-reversing meander. 28 × 328 mm FR4.",
         "sweep": {"start_mhz": 720, "stop_mhz": 1030, "points": 156},
         "params": {"freq_mhz": 868, "f0_mhz": 868, "eps_r": 4.5, "h_mm": 1.6, "tan_d": 0.02, "copper_um": 35,
                    "mesh": "normal", "band_lo_mhz": 677, "band_hi_mhz": 1076, "L_gnd": 71.0, "L_arm": 67.0,
                    "W_gnd": 26.0, "W_arm": 12.0, "gap": 2.0, "w50": 3.0, "taper": 0.0,
                    "sec_w": 14.0, "sec_y": 10.0, "sec_l": 11.5, "corner_r": 10.0, "tip_r": 10.0,
                    "pad_y": 16.0, "pad_w": 0.0, "pad_l": 0.0,
                    "n_up": 1, "L_e": 134.5, "W_e": 10.0, "m_w": 22.8, "m_n": 15, "m_pitch": 3.1,
                    "m_tw": 1.2, "m_lead": 1.5},
         "schema": None},
        {"id": "yagi3_868", "name": "Yagi 3-element · 868 MHz", "group": "Yagi", "type": "yagi",
         "description": "Reflector + driven + 1 director. Compact directional antenna for LoRa / ISM 868.",
         "sweep": {"start_mhz": 800, "stop_mhz": 940, "points": 41},
         "params": {"freq_mhz": 868, "refl_len_mm": 165.0, "driven_len_mm": 157.5, "dir1_len_mm": 140.0,
                    "refl_space_mm": 95.0, "dir1_space_mm": 66.5,
                    "radius_mm": 2.0, "segments": 20, "material": "aluminium"},
         "schema": _yagi_schema(1)},
        {"id": "yagi5_868", "name": "Yagi 5-element · 868 MHz", "group": "Yagi", "type": "yagi",
         "description": "Reflector + driven + 3 directors, about 0.8 λ boom.",
         "sweep": {"start_mhz": 800, "stop_mhz": 940, "points": 41},
         "params": {"freq_mhz": 868, "refl_len_mm": 170.0, "driven_len_mm": 160.0, "dir1_len_mm": 150.0,
                    "dir2_len_mm": 148.5, "dir3_len_mm": 135.5, "refl_space_mm": 66.5,
                    "dir1_space_mm": 52.0, "dir2_space_mm": 76.5, "dir3_space_mm": 93.5,
                    "radius_mm": 2.0, "segments": 20, "material": "aluminium"},
         "schema": _yagi_schema(3)},
        {"id": "patch1_2400", "name": "Patch single element · 2.4 GHz", "group": "Patch", "type": "patch",
         "description": "Rectangular microstrip patch on FR4, centred at 2.44 GHz.",
         "sweep": {"start_mhz": 2300, "stop_mhz": 2580, "points": 57},
         "params": _patch_params(2440, 4.4, 1.6, 0.02, 1, 1, 80.0),
         "schema": _PATCH_SCHEMA + _ARRAY_SCHEMA},
        {"id": "patch4_2400", "name": "Patch 4-element (2×2) · 2.4 GHz", "group": "Patch", "type": "patch",
         "description": "2×2 patch array, 0.65 λ spacing, in-phase feed.",
         "sweep": {"start_mhz": 2300, "stop_mhz": 2580, "points": 57},
         "params": _patch_params(2440, 4.4, 1.6, 0.02, 2, 2, 80.0),
         "schema": _PATCH_SCHEMA + _ARRAY_SCHEMA},
        {"id": "patch2x2_phased", "name": "Patch 2×2, 180° phase shifter · 5.97 GHz",
         "group": "Patch", "type": "patch_feednet",
         "description": "Inset-fed 2×2 array (16.7 × 19 mm patches, 25 mm pitch) with a corporate "
                        "feed; the right column is fed from the opposite side through a 180° line. "
                        "Substrate assumed Rogers RT5880 0.508 mm.",
         "sweep": {"start_mhz": 5500, "stop_mhz": 6400, "points": 61},
         "params": {"freq_mhz": 5970, "length_mm": 16.7, "width_mm": 19.0, "h_mm": 0.508, "eps_r": 2.2,
                    "tan_d": 0.0009, "feed_offset_mm": round(pm.feed_offset_for(50.0, 16.7e-3, 19e-3, 0.508e-3,
                                                                                 2.2, 0.0009) * 1e3, 2),
                    "dx_mm": 25.0, "dy_mm": 25.0, "w50_mm": 1.6, "w70_mm": 0.9, "right_feed": "phase180"},
         "schema": _PATCH_SCHEMA + [
             _f("dx_mm", "X spacing", "mm", 1, 2000, 0.5), _f("dy_mm", "Y spacing", "mm", 1, 2000, 0.5),
             _f("w50_mm", "50 Ω line width", "mm", 0.05, 20, 0.05),
             _f("w70_mm", "70.7 Ω line width", "mm", 0.05, 20, 0.05),
             {"key": "right_feed", "label": "Patches 2 and 4",
              "options": [{"value": "phase180", "label": "Mirrored feed + 180° line (as drawn)"},
                          {"value": "mirror_only", "label": "Mirrored feed, no phase line"},
                          {"value": "same", "label": "Same-side feed, in phase"}]}]},
        {"id": "helix_135", "name": "Right-hand helix · 135 MHz", "group": "Helix", "type": "helix",
         "description": "Axial-mode helix, circumference ≈ 1.1 λ, 13° pitch angle, 6 turns, over a ground plane. RHCP.",
         "sweep": {"start_mhz": 100, "stop_mhz": 180, "points": 33},
         "params": {"freq_mhz": 135, "turns": 6, "diameter_mm": 778.0, "pitch_mm": 564.0,
                    "feed_height_mm": 60.0, "radius_mm": 4.0, "seg_per_turn": 20,
                    "handed": "right", "material": "copper"},
         "schema": _HELIX_SCHEMA},
        {"id": "dipole_5800", "name": "Dipole · 5.8 GHz", "group": "Dipole", "type": "dipole",
         "description": "Half-wave dipole, FPV / Wi-Fi 5.8 GHz.",
         "sweep": {"start_mhz": 5000, "stop_mhz": 6600, "points": 41},
         "params": {"freq_mhz": 5800, "length_mm": 24.1, "radius_mm": 0.25, "segments": 20,
                    "material": "copper"},
         "schema": _DIPOLE_SCHEMA},
        {"id": "dipole_433", "name": "Dipole · 433 MHz", "group": "Dipole", "type": "dipole",
         "description": "Half-wave dipole, 433 MHz ISM / LoRa.",
         "sweep": {"start_mhz": 380, "stop_mhz": 490, "points": 41},
         "params": {"freq_mhz": 433, "length_mm": 328.0, "radius_mm": 1.0, "segments": 20,
                    "material": "copper"},
         "schema": _DIPOLE_SCHEMA},
    ]


def _share_schemas(presets):
    by_id = {p["id"]: p for p in presets}
    if "fdtd_dipole_868" in by_id:                    # same builder and fields as the ADS-B dipole
        by_id["fdtd_dipole_868"]["schema"] = by_id["fdtd_adsb_1090"]["schema"]
        by_id["fdtd_adsb_collinear2"]["schema"] = by_id["fdtd_adsb_collinear3"]["schema"]
        by_id["fdtd_collinear2_868"]["schema"] = by_id["fdtd_adsb_collinear3"]["schema"]
    return presets


PRESETS = _share_schemas(_presets())


def _imported_presets():
    known = {p["params"].get("file") for p in PRESETS if p["type"] == "pcb"}
    out = []
    if DESIGNS.is_dir():
        for path in sorted(DESIGNS.glob("*.json")):
            if path.name in known:
                continue
            f = easyeda.guess_freq_mhz(path.read_text(encoding="utf-8", errors="replace")) or 868.0
            out.append(pcb_preset(path.name, f))
            out.append(fdtd_pcb_preset(path.name, f))
    return out


def presets_payload():
    return {"backends": be.available(), "default_backend": be.default(),
            "presets": copy.deepcopy(PRESETS) + _imported_presets()}


def import_design(name, content):
    """Validate an uploaded EasyEDA JSON, store it in designs/ and return its preset."""
    if not isinstance(content, str) or not content.strip():
        raise UserError("The file is empty.")
    if len(content) > 4_000_000:
        raise UserError("The file is too large (max 4 MB).")
    stem = Path(os.path.basename(str(name or "design"))).stem
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:80] or "design"
    try:
        easyeda.build(content)
    except easyeda.ImportErrorPCB as exc:
        raise UserError(str(exc))
    DESIGNS.mkdir(exist_ok=True)
    path = DESIGNS / f"{stem}.json"
    path.write_text(content, encoding="utf-8")
    for p in PRESETS:
        if p["type"] == "pcb" and p["params"].get("file") == path.name:
            return {"ok": True, "preset": copy.deepcopy(p)}
    f = easyeda.guess_freq_mhz(content) or 868.0
    return {"ok": True, "preset": pcb_preset(path.name, f)}


# ----------------------------------------------------------------- analysis
def _build(kind, params):
    if kind not in BUILDERS:
        raise UserError(f"Unknown antenna type: {kind}")
    return BUILDERS[kind](params)


def _wire_fields(model, sol, theta, phi, backend):
    dirs = post.directions(theta, phi).reshape(-1, 3)
    n = be.radiation_sum(dirs, sol.src_pts, sol.src_w, sol.k, backend)
    n = n.reshape(len(theta), len(phi), 3)
    e_th, e_ph = post.unit_vectors(theta, phi)
    f_t = np.sum(n * e_th, axis=-1)
    f_p = np.sum(n * e_ph, axis=-1)
    if model["ground"]:
        low = theta > np.pi / 2 + 1e-9
        f_t[low, :] = 0
        f_p[low, :] = 0
    return f_t, f_p


def _wire_pattern(model, sol, theta, phi, backend):
    f_t, f_p = _wire_fields(model, sol, theta, phi, backend)
    eff = 1.0 - sol.p_loss / sol.p_in if sol.p_in > 0 else 1.0
    pat = post.Pattern(theta, phi, f_t, f_p, efficiency=max(min(eff, 1.0), 1e-6), ground=model["ground"])
    p_rad = radiation_intensity_scale(sol.k) * pat.p_int
    balance = (p_rad + sol.p_loss) / sol.p_in if sol.p_in > 0 else None
    return pat, balance


def _patch_solution(model, freq):
    return pm.model(freq, model["length"], model["width"], model["h"], model["eps_r"],
                    model["tan_d"], model["feed_offset"])


def _patch_pattern(model, freq, circuit, theta, phi):
    weights = model["weights"](freq) if model.get("weights") else None
    f_t, f_p = pm.far_field(theta, phi, freq, model["length"], model["width"], model["h"],
                            model["eps_r"], model["centres"], weights)
    return post.Pattern(theta, phi, f_t, f_p, efficiency=circuit["eff"], ground=True)


def _at_connector(model, z_port, freq):
    tl = model.get("tl")
    if not tl:
        return z_port
    return complex(qs.tl_transform(z_port, tl["z0"], tl["eeff"], tl["length"], freq, tl["alpha"]))


def _b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype="<f4").tobytes()).decode("ascii")


def _sigma(params):
    return MATERIALS.get(params.get("material", "ideal"))


def analyze_fullwave(kind, params):
    """Cached full-wave result, or a pending marker the server turns into a job."""
    from . import fdtd_run as R
    try:
        spec = R.job_spec(kind, params)
    except ValueError as exc:
        raise UserError(str(exc))
    freq = _num(params, "freq_mhz", 1, 1e6)
    if R.cache_path(spec).is_file():
        name = next((p["name"] for p in presets_payload()["presets"]
                     if p["type"] == kind and p["params"].get("file") == params.get("file")), kind)
        return R.payload(spec, freq, name)
    return {"ok": True, "pending": True, "key": R.spec_key(spec), "spec": spec}


def analyze(kind, params, resolution_deg=2.0, backend=None):
    if str(kind).startswith("fdtd_"):
        return analyze_fullwave(kind, params)
    t_start = time.perf_counter()
    res = float(resolution_deg)
    if res not in (5, 3, 2, 1, 0.5):
        raise UserError("Resolution must be 5, 3, 2, 1 or 0.5 degrees.")
    backend = be.resolve(backend)
    freq = _num(params, "freq_mhz", 0.001, 1e6) * 1e6
    lam = C0 / freq
    model = _build(kind, params)
    theta, phi = post.make_grid(res)
    notes = list(model["notes"])
    timings = {}
    geometry = {"wires": [], "patches": [], "ground": None, "feeds": []}

    if model["kind"] == "wire":
        solver = WireSolver(model["wires"], model["feeds"], model["ground"], couplings=model.get("couplings"))
        sol = solver.solve(freq, _sigma(params))
        timings.update(sol.timings)
        t0 = time.perf_counter()
        pat, balance = _wire_pattern(model, sol, theta, phi, backend)
        timings["farfield"] = (time.perf_counter() - t0) * 1e3
        zin = _at_connector(model, sol.zin, freq)
        if model.get("tl"):
            notes.append(f"Impedance at the antenna port (end of the feed line): {sol.zin.real:.1f} "
                         f"{'−' if sol.zin.imag < 0 else '+'} j{abs(sol.zin.imag):.1f} Ω.")
        i_max = max(float(np.max(np.abs(c))) for c in sol.node_currents) or 1.0
        pts_all = []
        for w, cur in zip(model["wires"], sol.node_currents):
            geometry["wires"].append({"role": w.role, "radius": w.radius,
                                      "points": np.round(w.points, 6).tolist(),
                                      "current": np.round(np.abs(cur) / i_max, 4).tolist()})
            pts_all.append(w.points)
        for line in model.get("extra_lines", []):
            geometry["wires"].append({"role": line["role"], "radius": line["radius"],
                                      "points": np.round(line["points"], 6).tolist(),
                                      "current": [0.0] * len(line["points"]), "passive": True})
            pts_all.append(line["points"])
        if model.get("feed_marks"):
            geometry["feeds"] = [np.round(np.asarray(p), 6).tolist() for p in model["feed_marks"]]
        else:
            for f in model["feeds"]:
                geometry["feeds"].append(np.round(model["wires"][f.wire].points[f.node], 6).tolist())
        if model.get("board"):
            geometry["board"] = [np.round(o, 6).tolist() for o in model["board"]]
        extent = float(np.max(np.linalg.norm(np.vstack(pts_all), axis=1)))
        if model["ground"]:
            s = float(model.get("ground_size", 2 * extent))
            geometry["ground"] = {"z": 0.0, "size": [s, s], "infinite": True}
        seg_max = float(np.max(solver.dl))
        if seg_max > lam / 8:
            notes.append(f"Warning: longest segment is λ/{lam / seg_max:.1f}; increase the segment count for accuracy.")
        if float(np.min(solver.dl / solver.rad)) < 2.0:
            notes.append("Warning: segments are shorter than twice the wire radius; the thin-wire approximation degrades.")
        info_solver = "Wire MoM (EFIE, triangle basis, Galerkin)"
        segs, unknowns = solver.nseg, solver.nbasis
    else:
        t0 = time.perf_counter()
        circuit = _patch_solution(model, freq)
        pat = _patch_pattern(model, freq, circuit, theta, phi)
        timings["farfield"] = (time.perf_counter() - t0) * 1e3
        zin, balance = circuit["z"], None
        if model.get("network"):
            notes.append(f"Single patch impedance: {circuit['z'].real:.1f} "
                         f"{'−' if circuit['z'].imag < 0 else '+'} j{abs(circuit['z'].imag):.1f} Ω.")
            zin = complex(model["network"](circuit["z"], freq))
        backend = "numpy"
        ln, wd, h = model["length"], model["width"], model["h"]
        signs = model.get("feed_sign") or [1] * len(model["centres"])
        for (cx, cy), sg in zip(model["centres"], signs):
            fx = float(cx - sg * model["feed_offset"])
            geometry["patches"].append({"center": [float(cx), float(cy), h], "size": [ln, wd],
                                        "feed": [fx, float(cy), h]})
            geometry["feeds"].append([fx, float(cy), h])
        span = np.max(np.abs(model["centres"]), axis=0) if len(model["centres"]) else np.zeros(2)
        gx, gy = 2 * span[0] + ln + 0.3 * lam, 2 * span[1] + wd + 0.3 * lam
        geometry["ground"] = {"z": 0.0, "size": [float(gx), float(gy)], "infinite": True}
        extent = float(np.hypot(span[0] + ln / 2, span[1] + wd / 2))
        notes.append(f"Resonance {circuit['f0'] / 1e6:.1f} MHz, Q ≈ {circuit['q']:.0f}, "
                     f"SWR<2 bandwidth ≈ {circuit['bw_swr2'] * 100:.1f} %, "
                     f"edge resistance ≈ {circuit['r_edge']:.0f} Ω.")
        info_solver = "Cavity / transmission-line model (analytic)"
        segs = unknowns = 0

    metrics = pat.metrics()
    metrics.update(post.match_metrics(zin))
    metrics["power_balance"] = None if balance is None else float(balance)
    geometry["extent"] = extent
    timings["total"] = (time.perf_counter() - t_start) * 1e3
    return {
        "ok": True,
        "info": {"name": model["name"], "freq_mhz": freq / 1e6, "wavelength_mm": lam * 1e3,
                 "solver": info_solver, "segments": segs, "unknowns": unknowns, "backend": backend,
                 "directions": int(len(theta) * len(phi)),
                 "timings_ms": {k: round(v, 2) for k, v in timings.items()}, "notes": notes},
        "geometry": geometry,
        "pattern": {"theta_deg": np.round(np.degrees(theta), 4).tolist(),
                    "phi_deg": np.round(np.degrees(phi), 4).tolist(),
                    "n_theta": len(theta), "n_phi": len(phi), "floor_dbi": post.FLOOR_DBI,
                    "components": {k: _b64(post.to_db(v)) for k, v in pat.lin.items()}},
        "metrics": metrics,
    }


def sweep(kind, params, start_mhz, stop_mhz, points, backend=None):
    t_start = time.perf_counter()
    points = int(points)
    if not (2 <= points <= 201):
        raise UserError("Number of points must be between 2 and 201.")
    start, stop = float(start_mhz), float(stop_mhz)
    if not (0 < start < stop):
        raise UserError("Start frequency must be positive and below the stop frequency.")
    model = _build(kind, params)
    freqs = np.linspace(start, stop, points) * 1e6
    theta, phi = post.make_grid(5.0)
    out = {k: [] for k in ("r", "x", "swr", "return_loss_db", "gain_dbi", "front_back_db")}
    solver = None
    if model["kind"] == "wire":
        solver = WireSolver(model["wires"], model["feeds"], model["ground"], couplings=model.get("couplings"))
    for f in freqs:
        if solver is not None:
            sol = solver.solve(float(f), _sigma(params))
            pat, _ = _wire_pattern(model, sol, theta, phi, "numpy")
            z = _at_connector(model, sol.zin, float(f))
        else:
            circuit = _patch_solution(model, float(f))
            pat = _patch_pattern(model, float(f), circuit, theta, phi)
            z = complex(model["network"](circuit["z"], float(f))) if model.get("network") else circuit["z"]
        m = pat.metrics()
        mm = post.match_metrics(z)
        out["r"].append(round(mm["z_real"], 3))
        out["x"].append(round(mm["z_imag"], 3))
        out["swr"].append(round(mm["swr"], 4))
        out["return_loss_db"].append(round(mm["return_loss_db"], 3))
        out["gain_dbi"].append(round(m["gain_dbi"], 3))
        fb = m["front_back_db"]
        out["front_back_db"].append(None if fb is None else round(fb, 3))
    return {"ok": True, "freq_mhz": np.round(freqs / 1e6, 4).tolist(), **out,
            "time_ms": round((time.perf_counter() - t_start) * 1e3, 1)}


def benchmark(kind, params, resolution_deg=1.0):
    model = _build(kind, params)
    freq = _num(params, "freq_mhz", 0.001, 1e6) * 1e6
    theta, phi = post.make_grid(float(resolution_deg))
    if model["kind"] != "wire":
        t0 = time.perf_counter()
        _patch_pattern(model, freq, _patch_solution(model, freq), theta, phi)
        ms = (time.perf_counter() - t0) * 1e3
        return {"ok": True, "directions": len(theta) * len(phi), "sources": len(model["centres"]),
                "note": "The patch model is analytic; the GPU is not used.",
                "results": [{"backend": "numpy", "farfield_ms": round(ms, 2)}]}
    sol = WireSolver(model["wires"], model["feeds"], model["ground"], couplings=model.get("couplings")).solve(freq, _sigma(params))
    dirs = post.directions(theta, phi).reshape(-1, 3)
    results = []
    for name in be.available():
        if name == "mlx":
            be.radiation_sum(dirs[:2048], sol.src_pts, sol.src_w, sol.k, name)     # warm-up
        best = np.inf
        for _ in range(2):
            t0 = time.perf_counter()
            be.radiation_sum(dirs, sol.src_pts, sol.src_w, sol.k, name)
            best = min(best, (time.perf_counter() - t0) * 1e3)
        results.append({"backend": name, "farfield_ms": round(best, 2)})
    return {"ok": True, "directions": int(dirs.shape[0]), "sources": int(sol.src_pts.shape[0]),
            "results": results}
